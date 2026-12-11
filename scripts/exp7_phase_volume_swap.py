"""Test phase-guided reassignment at exactly matched beta occupancy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from exp4_external import sha256
from exp4_observed import cr, track_sections
from exp7_ia_interior import verify_code
from exp7_native_indexing_repair import (ROOT, ZIRCONIUM, audit_hidden_phase, frozen_track_fill,
                                         prepared_variants, specimen_cases, strict_face_f1_with_abstentions)
from exp7_zircaloy_phase_partition import phase_scores, read_volume
from phase_distance import distance_interval
from section_flow import reconstruct_bounded, reliable_flow


def phase_transport_costs(exposed, keep, shape, *, axial_in_plane_ratio=1.):
    """Transport signed distance intervals and their beta-mask-only control."""
    lower, upper, mask_lower, mask_upper = [np.zeros(shape, dtype=np.float32) for _ in range(4)]
    features = np.eye(3, dtype=np.float32)[exposed][..., 1:]
    grid = np.indices(shape[1:], dtype=np.float32)
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = int(hi - lo)
        if gap <= 1:
            continue
        phase = exposed[i:i + 2]
        valid = phase > 0
        beta = phase == 2
        cap = gap * axial_in_plane_ratio
        bounds = [(*distance_interval(b, ~v, cap), *distance_interval(b, ~b, cap)) for b, v in zip(beta, valid)]
        fwd, back = reliable_flow(features[i], features[i + 1], *valid, gap, grid)
        for z in range(lo + 1, hi):
            t = (z - lo) / gap
            for j, field in enumerate((lower, upper, mask_lower, mask_upper)):
                a = map_coordinates(bounds[0][j], grid - t * fwd, order=1, mode="nearest")
                b = map_coordinates(bounds[1][j], grid - (1 - t) * back, order=1, mode="nearest")
                field[z] = (1 - t) * a + t * b
    return lower, upper, mask_lower, mask_upper


def budgeted_swaps(raw, expanded, remove_cost, add_cost, keep):
    """Pair worst existing claims with best new claims when phase cost strictly falls."""
    selected = raw > 0
    replace = np.zeros_like(selected)
    movable = np.ones(len(raw), dtype=bool)
    movable[keep] = False
    for z in np.flatnonzero(movable):
        old = np.flatnonzero(selected[z])
        new = np.flatnonzero(~selected[z] & (expanded[z] > 0))
        undo = remove_cost[z].ravel()
        use = add_cost[z].ravel()
        old = old[np.argsort(-undo[old], kind="stable")]
        new = new[np.argsort(use[new], kind="stable")]
        count = min(len(old), len(new))
        improving = use[new[:count]] < undo[old[:count]]
        selected[z].flat[old[:count][improving]] = False
        replace[z].flat[new[:count][improving]] = True
    np.testing.assert_array_equal((selected | replace).sum(axis=(1, 2)), (raw > 0).sum(axis=(1, 2)))
    field = np.where(replace, expanded, np.where(selected, raw, 0))
    return field, replace


def predict(q, mask, phase, keep, *, axial_in_plane_ratio=1.):
    measured = q[keep].copy()
    support = mask[keep]
    measured[~support] = (1., 0., 0., 0.)
    variants, _ = prepared_variants(measured, support, phase == 0)
    filled, offer = variants["fill"]
    observed_tracks = track_sections(measured, support)
    anchored_tracks = frozen_track_fill(observed_tracks, offer & ~support)
    filled[~(anchored_tracks > 0)] = (1., 0., 0., 0.)
    raw_q, raw = reconstruct_bounded(measured, observed_tracks, keep, mask.shape, move=True)
    more_q, expanded = reconstruct_bounded(filled, anchored_tracks, keep, mask.shape, move=True)
    expanded[keep] = raw[keep]
    more_q[keep] = raw_q[keep]
    lower, upper, mask_lower, mask_upper = phase_transport_costs(
        phase, keep, mask.shape, axial_in_plane_ratio=axial_in_plane_ratio)
    mid, binary_mid = (lower + upper) / 2, (mask_lower + mask_upper) / 2
    results = {"raw": (raw_q, raw), "unmatched_expansion": (more_q, expanded)}
    for name, a, b in (("matched_beta_mask_cost", binary_mid, binary_mid), ("matched_phase", mid, mid),
                       ("matched_interval", lower, upper)):
        field, replace = budgeted_swaps(raw, expanded, a, b, keep)
        pred = raw_q.copy()
        pred[replace] = more_q[replace]
        results[name] = pred, field
    return results


def score(results, q, native_mask, reference, keep, centers, phase_truth):
    hidden = np.ones_like(native_mask)
    hidden[keep] = False
    truth_support = native_mask & (reference > 0)
    common = truth_support & hidden
    for _, field in results.values():
        common &= field > 0
    midpoint = audit_hidden_phase(results, centers, phase_truth)
    output = {}
    for key, (pred, field) in results.items():
        raw = results["raw"][1] > 0
        removed = raw & (field == 0)
        phase_boundary = phase_scores(np.where(field[centers] > 0, 2, 1), phase_truth)
        output[key] = {**midpoint[key], "removed_claims_by_phase": [int((removed[centers] & (phase_truth == i)).sum())
                                                                 for i in range(3)],
                       "hidden_midpoint_phase_face_f1": phase_boundary["in_plane_phase_edge_f1"],
                       "hidden_midpoint_phase_face_counts": phase_boundary["in_plane_phase_edge_counts_pred_ref_match"],
                       "total_predicted_beta_hidden": int(((field > 0) & hidden).sum()),
                       "hidden_grain_face_f1": strict_face_f1_with_abstentions(field, reference, truth_support, hidden),
                       "hidden_beta_indexed_coverage": float((field[truth_support & hidden] > 0).mean()),
                       "hidden_deg_common_support": float(cr.misorientation_angle(pred[common], q[common]).mean())}
    return {"common_hidden_voxels": int(common.sum()), "metrics": output}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--start", type=int, choices=(189, 301), required=True)
    start = cli.parse_args().start
    keep = verify_code()
    visible_catalog = ROOT / f"linked_sections_Zircaloy4Nb_beta_visible_survey_{start}_4x.json"
    hidden_catalog = Path(f"_audit/zircaloy_registered_hidden_midpoint_phase_{start}.json")
    manifest = json.loads(hidden_catalog.read_text(encoding="utf-8"))
    centers = np.asarray(manifest["keep"])
    assert np.intersect1d(keep, centers).size == 0
    result = {"start": start, "visible_source_sha256": sha256(visible_catalog),
              "hidden_catalog_sha256": sha256(hidden_catalog), "rows": []}
    for origin, (q, mask, labels), phase in specimen_cases(ZIRCONIUM, visible_catalog):
        models = predict(q, mask, phase, keep)
        row = next(w for w in manifest["windows"] if w["origin_yx"] == origin[1:])
        with read_volume(row, "phase") as phase_data:
            observed = phase_data["phase"]
        metrics = score(models, q, mask, labels, keep, centers, observed)
        result["rows"].append({"origin_zyx": origin, **metrics})
        print(origin, {k: (v["beta_prediction_f1"], v["hidden_grain_face_f1"])
                       for k, v in metrics["metrics"].items()}, flush=True)
    output = ROOT / f"phase_volume_swap_Zircaloy_{start}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
