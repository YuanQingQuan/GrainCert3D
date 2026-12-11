"""Replay projected grain-reach predictions on unregistered EBSD sections."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr, wasserstein_distance

from exp3_feasibility_zones import ORIGINS
from exp4_observed import BOXES, cr, load_reference, mx
from exp5_bounded_sections import projected_evidence, section_tracks, transported_planes
from exp5_chord_exchange import aspect, long_range_scores
from exp5_observed import nearest_planes, rank_offsets, texture_l1
from exp5_stereology import CHECK_POSITIONS, POSITIONS, clamped_plane_mask
from grains import grain_neighbors, segment_grains
from observed import _section_labels
from section_reach import (axial_survival, directional_chord_scales, reach_projection, relative_chord_scales,
                           section_reach, survival_projection)


ORIGINS = {**BOXES, **ORIGINS, "AA6014_NoIA": (0, 0, 0), "AA6014_IA_interior": (0, 0, 0),
           "Zircaloy4Nb_beta": (0, 0, 72)}
MATERIALS = tuple(ORIGINS)


def sample(name, origin, side):
    sl = tuple(slice(o, o + side) for o in origin)
    file = {"AA6014_NoIA": "AA6014_NoIA_remote", "AA6014_IA_interior": "AA6014_IA_interior",
            "Zircaloy4Nb_beta": "Zircaloy4Nb_beta", "NIST_IN718": "NIST_IN718"}.get(name)
    if file:
        with np.load(f"data/processed/{file}.npz") as data:
            return tuple(data[k][sl].copy() for k in ("quat", "mask", "lab"))
    return tuple(array[sl].copy() for array in load_reference(name))


def off_axis_errors(first, second, common, hidden):
    deltas = ((0, 6, 6), (6, 0, 6), (6, 6, 0), (6, 6, 6), (6, -6, 6), (-6, 6, 6))
    errors = []
    for delta in deltas:
        a = tuple(slice(max(0, -d), min(n, n - d)) for d, n in zip(delta, common.shape))
        b = tuple(slice(max(0, d), min(n, n + d)) for d, n in zip(delta, common.shape))
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        errors.append(float((first[a][use] == first[b][use]).mean() - (second[a][use] == second[b][use]).mean()))
    return float(np.sqrt(np.mean(np.square(errors))))


def section_pair_errors(candidate, reference, mask):
    errors = []
    for dy, dx in ((2, 0), (0, 2), (4, 0), (0, 4), (4, 4), (4, -4), (8, 0), (0, 8), (8, 8), (8, -8)):
        a = tuple(slice(max(0, -d), min(n, n - d)) for d, n in zip((dy, dx), mask.shape))
        b = tuple(slice(max(0, d), min(n, n + d)) for d, n in zip((dy, dx), mask.shape))
        shared = mask[a] & mask[b]
        if shared.any():
            errors.append(float((candidate[a][shared] == candidate[b][shared]).mean() -
                                (reference[a][shared] == reference[b][shared]).mean()))
    return float(np.mean(np.square(errors))) if errors else None


def select_by_replay(sections, masks, offsets, radius, taper):
    """Rank family members by two-to-one in-plane prediction of measured geometry."""
    errors = {name: [] for name in ("nearest", "area_reach", "tapered_reach", "supported_reach")}
    for axis, observed in enumerate(sections):
        visible = [m if i != axis else np.zeros_like(m) for i, m in enumerate(masks)]
        nearest = nearest_planes(sections, visible, offsets)
        candidates = {"nearest": nearest}
        for name, reach in (("area_reach", radius), ("tapered_reach", taper), ("supported_reach", taper)):
            candidates[name] = reach_projection(sections, visible, offsets, nearest, reach,
                                               require_support=name == "supported_reach")
        use = masks[axis] & nearest[1].take(offsets[axis], axis)
        use &= ~clamped_plane_mask(nearest[1].shape, visible, offsets).take(offsets[axis], axis)
        reference_labels = _section_labels(observed, use, 5.)
        for name, (prediction, _) in candidates.items():
            reconstructed = _section_labels(prediction.take(offsets[axis], axis), use, 5.)
            error = section_pair_errors(reconstructed, reference_labels, use)
            if error is not None:
                errors[name].append(error)
    means = {name: float(np.mean(v)) if v else None for name, v in errors.items()}
    choice = min(means, key=lambda name: means[name] if means[name] is not None else np.inf)
    return choice, means


def evaluate(quat, mask, reference, positions, replay=False, ratios=False, survival=False):
    sections = [quat.take(p, axis) for axis, p in enumerate(positions)]
    masks = [mask.take(p, axis) for axis, p in enumerate(positions)]
    tick = perf_counter()
    offsets, offset_cost = rank_offsets(sections, masks, count=1)[0]
    nearest = nearest_planes(sections, masks, offsets)
    tracks, labels = section_tracks(sections, masks, offsets)
    radius, taper = zip(*(section_reach(label) for label in labels))
    scales = directional_chord_scales(labels)
    fixed = clamped_plane_mask(mask.shape, masks, offsets)
    predictions = {
        "nearest": nearest,
        "transported": transported_planes(sections, masks, offsets, nearest, tracks),
    }
    if survival:
        curves = axial_survival(labels, mask.shape)
        predictions["directional_nearest"] = nearest_planes(sections, masks, offsets, axis_scale=1 / scales)
        predictions["chord_survival"] = survival_projection(sections, masks, offsets, nearest, curves)
    elif ratios:
        relative, reliable, closure_error = relative_chord_scales(labels)
        fitted = reach_projection(sections, masks, offsets, nearest, [s * r for s, r in zip(relative, taper)])
        predictions["directional_nearest"] = nearest_planes(sections, masks, offsets, axis_scale=1 / scales)
        predictions["directional_tapered_reach"] = reach_projection(sections, masks, offsets, nearest,
                                                                   [s * r for s, r in zip(scales, taper)])
        predictions["relative_reach"] = fitted if reliable else nearest
    elif replay:
        choice, replay_errors = select_by_replay(sections, masks, offsets, radius, taper)
        supported = reach_projection(sections, masks, offsets, nearest, taper, require_support=True)
        selected = {"nearest": nearest, "supported_reach": supported}.get(choice)
        if selected is None:
            selected = reach_projection(sections, masks, offsets, nearest, radius if choice == "area_reach" else taper)
        predictions["supported_reach"] = supported
        if choice not in predictions:
            predictions[choice] = selected
    else:
        predictions.update({
            "bounded_evidence": projected_evidence(sections, masks, offsets, nearest, tracks, cap=True),
            "area_reach": reach_projection(sections, masks, offsets, nearest, radius),
            "tapered_reach": reach_projection(sections, masks, offsets, nearest, taper),
            "directional_tapered_reach": reach_projection(sections, masks, offsets, nearest,
                                                         [s * r for s, r in zip(scales, taper)]),
        })
    seconds = perf_counter() - tick
    fields = {}
    common = mask & (reference > 0)
    for name, (prediction, covered) in predictions.items():
        np.testing.assert_array_equal(prediction[fixed], nearest[0][fixed])
        labels_3d, _ = segment_grains(prediction, covered, threshold=5., min_voxels=16)
        fields[name] = prediction, labels_3d
        common &= covered & (labels_3d > 0)
    hidden = ~clamped_plane_mask(mask.shape, masks, positions)
    use = common & hidden
    truth_aspect = aspect(reference, common)
    contact_count = len(grain_neighbors(reference, common))
    truth_hidden = quat[use]
    rows = {}
    for name, (q, field) in fields.items():
        predicted_aspect = aspect(field, common)
        rows[name] = {"hidden_deg": float(cr.misorientation_angle(q[use], truth_hidden).mean()),
                      "face_f1": mx.interface_face_scores(field, reference, common, hidden)["exact_f1_micro"],
                      "hidden_axial_c2_rmse_13_24_zyx": long_range_scores(field, reference, common, hidden),
                      "hidden_off_axis_c2_rmse": off_axis_errors(field, reference, common, hidden),
                      "texture_l1": texture_l1(q, quat, use),
                      "volume_distribution": mx.grain_scores(field, reference, common),
                      "contact_count": len(grain_neighbors(field, common)),
                      "log_aspect_wasserstein": float(wasserstein_distance(predicted_aspect, truth_aspect))
                      if len(predicted_aspect) and len(truth_aspect) else None}
    if survival:
        center, compared = "chord_survival", ("nearest", "directional_nearest")
    elif ratios:
        center, compared = "relative_reach", ("nearest", "directional_tapered_reach")
    elif replay:
        center, compared = choice, ("nearest", "supported_reach")
    else:
        center, compared = "directional_tapered_reach", ("area_reach", "tapered_reach")
    base = fields[center][0][use]
    variants = [fields[k][0][use] for k in compared]
    spread = np.mean([cr.misorientation_angle(base, q) for q in variants], axis=0)
    corr = spearmanr(spread, cr.misorientation_angle(base, truth_hidden)).statistic if np.ptp(spread) else None
    if replay:
        rows["selected_by_replay"] = rows[choice]
    return {"true_offsets_zyx": positions, "estimated_offsets_zyx": offsets, "registration_cost": offset_cost,
            "selected_model": choice if replay else None, "section_replay_l2": replay_errors if replay else None,
            "axial_survival_curves": [curve.tolist() for curve in curves] if survival else None,
            "relative_chord_scale": relative.tolist() if ratios else None,
            "relative_axis_rank_agrees": reliable if ratios else None,
            "relative_log_cycle_error": closure_error if ratios else None,
            "observed_chord_normal_scales": scales.tolist(), "seconds_generation": seconds,
            "shared_hidden_voxels": int(use.sum()), "reference_contact_count": contact_count,
            "geometric_candidate_spread_deg": float(spread.mean()),
            "spread_error_spearman": float(corr) if corr is not None and np.isfinite(corr) else None,
            "metrics": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=MATERIALS)
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--disjoint-e309l", action="store_true", help="Score two disjoint 48-cubes before the main x strip")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true")
    modes.add_argument("--ratios", action="store_true")
    modes.add_argument("--survival", action="store_true")
    args = parser.parse_args()
    names = (args.material,) if args.material else MATERIALS
    sources = [(name, ORIGINS[name], 64) for name in names]
    if args.disjoint_e309l:
        if args.material not in (None, "E309L"):
            parser.error("--disjoint-e309l requires E309L")
        sources = [("E309L", (z, 4, 0), 48) for z in (0, 48)]
    for name, origin, side in sources:
        arrays = sample(name, origin, side)
        report = {"specimen": name, "window_origin_zyx": origin, "window_side_voxels": side,
                  "inputs_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "runs": []}
        mode = "_survival" if args.survival else "_replay" if args.replay else "_ratios" if args.ratios else ""
        suffix = mode + ("_first" if args.first else "")
        if args.disjoint_e309l:
            suffix += f"_disjoint_z{origin[0]}"
        out = Path(f"results/exp5/section_reach_{name}{suffix}.json")
        for protocol in POSITIONS[:1] if args.first else (*POSITIONS, *CHECK_POSITIONS):
            positions = tuple(round(pos * (side - 1) / 63) for pos in protocol)
            row = evaluate(*arrays, positions, args.replay, args.ratios, args.survival)
            report["runs"].append(row)
            out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(name, positions, {k: (round(v["hidden_deg"], 3), round(v["face_f1"], 3),
                                       round(float(np.mean(v["hidden_axial_c2_rmse_13_24_zyx"])), 4),
                                       round(v["hidden_off_axis_c2_rmse"], 4))
                                    for k, v in row["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
