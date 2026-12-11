"""Separate angular noise and local missing-data effects after registration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import WINDOWS, off_axis_errors, window_data
from exp5_independent_indexing import SEED, observed_planes
from exp5_observed import nearest_planes
from exp5_stereology import clamped_plane_mask
from grains import segment_grains
from section_flow import average_compatible


COMPATIBLE_DEG = 8.
NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def repair_section(section, mask):
    """Smooth compatible neighbors and separately fill fully compatible local holes."""
    h, w = mask.shape
    qpad = np.pad(section, ((1, 1), (1, 1), (0, 0)))
    mpad = np.pad(mask, 1)
    neighbors = np.stack([qpad[1+y:1+y+h, 1+x:1+x+w] for y, x in NEIGHBORS])
    available = np.stack([mpad[1+y:1+y+h, 1+x:1+x+w] for y, x in NEIGHBORS])

    smooth = section.copy()
    count = np.ones(mask.shape, dtype=int)
    for q, valid in zip(neighbors, available):
        candidates = mask & valid
        compatible = candidates.copy()
        compatible[candidates] = cr.misorientation_angle(section[candidates], q[candidates]) <= COMPATIBLE_DEG
        count[compatible] += 1
        smooth[compatible] = average_compatible(smooth[compatible], q[compatible], 1. / count[compatible, None])

    holes = ~mask & (available.sum(axis=0) >= 4)
    local = neighbors[:, holes].transpose(1, 0, 2)
    present = available[:, holes].T
    accepted = np.ones(len(local), dtype=bool)
    for k in range(len(NEIGHBORS)):
        for j in range(k):
            both = accepted & present[:, k] & present[:, j]
            accepted[both] = cr.misorientation_angle(local[both, k], local[both, j]) <= COMPATIBLE_DEG
    eligible = holes.copy()
    eligible[holes] = accepted
    local, present = local[accepted], present[accepted]
    indices = np.arange(len(local))
    filled = local[indices, present.argmax(axis=1)]
    count = np.zeros(len(local), dtype=int)
    for i in range(len(NEIGHBORS)):
        valid = present[:, i]
        count[valid] += 1
        filled[valid] = average_compatible(filled[valid], local[valid, i], 1. / count[valid, None])
    completed = section.copy()
    completed[eligible] = filled
    combined = smooth.copy()
    combined[eligible] = filled
    return {"raw": (section, mask), "smooth": (smooth, mask), "fill": (completed, mask | eligible),
            "smooth_fill": (combined, mask | eligible)}


def evaluate(q, mask, reference, positions, placed, sections, masks):
    variants = [repair_section(plane, available) for plane, available in zip(sections, masks)]
    hidden = np.ones_like(mask)
    for normal in {positions, placed}:
        for axis, coordinate in enumerate(normal):
            np.moveaxis(hidden, axis, 0)[coordinate] = False
    common = mask & (reference > 0)
    fixed = clamped_plane_mask(mask.shape, masks, placed)
    observed_q, _ = nearest_planes(sections, masks, placed)
    fields = {}
    for name in variants[0]:
        measured, support = zip(*(variant[name] for variant in variants))
        tracks, _ = section_tracks(measured, support, placed)
        nearest = nearest_planes(measured, support, placed)
        prediction, available = transported_planes(measured, support, placed, nearest, tracks)
        field, _ = segment_grains(prediction, available, threshold=5., min_voxels=16)
        prediction[fixed] = observed_q[fixed]
        common &= available & (field > 0)
        fields[name] = (prediction, field, available)
    use = common & hidden
    metrics = {}
    for name, (pred, field, available) in fields.items():
        metrics[name] = {"hidden_deg": float(cr.misorientation_angle(pred[use], q[use]).mean()),
                         "face_f1": mx.interface_face_scores(field, reference, common, hidden)["exact_f1_micro"],
                         "axial_c2_rmse_13_24": long_range_scores(field, reference, common, hidden),
                         "off_axis_c2_rmse": off_axis_errors(field, reference, common, hidden),
                         "hidden_coverage": float(available[mask & hidden].mean())}
    return {"positions": positions, "placed_positions": placed, "hidden_voxels": int(use.sum()),
            "added_pixels": sum(int(v["fill"][1].sum() - v["raw"][1].sum()) for v in variants), "metrics": metrics}


def audit_fills(q, mask, positions, sections, masks):
    rows = []
    for axis, (position, section, seen) in enumerate(zip(positions, sections, masks)):
        recovered, support = repair_section(section, seen)["fill"]
        original = mask.take(position, axis)
        added = support & ~seen
        checked = added & original
        error = cr.misorientation_angle(recovered[checked], q.take(position, axis)[checked])
        rows.append({"synthetically_dropped": int((original & ~seen).sum()),
                     "synthetically_dropped_recovered": int(checked.sum()),
                     "originally_unindexed_filled": int((added & ~original).sum()),
                     "angle_sum_deg": float(error.sum()), "within_5_deg": int((error <= 5).sum())})
    return {"positions": positions, "planes": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specimen", choices=WINDOWS, required=True)
    parser.add_argument("--fill-audit", action="store_true", help="Audit added pixels against pre-perturbation sections")
    args = parser.parse_args()
    specimen = args.specimen
    _, _, (q, mask, labels) = window_data(specimen)
    root = Path("results/exp5")
    audit = json.loads((root / f"independent_indexing_{specimen}.json").read_text(encoding="utf-8"))
    assert [hashlib.sha256(x.tobytes()).hexdigest() for x in (q, mask, labels)] == audit["input_hashes"]
    rows = [r for r in audit["rows"] if r["condition"] == "strong"]
    assert len(rows) == 6
    report = {"specimen": specimen, "input_hashes": audit["input_hashes"], "compatible_degrees": COMPATIBLE_DEG,
              "synthetic_perturbation": True, "rows": []}
    prefix = "indexing_fill_audit" if args.fill_audit else "indexing_repair"
    output = root / f"{prefix}_{specimen}.json"
    for index, trial in enumerate(rows):
        positions = tuple(trial["positions"])
        placed = tuple(trial["registration"]["evidence"]["offset"])
        sections, masks = observed_planes(q, mask, positions, "strong", SEED + index)
        if args.fill_audit:
            report["rows"].append(audit_fills(q, mask, positions, sections, masks))
            continue
        row = evaluate(q, mask, labels, positions, placed, sections, masks)
        report["rows"].append(row)
        print(specimen, index, row["added_pixels"], {k: (round(v["hidden_deg"], 3), round(v["face_f1"], 4))
                                                   for k, v in row["metrics"].items()}, flush=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
