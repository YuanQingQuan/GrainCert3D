"""Post-hoc exact face-edit ceiling for measured three-section tangent patches."""
from __future__ import annotations

import hashlib
from itertools import chain
import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import correct, fit_patches, new_windows, PATCH_RADIUS
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains


OUTPUT = Path("results/exp5/interface_edit_oracle.json")
SPECIMENS = {"BeladiFerrite", "Al1050", "Al6016-T4"}


def face_edit_scores(base, truth, common, hidden, editable):
    """An oracle can toggle any eligible face incident to an editable voxel."""
    tp = fp = fn = 0
    reachable = {name: [0, 0, 0] for name in editable}
    for axis in range(3):
        a = tuple(slice(None, -1) if dim == axis else slice(None) for dim in range(3))
        b = tuple(slice(1, None) if dim == axis else slice(None) for dim in range(3))
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        predicted = (base[a] != base[b]) & use
        reference = (truth[a] != truth[b]) & use
        missed = reference & ~predicted
        excess = predicted & ~reference
        tp += int((predicted & reference).sum())
        fn += int(missed.sum())
        fp += int(excess.sum())
        for name, mask in editable.items():
            can_edit = mask[a] | mask[b]
            counts = reachable[name]
            counts[0] += int((missed & can_edit).sum())
            counts[1] += int((excess & can_edit).sum())
            counts[2] += int((reference & can_edit).sum())
    return {
        "true_positives": tp, "false_negatives": fn, "false_positives": fp,
        "face_f1": 2 * tp / (2 * tp + fp + fn),
        "ceilings": {
            name: {
                "reachable_false_negatives": recover,
                "reachable_false_positives": remove,
                "reachable_reference_faces": reference,
                "face_f1_bound": 2 * (tp + recover) / (2 * tp + fp + fn + recover - remove),
            }
            for name, (recover, remove, reference) in reachable.items()
        },
    }


def ball_union(anchors, radius, shape):
    mask = np.zeros(shape, dtype=bool)
    for anchor in anchors:
        lower = np.maximum(0, np.ceil(anchor - radius).astype(int))
        upper = np.minimum(shape, np.floor(anchor + radius).astype(int) + 1)
        tile = tuple(slice(lo, hi) for lo, hi in zip(lower, upper))
        mask[tile] |= sum((grid - center)**2 for grid, center in zip(np.ogrid[tile], anchor)) <= radius**2
    return mask


def evaluate(q, valid, truth, nominal):
    positions = tuple(round(p * (n - 1) / 63) for p, n in zip(nominal, valid.shape))
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    patches, crossings = fit_patches(sections, tracks, offsets)
    measured = geometry_exposure(valid.shape, offsets)
    hidden = ~geometry_exposure(valid.shape, positions)
    corrected, eligible = correct(base, assignment, measured, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    np.testing.assert_array_equal(corrected[measured & support], nearest[0][measured & support])
    base_lab = segment_grains(base, support, threshold=5., min_voxels=16)[0]
    corrected_lab = segment_grains(corrected, support, threshold=5., min_voxels=16)[0]
    common = valid & (truth > 0) & (base_lab > 0) & (corrected_lab > 0)
    editable = {
        "actual_changed": np.any(base != corrected, axis=-1),
        "current_eligibility": eligible,
        "radius8_geometric": ball_union([p[0] for p in patches], PATCH_RADIUS, valid.shape),
        "radius16_geometric": ball_union([p[0] for p in patches], PATCH_RADIUS * 2, valid.shape),
        "all_unobserved": ~measured,
    }
    visibility = np.bincount(truth[~hidden & valid])
    visible = np.flatnonzero(visibility)
    editable["visible_grain"] = np.isin(truth, visible)
    editable = {key: mask & common & hidden & ~measured for key, mask in editable.items()}
    bounds = face_edit_scores(base_lab, truth, common, hidden, editable)
    correction = face_edit_scores(corrected_lab, truth, common, hidden, {})
    return {
        "true_positions": positions, "estimated_positions": offsets, "registration": registration,
        "line_crossings": crossings, "accepted_patches": len(patches), "hidden_voxels": int((common & hidden).sum()),
        "editable_voxels": {k: int(v.sum()) for k, v in editable.items()},
        "baseline": bounds, "real_correction": correction,
    }


def main():
    entries = []
    groups = chain((("disjoint", case) for case in new_windows()),
                   (("main", case) for case in cases() if case[0] in SPECIMENS))
    for group, (name, origin, arrays) in groups:
        entry = {"specimen": name, "window": group, "origin": origin,
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "rows": []}
        entries.append(entry)
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            row = evaluate(*arrays, nominal)
            entry["rows"].append(row)
            print(name, group, row["true_positions"],
                  round(row["baseline"]["face_f1"], 4),
                  [round(r["face_f1_bound"], 4) for r in row["baseline"]["ceilings"].values()], flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(entries, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
