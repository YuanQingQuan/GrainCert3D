"""Verify an equal-dose 4× sampling change on independently measured ferrite."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_section_flow import sampled_c2
from exp7_beladi_axis_replay import AUDIT, DATA, OUTPUT as ARCHIVE
from exp7_frozen_4x_grain_geometry import (
    components, contact_pairs, cr, cube, instance_matches, mx, reconstruct, score_geometry, shapes,
)


OUTPUT = Path("results/exp4/frozen_4x_beladi_center_gap.json")
ARMS = ("bounded_flow", "linked_centroid")


def moved_schedule(keep):
    gaps = np.diff(keep)
    assert gaps[-1] == 3 and (gaps[:-1] == 4).all()
    moved = keep.copy()
    moved[len(gaps) // 2 + 1:-1] -= 1
    np.testing.assert_array_equal(moved[[0, -1]], keep[[0, -1]])
    np.testing.assert_array_equal(np.sort(np.diff(moved)), np.sort(gaps))
    return moved


def predict(q, valid, keep):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    arms = reconstruct(measured, valid[keep], keep, valid.shape)
    for pred, _, _ in arms.values():
        np.testing.assert_array_equal(pred[keep], measured)
    return arms


def evaluate(q, valid, reference, original, spacing):
    keep = np.asarray(original["keep"])
    moved = moved_schedule(keep)
    configs = {"end_gap": keep, "center_gap": moved}
    candidates = {name: predict(q, valid, slices) for name, slices in configs.items()}
    support = valid & (reference > 0)
    original_support = support.copy()
    for _, labels, _ in candidates["end_gap"].values():
        original_support &= labels > 0
    original_hidden = np.ones(valid.shape, dtype=bool)
    original_hidden[keep] = False
    assert int((original_support & original_hidden).sum()) == original["paired_hidden_voxels"]
    for name in ARMS:
        _, labels, _ = candidates["end_gap"][name]
        boundary = mx.interface_face_scores(labels, reference, original_support, original_hidden)
        assert boundary["exact_f1_micro"] == original["metrics"][name]["face_f1"]

    common = original_support.copy()
    for _, labels, _ in candidates["center_gap"].values():
        common &= labels > 0
    hidden = original_hidden.copy()
    hidden[moved] = False
    use = hidden & common
    truth = components(np.where(common, reference, 0), connectivity=1)
    target_edges = contact_pairs(truth, hidden)
    target_shapes = shapes(truth, hidden, spacing)
    reference_c2 = sampled_c2(reference, common, hidden)

    measured_ids = {name: np.unique(truth[slices]) for name, slices in configs.items()}
    newly_visible = np.setdiff1d(measured_ids["center_gap"], measured_ids["end_gap"])
    newly_lost = np.setdiff1d(measured_ids["end_gap"], measured_ids["center_gap"])
    ids_scored = np.unique(truth[use])
    newly_visible = np.intersect1d(newly_visible, ids_scored)
    newly_lost = np.intersect1d(newly_lost, ids_scored)
    results = {}
    for config, slices in configs.items():
        row = {}
        for name in ARMS:
            field, labels, _ = candidates[config][name]
            f1 = mx.interface_face_scores(labels, reference, common, hidden)["exact_f1_micro"]
            q_error = cr.misorientation_angle(field[use], q[use]).mean()
            delta = sampled_c2(labels, common, hidden) - reference_c2
            part = components(np.where(common, labels, 0), connectivity=1)
            mapping, _ = instance_matches(part, truth, use)
            row[name] = {
                "face_f1": f1, "hidden_deg": float(q_error),
                "c2_rmse_zyx": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
                "matched_newly_visible": int(np.isin(mapping, newly_visible).sum()),
                "matched_newly_lost": int(np.isin(mapping, newly_lost).sum()),
                **score_geometry(labels, truth, common, hidden, spacing, target_edges, target_shapes),
            }
        results[config] = row
    return {
        "keep": {name: values.tolist() for name, values in configs.items()},
        "visible_indexed_fraction": {name: float(valid[values].mean()) for name, values in configs.items()},
        "paired_hidden_voxels": int(use.sum()),
        "paired_reference_instances_newly_visible": int(len(newly_visible)),
        "paired_reference_instances_newly_lost": int(len(newly_lost)),
        "metrics": results,
    }


def main():
    metadata = json.loads(AUDIT.read_text(encoding="utf-8"))
    spacing = metadata["spacing_um_zyx"]
    recorded = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    with np.load(DATA) as data:
        arrays = tuple(data[key] for key in ("quat", "mask", "lab"))
    rows = []
    for recorded_row in recorded["rows"]:
        if recorded_row["slice_normal"] != "z" or recorded_row["native_stride"] != 4:
            continue
        origin = recorded_row["origin_zyx"]
        patch = cube(arrays, origin, 64)
        with threadpool_limits(limits=2):
            row = evaluate(*patch, recorded_row, spacing)
        assert min(row["visible_indexed_fraction"].values()) >= 0.8
        rows.append({"origin_zyx": origin,
                     "input_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in patch], **row})
        print(origin, row["paired_hidden_voxels"], flush=True)
        write(rows, complete=False)
    assert len(rows) == 12
    write(rows, complete=True)


def write(rows, *, complete):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
