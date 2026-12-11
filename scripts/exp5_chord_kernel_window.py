"""Separate finite-window exposure from grain continuation in three-plane reconstruction."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_kernel import grain_votes, SMOOTHING_FRACTION
from exp5_interface_tangents import score
from exp5_intersection_estimator import LABDCT_TEST
from exp5_observed import nearest_planes, rank_offsets
from exp5_scout_planes import cases, geometry_exposure
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains
from section_reach import axial_survival


OUTPUT = Path("results/exp5/chord_kernel_window.json")


def count_chords(labels, axis):
    """Count observable intervals, no-crossing intervals and equal endpoints."""
    line = np.moveaxis(labels, axis, 0)
    live = line > 0
    bad = np.cumsum(~live, axis=0, dtype=np.int32)
    bad = np.concatenate([np.zeros_like(bad[:1]), bad])
    edges = np.concatenate([np.zeros_like(line[:1], dtype=np.int32),
                            np.cumsum(line[1:] != line[:-1], axis=0, dtype=np.int32)])
    rows = []
    for k in range(len(line)):
        span = bad[k + 1:] == bad[:len(line) - k]
        intact = edges[k:] == edges[:len(line) - k]
        equal = line[k:] == line[:len(line) - k]
        rows.append((span.sum(), (span & intact).sum(), (span & equal).sum()))
    return np.asarray(rows)


def conditional_curves(sections, shape):
    output = []
    for axis, length in enumerate(shape):
        count = sum(count_chords(section, axis - (axis > normal)) for normal, section in enumerate(sections)
                    if normal != axis)
        total, intact, _ = count.T
        cond = np.divide(intact, total, out=np.zeros(length), where=total > 0)
        output.append(cond)
    return output


def evaluate(q, valid, reference, nominal):
    positions = tuple(round(p * (n - 1) / 63) for p, n in zip(nominal, valid.shape))
    sections = [q.take(i, axis=a) for a, i in enumerate(positions)]
    masks = [valid.take(i, axis=a) for a, i in enumerate(positions)]
    offsets = rank_offsets(sections, masks, count=1)[0][0]
    nearest = nearest_planes(sections, masks, offsets)
    tracks, observed = section_tracks(sections, masks, offsets)
    site = axial_survival(observed, valid.shape)
    conditional = conditional_curves(observed, valid.shape)
    width = np.maximum(.5, SMOOTHING_FRACTION * np.array([1 + 2 * c[1:].sum() for c in site]))
    transport, support = transported_planes(sections, masks, offsets, nearest, tracks)
    methods = {"transport": transport}
    for name, curves in (("site_exposure", site), ("conditional_chord", conditional)):
        methods[name] = grain_votes(sections, masks, tracks, offsets, nearest, curves, width, True)
    for axis, index in enumerate(offsets):
        for pred in methods.values():
            np.testing.assert_array_equal(pred.take(index, axis)[masks[axis]],
                                          nearest[0].take(index, axis)[masks[axis]])
    partitions = {name: segment_grains(pred, support, threshold=5., min_voxels=16)[0]
                  for name, pred in methods.items()}
    hidden = ~geometry_exposure(valid.shape, positions)
    common = valid & (reference > 0) & np.logical_and.reduce([lab > 0 for lab in partitions.values()])
    reference = np.where(valid, reference, 0)
    stats = {}
    for axis, normal in enumerate("zyx"):
        counts = count_chords(reference, axis)
        total, intact, equal = counts[13:25].T
        # The complete-path denominator is the same for the two 3D observables.
        curve = intact / total
        stats[normal] = {
            "mean_site_survival": float(np.mean(site[axis][13:25])),
            "mean_conditional_survival": float(np.mean(conditional[axis][13:25])),
            "true_complete_path_survival": float(curve.mean()),
            "true_complete_path_same_grain": float(np.mean(equal / total)),
            "site_vs_path_rmse": float(np.sqrt(np.mean((site[axis][13:25] - curve)**2))),
            "conditional_vs_path_rmse": float(np.sqrt(np.mean((conditional[axis][13:25] - curve)**2))),
        }
    return {
        "positions": positions, "estimated_positions": offsets, "statistics": stats,
        "hidden_common_voxels": int((common & hidden).sum()),
        "scores": {name: score(pred, partitions[name], q, reference, common, hidden)
                   for name, pred in methods.items()},
    }


def main():
    result = {}
    for name, _, arrays in cases():
        if name not in (*LABDCT_TEST, "BeladiFerrite"):
            continue
        rows = result.setdefault(name, [])
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            row = evaluate(*arrays, nominal)
            rows.append(row)
            print(name, row["positions"], {m: round(s["face_f1"], 4) for m, s in row["scores"].items()},
                  flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
