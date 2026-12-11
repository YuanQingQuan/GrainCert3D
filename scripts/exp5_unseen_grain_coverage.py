"""Test same-budget acquisition against exact reference-ID coverage ceilings."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks
from exp5_anchor_acquisition import reconstruction
from exp5_interface_tangents import score
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_sequential_interface_acquisition import COVERAGE_LIMIT, depth_cost
from exp5_unseen_grain_births import SPECIMENS


OUTPUT = Path("results/exp5/unseen_grain_coverage.json")


def feasible_pairs(shape, z):
    center = tuple(n // 2 for n in shape[1:])
    cost = depth_cost(shape, z)
    admit = np.zeros(cost.shape, dtype=bool)
    bounds = tuple(slice(n // 4, n - n // 4) for n in shape[1:])
    admit[bounds] = cost[bounds] <= COVERAGE_LIMIT * cost[center] + 1e-12
    return admit, cost


def distinct_on_line(labels, axis):
    return [np.setdiff1d(np.unique(a), [0], assume_unique=True) for a in np.moveaxis(labels, axis, 0)]


def select(q, valid, z, admit, cost):
    """Favor measured intersection lines with many different grain tracks."""
    ny, nx = valid.shape[1:]
    zq, zm = q[z], valid[z]
    blank_y, blank_x = np.zeros_like(q[:, 0]), np.zeros_like(q[:, :, 0])
    empty_y, empty_x = np.zeros_like(valid[:, 0]), np.zeros_like(valid[:, :, 0])
    initial, _ = section_tracks([zq, blank_y, blank_x], [zm, empty_y, empty_x], (z, ny//2, nx//2))
    by_y = distinct_on_line(initial[0], 0)
    y = min(np.flatnonzero(admit.any(axis=1)), key=lambda p: (-len(by_y[p]), cost[p].min(), p))
    tracks, _ = section_tracks([zq, q[:, y], blank_x], [zm, valid[:, y], empty_x], (z, y, nx//2))
    x_lines = [distinct_on_line(tracks[normal], 1) for normal in (0, 1)]
    x = min(np.flatnonzero(admit[y]),
            key=lambda p: (-len(np.union1d(x_lines[0][p], x_lines[1][p])), cost[y, p], p))
    return (z, int(y), int(x))


def incidence(reference, axis, n_ids):
    rows = np.moveaxis(reference, axis, 0)
    out = np.ones((len(rows), n_ids), dtype=bool)
    for i, plane in enumerate(rows):
        out[i, np.unique(plane)] = False
    return out


def optimal_pair(not_y, not_x, counts, yx_allowed, yx_cost):
    """Minimize mass missed by both slices at fixed first slice."""
    objective = (not_y * counts) @ not_x.T
    best_mass = objective[yx_allowed].min()
    ties = np.argwhere(yx_allowed & (objective == best_mass))
    y, x = min((tuple(p) for p in ties), key=lambda p: (yx_cost[p], p))
    return int(y), int(x), int(best_mass)


def evaluate(q, valid, lab, z, coverage):
    counts, not_seen = coverage
    admit, cost = feasible_pairs(valid.shape, z)
    center = (z, valid.shape[1] // 2, valid.shape[2] // 2)
    adaptive = select(q, valid, z, admit, cost)
    eligible = not_seen[0][z]
    mass_optimum = optimal_pair(not_seen[1], not_seen[2], counts * eligible, admit, cost)
    count_optimum = optimal_pair(not_seen[1], not_seen[2], ((counts > 0) & eligible).astype(int), admit, cost)
    placements = {"center": center, "line_diversity": adaptive, "oracle_mass": (z, *mass_optimum[:2])}
    common = valid & (lab > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    attempted, scored, reconstructions = set(), {}, {}
    for name, p in placements.items():
        if p not in reconstructions:
            sections = [q.take(i, axis=a) for a, i in enumerate(p)]
            masks = [valid.take(i, axis=a) for a, i in enumerate(p)]
            reconstructions[p] = reconstruction(sections, masks, combined_only=True)
        fields, inferred, registration, _, patches, _ = reconstructions[p]
        pred, labels = fields["combined"]
        measured = geometry_exposure(valid.shape, p)
        attempted.add(int(measured.sum()))
        hidden &= ~(measured | geometry_exposure(valid.shape, inferred))
        common &= labels > 0
        unseen_ids = eligible & not_seen[1][p[1]] & not_seen[2][p[2]]
        unseen_voxels = int(counts[unseen_ids].sum())
        scored[name] = {"positions": p, "inferred": inferred, "registration": registration,
                        "unseen_voxels": unseen_voxels, "unseen_grains": int(np.sum(unseen_ids & (counts > 0))),
                        "unseen_fraction_full_support": unseen_voxels / int(counts.sum()),
                        "geometric_cost": float(cost[p[1:]]), "patches": patches}
        placements[name] = (p, pred, labels)
    assert len(attempted) == 1 and scored["oracle_mass"]["unseen_voxels"] == mass_optimum[2]
    for name, (_, pred, labels) in placements.items():
        scored[name]["hidden_metrics"] = score(pred, labels, q, lab, common, hidden)
    return {"first_plane": z, "attempted_voxels": attempted.pop(), "feasible_pairs": int(admit.sum()),
            "observed_policy": scored, "oracle_minimum_unseen_grain_count": count_optimum[2],
            "oracle_count_positions": (z, *count_optimum[:2]), "common_hidden": int((common & hidden).sum())}


def main():
    result = {"distance_cost_limit_relative_to_center": COVERAGE_LIMIT, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        q, valid, lab = arrays
        native = np.where(valid, lab, 0)
        unique, dense = np.unique(native, return_inverse=True)
        if unique[0] != 0:
            dense += 1
        dense = dense.reshape(lab.shape)
        counts = np.bincount(dense.ravel()).astype(np.int64)
        counts[0] = 0
        not_seen = [incidence(dense, a, len(counts)) for a in range(3)]
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for n, d in SCOUT_FRACTIONS:
            row = evaluate(q, valid, lab, valid.shape[0] * n // d, (counts, not_seen))
            entry["rows"].append(row)
            print(name, row["first_plane"], {k: (round(v["unseen_fraction_full_support"], 4),
                                                 round(v["hidden_metrics"]["face_f1"], 4))
                                             for k, v in row["observed_policy"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
