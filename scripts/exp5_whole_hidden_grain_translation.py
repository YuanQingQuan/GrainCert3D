"""Translate compact measured grains while preserving three sections and exact C2 counts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from exp5_anchored_boundary_ambiguity import DELTAS, pair_slices
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure


OUTPUT = Path("results/exp5/whole_hidden_grain_translation.json")
CROSS = np.vstack((np.zeros((1, 3), dtype=int), np.eye(3, dtype=int), -np.eye(3, dtype=int)))
SHIFTS = sorted((tuple(x-4 for x in i) for i in np.ndindex(9, 9, 9)
                 if 2 <= np.linalg.norm(np.asarray(i)-4) <= 4),
                key=lambda x: (-sum(t*t for t in x), x))


def signature(parent, coords):
    padded = np.pad(parent, 25)
    points = coords + 25
    return tuple(sum(int(padded[tuple((points + s * np.asarray(lag)).T)].sum()) for s in (-1, 1))
                 for lag in DELTAS)


def find_translation(labels, exposed):
    keep = (labels > 0) & ~exposed
    shape = np.asarray(labels.shape)
    inventory = 0
    feasible = 0
    best = None
    for grain, box in enumerate(ndi.find_objects(labels), start=1):
        if box is None or any(r.start == 0 or r.stop == n for r, n in zip(box, shape)):
            continue
        local = labels[box] == grain
        if local.sum() < 8 or not keep[box][local].all() or ndi.label(local)[1] != 1:
            continue
        current = np.argwhere(local) + [s.start for s in box]
        halo = np.unique((current[:, None] + CROSS[None]).reshape(-1, 3), axis=0)
        neighbor = np.unique(labels[tuple(halo.T)])
        parent_ids = neighbor[neighbor != grain]
        if len(parent_ids) != 1 or parent_ids[0] <= 0:
            continue
        inventory += 1
        parent_id = int(parent_ids[0])
        parent = (labels == parent_id) | (labels == grain)
        key = None
        for delta in SHIFTS:
            moved, ring = current + delta, halo + delta
            if (ring < 0).any() or (ring >= shape).any():
                continue
            if not np.all(labels[tuple(ring.T)] == parent_id) or exposed[tuple(moved.T)].any():
                continue
            host_before = labels == parent_id
            host_after = parent.copy()
            host_after[tuple(moved.T)] = False
            if ndi.label(host_before)[1] != ndi.label(host_after)[1]:
                continue
            feasible += 1
            if key is None:
                key = np.asarray(signature(parent, current))
            delta_counts = np.abs(np.asarray(signature(parent, moved)) - key)
            rank = (int(delta_counts.sum()), -len(current), -sum(d*d for d in delta))
            if best is None or rank < best[0]:
                record = {"grain": grain, "parent": parent_id, "shift_zyx": delta,
                          "volume_voxels": len(current), "exact_78_counts": rank[0] == 0,
                          "expected_l1_count_change": rank[0]}
                best = (rank, record, current, moved)
    if best is None:
        return None, None, None, inventory, feasible
    _, record, start, end = best
    return record, start, end, inventory, feasible


def evaluate(_q, valid, ref, positions):
    orig = np.where(valid, ref, 0)
    exposed = geometry_exposure(orig.shape, positions)
    row, before, after, inventory, feasible = find_translation(orig, exposed)
    if row is None:
        return {"positions_zyx": positions, "single_host_grains_scanned": inventory,
                "geometrically_feasible_shifts_scanned": feasible, "translation": None}
    variant = orig.copy()
    old, new = tuple(before.T), tuple(after.T)
    variant[old], variant[new] = row["parent"], row["grain"]
    np.testing.assert_array_equal(variant[exposed], orig[exposed])
    np.testing.assert_array_equal(np.bincount(variant.ravel()), np.bincount(orig.ravel()))
    errors, probability_error = [], []
    for delta in DELTAS:
        a, b = pair_slices(orig.shape, delta)
        support = (orig[a] > 0) & (orig[b] > 0)
        use = support & (~exposed[a] | ~exposed[b])
        change = [abs(np.count_nonzero((orig[a] == orig[b]) & cover) -
                      np.count_nonzero((variant[a] == variant[b]) & cover))
                  for cover in (support, use)]
        assert change[0] == change[1]
        errors.append(change[1])
        probability_error.append(change[1] / int(use.sum()) if use.any() else 0.)
    assert sum(errors) == row["expected_l1_count_change"]
    changed = both = count_a = count_b = 0
    for axis in range(3):
        a, b = pair_slices(orig.shape, tuple(int(i == axis) for i in range(3)))
        use = (orig[a] > 0) & (orig[b] > 0) & (~exposed[a] | ~exposed[b])
        lhs = (orig[a] != orig[b]) & use
        rhs = (variant[a] != variant[b]) & use
        changed += np.count_nonzero(lhs != rhs)
        both += np.count_nonzero(lhs & rhs)
        count_a += np.count_nonzero(lhs)
        count_b += np.count_nonzero(rhs)
    row.update({"hidden_face_changes": int(changed), "hidden_boundary_f1": float(2*both/(count_a+count_b)),
                "lags_with_changed_counts": int(np.count_nonzero(errors)),
                "max_hidden_count_change": int(max(errors)),
                "max_hidden_same_grain_probability_change": float(max(probability_error))})
    return {"positions_zyx": positions, "single_host_grains_scanned": inventory,
            "geometrically_feasible_shifts_scanned": feasible, "translation": row}


def main():
    rows = []
    for name, origin, arrays in cases():
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            result = evaluate(*arrays, positions)
            rows.append({"specimen": name, "origin": origin,
                         "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
                         **result})
            print(name, positions, result["translation"] is not None, flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"counterfactual": True, "lags": DELTAS, "rows": rows},
                               indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
