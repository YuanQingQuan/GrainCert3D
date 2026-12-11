"""Exchange measured orientation fields of whole hidden grains with fixed shapes and texture."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_anchored_boundary_ambiguity import pair_slices
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure


OUTPUT = Path("results/exp5/whole_hidden_grain_orientation_exchange.json")
MIN_VOXELS = 16
MIN_SWAP_ANGLE = 15.
MAX_GRAIN_RADIUS = 2.49
BOUNDARY_ANGLE = 5.
ORIENTATION_LAGS = tuple(tuple(lag if a == axis else 0 for a in range(3))
                         for axis in range(3) for lag in (1, 8, 16))


def hidden_inventory(q, valid, labels, exposed):
    invisible = set(np.unique(labels[valid & exposed]))
    groups = defaultdict(list)
    for identity, box in enumerate(ndi.find_objects(labels), start=1):
        if box is None or identity in invisible:
            continue
        if any(s.start == 0 or s.stop == n for s, n in zip(box, labels.shape)):
            continue
        region = labels[box] == identity
        size = int(region.sum())
        if (size < MIN_VOXELS or not valid[box][region].all() or
                ndi.label(region)[1] != 1):
            continue
        coords = np.argwhere(region) + [s.start for s in box]
        indices = np.ravel_multi_index(coords.T, labels.shape)
        measured = q.reshape(-1, 4)[indices]
        center_q = cr.symmetric_mean(measured)
        if cr.misorientation_angle(measured, np.broadcast_to(center_q, measured.shape)).max() > MAX_GRAIN_RADIUS:
            continue
        groups[size].append((identity, coords, indices, center_q))
    return groups


def interface_edges(shape, valid, lab, coords):
    src, dst = [], []
    for axis in range(3):
        for sign in (-1, 1):
            other = coords.copy()
            other[:, axis] += sign
            # Inventory excludes grains that touch the window boundary.
            x, y = tuple(coords.T), tuple(other.T)
            mask = valid[y] & (lab[x] != lab[y])
            src.append(np.ravel_multi_index(coords[mask].T, shape))
            dst.append(np.ravel_multi_index(other[mask].T, shape))
    return np.concatenate(src), np.concatenate(dst)


def changed_angles(q, valid, changed, transformed):
    audit = []
    for delta in ORIENTATION_LAGS:
        a, b = pair_slices(valid.shape, delta)
        use = valid[a] & valid[b]
        diff = use & (changed[a] | changed[b])
        total = int(use.sum())
        if total:
            before = cr.misorientation_angle(q[a][diff], q[b][diff])
            after = cr.misorientation_angle(transformed[a][diff], transformed[b][diff])
            audit.append({"lag_zyx": delta, "pair_count": total, "affected_pairs": int(diff.sum()),
                          "mean_cubic_angle_change_deg": float((after - before).sum() / total),
                          "mean_absolute_affected_angle_change_deg": float(np.abs(after - before).mean())
                          if diff.any() else 0.})
    return audit


def retrospective_probe_planes(changed, valid, visible, positions):
    """Find the best independent section for exposing this particular counterfactual."""
    if not changed.any():
        return []
    probes = []
    for axis, original in enumerate(positions):
        others = tuple(a for a in range(3) if a != axis)
        counts = changed.sum(axis=others)
        assert counts[original] == 0
        location = int(np.argmax(counts))
        available = np.take(valid & ~visible, location, axis=axis)
        probes.append({"axis": axis, "index": location, "affected_voxels": int(counts[location]),
                       "new_valid_voxels": int(available.sum())})
    return probes


def evaluate(q, valid, input_labels, positions):
    valid = valid & (input_labels > 0)
    labels = np.where(valid, input_labels, 0)
    visible = geometry_exposure(valid.shape, positions)
    inventory = hidden_inventory(q, valid, labels, visible)
    flat = q.reshape(-1, 4)
    permutation = np.arange(valid.size)
    candidates = []
    for size, grains in inventory.items():
        for first, second in combinations(grains, 2):
            separation = float(cr.misorientation_angle(first[3][None], second[3][None])[0])
            if separation >= MIN_SWAP_ANGLE:
                candidates.append((size * separation, size, separation, first, second))
    candidates.sort(key=lambda row: (-row[0], row[3][0], row[4][0]))
    locked, moves = set(), []
    for _, size, separation, a, b in candidates:
        if a[0] in locked or b[0] in locked:
            continue
        x0, y0 = interface_edges(valid.shape, valid, labels, a[1])
        x1, y1 = interface_edges(valid.shape, valid, labels, b[1])
        x, y = np.r_[x0, x1], np.r_[y0, y1]
        current = cr.misorientation_angle(flat[permutation[x]], flat[permutation[y]]) > BOUNDARY_ANGLE
        permutation[a[2]], permutation[b[2]] = b[2], a[2]
        proposal = cr.misorientation_angle(flat[permutation[x]], flat[permutation[y]]) > BOUNDARY_ANGLE
        if not np.array_equal(proposal, current):
            permutation[a[2]], permutation[b[2]] = a[2], b[2]
            continue
        moves.append({"first_id": a[0], "second_id": b[0], "grain_volume_voxels": size,
                      "center_separation_voxels": float(np.linalg.norm(a[1].mean(0) - b[1].mean(0))),
                      "orientation_separation_deg": separation})
        locked.update((a[0], b[0]))

    np.testing.assert_array_equal(np.sort(permutation), np.arange(valid.size))
    assert np.array_equal(permutation[visible.ravel()], np.flatnonzero(visible.ravel()))
    transformed = flat[permutation].reshape(q.shape)
    np.testing.assert_array_equal(q[visible], transformed[visible])
    changed = (permutation != np.arange(valid.size)).reshape(valid.shape)
    for axis in range(3):
        a, b = pair_slices(valid.shape, tuple(int(i == axis) for i in range(3)))
        use = valid[a] & valid[b] & (changed[a] | changed[b])
        before = cr.misorientation_angle(q[a][use], q[b][use]) > BOUNDARY_ANGLE
        after = cr.misorientation_angle(transformed[a][use], transformed[b][use]) > BOUNDARY_ANGLE
        np.testing.assert_array_equal(before, after)
    angles = cr.misorientation_angle(q[changed], transformed[changed])
    hidden = int((valid & ~visible).sum())
    return {"positions_zyx": positions, "hidden_voxels": hidden,
            "eligible_whole_hidden_grains": sum(map(len, inventory.values())),
            "candidate_swaps": len(candidates), "accepted_swaps": len(moves),
            "reassigned_hidden_voxels": int(changed.sum()),
            "moved_voxel_mean_misorientation_deg": float(angles.mean()) if changed.any() else None,
            "hidden_mean_misorientation_deg": float(angles.sum() / hidden) if hidden else None,
            "orientation_lag_changes": changed_angles(q, valid, changed, transformed),
            "retrospective_probe_planes": retrospective_probe_planes(changed, valid, visible, positions),
            "transformed_q_sha256": hashlib.sha256(transformed.tobytes()).hexdigest(),
            "exchanges": moves}


def main():
    windows = []
    for name, origin, arrays in cases():
        rows = []
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            with threadpool_limits(limits=2):
                result = evaluate(*arrays, positions)
            rows.append(result)
            print(name, positions, result["accepted_swaps"], result["reassigned_hidden_voxels"], flush=True)
        windows.append({"specimen": name, "origin": origin, "rows": rows,
                        "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"counterfactual": True, "windows": windows}, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
