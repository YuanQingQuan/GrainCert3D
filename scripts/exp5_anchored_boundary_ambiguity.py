"""Embed C2-indistinguishable synthetic inclusions into measured grain volumes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure


OUTPUT = Path("results/exp5/anchored_boundary_ambiguity.json")
DELTAS = tuple(tuple(lag if a == axis else 0 for a in range(3))
               for axis in range(3) for lag in range(1, 25)) + (
    (0, 6, 6), (6, 0, 6), (6, 6, 0), (6, 6, 6), (6, -6, 6), (-6, 6, 6),
)
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)
OFFSETS = np.indices((3, 3, 3)).reshape(3, -1).T - 1


def pair_slices(shape, delta):
    return (tuple(slice(max(0, -d), min(n, n - d)) for d, n in zip(delta, shape)),
            tuple(slice(max(0, d), min(n, n + d)) for d, n in zip(delta, shape)))


def signatures(labels, centers, parents):
    """Equal signatures imply identical pair-count losses for congruent inclusions."""
    pad = 25
    padded = np.pad(labels, pad)
    inside = centers[:, None, :] + OFFSETS + pad
    out = np.empty((len(centers), len(DELTAS)), dtype=np.uint8)
    for k, delta in enumerate(DELTAS):
        shifted = np.asarray(delta)
        plus = (padded[tuple((inside + shifted).transpose(2, 0, 1))] == parents[:, None]).sum(axis=1)
        minus = (padded[tuple((inside - shifted).transpose(2, 0, 1))] == parents[:, None]).sum(axis=1)
        out[:, k] = plus + minus
    return out


def paired_centers(labels, eligible):
    lo = ndimage.minimum_filter(labels, size=3, mode="constant", cval=0)
    hi = ndimage.maximum_filter(labels, size=3, mode="constant", cval=0)
    centers = np.argwhere((lo > 0) & (lo == hi) & ndimage.binary_erosion(eligible, structure=np.ones((3,)*3)))
    parents = labels[tuple(centers.T)]
    fingerprint = signatures(labels, centers, parents)
    keys = np.column_stack((parents, fingerprint))
    _, inverse, groups = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    parts = np.split(order, np.cumsum(groups)[:-1])
    candidates = {}
    for group in parts:
        if len(group) < 2:
            continue
        parent = int(parents[group[0]])
        sites = centers[group]
        for a in range(3):
            p, q = sites[np.argmin(sites[:, a])], sites[np.argmax(sites[:, a])]
            distance = int(q[a] - p[a])
            if distance >= 4 and distance > candidates.get(parent, (0,))[0]:
                candidates[parent] = (distance, p, q)
    result = {}
    boxes = ndimage.find_objects(labels)
    for parent, (distance, first, second) in candidates.items():
        box = boxes[parent - 1]
        parent_mask = labels[box] == parent
        if ndimage.label(parent_mask, structure=CONNECTIVITY)[1] != 1:
            continue
        keep = True
        start = np.array([s.start for s in box])
        for center in (first, second):
            copy = parent_mask.copy()
            copy[tuple((center + OFFSETS - start).T)] = False
            keep &= ndimage.label(copy, structure=CONNECTIVITY)[1] == 1
        if keep:
            result[parent] = distance, first, second
    return result, len(centers)


def compare_boundaries(reference, first, second, valid):
    baseline = shared = unique_first = unique_second = 0
    for axis in range(3):
        a, b = pair_slices(reference.shape, tuple(int(i == axis) for i in range(3)))
        use = valid[a] & valid[b]
        old = use & (reference[a] != reference[b])
        fa = use & (first[a] != first[b])
        fb = use & (second[a] != second[b])
        assert np.all(fa[old]) and np.all(fb[old])
        baseline += int(old.sum())
        shared += int((fa & fb).sum())
        unique_first += int((fa & ~fb).sum())
        unique_second += int((fb & ~fa).sum())
    assert unique_first == unique_second and baseline == shared
    return baseline, unique_first


def evaluate(valid, grains, positions):
    reference = np.where(valid, grains, 0)
    valid = reference > 0
    exposed = geometry_exposure(valid.shape, positions)
    sites, center_count = paired_centers(reference, valid & ~exposed)
    first, second = reference.copy(), reference.copy()
    records = []
    for label, (parent, (distance, a, b)) in enumerate(sorted(sites.items()), int(reference.max()) + 1):
        first[tuple((a + OFFSETS).T)] = label
        second[tuple((b + OFFSETS).T)] = label
        records.append({"parent": parent, "first": a.tolist(), "second": b.tolist(), "axis_separation": distance})
    np.testing.assert_array_equal(first[exposed], second[exposed])
    np.testing.assert_array_equal(np.bincount(first.ravel()), np.bincount(second.ravel()))
    for delta in DELTAS:
        a, b = pair_slices(reference.shape, delta)
        use = valid[a] & valid[b]
        same_first = use & (first[a] == first[b])
        same_second = use & (second[a] == second[b])
        assert int(same_first.sum()) == int(same_second.sum())
        assert int((same_first & (~exposed[a] | ~exposed[b])).sum()) == int(
            (same_second & (~exposed[a] | ~exposed[b])).sum())
    initial, exclusive = compare_boundaries(reference, first, second, valid)
    sum_faces = initial + exclusive
    return {"positions": positions, "native_faces": initial, "centers_in_homogeneous_3x3x3": center_count,
            "paired_parents": len(records), "exclusive_faces_each": exclusive,
            "pair_face_f1": initial / sum_faces if sum_faces else None,
            "minimax_whole_face_f1_fixed_budget": 1 - exclusive / (2 * sum_faces) if sum_faces else None,
            "placements": records}


def main():
    output = {"hybrid_synthetic": True, "lags": DELTAS, "windows": []}
    for name, origin, arrays in cases():
        window = {"specimen": name, "origin": origin, "rows": [],
                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        output["windows"].append(window)
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(arrays[1], arrays[2], positions)
            window["rows"].append(row)
            print(name, positions, row["paired_parents"], row["exclusive_faces_each"], flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
