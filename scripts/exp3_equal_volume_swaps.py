"""Enumerate directional texture witnesses with fixed observed grain geometry."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp4_observed import BOXES, FERRITE, SIZE, TUTORIAL, cr, load_reference, track_orientations
from exp5_stereology import CENTRAL
from grains import grain_neighbors


LAG = 8
MAX_SWAPS = 14


def choose_swaps(sizes, marked):
    pairs = []
    for size in sorted(np.unique(sizes[1:]), reverse=True):
        ids = np.flatnonzero((sizes == size) & (np.arange(len(sizes)) > 0))
        pairs.extend(zip(ids[marked[ids]], ids[~marked[ids]]))
        if len(pairs) >= MAX_SWAPS:
            break
    return np.asarray(pairs[:MAX_SWAPS], dtype=np.int32).reshape(-1, 2)


def pair_endpoints(lab, axis, lag):
    rows = np.moveaxis(lab, axis, 0)
    a, b = rows[:-lag], rows[lag:]
    use = (a > 0) & (b > 0)
    return a[use], b[use]


def marked_counts(a, b, marked, swaps, states):
    """Expand the point-pair count as an exact quadratic over binary switches."""
    swaps_id = np.full(len(marked), -1, dtype=int)
    swaps_id[swaps.ravel()] = np.repeat(np.arange(len(swaps)), 2)
    va, vb = swaps_id[a], swaps_id[b]
    ma, mb = marked[a].astype(int), marked[b].astype(int)
    da, db = 1 - 2 * ma, 1 - 2 * mb
    linear = np.zeros(len(swaps), dtype=np.int64)
    np.add.at(linear, va[va >= 0], (da * mb)[va >= 0])
    np.add.at(linear, vb[vb >= 0], (db * ma)[vb >= 0])
    both = (va >= 0) & (vb >= 0)
    quadratic = np.zeros((len(swaps), len(swaps)), dtype=np.int64)
    np.add.at(quadratic, (va[both], vb[both]), (da * db)[both])
    return (ma @ mb) + states @ linear + np.sum((states @ quadratic) * states, axis=1)


def contact_constraints(q, labels, swaps, states, threshold=5.0):
    """Filter orientation assignments without creating any newly low-angle contact."""
    ids = np.full(len(q), -1, dtype=int)
    ids[swaps.ravel()] = np.repeat(np.arange(len(swaps)), 2)
    alternate = np.arange(len(q))
    alternate[swaps.ravel()] = swaps[:, ::-1].ravel()
    contacts = grain_neighbors(labels, labels > 0)[:, :2]
    a, b = contacts[np.any(ids[contacts] >= 0, axis=1)].T
    extended = np.pad(states, ((0, 0), (0, 1)))
    original = cr.misorientation_angle(q[a], q[b])
    bin_original = (original // 10).astype(int)
    gate = np.ones(len(states), bool)
    bin_gate = gate.copy()
    for i, j in ((0, 1), (1, 0), (1, 1)):
        angle = cr.misorientation_angle(q[alternate[a] if i else a], q[alternate[b] if j else b])
        for k in np.flatnonzero((original >= threshold) & (angle < threshold)):
            gate &= ~((extended[:, ids[a[k]]] == i) & (extended[:, ids[b[k]]] == j))
        for k in np.flatnonzero((angle // 10).astype(int) != bin_original):
            bin_gate &= ~((extended[:, ids[a[k]]] == i) & (extended[:, ids[b[k]]] == j))
    return gate, bin_gate


def read_window(material):
    if material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as data:
            quat, valid, lab = data["quat"], data["mask"], data["lab"]
    else:
        quat, valid, lab = load_reference(material)
    origin = CENTRAL.get(material, BOXES.get(material))
    box = tuple(slice(i, i + SIZE) for i in origin)
    used = np.where(valid[box] & (lab[box] > 0), lab[box], 0)
    # Reserve zero for unindexed material, including volumes with complete coverage.
    ids = np.unique(np.r_[0, used.ravel()])
    return quat[box], np.searchsorted(ids, used), ids


def evaluate(quat, labels, raw_ids):
    q = track_orientations(quat, labels)
    sizes = np.bincount(labels.ravel(), minlength=len(q))
    align = np.abs(cr.quat_to_matrix(q)[1:, 2]).max(axis=-1)
    mark = np.r_[False, align >= np.median(align)]
    swaps = choose_swaps(sizes, mark)
    if not len(swaps):
        return {"equal_volume_opposite_mark_swaps": [], "reachability": None}
    assert np.array_equal(sizes[swaps[:, 0]], sizes[swaps[:, 1]])
    all_states = (np.arange(2 ** len(swaps), dtype=np.int64)[:, None] >> np.arange(len(swaps))) & 1
    gate, bin_gate = contact_constraints(q, labels, swaps, all_states)
    states = all_states[gate]
    result, ranges = {}, {}
    for axis, name in enumerate("zyx"):
        a, b = pair_endpoints(labels, axis, LAG)
        total = marked_counts(a, b, mark, swaps, all_states)
        count = total[gate]
        result[name] = count
        for i in (int(count.argmin()), int(count.argmax())):
            flipped = swaps[states[i].astype(bool)].ravel()
            other = mark.copy()
            other[flipped] ^= True
            assert int((other[a] & other[b]).sum()) == int(count[i])
            assert int(sizes @ other) == int(sizes @ mark)
        strict = total[gate & bin_gate]
        denom = len(a)
        ranges[name] = {"reference": float(count[0] / denom),
                        "minimum": float(count.min() / denom), "maximum": float(count.max() / denom),
                        "unrestricted": [float(total.min() / denom), float(total.max() / denom)],
                        "also_same_angle_bins": [float(strict.min() / denom), float(strict.max() / denom)],
                        "min_witness_swaps": np.flatnonzero(states[count.argmin()]).tolist(),
                        "max_witness_swaps": np.flatnonzero(states[count.argmax()]).tolist()}
    joint = {}
    for a, b in (("z", "y"), ("z", "x"), ("y", "x")):
        col = [result[k] for k in (a, b)]
        both_max = (col[0] == col[0].max()) & (col[1] == col[1].max())
        bounds = [x.max() - x[0] for x in col]
        fraction = None
        if min(bounds) > 0:
            fraction = float(np.minimum(*[(x - x[0]) / upper for x, upper in zip(col, bounds)]).max())
        joint[a+b] = {"simultaneous_maxima": bool(both_max.any()),
                      "max_common_fraction_of_upward_excursions": fraction}
    return {"synthetic_orientation_permutation_on_real_fixed_labels": True,
            "median_nearest_pole_alignment": float(np.median(align)),
            "marked_voxel_count": int(sizes @ mark),
            "equal_volume_opposite_mark_swaps": [
                {"labels": raw_ids[p].tolist(), "voxels_per_grain": int(sizes[p[0]])} for p in swaps],
            "tailored_family_size": len(all_states),
            "no_new_sub5_degree_contact_count": len(states),
            "also_same_10_degree_bin_on_every_contact_count": int((gate & bin_gate).sum()),
            "lag_vox": LAG, "ranges": ranges, "joint_max": joint}


def main():
    out = Path("results/exp3/equal_volume_swaps.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    materials = {}
    for name in (*BOXES, *CENTRAL):
        materials[name] = evaluate(*read_window(name))
        out.write_text(json.dumps(materials, indent=2, allow_nan=False), encoding="utf-8")
        print(name, len(materials[name]["equal_volume_opposite_mark_swaps"]),
              materials[name].get("joint_max"), flush=True)


if __name__ == "__main__":
    main()
