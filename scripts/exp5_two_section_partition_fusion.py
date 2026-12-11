"""Project two-section face votes to a connected three-dimensional partition."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import score
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_two_section_face_agreement import estimate, score as face_score, stratum_ranking


OUTPUT = Path("results/exp5/two_section_partition_fusion.json")
CYCLE_OUTPUT = Path("results/exp5/two_section_partition_fusion_cycles.json")
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)
STEPS = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
PASSES = 4


def edge_slices(axis):
    a = [slice(None)] * 3
    b = a.copy()
    a[axis], b[axis] = slice(None, -1), slice(1, None)
    return tuple(a), tuple(b)


def build_target(labels, pairs, masks, offsets, locked):
    common = (labels > 0) & np.logical_and.reduce([pair > 0 for pair in pairs])
    depth = [np.abs(g - p) for g, p in zip(np.ogrid[tuple(slice(n) for n in labels.shape)], offsets)]
    nearest = np.minimum(np.minimum(depth[0], depth[1]), depth[2])
    source = np.argmin(np.stack([np.where(np.expand_dims(mask, a), depth[a], np.inf)
                                 for a, mask in enumerate(masks)]), axis=0)
    targets, votes, original, strata, masks_by_axis = [], [], [], [], []
    for axis in range(3):
        a, b = edge_slices(axis)
        allowed = common[a] & common[b] & ~(locked[a] & locked[b])
        masks_by_axis.append(allowed)
        current = labels[a] != labels[b]
        targets.append(current)
        original.append(current[allowed])
        votes.append(sum((pair[a][allowed] != pair[b][allowed]).astype(np.int8) for pair in pairs))
        d = np.maximum(nearest[a][allowed], nearest[b][allowed])
        strata.append((axis * (max(labels.shape) + 1) + d) * 2 + (source[a][allowed] != source[b][allowed]))
    baseline, votes, strata = (np.concatenate(x) for x in (original, votes, strata))
    if not len(baseline):
        return targets
    union = baseline | (votes > 0)
    selected = stratum_ranking(union, baseline, strata, votes, baseline.astype(np.int8))
    start = 0
    for target, allowed in zip(targets, masks_by_axis):
        end = start + int(allowed.sum())
        target[allowed] = selected[start:end]
        start = end
    return targets


def removable(labels, point, same_neighbors):
    if not len(same_neighbors):
        return False
    if len(same_neighbors) == 1:
        return True
    low = np.maximum(0, point - 1)
    high = np.minimum(labels.shape, point + 2)
    box = tuple(slice(i, j) for i, j in zip(low, high))
    block = labels[box] == labels[tuple(point)]
    block[tuple(point - low)] = False
    components, _ = ndimage.label(block, structure=CONNECTIVITY)
    marks = components[tuple((same_neighbors - low).T)]
    return marks[0] > 0 and np.all(marks == marks[0])


def single_cut_plaquettes(target, support):
    """A four-edge lattice square cannot separate labels on exactly one edge."""
    count = 0
    for a, b in ((0, 1), (0, 2), (1, 2)):
        low_a, high_a = edge_slices(a)
        low_b, high_b = edge_slices(b)
        complete = support[low_a] & support[high_a]
        usable = complete[low_b] & complete[high_b]
        cuts = (target[a][low_b].astype(np.int8) + target[a][high_b]
                + target[b][low_a] + target[b][high_a])
        count += int((usable & (cuts == 1)).sum())
    return count


def project(base_q, baseline, target, locked):
    labels, q = baseline.copy(), base_q.copy()
    frontier = np.zeros(labels.shape, bool)
    requested = 0
    for axis in range(3):
        a, b = edge_slices(axis)
        changed = (baseline[a] != baseline[b]) != target[axis]
        frontier[a] |= changed
        frontier[b] |= changed
        requested += int(changed.sum())
    frontier = ndimage.binary_dilation(frontier, structure=CONNECTIVITY) & ~locked & (labels > 0)
    active = np.argwhere(frontier)
    shape = np.asarray(labels.shape)
    edits = 0
    for _ in range(PASSES):
        accepted = 0
        for point in active:
            location = tuple(point)
            close = point + STEPS
            inside = ((close >= 0) & (close < shape)).all(axis=1)
            close, directions = close[inside], np.flatnonzero(inside)
            adjacent = labels[tuple(close.T)]
            valid = adjacent > 0
            close, directions, adjacent = close[valid], directions[valid], adjacent[valid]
            previous = labels[location]
            options = np.unique(adjacent[adjacent != previous])
            if not len(options):
                continue
            desired = np.array([target[d % 3][location if d < 3 else tuple(p)]
                                for d, p in zip(directions, close)])
            old_cost = np.count_nonzero((adjacent != previous) != desired)
            costs = np.count_nonzero((adjacent != options[:, None]) != desired, axis=1)
            best = int(np.argmin(costs))
            if costs[best] >= old_cost or not removable(labels, point, close[adjacent == previous]):
                continue
            new = options[best]
            labels[location] = new
            q[location] = q[tuple(close[np.flatnonzero(adjacent == new)[0]])]
            accepted += 1
        edits += accepted
        if not accepted:
            break
    np.testing.assert_array_equal(labels[locked], baseline[locked])
    np.testing.assert_array_equal(q[locked], base_q[locked])
    initial_loss = final_loss = 0
    applied = 0
    for axis in range(3):
        a, b = edge_slices(axis)
        active_edges = (baseline[a] > 0) & (baseline[b] > 0)
        old = baseline[a] != baseline[b]
        new = labels[a] != labels[b]
        initial_loss += int((active_edges & (old != target[axis])).sum())
        final_loss += int((active_edges & (new != target[axis])).sum())
        applied += int((active_edges & (new != old)).sum())
    assert initial_loss == requested and final_loss <= initial_loss
    return q, labels, {"requested_faces": requested, "changed_faces": applied, "accepted_moves": edits,
                       "remaining_target_disagreement": final_loss,
                       "changed_voxels": int((labels != baseline).sum())}


def evaluate(q, valid, reference, positions, *, cycle_audit=False):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    base_q, baseline = estimate(sections, masks, offsets)
    pairs = [estimate(sections, masks, offsets, omit=a)[1] for a in range(3)]
    lock = geometry_exposure(valid.shape, offsets)
    target = build_target(baseline, pairs, masks, offsets, lock)
    fusion_q, fused, edits = project(base_q, baseline, target, lock)
    if cycle_audit:
        def from_labels(labels):
            return [labels[a] != labels[b] for a, b in map(edge_slices, range(3))]

        cuts = {k: single_cut_plaquettes(v, baseline > 0) for k, v in
                (("baseline", from_labels(baseline)), ("target", target), ("fusion", from_labels(fused)))}
        assert cuts["baseline"] == cuts["fusion"] == 0
        return {"positions": positions, "impossible_single_cut_squares": cuts,
                "minimum_target_edge_errors": (cuts["target"] + 3) // 4, "edits": edits}
    common = valid & (reference > 0) & (baseline > 0)
    hidden = ~(lock | geometry_exposure(valid.shape, positions))
    predictions, truth = [], []
    for axis in range(3):
        a, b = edge_slices(axis)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        predictions.append(target[axis][use])
        truth.append(reference[a][use] != reference[b][use])
    return {"positions": positions, "offsets": offsets, "registration": registration,
            "common_hidden_voxels": int((hidden & common).sum()), "edits": edits,
            "raw_target": face_score(np.concatenate(truth), np.concatenate(predictions)),
            "baseline": score(base_q, baseline, q, reference, common, hidden),
            "fusion": score(fusion_q, fused, q, reference, common, hidden)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle-audit", action="store_true", help="Audit elementary cycles at each center placement.")
    options = parser.parse_args()
    output = CYCLE_OUTPUT if options.cycle_audit else OUTPUT
    result = {"passes": PASSES, "windows": []}
    for name, origin, arrays in cases():
        rows = []
        result["windows"].append({"specimen": name, "origin": origin, "rows": rows,
                                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        fractions = ((1, 2),) if options.cycle_audit else SCOUT_FRACTIONS
        for m, n in fractions:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions, cycle_audit=options.cycle_audit)
            rows.append(row)
            if options.cycle_audit:
                print(name, positions, row["impossible_single_cut_squares"], flush=True)
            else:
                print(name, positions, row["edits"], f'{row["baseline"]["face_f1"]:.6f}',
                      f'{row["fusion"]["face_f1"]:.6f}', flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
