"""Merge touching regions only when an observed same-grain chord crosses their interface."""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from exp5_chord_exchange import long_range_scores
from exp5_section_reach import off_axis_errors
from exp5_three_plane_hidden_boundary_ranking import cr, endpoints, main, split_with_faces
from exp8_linked_resources import strict_faces

OUT = Path('results/exp5/three_plane_observed_split_merge.json')


def pairs(a, b, selected):
    return np.sort(np.column_stack((a[selected], b[selected])), axis=1)


def measured_evidence(labels, sections, masks, positions, *, sym_quats=None):
    positive, negative = Counter(), set()
    for normal, (q, mask, position) in enumerate(zip(sections, masks, positions)):
        lab = labels.take(position, axis=normal)
        for d in range(2):
            a, b = endpoints(2, d)
            common = mask[a] & mask[b] & (lab[a] != lab[b]) & (lab[a] > 0) & (lab[b] > 0)
            ids = pairs(lab[a], lab[b], common)
            same = cr.misorientation_angle(q[a][common], q[b][common], sym_quats=sym_quats) < 5.
            pos, count = np.unique(ids[same], axis=0, return_counts=True)
            positive.update({tuple(edge): int(n) for edge, n in zip(pos, count)})
            negative.update(map(tuple, np.unique(ids[~same], axis=0)))
    return positive, negative


def contacts(labels, anchored):
    counts = Counter()
    for d in range(3):
        a, b = endpoints(3, d)
        first, second = labels[a], labels[b]
        cross = (first != second) & anchored[first] & anchored[second]
        pos, count = np.unique(pairs(first, second, cross), axis=0, return_counts=True)
        counts.update({tuple(edge): int(n) for edge, n in zip(pos, count)})
    return counts


def merge(labels, old_labels, proposals, prohibited, budget=None, *, accept=None):
    n = int(labels.max()) + 1
    link = np.arange(n, dtype=np.int32)
    child, at = np.unique(labels.ravel(), return_index=True)
    parents = {int(c): {int(p)} for c, p in zip(child, old_labels.ravel()[at])}
    denied = defaultdict(set)
    for a, b in prohibited:
        denied[a].add(b)
        denied[b].add(a)

    def root(i):
        while link[i] != i:
            link[i] = link[link[i]]
            i = link[i]
        return int(i)

    accepted = []
    for a, b in proposals:
        if budget is not None and len(accepted) >= budget:
            break
        i, j = root(a), root(b)
        if i == j or j in denied[i] or parents[i] & parents[j]:
            continue
        if accept is not None and not accept(i, j):
            continue
        link[j] = i
        parents[i] |= parents.pop(j)
        for k in denied.pop(j, set()):
            denied[k].discard(j)
            denied[k].add(i)
            denied[i].add(k)
        accepted.append((int(a), int(b)))
    mapping = np.array([root(i) for i in range(n)], dtype=np.int32)
    assert all(mapping[a] != mapping[b] for a, b in prohibited)
    return mapping[labels], accepted


def merge_evidence(labels, sections, seen, positions):
    positive, negative = measured_evidence(labels, sections, seen, positions)
    anchored = np.zeros(labels.max() + 1, dtype=bool)
    for axis, pos in enumerate(positions):
        anchored[labels.take(pos, axis=axis)[seen[axis]]] = True
    anchored[0] = False
    area = contacts(labels, anchored)
    proposed = sorted(positive, key=lambda ab: (-positive[ab], -area[ab], ab))
    return proposed, negative, area


def alternatives(labels, base, sections, seen, positions):
    proposed, negative, area = merge_evidence(labels, sections, seen, positions)
    supported, accepted = merge(labels, base, proposed, negative)
    control_order = sorted(area, key=lambda ab: (-area[ab], ab))
    control, control_accepted = merge(labels, base, control_order, negative, len(accepted))
    if len(control_accepted) < len(accepted):
        supported, accepted = merge(labels, base, proposed, negative, len(control_accepted))
    assert len(accepted) == len(control_accepted)
    audit = dict(measured_same_pairs=len(proposed), measured_boundary_pairs=len(negative),
                 conflicting_pairs=len(set(proposed) & negative), accepted_merges=len(accepted),
                 shared_control_merges=len(set(accepted) & set(control_accepted)))
    return supported, control, audit


def metrics(labels, truth, common, hidden):
    return dict(strict_face_f1=strict_faces(labels, truth, common, hidden),
                axial_c2_rmse=long_range_scores(labels, truth, common, hidden),
                off_axis_c2_rmse=off_axis_errors(labels, truth, common, hidden))


def experiment(pred, cuts, sections, seen, positions, truth, common, hidden):
    base = split_with_faces(pred, [np.zeros_like(cut) for cut in cuts])
    split = split_with_faces(pred, cuts)
    joined, control, edits = alternatives(split, base, sections, seen, positions)
    joined_base, _, edits_base = alternatives(base, base, sections, seen, positions)
    arms = dict(split_then_chord=joined, split_then_contact=control, chord_only=joined_base)
    return dict(merge_audit=edits, merge_only_audit=edits_base,
                scores={name: metrics(labels, truth, common, hidden) for name,labels in arms.items()})


if __name__ == '__main__':
    main(experiment, OUT)
