"""Grain tracks inferred solely from the measured orientation slices."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import crystal as cr
from grains import axis_misorientation


def track_orientations(quat, labels, *, sym_quats=None):
    """Average each positive label without repeatedly scanning the full input."""
    table = np.zeros((int(labels.max()) + 1, 4))
    table[:, 0] = 1
    flat_labels = labels.ravel()
    active = np.flatnonzero(flat_labels > 0)
    if not active.size:
        return table
    order = active[np.argsort(flat_labels[active], kind="stable")]
    ids, starts, lengths = np.unique(flat_labels[order], return_index=True, return_counts=True)
    ordered_quat = quat.reshape(-1, 4)[order]
    for grain, start, length in zip(ids, starts, lengths):
        table[grain] = cr.symmetric_mean(ordered_quat[start:start + length], sym_quats=sym_quats)
    return table


def _section_labels(quat, valid, threshold, *, sym_quats=None):
    ids = np.arange(valid.size, dtype=np.int32).reshape(valid.shape)
    edges = []
    for axis in (0, 1):
        angles = axis_misorientation(quat[None], valid[None], axis + 1, sym_quats=sym_quats)[0]
        lo = [slice(None)] * 2
        hi = lo.copy()
        lo[axis] = slice(None, -1)
        hi[axis] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        same = valid[lo] & valid[hi] & (angles <= threshold)
        edges.append(np.stack((ids[lo][same], ids[hi][same])))
    left, right = np.concatenate(edges, axis=1)
    graph = coo_matrix((np.ones(left.size), (left, right)), shape=(ids.size, ids.size))
    _, components = connected_components(graph, directed=False)
    labels = np.zeros(valid.shape, dtype=np.int32)
    labels[valid] = np.unique(components[valid.ravel()], return_inverse=True)[1] + 1
    return labels


def track_sections(quat, valid, threshold=5.0, *, sym_quats=None):
    """Label 2D components, then link reciprocal overlap matches in adjacent observations."""
    if quat.shape != valid.shape + (4,) or valid.ndim != 3:
        raise ValueError("Expected measured arrays with shape (sections, y, x[, 4])")
    labels = np.empty(valid.shape, dtype=np.int32)
    means = [np.array([1.0, 0.0, 0.0, 0.0])]
    for index, (section, mask) in enumerate(zip(quat, valid)):
        local = _section_labels(section, mask, threshold, sym_quats=sym_quats)
        labels[index] = np.where(mask, local + len(means) - 1, 0)
        means.extend(track_orientations(section, local, sym_quats=sym_quats)[1:])
    means = np.asarray(means)
    edges = []
    for left, right in zip(labels[:-1], labels[1:]):
        overlap = (left > 0) & (right > 0)
        if not overlap.any():
            continue
        pairs, counts = np.unique(np.stack((left[overlap], right[overlap]), axis=1),
                                  axis=0, return_counts=True)
        compatible = cr.misorientation_angle(means[pairs[:, 0]], means[pairs[:, 1]], sym_quats=sym_quats) <= threshold
        pairs, counts = pairs[compatible], counts[compatible]
        best_left, best_right = {}, {}
        for a, b, count in zip(*pairs.T, counts):
            if a not in best_left or count > best_left[a][1]:
                best_left[a] = (b, count)
            if b not in best_right or count > best_right[b][1]:
                best_right[b] = (a, count)
        edges.extend((a, b) for a, (b, _) in best_left.items() if best_right[b][0] == a)
    left, right = np.asarray(edges, dtype=int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(left.size), (left, right)), shape=(len(means), len(means)))
    _, tracks = connected_components(graph, directed=False)
    return tracks[labels]
