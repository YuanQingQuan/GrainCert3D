"""Volume-preserving label exchanges driven by observed chord statistics."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def lineal_count(labels, axis, lag):
    """Continuous valid same-grain paths and their valid endpoint denominator."""
    path = sliding_window_view(labels, lag + 1, axis=axis)
    endpoints = (path[..., 0] > 0) & (path[..., -1] > 0)
    continuous = np.all(path == path[..., :1], axis=-1)
    return np.count_nonzero(endpoints & continuous), np.count_nonzero(endpoints)


def stencil_counts(labels):
    return np.asarray([lineal_count(labels, axis, lag) for lag in (1, 4) for axis in range(3)])


def swap_deltas(padded, first, second, axis, lag, move_axis):
    """Exact changes in continuous chord counts for each independent exchange."""
    n = len(first)
    along = np.eye(3, dtype=int)[axis]
    # The start coordinates affected by either voxel, with duplicate starts removed.
    starts = np.arange(-lag, 1)
    all_starts = np.concatenate((first[:, None] + starts[None, :, None] * along,
                                 second[:, None] + starts[None, :, None] * along), axis=1)
    keep = np.ones((n, 2 * (lag + 1)), dtype=bool)
    if axis == move_axis:
        keep[:, lag + 1:2 * lag + 1] = False
    coords = all_starts[:, :, None] + np.arange(lag + 1)[None, None, :, None] * along
    values = padded[tuple(np.moveaxis(coords, -1, 0))]
    first_label = padded[tuple(first.T)]
    second_label = padded[tuple(second.T)]
    new = np.where(np.all(coords == first[:, None, None], axis=-1), second_label[:, None, None], values)
    new = np.where(np.all(coords == second[:, None, None], axis=-1), first_label[:, None, None], new)
    before = np.all(values == values[..., :1], axis=-1) & (values[..., 0] > 0)
    after = np.all(new == new[..., :1], axis=-1) & (new[..., 0] > 0)
    return np.sum(after & keep, axis=1) - np.sum(before & keep, axis=1)


SIX = np.concatenate((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
LOCAL = np.stack(np.mgrid[-1:2, -1:2, -1:2], axis=-1).reshape(-1, 3)
ADJACENT = np.abs(LOCAL[:, None] - LOCAL[None]).sum(axis=-1) == 1
CARDINAL = np.abs(LOCAL).sum(axis=-1) == 1


def removable(padded, coords, values):
    """Check that the incident same-grain neighbours stay locally connected."""
    neighbours = coords[:, None, :] + LOCAL
    part = padded[tuple(np.moveaxis(neighbours, -1, 0))] == values[:, None]
    part[:, 13] = False
    anchors = part & CARDINAL
    connected = np.zeros_like(part)
    connected[np.arange(len(coords)), anchors.argmax(axis=1)] = anchors.any(axis=1)
    for _ in range(26):
        expanded = ((connected.astype(np.int16) @ ADJACENT) > 0) & part
        update = connected | expanded
        if np.array_equal(update, connected):
            break
        connected = update
    return anchors.any(axis=1) & np.all(~anchors | connected, axis=1)


def shape_preserving(padded, a, b):
    va, vb = padded[tuple(a.T)], padded[tuple(b.T)]
    around_a, around_b = a[:, None] + SIX, b[:, None] + SIX
    attach_a = (padded[tuple(np.moveaxis(around_b, -1, 0))] == va[:, None])
    attach_b = (padded[tuple(np.moveaxis(around_a, -1, 0))] == vb[:, None])
    attach_a &= np.any(around_b != a[:, None], axis=-1)
    attach_b &= np.any(around_a != b[:, None], axis=-1)
    return (attach_a.any(axis=1) & attach_b.any(axis=1) &
            removable(padded, a, va) & removable(padded, b, vb))


def constrained_exchange(labels, fixed, target, seed, batches, *, finite_chords, move_limit=None):
    """Use equally budgeted moves, with or without observed four-voxel chord guidance."""
    pad = 4
    state = np.pad(labels, pad)
    identity = np.pad(np.arange(labels.size).reshape(labels.shape), pad, constant_values=-1)
    changeable = np.pad((labels > 0) & ~fixed, pad)
    start = stencil_counts(labels)
    count, total = start.T
    scl = 1 / total
    active = slice(None) if finite_chords else slice(3)
    rng = np.random.default_rng(seed)
    accepted = 0
    eligible = 0

    for i in range(batches):
        if move_limit is not None and accepted >= move_limit:
            break
        axis = i % 3
        step = np.eye(3, dtype=int)[axis].copy()
        # A diagonal proposal lets both labels retain a face connection across a flat boundary.
        diagonal = (i // 3) % 3
        if diagonal:
            step[(axis + diagonal) % 3] = 1
        stride = 5 + step
        starts = rng.integers(stride)
        coord = np.meshgrid(*(np.arange(s, n - d, h) for s, n, d, h in
                              zip(starts, labels.shape, step, stride)), indexing="ij")
        a = np.stack(coord, axis=-1).reshape(-1, 3) + pad
        b = a + step
        aa, bb = tuple(a.T), tuple(b.T)
        move = changeable[aa] & changeable[bb] & (state[aa] != state[bb])
        a, b = a[move], b[move]
        if len(a) == 0:
            continue
        eligible += len(a)
        delta = np.stack([swap_deltas(state, a, b, j, lag, None if diagonal else axis)
                          for lag in (1, 4) for j in range(3)], axis=1)
        residual = (count * scl - target)[active]
        effects = (delta * scl)[..., active]
        score = np.einsum("ij,ij->i", effects, effects + 2 * residual)
        good = score < 0
        if not good.any():
            continue
        a, b, delta, score = a[good], b[good], delta[good], score[good]
        admissible = shape_preserving(state, a, b)
        a, b, delta, score = a[admissible], b[admissible], delta[admissible], score[admissible]
        if len(a) == 0:
            continue
        order = np.argsort(score, kind="stable")
        if move_limit is not None:
            order = order[:move_limit - accepted]
        partial = np.cumsum(delta[order], axis=0)
        loss = np.sum(((count + partial) * scl - target)[..., active] ** 2, axis=1)
        best = int(np.argmin(loss))
        if loss[best] >= residual @ residual:
            continue
        choose = order[:best + 1]
        aa, bb = tuple(a[choose].T), tuple(b[choose].T)
        state[aa], state[bb] = state[bb].copy(), state[aa].copy()
        identity[aa], identity[bb] = identity[bb].copy(), identity[aa].copy()
        count = count + partial[best]
        accepted += len(choose)

    box = (slice(pad, -pad),) * 3
    result = state[box].copy()
    permutation = identity[box].copy()
    np.testing.assert_array_equal(stencil_counts(result)[:, 0], count)
    np.testing.assert_array_equal(result[fixed], labels[fixed])
    np.testing.assert_array_equal(np.bincount(result.ravel()), np.bincount(labels.ravel()))
    return result, permutation, {"proposed": eligible, "accepted": accepted,
                                 "initial": (start[:, 0] * scl).tolist(), "final": (count * scl).tolist()}
