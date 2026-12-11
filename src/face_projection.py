"""Reconcile visible-layer transport proposals in a voxel partition."""
from __future__ import annotations

import numpy as np


def project_faces(proposals, visible, *, sweeps=6):
    """Minimize proposal disagreement with alternating independent checkerboards."""
    proposals = np.asarray(proposals)
    baseline = proposals[0]
    supported = (proposals > 0).all(axis=0)
    adjustable = supported & ~visible
    unary = np.stack([(proposals != label).sum(axis=0) for label in proposals]).astype(np.int16)
    initial = np.take_along_axis(proposals, unary.argmin(axis=0)[None], axis=0)[0]
    unary_only = np.where(adjustable, initial, baseline)
    labels = unary_only.copy()
    active = adjustable & (proposals != baseline).any(axis=0)
    parity = np.indices(labels.shape, sparse=True)
    parity = sum(parity) % 2
    moves = []
    for axis in range(labels.ndim):
        start, stop = [slice(None)] * labels.ndim, [slice(None)] * labels.ndim
        start[axis], stop[axis] = slice(None, -1), slice(1, None)
        start, stop = tuple(start), tuple(stop)
        a, b = (slice(None), *start), (slice(None), *stop)
        # For an edge with v proposed cuts, changing its state to cut adds 3-2v disagreements.
        weight = len(proposals) - 2 * (proposals[a] != proposals[b]).sum(axis=0).astype(np.int16)
        weight *= supported[start] & supported[stop]
        moves.extend(((start, stop, weight), (stop, start, weight)))
    for _ in range(sweeps):
        changed = False
        for color in (0, 1):
            costs = unary.copy()
            for current, neighbor, weight in moves:
                proposed_here = (slice(None), *current)
                costs[proposed_here] += weight * (proposals[proposed_here] != labels[neighbor])
            best_cost = costs.min(axis=0)
            current_cost = np.min(np.where(proposals == labels, costs, np.iinfo(costs.dtype).max), axis=0)
            update = active & (parity == color) & (best_cost < current_cost)
            options = costs.argmin(axis=0)
            labels[update] = np.take_along_axis(proposals, options[None], axis=0)[0][update]
            changed |= bool(update.any())
        if not changed:
            break
    return unary_only, labels
