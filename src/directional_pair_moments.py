"""Joint necessary conditions on a finite directional same-grain curve."""
from __future__ import annotations

import numpy as np


def directional_budget_columns(labels, valid, axis):
    """Return same-grain pair count and squared-distance sum for each column.

    Group by (transverse column, grain), including separate runs of the same
    grain and pairs whose endpoints are separated by an invalid voxel.
    """
    aligned = np.moveaxis(labels, axis, 0)
    view = aligned.reshape(labels.shape[axis], -1)
    mask = np.moveaxis(valid, axis, 0).reshape(view.shape)
    budgets = np.zeros((2, view.shape[1]), dtype=np.int64)
    positions, columns = np.nonzero(mask & (view > 0))
    grains = view[positions, columns]
    order = np.lexsort((grains, columns))
    columns, grains, positions = columns[order], grains[order], positions[order]
    if not len(positions):
        return budgets.reshape(2, *aligned.shape[1:])
    changes = (columns[1:] != columns[:-1]) | (grains[1:] != grains[:-1])
    starts = np.r_[0, np.flatnonzero(changes) + 1]
    sizes = np.diff(np.r_[starts, len(positions)])
    first = np.add.reduceat(positions, starts, dtype=np.int64)
    second = np.add.reduceat(positions.astype(np.int64) ** 2, starts, dtype=np.int64)
    np.add.at(budgets[0], columns[starts], sizes * (sizes - 1) // 2)
    np.add.at(budgets[1], columns[starts], sizes * second - first ** 2)
    return budgets.reshape(2, *aligned.shape[1:])


def directional_budgets(labels, valid, axis):
    """Return the two budgets over the full transverse area."""
    count, squared_distance = directional_budget_columns(labels, valid, axis).sum(axis=(1, 2))
    return int(count), int(squared_distance)


def _fill(capacity, weights, mass):
    used_before = np.cumsum(capacity) - capacity
    assigned = np.clip(mass - used_before, 0, capacity)
    return int(assigned @ weights)


def moment_interval(lower, upper, pair_count):
    """Extrema of the squared-distance moment with a fixed pair count.

    Inputs are ordered by positive axial lag starting at one. The range is
    exact for real-valued counts in the box with the prescribed pair count.
    Integer counts or realizable grain fields can have a smaller range.
    """
    weights = np.arange(1, len(lower) + 1, dtype=np.int64) ** 2
    capacity = upper - lower
    mass = pair_count - int(np.sum(lower))
    if np.any(capacity < 0) or not 0 <= mass <= int(np.sum(capacity)):
        return None
    base = int(lower @ weights)
    return (base + _fill(capacity, weights, mass),
            base + _fill(capacity[::-1], weights[::-1], mass))


def pair_moment_feasible(lower, upper, pair_count, squared_distance):
    interval = moment_interval(lower, upper, pair_count)
    return interval is not None and interval[0] <= squared_distance <= interval[1]
