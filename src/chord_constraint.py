"""Chord-budget constraint for sparse-slice reconstruction.

Motivation
----------
The chord decomposition (``src/chord_band.py``) splits the axial same-grain
correlation into a chord floor plus a non-convexity excess X >= 0.  On real 3D
EBSD windows the measured profile sits only 2-20% above its own floor, and
Voronoi (convex) grains sit exactly on it.  A reconstruction that inserts many
extra label transitions inside a column therefore *manufactures* non-convexity the
material does not have: on E309L the frozen baselines create about 15.3 axial runs
per column where the truth has 4.49.

The observable statistic
------------------------
For a column of the volume, count the distinct grain labels appearing on the
*observed* sections of that column.  Two distinct observed labels in one column
are already two distinct axial runs, and any further run inserted between them is
unobserved, evidence-free invention.  This yields a data-only budget: the number
of axial runs in a column should not exceed the number of distinct labels visible
on its observed sections.  The budget uses measured slices only; no hidden slice
and no published segmentation enters it.

Constraint
----------
Process each column along the reconstruction axis.  While the column has more runs
than its budget, delete the *shortest* run that contains no observed voxel,
relabelling it to the longer of its two surviving neighbours.  Observed voxels are
never touched, so the constraint is exactly compatible with the measurements, and
runs are only ever removed, so the non-convexity excess X cannot increase.

Validity status: the budget is NOT a necessary condition
--------------------------------------------------------
Measured on real 64^3 windows at 4x sampling, the *true* microstructure violates
this budget: 1073/4096, 1233/4096 and 823/4096 columns on three PureIron windows,
and 821/4096 and 1355/4096 on two E309L windows (axis z).  Along y and x the truth
violates it even more often, because those axes are not the sampling axis.
A visible section exposes fewer distinct labels per column than the full 3D column
contains, because a grain can enter and leave between two observed slices.  The
budget is therefore an *empirical heuristic*, not a physical law, and projecting a
reconstruction onto it removes real structure.  It is kept in the code so the
negative result is reproducible, and it must never be described as a compatibility
constraint.  The provable statement in the theory is the one-sided chord floor
C2 >= L/N of ``src/chord_band.py``, which is a theorem about a different quantity.
"""
from __future__ import annotations

import numpy as np


def column_view(volume: np.ndarray, axis: int) -> np.ndarray:
    """Columns along ``axis`` as columns of the result, shape (n, ncol).

    Row ``t`` of the result is slice ``t`` along ``axis``, so a column of the
    volume is a column of the result and ``axial_runs`` works along axis 0.
    """
    moved = np.moveaxis(volume, axis, 0)
    return moved.reshape(moved.shape[0], -1).copy()


def column_from_view(rows: np.ndarray, shape, axis: int) -> np.ndarray:
    """Inverse of :func:`column_view`."""
    moved_shape = (shape[axis], *[shape[i] for i in range(len(shape)) if i != axis])
    return np.moveaxis(np.asarray(rows).reshape(moved_shape), 0, axis)


def run_spans(column: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end indices of maximal positive-label runs of one column."""
    valid = column > 0
    if not valid.any():
        return np.empty(0, np.int64), np.empty(0, np.int64)
    cont = np.r_[False, valid[1:] & (column[1:] == column[:-1])]
    starts = np.flatnonzero(valid & ~cont)
    ends = np.flatnonzero(valid & ~np.r_[cont[1:], False])
    return starts, ends


def axial_runs(view: np.ndarray) -> np.ndarray:
    """Number of maximal positive-label runs in every column of a view."""
    valid = view > 0
    starts = valid.copy()
    starts[1:] = valid[1:] & (view[1:] != view[:-1])
    return starts.sum(axis=0)


def observed_run_budget(labels: np.ndarray, observed: np.ndarray, axis: int) -> np.ndarray:
    """Distinct labels visible per column: a measured-only axial run budget."""
    view = column_view(labels, axis)
    seen = column_view(observed, axis) > 0
    return np.array([len(np.unique(view[:, k][seen[:, k]])) for k in range(view.shape[1])],
                    dtype=np.int64)


def enforce_column(row: np.ndarray, seen: np.ndarray, limit: int) -> int:
    """Relabel hidden runs of one column until it has at most ``limit`` runs.

    Returns the number of merges performed.  A run holding an observed voxel is
    never removed, so the constraint cannot contradict the measurements.
    """
    merges = 0
    for _ in range(4096):
        starts, ends = run_spans(row)
        if len(starts) <= limit:
            break
        lengths = ends - starts + 1
        locked = np.array([bool(seen[a:b + 1].any()) for a, b in zip(starts, ends)])
        if locked.all():
            break
        pick = int(np.argmin(np.where(locked, np.iinfo(np.int64).max, lengths)))
        a, b = int(starts[pick]), int(ends[pick])
        left = row[a - 1] if a > 0 else 0
        right = row[b + 1] if b + 1 < len(row) else 0
        if left == 0 and right == 0:
            break
        if left == 0:
            row[a:b + 1] = right
        elif right == 0:
            row[a:b + 1] = left
        else:
            left_count = int(np.count_nonzero(row == left))
            right_count = int(np.count_nonzero(row == right))
            row[a:b + 1] = left if left_count >= right_count else right
        merges += 1
    return merges


def enforce_budget(labels: np.ndarray, observed: np.ndarray, axis: int,
                   budget: np.ndarray | None = None) -> dict:
    """Apply the chord budget along ``axis`` and report what changed."""
    labels = np.asarray(labels).copy()
    observed = np.asarray(observed, dtype=bool)
    if budget is None:
        budget = observed_run_budget(labels, observed, axis)
    view = column_view(labels, axis).copy()
    seen = column_view(observed, axis) > 0
    before = axial_runs(view)
    merged = 0
    for k in range(view.shape[1]):
        merged += enforce_column(view[:, k], seen[:, k], int(budget[k]))
    rebuilt = column_from_view(view, labels.shape, axis)
    rebuilt[observed] = labels[observed]
    after = axial_runs(column_view(rebuilt, axis))
    return {"labels": rebuilt, "budget": budget, "before": before, "after": after,
            "merged": int(merged),
            "runs_before_mean": float(before.mean()),
            "runs_after_mean": float(after.mean()),
            "violations_before": int((before > budget).sum()),
            "violations_after": int((after > budget).sum()),
            "observed_untouched": bool(np.array_equal(rebuilt[observed], labels[observed]))}


def excess_fraction(labels: np.ndarray, axis: int, rmax: int = 12) -> float:
    """Mean non-convexity excess E(r) of a labelling along one axis."""
    import chord_band as cb
    runs = cb.column_runs(labels, axis)
    return float(np.mean(cb.convexity_excess(runs, rmax, runs["run_label"])["excess_fraction"]))
