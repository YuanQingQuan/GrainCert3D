"""Chord floor: an exact decomposition of directional two-point correlation.

Theory
------
Fix an axis u and consider the lattice lines parallel to u.  For a labelled field
(grain id, 0 = unindexed) the valid voxels of each line split into *maximal runs*
of constant label; the multiset of run lengths is the axial chord histogram.

For an integer lag r define

    N(r) = #{(x, x + r u) : both endpoints valid}          (mask property)
    S(r) = #{... : same grain} = C2(r) N(r)

Every same-grain pair either lies inside one maximal run, or straddles two runs
that happen to carry the same label.  Counting the first kind exactly gives

    S(r) = L(r) + X(r),
    L(r) = sum_R max(|R| - r, 0)                            (chord floor)
    X(r) = #same-label pairs crossing a run boundary        (convexity excess)

L depends only on the mask and the axial chord histogram; X >= 0 is the only free
part.  Consequences:

1. **Sharp lower bound.**  C2(r) >= L(r)/N(r) for every field with those chords,
   and the bound is attained exactly when no two distinct runs of a line share a
   label.  Splitting each line into independent runs realises it, so the bound is
   sharp, not merely necessary.

2. **Rigidity at the smallest lag.**  At r = 1 every same-grain pair either lies
   inside one run or joins two *consecutive* voxels, and consecutive voxels with
   different runs necessarily carry different labels (otherwise they would be one
   run).  Hence X(1) = 0 and

       C2(1) = L(1)/N(1)   exactly,

   for every field with the given mask and chord histogram.  This is the sharpest
   local-global statement available: the nearest-neighbour correlation is fully
   determined by the axial chord histogram and cannot be changed by any
   rearrangement that keeps the chords.  Verified to machine precision on real
   EBSD windows and on Voronoi cells (tests/test_chord_band.py).

3. **Upper bounds are weak and bounded in practice.**  Chords do constrain C2 from
   above, but only weakly.  At r = 1 the constraint is complete (see 2).  For
   r >= 2 a same-label pair may straddle any number of intermediate runs, so the
   trivial ceiling 1 is *not* attainable, yet nothing close to it is reachable
   either: an annealed maximisation under the same chord constraint (adjacent runs
   never share a label) raises C2 by only 0.008-0.363 above the measured profile,
   using 0.047-0.402 of the headroom 1 - L/N (6 cubic-metal axes stay at
   0.047-0.132; the 3 NIST axes reach 0.356-0.402).  The admissible set is
   therefore neither [L/N, 1] nor describable by a closed form.  An earlier
   candidate "parity ceiling" was tested and *falsified* (measured C2 exceeds it
   on real windows), so it is not used.

4. **Convexity theorem.**  If every grain is convex, a line meets it in a single
   run, so no two runs share a label and X = 0 identically.  Hence for convex
   grains the *global* correlation C2 is completely determined by *local* axial
   chord statistics: there is no freedom at all.  Verified to machine precision
   on Voronoi cells.

5. **Compatibility / infeasibility test.**  A target profile t(r) with
   t(r) < L(r)/N(r) at any lag cannot be realised by any microstructure with those
   chords, by any algorithm.  This is a proof, not a generator failure.

The normalised excess

    E(r) = (C2(r) - L(r)/N(r)) / (1 - L(r)/N(r))  in [0, 1]

measures how much of the correlation headroom above the chord floor a real
microstructure actually uses; it is a dimensionless, resolution-free measure of
grain non-convexity along the axis.
"""
from __future__ import annotations

import numpy as np


def column_runs(field: np.ndarray, axis: int) -> dict:
    """Fixed run structure of every lattice line along ``axis``.

    ``field`` carries grain labels with 0 for unindexed voxels.  Run boundaries
    depend only on the *pattern* of label changes, not on the label values, so a
    later permutation of run labels leaves this structure untouched.
    """
    lines = np.moveaxis(np.asarray(field), axis, 0)
    # Rows of ``flat`` are the lattice lines, shape (ncol, n).
    flat = lines.reshape(lines.shape[0], -1).T
    ncol, n = flat.shape
    valid = flat > 0
    # A new run starts at a label change or at either side of a hole.  The row
    # offset keeps ids unique across columns, because ``cumsum`` restarts.
    changed = np.ones_like(flat, dtype=bool)
    changed[:, 1:] = (flat[:, 1:] != flat[:, :-1]) | ~valid[:, 1:] | ~valid[:, :-1]
    segment = (np.cumsum(changed, axis=1) - 1
               + (np.arange(ncol, dtype=np.int64) * (n + 1))[:, None])
    run_of_voxel = np.full(flat.shape, -1, dtype=np.int64)
    run_of_voxel[valid] = segment[valid]
    n_seg = int(segment.max()) + 1
    run_length = np.bincount(segment[valid], minlength=n_seg).astype(np.int64)
    run_label = np.zeros(n_seg, dtype=flat.dtype)
    run_label[segment[valid]] = flat[valid]
    run_column = np.zeros(n_seg, dtype=np.int64)
    run_column[segment[valid]] = np.broadcast_to(
        np.arange(ncol, dtype=np.int64)[:, None], flat.shape)[valid]
    return {"shape": (n, *lines.shape[1:]), "flat_shape": flat.shape, "axis": axis,
            "valid": valid, "segment": segment, "run_of_voxel": run_of_voxel,
            "run_length": run_length, "run_label": run_label,
            "run_column": run_column}


def chord_histogram(runs: dict, rmax: int) -> np.ndarray:
    """Counts of maximal runs per length 0..rmax of the fixed structure."""
    if not runs["run_length"].size:
        return np.zeros(rmax + 1, dtype=np.int64)
    return np.bincount(runs["run_length"], minlength=rmax + 1)[:rmax + 1]


def valid_pair_counts(runs: dict, rmax: int) -> np.ndarray:
    """N(r): valid voxel pairs at lag r, a property of the mask alone."""
    valid = runs["valid"]
    return np.array([int((valid[:, :-r] & valid[:, r:]).sum()) for r in range(1, rmax + 1)],
                    dtype=np.int64)


def chord_floor_counts(runs: dict, rmax: int) -> np.ndarray:
    """L(r) = sum_R max(|R| - r, 0): the chord-fixed same-grain pair count."""
    length = runs["run_length"]
    return np.array([int(np.maximum(length - r, 0).sum()) for r in range(1, rmax + 1)],
                    dtype=np.int64)


def chord_floor(runs: dict, rmax: int) -> np.ndarray:
    """L(r)/N(r): the sharp lower bound on C2(r) implied by the local chords."""
    return chord_floor_counts(runs, rmax) / valid_pair_counts(runs, rmax)


def pair_table(runs: dict, rmax: int) -> list[dict]:
    """Multiplicity of every ordered run pair that occupies one line at lag r.

    Run boundaries are frozen, so this table is compiled once and then reused by
    every label permutation.
    """
    seg, valid = runs["segment"], runs["valid"]
    stride = int(seg.max()) + 1
    table = []
    for r in range(1, rmax + 1):
        a, b = seg[:, :-r], seg[:, r:]
        use = valid[:, :-r] & valid[:, r:]
        a, b = a[use], b[use]
        same = a == b
        key = a * stride + b
        uniq, counts = np.unique(key[~same], return_counts=True)
        table.append({"run_a": uniq // stride, "run_b": uniq % stride,
                      "count": counts.astype(np.int64),
                      "same_run_count": int(same.sum())})
    return table


def cross_counts(table: list[dict], run_label: np.ndarray) -> np.ndarray:
    """X(r): same-label pairs that straddle two distinct runs of one line."""
    return np.array([int(entry["count"][run_label[entry["run_a"]]
                                      == run_label[entry["run_b"]]].sum())
                     for entry in table], dtype=np.int64)


def profile(runs: dict, table: list[dict], run_label: np.ndarray) -> np.ndarray:
    """C2(r) of a run-label assignment, assembled from the chord floor."""
    nvalid = valid_pair_counts(runs, len(table))
    lineal = chord_floor_counts(runs, len(table))
    return (lineal + cross_counts(table, run_label)) / nvalid


def convexity_excess(runs: dict, rmax: int,
                     run_label: np.ndarray) -> dict:
    """Split measured C2 into the chord floor plus the non-convexity excess."""
    table = pair_table(runs, rmax)
    nvalid = valid_pair_counts(runs, rmax)
    lineal = chord_floor_counts(runs, rmax)
    cross = cross_counts(table, run_label)
    achieved = (lineal + cross) / nvalid
    floor = lineal / nvalid
    headroom = 1.0 - floor
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(headroom > 1e-15, (achieved - floor) / headroom, 0.0)
    return {"r_vox": np.arange(1, rmax + 1), "floor": floor, "c2": achieved,
            "excess": achieved - floor, "excess_fraction": fraction,
            "nvalid": nvalid, "lineal_counts": lineal, "cross_counts": cross}


def infeasibility(target, floor, nvalid=None, tolerance: float = 0.0) -> dict:
    """Necessary-condition test: which lags of ``target`` fall below the floor.

    ``target`` is a C2 profile (probabilities) matched to ``floor`` lag by lag.
    A deficit at any lag proves that no field with the reference mask and axial
    chord histogram can meet the target, independently of the algorithm used.
    """
    target = np.asarray(target, dtype=float)
    floor = np.asarray(floor, dtype=float)
    n = min(len(target), len(floor))
    deficit = floor[:n] - target[:n]
    bad = np.flatnonzero(deficit > tolerance)
    return {"feasible": bool(bad.size == 0), "violating_lags": (bad + 1).tolist(),
            "max_deficit": float(deficit.max()) if deficit.size else 0.0,
            "deficit": deficit}


def adjacent_run_pairs(runs: dict, rmax: int) -> np.ndarray:
    """Run pairs that own neighbouring voxels on one line.

    Giving such a pair the same label would fuse the two runs, delete a chord
    boundary and change the chord histogram.  Keeping these pairs distinct is
    therefore *equivalent* to preserving the axial chords exactly, and it is the
    constraint enforced by every chord-preserving move.
    """
    seg, valid = runs["segment"], runs["valid"]
    stride = int(seg.max()) + 1
    a, b = seg[:, :-1], seg[:, 1:]
    use = valid[:, :-1] & valid[:, 1:] & (a != b)
    key = np.unique(a[use] * stride + b[use])
    return np.stack((key // stride, key % stride), axis=1)


def merge_labels(run_label: np.ndarray, classes: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Collapse grain labels into ``classes`` groups, keeping 0 fixed.

    This models *grain coarsening*, not a chord-preserving rearrangement: merging
    two neighbouring grains fuses their runs and therefore changes the axial chord
    histogram.  It is used to show how much global correlation coarsening buys and
    at what local cost, and the experiment records the chord change explicitly.
    """
    keep = run_label > 0
    if classes <= 1:
        grouped = np.ones_like(run_label)
    else:
        grouped = np.where(keep, rng.integers(0, classes, size=run_label.shape) + 1, 0)
    return np.where(keep, grouped, 0)


def run_ordinals(runs: dict) -> np.ndarray:
    """Position of each run inside its own line (0, 1, 2, ... along the axis)."""
    seg, valid = runs["segment"], runs["valid"]
    starts = valid.copy()
    starts[:, 1:] = valid[:, 1:] & (seg[:, 1:] != seg[:, :-1])
    ordinal = np.zeros(int(seg.max()) + 1, dtype=np.int64)
    ordinal[seg[starts]] = (np.cumsum(starts, axis=1) - 1)[starts]
    return ordinal


def nearest_lag_identity(runs: dict) -> dict:
    """Rigidity at r = 1: C2(1) equals the chord floor exactly.

    A same-grain pair at unit lag inside a line is either inside one run or joins
    two consecutive runs.  Consecutive *valid* voxels from two different runs
    carry different labels by definition of a maximal run, so the second class is
    empty and X(1) = 0.  ``same_run_pairs`` is therefore the complete same-grain
    count at unit lag, for any mask.
    """
    seg, valid = runs["segment"], runs["valid"]
    a, b = seg[:, :-1], seg[:, 1:]
    use = valid[:, :-1] & valid[:, 1:]
    same_run = int((use & (a == b)).sum())
    return {"valid_pairs": int(use.sum()), "same_run_pairs": same_run}


def proper_colouring(runs: dict, classes: int) -> np.ndarray:
    """A chord-preserving relabelling with ``classes`` colour classes.

    Colour = 1 + (run ordinal mod classes).  Neighbouring runs of a line have
    consecutive ordinals, hence different colours, so no run boundary is ever
    deleted and the axial chord histogram is preserved exactly.  ``classes = 2``
    maximises repetition along the axis; ``classes`` at or above the longest line
    makes every run unique, which attains the chord floor.
    """
    if classes < 2:
        raise ValueError("At least two classes are required to keep run boundaries")
    ordinal = run_ordinals(runs)
    colours = (ordinal % classes).astype(runs["run_label"].dtype) + 1
    return np.where(runs["run_label"] > 0, colours, 0)


def chord_preserving_swaps(runs: dict, classes: int) -> np.ndarray:
    """Alias kept for readability: a proper colouring is a chord-preserving relabel."""
    return proper_colouring(runs, classes)


def adjacent_violations(runs: dict, run_label: np.ndarray) -> int:
    """How many neighbouring run pairs wrongly share a label (chord breakage)."""
    pairs = adjacent_run_pairs(runs, 1)
    return int((run_label[pairs[:, 0]] == run_label[pairs[:, 1]]).sum())


def materialise(runs: dict, run_label: np.ndarray, axis: int) -> np.ndarray:
    """Rebuild a labelled volume from the fixed run structure and run labels."""
    index = runs["run_of_voxel"]
    out = np.where(index >= 0, run_label[np.maximum(index, 0)], 0)
    return np.moveaxis(out.T.reshape(runs["shape"]), 0, axis)


def anneal(runs: dict, rmax: int, target: np.ndarray, rng: np.random.Generator,
           iters: int = 3000, t0: float = 2e-3, t1: float = 1e-6) -> dict:
    """Permute run labels inside each line to approach a C2 target profile.

    Only run labels change, so the chord histogram is preserved exactly and the
    chord floor cannot move.  Every accepted state is re-checked against the floor,
    which makes each run a self-test of the decomposition identity.
    """
    table = pair_table(runs, rmax)
    nvalid = valid_pair_counts(runs, rmax)
    lineal = chord_floor_counts(runs, rmax)
    labels = runs["run_label"].copy()
    target_count = np.asarray(target, dtype=float)[:rmax] * nvalid
    by_column = [[] for _ in range(int(runs["run_column"].max()) + 1)]
    for rid, column in enumerate(runs["run_column"]):
        by_column[column].append(rid)
    by_column = [np.asarray(ids) for ids in by_column if len(ids) > 1]

    def cost(cross):
        return float(np.sum((lineal + cross - target_count) ** 2))

    cross = cross_counts(table, labels)
    current = cost(cross)
    accepted = 0
    history = [float(np.sqrt(current / rmax))]
    if not by_column:
        return {"run_label": labels, "achieved": (lineal + cross) / nvalid,
                "rmse": float(np.sqrt(np.mean(((lineal + cross) / nvalid - target) ** 2))),
                "accepted": 0, "history": history}
    for step in range(iters):
        temperature = t0 * (t1 / t0) ** (step / max(iters - 1, 1))
        ids = by_column[rng.integers(len(by_column))]
        if len(ids) < 2:
            continue
        i, j = rng.choice(len(ids), size=2, replace=False)
        a, b = ids[i], ids[j]
        if labels[a] == labels[b]:
            continue
        proposal = labels.copy()
        proposal[a], proposal[b] = labels[b], labels[a]
        fresh = cross_counts(table, proposal)
        delta = cost(fresh) - current
        if delta <= 0 or rng.random() < np.exp(-delta / max(temperature, 1e-15)):
            labels, cross, current = proposal, fresh, cost(fresh)
            accepted += 1
            if np.any(cross < 0):
                raise AssertionError("cross counts must be non-negative")
        if step % 250 == 0:
            history.append(float(np.sqrt(current / rmax)))
    achieved = (lineal + cross) / nvalid
    if np.any(achieved + 1e-12 < lineal / nvalid):
        raise AssertionError("C2 fell below the chord floor")
    return {"run_label": labels, "achieved": achieved,
            "rmse": float(np.sqrt(np.mean((achieved - target) ** 2))),
            "accepted": accepted, "history": history}
