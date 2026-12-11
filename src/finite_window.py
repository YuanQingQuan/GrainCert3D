"""Necessary same-grain correlation bounds for a masked voxel window."""
from __future__ import annotations

import numpy as np


def chord_histogram(labels):
    """Count uninterrupted positive-label runs along axis zero."""
    lines = np.moveaxis(labels, 0, -1).reshape(-1, labels.shape[0])
    changed = lines[:, 1:] != lines[:, :-1]
    edge = np.ones((len(lines), 1), dtype=bool)
    starts = np.nonzero((lines > 0) & np.concatenate((edge, changed), axis=1))[1]
    ends = np.nonzero((lines > 0) & np.concatenate((changed, edge), axis=1))[1]
    return np.bincount(ends - starts + 1, minlength=labels.shape[0] + 1)


def correlation_envelope(labels, valid, axis, max_lag):
    """Exact count-based bounds at integer lags along Cartesian lattice lines.

    The lower bound uses observed face crossings on fully valid paths and
    charges one possible mismatch for each path interrupted by a mask hole.
    The upper bound uses the available directional extent of both endpoint
    labels. Both bounds are conditional on the represented local statistics.
    """
    valid = np.asarray(valid, dtype=bool) & (labels > 0)
    lab = np.moveaxis(np.where(valid, labels, 0), axis, 0)
    valid = np.moveaxis(valid, axis, 0)
    extent_lo = np.full(int(lab.max()) + 1, len(lab), dtype=np.int32)
    extent_hi = np.full_like(extent_lo, -1)
    voxels = np.nonzero(valid)
    np.minimum.at(extent_lo, lab[voxels], voxels[0])
    np.maximum.at(extent_hi, lab[voxels], voxels[0])
    grain_size = np.bincount(lab[voxels], minlength=len(extent_lo))
    present = grain_size > 0
    sizes = grain_size[present]
    diameters = extent_hi[present] - extent_lo[present]
    chords = chord_histogram(lab)
    lengths = np.arange(len(chords))

    edge_valid = valid[:-1] & valid[1:]
    crosses = edge_valid & (lab[:-1] != lab[1:])
    boundary_faces = int(crosses.sum())
    prefix_shape = (1, *lab.shape[1:])
    zero = np.zeros(prefix_shape, dtype=np.int32)
    crossings = np.concatenate((zero, np.cumsum(crosses, axis=0, dtype=np.int32)))
    missing = np.concatenate((zero, np.cumsum(~edge_valid, axis=0, dtype=np.int32)))
    positions = np.arange(len(lab), dtype=np.int32)[:, None, None]

    rows = []
    for lag in range(1, min(max_lag + 1, len(lab))):
        left, right = lab[:-lag], lab[lag:]
        pairs = valid[:-lag] & valid[lag:]
        count = int(pairs.sum())
        if count == 0:
            continue
        complete = pairs & (missing[lag:] == missing[:-lag])
        gaps = count - int(complete.sum())
        cuts = int(np.sum(crossings[lag:][complete] - crossings[:-lag][complete]))
        lineal = int(np.dot(chords[lag + 1:], lengths[lag + 1:] - lag))
        positional_upper = int(np.count_nonzero(pairs & (extent_hi[left] >= positions[lag:]) &
                                                (extent_lo[right] <= positions[:-lag])))
        chain_capacity = diameters // lag + 1
        minimum_chains = (sizes + chain_capacity - 1) // chain_capacity
        morphology_upper = int(np.sum(sizes - minimum_chains))
        upper_count = min(positional_upper, morphology_upper)
        same_count = int(np.count_nonzero(pairs & (left == right)))
        same_complete = int(np.count_nonzero(complete & (left == right)))
        grain_returns = same_complete - lineal
        lower_count = max(lineal, count - gaps - cuts)
        if grain_returns < 0 or not lower_count <= same_count <= upper_count:
            raise AssertionError(f"Invalid bound at axis {axis}, lag {lag}")
        rows.append({"lag_vox": lag, "pairs": count, "hole_paths": gaps, "crossings": cuts,
                     "axis_boundary_faces": boundary_faces,
                     "aggregate_lower_count": max(0, count - gaps - lag * boundary_faces),
                     "lineal_count": lineal, "same_grain_return_count": grain_returns,
                     "same_grain_endpoint_pairs_with_hole": same_count - same_complete,
                     "caliper_positional_upper_count": positional_upper,
                     "caliper_morphology_upper_count": min(count, morphology_upper),
                     "same_grain_count": same_count, "lower_count": lower_count,
                     "upper_count": upper_count})
    return rows
