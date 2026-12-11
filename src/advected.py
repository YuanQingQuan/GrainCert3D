"""Interpolate section shapes with optional transport and same-grain chords."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def signed_section_distance(inside):
    """Signed voxel distance, positive outside of a grain section."""
    if not inside.any():
        return np.full(inside.shape, np.hypot(*inside.shape), dtype=np.float32)
    return (ndi.distance_transform_edt(~inside) -
            ndi.distance_transform_edt(inside)).astype(np.float32)


def minimum_crossing_path(candidates, costs, left, right, penalty):
    """Minimize unary cost plus a cost per label change on each column."""
    previous = costs[0] + penalty * (candidates[0] != left)
    links = []
    for before, after, data in zip(candidates[:-1], candidates[1:], costs[1:]):
        pair = previous[:, None] + penalty * (before[:, None] != after[None, :])
        links.append(pair.argmin(axis=0))
        previous = pair.min(axis=0) + data
    best = (previous + penalty * (candidates[-1] != right)).argmin(axis=0)
    path = np.empty((len(candidates), *left.shape), dtype=candidates.dtype)
    for depth in range(len(path) - 1, -1, -1):
        path[depth] = np.take_along_axis(candidates[depth], best[None], axis=0)[0]
        if depth:
            best = np.take_along_axis(links[depth - 1], best[None], axis=0)[0]
    return path


def interpolate_tracks(sections, keep, shape, *, transport, chords, transition_penalty=0):
    """Return the label field and voxels where a unique grain claims a chord.

    A claimed chord between endpoints from the same grain lies inside the grain
    if its 3D region is convex. Grains with intersecting chord claims are left
    to the distance-field competition. Label zero is an observation mask,
    so it supplies neither a centroid motion nor a same-grain claim.

    The optional crossing penalty optimizes paths over each voxel's two
    best distance candidates and both labels from the column's observed ends.
    """
    labels = np.zeros(shape, dtype=np.int32)
    if transition_penalty < 0 or (chords and transition_penalty):
        raise ValueError("Use a nonnegative crossing penalty without the hard chord override")
    labels[keep] = sections
    claims = np.zeros_like(labels) if chords else None
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        left, right = sections[i:i + 2]
        hidden = labels[lo + 1:hi]
        fractions = np.arange(1, hi - lo) / (hi - lo)
        best = np.full(hidden.shape, np.inf, dtype=np.float32)
        if transition_penalty:
            second = np.full_like(best, np.inf)
            runner_up = np.zeros_like(hidden)
            left_cost = np.empty_like(best)
            right_cost = np.empty_like(best)
        if chords:
            unique = claims[lo + 1:hi]
            conflict = np.zeros(hidden.shape, dtype=bool)
            yy, xx = np.ogrid[:left.shape[0], :left.shape[1]]
        for label in np.union1d(left, right):
            a, b = left == label, right == label
            da, db = signed_section_distance(a), signed_section_distance(b)
            linked = label > 0 and a.any() and b.any()
            shift = (np.asarray(ndi.center_of_mass(b)) - ndi.center_of_mass(a)
                     if transport and linked else None)
            for j, t in enumerate(fractions):
                if shift is None:
                    aa, bb = da, db
                else:
                    aa = ndi.shift(da, t * shift, order=1, mode="nearest")
                    bb = ndi.shift(db, (t - 1) * shift, order=1, mode="nearest")
                cost = (1 - t) * aa + t * bb
                replace = cost < best[j]
                if transition_penalty:
                    second[j, replace] = best[j, replace]
                    runner_up[j, replace] = hidden[j, replace]
                    improve_second = ~replace & (cost < second[j])
                    second[j, improve_second] = cost[improve_second]
                    runner_up[j, improve_second] = label
                    left_cost[j, a] = cost[a]
                    right_cost[j, b] = cost[b]
                best[j, replace] = cost[replace]
                hidden[j, replace] = label
                if chords and linked:
                    common = (aa < 0) & (bb < 0)
                    if shift is not None:
                        # A shifted endpoint outside the measured section does
                        # not establish a chord, even when distances extrapolate.
                        for w in (t, t - 1):
                            oy, ox = yy - w * shift[0], xx - w * shift[1]
                            common &= ((0 <= oy) & (oy <= left.shape[0] - 1) &
                                       (0 <= ox) & (ox <= left.shape[1] - 1))
                    conflict[j] |= common & (unique[j] != 0)
                    unique[j, common] = label
        if chords:
            unique[conflict] = 0
            hidden[unique > 0] = unique[unique > 0]
        if transition_penalty:
            candidates = np.stack((hidden, runner_up, np.broadcast_to(left, hidden.shape),
                                   np.broadcast_to(right, hidden.shape)), axis=1)
            costs = np.stack((best, second, left_cost, right_cost), axis=1)
            hidden[:] = minimum_crossing_path(candidates, costs, left, right, transition_penalty)
    return labels, claims
