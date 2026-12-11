"""Transport measured EBSD values with local, cubic-invariant correspondence."""
from __future__ import annotations

from itertools import product

import numpy as np
from scipy import ndimage as ndi

import crystal as cr
from advected import signed_section_distance


DIRECTIONS = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1),
                       (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
                       (0, 1, 1), (0, 1, -1), (1, 1, 1), (1, -1, 1)], dtype=float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)


def cubic_features(quat):
    """Fourth powers of projections onto lattice axes, summed over equivalent axes."""
    axes = cr.quat_to_matrix(quat)
    return np.sum((DIRECTIONS @ axes) ** 4, axis=-1).astype(np.float32)


def put_shape_at_shift(shape, dy, dx):
    y, x = shape
    target = tuple(slice(max(0, -d), min(n, n - d)) for n, d in ((y, dy), (x, dx)))
    source = tuple(slice(s.start + d, s.stop + d) for s, d in zip(target, (dy, dx)))
    return target, source


def patch_matches(first, second, mask_first, mask_second, radius):
    """Match patches by square error with a small cost per displaced pixel."""
    shape = mask_first.shape
    best = np.full(shape, np.inf, dtype=np.float32)
    motion = np.zeros((2, *shape), dtype=np.float32)
    shifts = [(0, 0), *(p for p in product(range(-radius, radius + 1), repeat=2) if p != (0, 0))]
    for dy, dx in shifts:
        a, b = put_shape_at_shift(shape, dy, dx)
        pair = np.zeros(shape, dtype=np.float32)
        pair[a] = mask_first[a] & mask_second[b]
        delta = np.zeros(shape, dtype=np.float32)
        delta[a] = np.mean((first[a] - second[b]) ** 2, axis=-1)
        support = ndi.uniform_filter(pair, size=5, mode="constant")
        cost = ndi.uniform_filter(delta * pair, size=5, mode="constant") / np.maximum(support, .20)
        # Reject poorly supported matches instead of rewarding missing pixels.
        cost += .013 * (1 - support) + .00037 * (dy * dy + dx * dx)
        cost[(support < .32) | ~mask_first] = np.inf
        if dy == dx == 0:
            stationary = cost.copy()
        improve = cost < best
        best[improve] = cost[improve]
        motion[:, improve] = np.array((dy, dx), dtype=np.float32)[:, None]
    benefit = np.zeros(shape, dtype=np.float32)
    finite = np.isfinite(stationary) & np.isfinite(best)
    benefit[finite] = (stationary[finite] - best[finite]) / (stationary[finite] + .003)
    return motion, benefit


def reliable_flow(first, second, mask_a, mask_b, gap, grid):
    max_move = min(gap + 1, 6)
    fwd, gain_a = patch_matches(first, second, mask_a, mask_b, max_move)
    bwd, gain_b = patch_matches(second, first, mask_b, mask_a, max_move)
    reliable = []
    for flow, reverse, gain in ((fwd, bwd, gain_a), (bwd, fwd, gain_b)):
        inverse = np.stack([ndi.map_coordinates(d, grid + flow, order=1, mode="nearest") for d in reverse])
        residual = np.linalg.norm(flow + inverse, axis=0)
        weight = np.clip(gain * 3, 0, 1) * np.clip((2 - residual) / 2, 0, 1)
        reliable.append(np.stack([ndi.gaussian_filter(d * weight, sigma=.65, mode="nearest") for d in flow]))
    return reliable


def average_compatible(q, other, weight):
    """Align equivalent quaternion representatives before weighted interpolation."""
    if not len(q):
        return q
    choices = cr.quat_mul(other[:, None], cr.CUBIC_SYM_QUATS[None, :])
    dot = np.einsum("nij,nj->ni", choices, q)
    best = np.abs(dot).argmax(axis=1)
    row = np.arange(len(q))
    aligned = choices[row, best] * np.where(dot[row, best] >= 0, 1, -1)[:, None]
    out = q * (1 - weight) + aligned * weight
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def reconstruct_flow(measured, labels, keep, shape, *, move=True, blend=True):
    q = np.zeros((*shape, 4), dtype=measured.dtype)
    q[..., 0] = 1
    lab = np.zeros(shape, dtype=labels.dtype)
    q[keep], lab[keep] = measured, labels
    grid = np.indices(shape[1:], dtype=np.float32)
    features = cubic_features(measured) if move else None
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        if move:
            flow_a, flow_b = reliable_flow(features[i], features[i + 1],
                                           labels[i] > 0, labels[i + 1] > 0, hi - lo, grid)
        else:
            flow_a = flow_b = np.zeros_like(grid)
        for z in range(lo + 1, hi):
            t = (z - lo) / (hi - lo)
            left, right = grid - t * flow_a, grid - (1 - t) * flow_b
            a, b = [tuple(np.clip(np.rint(coords), 0, np.asarray(shape[1:])[:, None, None] - 1).astype(int))
                    for coords in (left, right)]
            qa, qb = measured[i][a], measured[i + 1][b]
            la, lb = labels[i][a], labels[i + 1][b]
            use_b = (lb > 0) & ((t > .5) | (la == 0))
            q[z] = np.where(use_b[..., None], qb, qa)
            lab[z] = np.where(use_b, lb, la)
            if blend:
                both = (la > 0) & (lb > 0)
                compatible = both.copy()
                compatible[both] = cr.misorientation_angle(qa[both], qb[both]) <= 5
                q[z][compatible] = average_compatible(qa[compatible], qb[compatible], t)
    return q, lab


def orientations_from_sections(measured, labels, keep, lab):
    """Sample only the observed grain selected by the geometry model."""
    q = np.zeros((*lab.shape, 4), dtype=measured.dtype)
    q[..., 0] = 1
    q[keep] = measured
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        for grain in np.unique(lab[lo + 1:hi]):
            if grain == 0:
                continue
            a, b = labels[i:i + 2] == grain
            fields = []
            for j, inside in enumerate((a, b)):
                if not inside.any():
                    fields.append(None)
                    continue
                coordinates = ndi.distance_transform_edt(~inside, return_distances=False,
                                                         return_indices=True)
                fields.append(measured[i + j][tuple(coordinates)])
            for z in range(lo + 1, hi):
                support = lab[z] == grain
                t = (z - lo) / (hi - lo)
                left, right = fields
                if left is None or right is None:
                    available = right if left is None else left
                    if available is not None:
                        q[z][support] = available[support]
                else:
                    first, second = left[support], right[support]
                    fit = cr.misorientation_angle(first, second) <= 5
                    chosen = (first if t <= .5 else second).copy()
                    chosen[fit] = average_compatible(first[fit], second[fit], t)
                    q[z][support] = chosen
    return q


def reconstruct_bounded(measured, labels, keep, shape, *, move=False, clip_distance=True):
    """Interpolate clipped signed distances, limiting evidence far from a boundary."""
    lab = np.zeros(shape, dtype=labels.dtype)
    lab[keep] = labels
    grid = np.indices(shape[1:], dtype=np.float32)
    features = cubic_features(measured) if move else None
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        left, right = labels[i:i + 2]
        flow_a, flow_b = (reliable_flow(features[i], features[i + 1], left > 0, right > 0,
                                       gap, grid) if move else (None, None))
        hidden = lab[lo + 1:hi]
        best = np.full(hidden.shape, np.inf)
        grains = np.union1d(left[left > 0], right[right > 0])
        distances = [tuple(signed_section_distance(section == grain) for section in (left, right))
                     for grain in grains]
        if clip_distance:
            distances = [(np.clip(a, -gap, gap), np.clip(b, -gap, gap)) for a, b in distances]
        # Missing points contribute no evidence. The normalization is the same for every grain.
        for depth in range(1, gap):
            t = depth / gap
            va, vb = left > 0, right > 0
            if move:
                coord_a, coord_b = grid - t * flow_a, grid - (1 - t) * flow_b
                va = ndi.map_coordinates(va, coord_a, order=0, mode="nearest")
                vb = ndi.map_coordinates(vb, coord_b, order=0, mode="nearest")
            wa, wb = (1 - t) * va, t * vb
            supported = va | vb
            for grain, (da, db) in zip(grains, distances):
                pa, pb = da, db
                if move:
                    pa = ndi.map_coordinates(da, coord_a, order=1, mode="nearest")
                    pb = ndi.map_coordinates(db, coord_b, order=1, mode="nearest")
                cost = wa * pa + wb * pb
                win = supported & (cost < best[depth - 1])
                best[depth - 1][win] = cost[win]
                hidden[depth - 1][win] = grain
    return orientations_from_sections(measured, labels, keep, lab), lab
