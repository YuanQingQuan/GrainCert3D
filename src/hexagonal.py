"""Symmetry-aware operations for the proper rotational group of 6/mmm."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import crystal as cr
from section_flow import DIRECTIONS, put_shape_at_shift


_a = np.arange(6) * np.pi / 6
HEX_SYM_QUATS = np.r_[np.column_stack((np.cos(_a), np.zeros((6, 2)), np.sin(_a))),
                      np.column_stack((np.zeros(6), np.cos(_a), np.sin(_a), np.zeros(6)))]


def disorientation(a, b):
    return cr.misorientation_angle(a, b, sym_quats=HEX_SYM_QUATS)


def invariant_features(quat):
    """Encode an unoriented c axis and the six-fold basal angular coordinate."""
    projections = DIRECTIONS @ cr.quat_to_matrix(quat)
    basal = projections[..., 0] + 1j * projections[..., 1]
    return np.concatenate((projections[..., 2] ** 2, np.real(basal**6)), axis=-1).astype(np.float32)


def components(quat, valid, threshold=5.):
    """Partition a measured lattice by nearest-neighbor disorientation."""
    index = np.arange(valid.size).reshape(valid.shape)
    edges = []
    for axis in range(valid.ndim):
        mask = np.moveaxis(valid, axis, 0)
        ind = np.moveaxis(index, axis, 0)
        q = np.moveaxis(quat, axis, 0)
        use = mask[:-1] & mask[1:]
        linked = disorientation(q[:-1][use], q[1:][use]) <= threshold
        edges.append(np.stack((ind[:-1][use][linked], ind[1:][use][linked])))
    left, right = np.concatenate(edges, axis=1)
    graph = coo_matrix((np.ones(left.size, dtype=np.uint8), (left, right)), shape=(valid.size, valid.size))
    _, roots = connected_components(graph, directed=False)
    lab = np.zeros_like(valid, dtype=np.int32)
    lab[valid] = np.unique(roots[valid.ravel()], return_inverse=True)[1] + 1
    return lab


def section_tracks(quat, valid, threshold=5.):
    """Link reciprocal overlaps of independently segmented, compatible HCP grains."""
    layers = []
    means = [np.array([1., 0., 0., 0.])]
    for q, mask in zip(quat, valid):
        labels = components(q, mask, threshold)
        layers.append(np.where(mask, labels + len(means) - 1, 0))
        for grain, bounds in enumerate(ndi.find_objects(labels), 1):
            means.append(cr.symmetric_mean(q[bounds][labels[bounds] == grain], sym_quats=HEX_SYM_QUATS))
    table = np.asarray(means)
    edges = []
    for left, right in zip(layers[:-1], layers[1:]):
        common = (left > 0) & (right > 0)
        pairs, counts = np.unique(np.column_stack((left[common], right[common])), axis=0, return_counts=True)
        compatible = disorientation(table[pairs[:, 0]], table[pairs[:, 1]]) <= threshold
        a, b = {}, {}
        for i in np.argsort(-counts, kind="stable"):
            if compatible[i]:
                x, y = pairs[i]
                a.setdefault(x, y)
                b.setdefault(y, x)
        edges.extend((x, y) for x, y in a.items() if b[y] == x)
    src, dest = np.asarray(edges, dtype=int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(src), dtype=np.uint8), (src, dest)), shape=(len(table), len(table)))
    _, root = connected_components(graph, directed=False)
    return root[np.stack(layers)]


def transport_orientations(measured, tracked, keep, field):
    """Map to the closest observed point in the selected grain on each endpoint."""
    q = np.zeros((*field.shape, 4), dtype=measured.dtype)
    q[..., 0] = 1
    q[keep] = measured
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        for number in np.unique(field[lo + 1:hi]):
            if number == 0:
                continue
            fields = []
            for j, labels in enumerate(tracked[i:i + 2]):
                inside = labels == number
                nearest = (ndi.distance_transform_edt(~inside, return_distances=False, return_indices=True)
                           if inside.any() else None)
                fields.append(measured[i + j][tuple(nearest)] if nearest is not None else None)
            first, second = fields
            for z in range(lo + 1, hi):
                selected = field[z] == number
                t = (z - lo) / (hi - lo)
                if first is None or second is None:
                    q[z][selected] = (second if first is None else first)[selected]
                    continue
                a, b = first[selected], second[selected]
                q[z][selected] = a if t <= .5 else b
                compatible = disorientation(a, b) <= 5.
                variants = cr.quat_mul(b[compatible, None], HEX_SYM_QUATS[None])
                dot = np.einsum("ij,ikj->ik", a[compatible], variants)
                rows, choice = np.arange(len(dot)), np.argmax(abs(dot), axis=1)
                aligned = variants[rows, choice] * np.where(dot[rows, choice] < 0, -1., 1.)[:, None]
                blend = (1 - t) * a[compatible] + t * aligned
                ys, xs = np.nonzero(selected)
                q[z, ys[compatible], xs[compatible]] = blend / np.linalg.norm(blend, axis=-1, keepdims=True)
    return q


def register_hexagonal(quat, valid, keep, y, x, side=64):
    """Register retained sections independently, using held-out comparisons only to score."""
    features = [invariant_features(q) for q in quat]
    offsets = np.zeros((len(quat), 2), dtype=int)

    def align(i, j):
        radius = min(2 + abs(j - i), 6)
        proposals = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
        losses = []
        for dy, dx in proposals:
            a, b = put_shape_at_shift(valid.shape[1:], dy, dx)
            use = (valid[i][a] & valid[j][b])[::3, ::3]
            error = (features[i][a][::3, ::3] - features[j][b][::3, ::3])[use]
            losses.append((float(np.mean(error**2)) if len(error) else .01)
                          + .01 * (1 - use.mean()) + .00004 * (dy**2 + dx**2))
        offsets[j] = offsets[i] + proposals[int(np.argmin(losses))]

    for i, j in zip(keep[:-1], keep[1:]):
        align(i, j)
    for j in np.setdiff1d(np.arange(len(quat)), keep):
        align(keep[np.argmin(abs(keep - j))], j)
    offsets -= offsets[keep[len(keep) // 2]]
    iy, ix = np.indices((side, min(valid.shape[2] - x, 384))) + np.array([y, x])[:, None, None]
    result, masks = [], []
    for q, mask, (dy, dx) in zip(quat, valid, offsets):
        ry, rx = iy + dy, ix + dx
        fy, fx = np.clip(ry, 0, mask.shape[0] - 1), np.clip(rx, 0, mask.shape[1] - 1)
        available = (fy == ry) & (fx == rx) & mask[fy, fx]
        plane = q[fy, fx].copy()
        plane[~available] = (1, 0, 0, 0)
        result.append(plane)
        masks.append(available)
    return np.stack(result), np.stack(masks), offsets
