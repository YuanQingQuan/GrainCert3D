"""Grain segmentation and morphological characterisation."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

import crystal as cr


def axis_misorientation(q: np.ndarray, mask: np.ndarray, axis: int, threshold: float = 5.0, *, sym_quats=None):
    """Misorientation across voxel pairs along an axis; returns angle array (n-1 along axis)."""
    q0 = np.take(q, np.arange(q.shape[axis] - 1), axis=axis)
    q1 = np.take(q, np.arange(1, q.shape[axis]), axis=axis)
    if axis == 0:
        valid = mask[:-1] & mask[1:]
    elif axis == 1:
        valid = mask[:, :-1] & mask[:, 1:]
    else:
        valid = mask[:, :, :-1] & mask[:, :, 1:]
    ang = np.zeros(valid.shape, dtype=np.float32)
    idx = np.nonzero(valid)
    if idx[0].size:
        a = q0[idx]
        b = q1[idx]
        ang[idx] = cr.misorientation_angle(a, b, sym_quats=sym_quats, chunk=300_000)
    return ang


def boundary_mask(q, mask, threshold=5.0, *, sym_quats=None):
    """Voxels incident to a >threshold misorientation edge or to a mask edge."""
    b = np.zeros(mask.shape, dtype=bool)
    for axis in range(3):
        ang = axis_misorientation(q, mask, axis, threshold, sym_quats=sym_quats)
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        bad = ang > threshold
        b[tuple(sl0)] |= bad
        b[tuple(sl1)] |= bad
    # mask boundary (material/void interface) is also a grain boundary
    er = ndi.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)
    b |= mask & ~er
    return b


def merge_small_grains(lab: np.ndarray, mask: np.ndarray, min_voxels: int,
                       rounds: int = 3) -> np.ndarray:
    """Relabel grains smaller than min_voxels into their dominant large neighbour."""
    lab = lab.copy()
    for _ in range(rounds):
        sizes = np.bincount(lab.ravel())
        small = np.nonzero((sizes < min_voxels) & (np.arange(sizes.size) > 0))[0]
        if small.size == 0:
            break
        small_set = set(int(x) for x in small)
        # collect adjacency counts around small grains
        best = {}
        for axis in range(3):
            sl0 = [slice(None)] * 3
            sl1 = [slice(None)] * 3
            sl0[axis] = slice(0, -1)
            sl1[axis] = slice(1, None)
            a = lab[tuple(sl0)].ravel()
            b = lab[tuple(sl1)].ravel()
            ok = (a != b) & (a > 0) & (b > 0)
            aa, bb = a[ok], b[ok]
            for x, y in ((aa, bb), (bb, aa)):
                sel = np.isin(x, small)
                if not sel.any():
                    continue
                xs, ys = x[sel], y[sel]
                # keep only large neighbours
                ys_keep = ~np.isin(ys, small)
                if not ys_keep.any():
                    continue
                pairs, cnt = np.unique(np.stack([xs[ys_keep], ys[ys_keep]], 1), axis=0, return_counts=True)
                for (s, n), c in zip(pairs, cnt):
                    key = (int(s), int(n))
                    best[key] = best.get(key, 0) + int(c)
        target = {}
        for (s, n), c in best.items():
            if s not in target or c > target[s][1]:
                target[s] = (n, c)
        for s, (n, _) in target.items():
            lab[lab == s] = n
    return lab


def segment_grains(q, mask, threshold=5.0, min_voxels=8, *, sym_quats=None):
    """Segment grains: label misorientation-consistent interiors, then grow into boundary voxels."""
    b = boundary_mask(q, mask, threshold, sym_quats=sym_quats)
    interior = mask & ~b
    # 6-connectivity is essential: a one-voxel-thick boundary sheet must separate grains
    lab, n = ndi.label(interior, structure=ndi.generate_binary_structure(3, 1))
    if n == 0:
        return np.zeros(mask.shape, dtype=np.int32), 0
    # assign boundary voxels to nearest interior label
    if (~interior).any():
        ind = ndi.distance_transform_edt(~interior, return_distances=False, return_indices=True)
        lab = lab[tuple(ind)]
        lab[~mask] = 0
    if min_voxels > 1:
        lab = merge_small_grains(lab, mask, min_voxels)
    # compact labels
    used = np.unique(lab)
    used = used[used > 0]
    remap = np.zeros(lab.max() + 1, dtype=np.int32)
    remap[used] = np.arange(1, len(used) + 1)
    lab = remap[lab]
    return lab, int(len(used))


def grain_table(lab: np.ndarray, spacing) -> dict:
    """Per-grain volume, equivalent diameter, centroid, inertia aspect ratio, bounding box."""
    n = int(lab.max())
    vox = float(np.prod([s if s else 1.0 for s in spacing]))
    idx = [np.arange(s) for s in lab.shape]
    Z, Y, X = np.meshgrid(*idx, indexing="ij")
    counts = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    ids = np.arange(1, n + 1)
    cx = np.bincount(lab.ravel(), weights=X.ravel(), minlength=n + 1)[1:] / np.maximum(counts, 1)
    cy = np.bincount(lab.ravel(), weights=Y.ravel(), minlength=n + 1)[1:] / np.maximum(counts, 1)
    cz = np.bincount(lab.ravel(), weights=Z.ravel(), minlength=n + 1)[1:] / np.maximum(counts, 1)
    vol = counts * vox
    deq = (6.0 * vol / np.pi) ** (1.0 / 3.0)
    # inertia tensor in physical units (voxel index * spacing)
    sp = [s if s else 1.0 for s in spacing]
    mom = np.zeros((n, 3, 3))
    dx = (X - cx[lab - 1]) * sp[2]
    dy = (Y - cy[lab - 1]) * sp[1]
    dz = (Z - cz[lab - 1]) * sp[0]
    for i, a in enumerate((dx, dy, dz)):
        for j, bcol in enumerate((dx, dy, dz)):
            mom[:, i, j] = np.bincount(lab.ravel(), weights=(a * bcol).ravel(), minlength=n + 1)[1:] / np.maximum(counts, 1)
    eig = np.linalg.eigvalsh(mom)
    eig = np.clip(eig, 1e-12, None)
    aspect = np.sqrt(eig[:, 2] / eig[:, 0])
    return {"id": ids, "count": counts, "volume": vol, "deq": deq,
            "centroid": np.stack([cz, cy, cx], axis=1), "aspect": aspect, "inertia": mom}


def grain_neighbors(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Adjacency list (grain_a, grain_b, shared_face_count) for 6-connected neighbours."""
    pairs = []
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        a = lab[tuple(sl0)].ravel()
        b = lab[tuple(sl1)].ravel()
        va = mask[tuple(sl0)].ravel()
        vb = mask[tuple(sl1)].ravel()
        ok = va & vb & (a > 0) & (b > 0) & (a != b)
        pairs.append(np.stack([a[ok], b[ok]], axis=1))
    p = np.vstack(pairs)
    p = np.sort(p, axis=1)
    if len(p) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    uniq, cnt = np.unique(p, axis=0, return_counts=True)
    return np.column_stack([uniq, cnt])


def boundary_area_density(lab: np.ndarray, spacing, directions: np.ndarray | None = None) -> dict:
    """Directional projected grain-boundary area per unit volume S_V(u).

    Counts boundary faces between different grains; each face of area A contributes
    A*|n.u| to the projected area.  Returns S_V along each requested unit direction.
    """
    if directions is None:
        directions = np.eye(3)
    directions = np.asarray(directions, dtype=np.float64)
    A = [spacing[0] * spacing[1], spacing[0] * spacing[2], spacing[1] * spacing[2]]
    normals = [np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])]
    counts = np.zeros(3)
    vol = float(np.prod([s if s else 1.0 for s in spacing]))
    nmat = 0
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        a = lab[tuple(sl0)]
        b = lab[tuple(sl1)]
        m = (a > 0) & (b > 0) & (a != b)
        counts[axis] = m.sum()
    nmat = np.prod(lab.shape)
    # face normals: axis0 -> z, axis1 -> y, axis2 -> x
    area_vec = np.array([A[0], A[1], A[2]])
    sv = np.zeros(len(directions))
    for d_i, u in enumerate(directions):
        s = 0.0
        for axis in range(3):
            s += counts[axis] * area_vec[axis] * abs(np.dot(normals[axis], u))
        sv[d_i] = s / (nmat * vol)
    return {"directions": directions, "SV": sv, "face_counts": counts, "voxel_volume": vol}
