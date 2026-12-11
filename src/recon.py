"""Reconstruction of sparse-slice orientation fields.

Building blocks
---------------
nn      nearest known slice replicated
euler   linear interpolation of Bunge Euler angles (non-physical reference)
slerp   voxel-wise symmetry-aware quaternion interpolation
morph   linear interpolation of one-hot label fields between the two bracketing
        slices: grain cross-sections move continuously and grains that terminate
        between slices shrink smoothly instead of being duplicated
grow    grain labels grown from the known slices as seeds under a metric that
        scales the slice direction

Orientation is then assigned per grain, because a grain is a physical object with
a single lattice orientation; voxel-wise interpolation blurs grain boundaries and
creates orientations that no grain possesses.  With ``hybrid`` the measured
orientation is kept on the known slices.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

import crystal as cr


def known_slices(nz: int, k: int) -> np.ndarray:
    z = np.arange(0, nz, k)
    if z[-1] != nz - 1:
        z = np.append(z, nz - 1)
    return z


def nn_labels(lab, keep):
    idx = np.abs(keep[None, :] - np.arange(lab.shape[0])[:, None]).argmin(axis=1)
    return lab[keep[idx]].copy(), keep[idx]


def euler_interp(quat, lab, mask, keep, euler):
    nz = quat.shape[0]
    out = np.empty_like(euler)
    for z in range(nz):
        z0 = keep[keep <= z].max() if np.any(keep <= z) else keep[0]
        z1 = keep[keep >= z].min() if np.any(keep >= z) else keep[-1]
        t = 0.0 if z1 == z0 else (z - z0) / (z1 - z0)
        out[z] = (1 - t) * euler[z0] + t * euler[z1]
    q = cr.euler_to_quat(out[..., 0], out[..., 1], out[..., 2])
    lab_out, _ = nn_labels(lab, keep)
    return q, lab_out, mask.copy()


def _align(q, ref):
    cand = cr.quat_mul(q[..., None, :], cr.CUBIC_SYM_QUATS)
    dots = np.abs((cand * ref[..., None, :]).sum(axis=-1))
    best = np.argmax(dots, axis=-1)
    idx = np.indices(best.shape)
    out = cand[tuple(idx) + (best,)]
    out[out[..., 0] < 0] *= -1
    return out


def slerp(quat, lab, mask, keep):
    nz = quat.shape[0]
    out = np.empty_like(quat)
    for z in range(nz):
        z0 = keep[keep <= z].max() if np.any(keep <= z) else keep[0]
        z1 = keep[keep >= z].min() if np.any(keep >= z) else keep[-1]
        t = 0.0 if z1 == z0 else (z - z0) / (z1 - z0)
        q0, q1 = quat[z0], quat[z1]
        q = (1 - t) * q0 + t * _align(q1, q0)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        out[z] = q
    lab_out, _ = nn_labels(lab, keep)
    return out, lab_out, mask.copy()


def morph_labels(lab, keep):
    """Interpolate one-hot label fields between bracketing known slices."""
    out = lab.copy()
    labels_all = np.unique(lab)
    for z0, z1 in zip(keep[:-1], keep[1:]):
        if z1 - z0 < 2:
            continue
        l0, l1 = lab[z0], lab[z1]
        labels = np.union1d(np.unique(l0), np.unique(l1))
        n = len(labels)
        score = np.empty((n,) + l0.shape, dtype=np.float32)
        for i, L in enumerate(labels):
            score[i] = (l0 == L).astype(np.float32)
        base0 = score.copy()
        for i, L in enumerate(labels):
            score[i] = (l1 == L).astype(np.float32)
        base1 = score.copy()
        for z in range(z0 + 1, z1):
            t = (z - z0) / (z1 - z0)
            blend = (1 - t) * base0 + t * base1
            out[z] = labels[np.argmax(blend, axis=0)]
    return out


def morph_labels_sdf(lab, keep):
    """Interpolate signed distance fields of every grain between bracketing slices.

    Distance fields handle grain birth/death better than one-hot blending, which
    is biased towards the grain that occupied more area on either side.
    """
    from scipy.ndimage import distance_transform_edt

    out = lab.copy()
    for z0, z1 in zip(keep[:-1], keep[1:]):
        if z1 - z0 < 2:
            continue
        l0, l1 = lab[z0], lab[z1]
        labels = np.union1d(np.unique(l0), np.unique(l1))
        d0 = {int(L): distance_transform_edt(l0 != L).astype(np.float32) for L in labels}
        d1 = {int(L): distance_transform_edt(l1 != L).astype(np.float32) for L in labels}
        for z in range(z0 + 1, z1):
            t = (z - z0) / (z1 - z0)
            best = np.full(l0.shape, np.inf, dtype=np.float32)
            arg = np.zeros(l0.shape, dtype=np.int32)
            for L in labels:
                f = (1 - t) * d0[int(L)] + t * d1[int(L)]
                m = f < best
                best[m] = f[m]
                arg[m] = int(L)
            out[z] = arg
    return out


def grow_labels(lab, keep, alpha: float = 1.0, spacing=None):
    nz, ny, nx = lab.shape
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    coords = np.stack([xx.astype(float), yy.astype(float), zz.astype(float) * alpha], axis=-1)
    tree = cKDTree(coords[keep].reshape(-1, 3))
    _, idx = tree.query(coords.reshape(-1, 3), k=1, workers=-1)
    return lab[keep].reshape(-1)[idx].reshape(lab.shape), tree, coords


def orient_by_grain(quat, lab_obs, lab_out, keep, hybrid=True, local=True):
    """Assign one symmetry-averaged orientation per grain.

    hybrid : keep the measured orientation on known slices
    local  : average only voxels within the two bracketing slices of the target
    """
    q_out = np.zeros(quat.shape, dtype=np.float64)
    lab_k = lab_obs[keep]
    q_k = quat[keep]
    cache = {}
    nz = quat.shape[0]
    for z in range(nz):
        if hybrid and z in set(int(x) for x in keep):
            q_out[z] = quat[z]
            continue
        z0 = keep[keep <= z].max() if np.any(keep <= z) else keep[0]
        z1 = keep[keep >= z].min() if np.any(keep >= z) else keep[-1]
        lo = max(0, int(np.searchsorted(keep, z0) - 1))
        hi = min(len(keep), int(np.searchsorted(keep, z1) + 2))
        key = (lo, hi, z if local else -1)
        if not local:
            key = (lo, hi, -1)
        row = lab_out[z]
        labels = np.unique(row[row >= 0])
        for L in labels:
            ck = (int(L),) + key if local else (int(L),)
            if ck in cache:
                q_out[z][row == L] = cache[ck]
                continue
            sel = (lab_k[lo:hi] == L)
            if not sel.any():
                sel = (lab_k == L)
            qs = q_k[lo:hi][sel]
            if qs.size == 0:
                continue
            q = cr.symmetric_mean(qs) if len(qs) > 1 else qs[0]
            cache[ck] = q
            q_out[z][row == L] = q
    return q_out


def dominant_neighbour(lab, L):
    best, cnt_best = None, -1
    for ax in range(3):
        for sh in (1, -1):
            nb = np.roll(lab, sh, axis=ax)
            sel = (lab == L) & (nb != L) & (nb >= 0)
            if not sel.any():
                continue
            vals, cnts = np.unique(nb[sel], return_counts=True)
            i = int(np.argmax(cnts))
            if cnts[i] > cnt_best:
                best, cnt_best = int(vals[i]), int(cnts[i])
    return best


def merge_small(lab, min_voxels: int):
    if min_voxels <= 1:
        return lab
    out = lab.copy()
    for _ in range(3):
        uniq, cnt = np.unique(out[out >= 0], return_counts=True)
        small = uniq[cnt < min_voxels]
        if small.size == 0:
            break
        for L in small:
            nb = dominant_neighbour(out, int(L))
            if nb is not None:
                out[out == L] = nb
    return out
