"""Crystallography utilities for cubic (m-3m) orientation data.

Conventions
-----------
* Euler angles are Bunge ZXZ in degrees, as stored by EDAX/DREAM3D H5EBSD.
* Quaternions are (w, x, y, z), unit norm, representing passive crystal-to-sample
  rotations exactly as constructed from the stored Euler triple.  Misorientation
  angles are invariant to the global convention, but absolute texture axes are not;
  this is stated wherever axes are interpreted.
* Crystal symmetry is the proper rotational subgroup of m-3m: 24 rotations.
"""
from __future__ import annotations

import numpy as np

_DEG = np.pi / 180.0


def _signed_permutation_matrices() -> np.ndarray:
    """All 24 proper rotations that map the cubic lattice onto itself."""
    from itertools import permutations, product

    mats = []
    for perm in permutations((0, 1, 2)):
        for signs in product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for row, col in enumerate(perm):
                m[row, col] = signs[row]
            if np.linalg.det(m) > 0:
                mats.append(m)
    mats = np.array(mats)
    assert mats.shape == (24, 3, 3)
    return mats


CUBIC_SYM_MATRICES = _signed_permutation_matrices()


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix (...,3,3) -> unit quaternion (...,4) with w>=0."""
    m = np.asarray(m, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.empty((n, 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    idx0 = tr > 0
    if np.any(idx0):
        s = np.sqrt(tr[idx0] + 1.0) * 2
        q[idx0, 0] = 0.25 * s
        q[idx0, 1] = (m[idx0, 2, 1] - m[idx0, 1, 2]) / s
        q[idx0, 2] = (m[idx0, 0, 2] - m[idx0, 2, 0]) / s
        q[idx0, 3] = (m[idx0, 1, 0] - m[idx0, 0, 1]) / s
    idx1 = (~idx0) & (m[:, 0, 0] >= m[:, 1, 1]) & (m[:, 0, 0] >= m[:, 2, 2])
    if np.any(idx1):
        s = np.sqrt(1.0 + m[idx1, 0, 0] - m[idx1, 1, 1] - m[idx1, 2, 2]) * 2
        q[idx1, 0] = (m[idx1, 2, 1] - m[idx1, 1, 2]) / s
        q[idx1, 1] = 0.25 * s
        q[idx1, 2] = (m[idx1, 0, 1] + m[idx1, 1, 0]) / s
        q[idx1, 3] = (m[idx1, 0, 2] + m[idx1, 2, 0]) / s
    idx2 = (~idx0) & (~idx1) & (m[:, 1, 1] >= m[:, 2, 2])
    if np.any(idx2):
        s = np.sqrt(1.0 + m[idx2, 1, 1] - m[idx2, 0, 0] - m[idx2, 2, 2]) * 2
        q[idx2, 0] = (m[idx2, 0, 2] - m[idx2, 2, 0]) / s
        q[idx2, 1] = (m[idx2, 0, 1] + m[idx2, 1, 0]) / s
        q[idx2, 2] = 0.25 * s
        q[idx2, 3] = (m[idx2, 1, 2] + m[idx2, 2, 1]) / s
    idx3 = ~(idx0 | idx1 | idx2)
    if np.any(idx3):
        s = np.sqrt(1.0 + m[idx3, 2, 2] - m[idx3, 0, 0] - m[idx3, 1, 1]) * 2
        q[idx3, 0] = (m[idx3, 1, 0] - m[idx3, 0, 1]) / s
        q[idx3, 1] = (m[idx3, 0, 2] + m[idx3, 2, 0]) / s
        q[idx3, 2] = (m[idx3, 1, 2] + m[idx3, 2, 1]) / s
        q[idx3, 3] = 0.25 * s
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.reshape(shape + (4,))


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    shape = q.shape[:-1]
    w, x, y, z = np.moveaxis(q, -1, 0)
    m = np.empty(shape + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def euler_to_matrix(e1: np.ndarray, e2: np.ndarray, e3: np.ndarray) -> np.ndarray:
    """Bunge ZXZ Euler (deg) to rotation matrix R = Rz(e1) Rx(e2) Rz(e3)."""
    a, b, c = np.asarray(e1) * _DEG, np.asarray(e2) * _DEG, np.asarray(e3) * _DEG
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cc, sc = np.cos(c), np.sin(c)
    m = np.empty(np.broadcast(a, b, c).shape + (3, 3))
    m[..., 0, 0] = ca * cc - sa * cb * sc
    m[..., 0, 1] = -ca * sc - sa * cb * cc
    m[..., 0, 2] = sa * sb
    m[..., 1, 0] = sa * cc + ca * cb * sc
    m[..., 1, 1] = -sa * sc + ca * cb * cc
    m[..., 1, 2] = -ca * sb
    m[..., 2, 0] = sb * sc
    m[..., 2, 1] = sb * cc
    m[..., 2, 2] = cb
    return m


def euler_to_quat(e1, e2, e3) -> np.ndarray:
    return matrix_to_quat(euler_to_matrix(e1, e2, e3))


def matrix_to_euler(m: np.ndarray) -> np.ndarray:
    """Rotation matrix (...,3,3) -> Bunge ZXZ Euler angles in degrees."""
    m = np.asarray(m, dtype=np.float64)
    phi = np.degrees(np.arccos(np.clip(m[..., 2, 2], -1.0, 1.0)))
    phi1 = np.degrees(np.arctan2(m[..., 0, 2], -m[..., 1, 2]))
    phi2 = np.degrees(np.arctan2(m[..., 2, 0], m[..., 2, 1]))
    phi1 = np.mod(phi1, 360.0)
    phi2 = np.mod(phi2, 360.0)
    return np.stack([phi1, phi, phi2], axis=-1)


CUBIC_SYM_QUATS = matrix_to_quat(CUBIC_SYM_MATRICES)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = np.array(q, copy=True)
    out[..., 1:] *= -1
    return out


def _angle_deg(q: np.ndarray) -> np.ndarray:
    """Rotation angle (deg) of quaternions, numerically stable near 0 and 180 deg."""
    w = np.abs(q[..., 0])
    v = np.linalg.norm(q[..., 1:], axis=-1)
    return 2.0 * np.degrees(np.arctan2(v, w))


def misorientation_angle(q1: np.ndarray, q2: np.ndarray, sym_quats: np.ndarray | None = None,
                         chunk: int = 200_000) -> np.ndarray:
    """Symmetry-reduced misorientation angle in degrees between paired quaternions."""
    sym = CUBIC_SYM_QUATS if sym_quats is None else sym_quats
    q1 = np.asarray(q1, dtype=np.float32)
    q2 = np.asarray(q2, dtype=np.float32)
    shape = np.broadcast_shapes(q1.shape[:-1], q2.shape[:-1])
    q1 = np.broadcast_to(q1, shape + (4,)).reshape(-1, 4)
    q2 = np.broadcast_to(q2, shape + (4,)).reshape(-1, 4)
    out = np.empty(q1.shape[0], dtype=np.float32)
    for start in range(0, q1.shape[0], chunk):
        stop = min(start + chunk, q1.shape[0])
        rel = quat_mul(quat_conj(q1[start:stop]), q2[start:stop])
        best = np.full(stop - start, np.inf, dtype=np.float32)
        for s in sym.astype(np.float32):
            rw, rx, ry, rz = rel[:, 0], rel[:, 1], rel[:, 2], rel[:, 3]
            sw, sx, sy, sz = s
            w = rw * sw - rx * sx - ry * sy - rz * sz
            vx = rw * sx + rx * sw + ry * sz - rz * sy
            vy = rw * sy - rx * sz + ry * sw + rz * sx
            vz = rw * sz + rx * sy - ry * sx + rz * sw
            ang = 2.0 * np.degrees(np.arctan2(np.sqrt(vx * vx + vy * vy + vz * vz), np.abs(w)))
            np.minimum(best, ang, out=best)
        out[start:stop] = best
    return out.reshape(shape)


def quat_geodesic_distance(q1, q2, chunk: int = 200_000) -> np.ndarray:
    """Symmetry-reduced geodesic distance in degrees (same as misorientation angle)."""
    return misorientation_angle(q1, q2, chunk=chunk)


def random_quaternions(n: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.normal(size=(n, 4))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u[u[:, 0] < 0] *= -1
    return u


def _sym_angle_single(q1: np.ndarray, q2: np.ndarray, sym: np.ndarray) -> float:
    variants = quat_mul(np.broadcast_to(q2, (len(sym), 4)), sym)
    dots = np.clip(np.abs(variants @ q1), 0.0, 1.0)
    return float(np.min(2.0 * np.degrees(np.arctan2(np.sqrt(1.0 - dots * dots), dots))))


def symmetric_mean(q: np.ndarray, sym_quats: np.ndarray | None = None, iters: int = 12,
                   weights: np.ndarray | None = None) -> np.ndarray:
    """Crystal-symmetry-aware mean orientation (quaternion eigenvector mean).

    Each input is replaced by the symmetry-equivalent variant closest to the
    running reference; the mean is the dominant eigenvector of the weighted
    quaternion scatter matrix.  Convergence is judged modulo crystal symmetry.
    """
    sym = CUBIC_SYM_QUATS if sym_quats is None else sym_quats
    q = np.asarray(q, dtype=np.float64)
    if q.size == 0:
        raise ValueError("empty orientation set")
    w = np.ones(len(q)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    ref = q[np.argmax(w)].copy()
    for _ in range(iters):
        # candidates[i, j] = q_i * s_j ; choose the variant closest to ref
        cand = quat_mul(q[:, None, :], sym[None, :, :])  # (n,24,4)
        dots = np.abs((cand * ref[None, None, :]).sum(axis=-1))  # (n,24)
        best = np.argmax(dots, axis=1)
        q_aligned = cand[np.arange(len(q)), best]
        q_aligned[q_aligned[:, 0] < 0] *= -1
        scatter = (q_aligned * w[:, None]).T @ q_aligned
        eigval, eigvec = np.linalg.eigh(scatter)
        new = eigvec[:, np.argmax(eigval)]
        if new[0] < 0:
            new *= -1
        if _sym_angle_single(new, ref, sym) < 1e-8:
            ref = new
            break
        ref = new
    return ref
