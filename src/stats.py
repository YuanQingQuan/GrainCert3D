"""Statistical descriptors of polycrystalline microstructures."""
from __future__ import annotations

import numpy as np


UNIT_DIRECTIONS = {
    "x": np.array([1.0, 0, 0]),
    "y": np.array([0, 1.0, 0]),
    "z": np.array([0, 0, 1.0]),
    "xy": np.array([1, 1.0, 0]) / np.sqrt(2),
    "xz": np.array([1, 0, 1.0]) / np.sqrt(2),
    "yz": np.array([0, 1, 1.0]) / np.sqrt(2),
    "xyz": np.array([1, 1, 1.0]) / np.sqrt(3),
}
STEP_VECTORS = {
    "x": (0, 0, 1), "y": (0, 1, 0), "z": (1, 0, 0),
    "xy": (0, 1, 1), "xz": (1, 0, 1), "yz": (1, 1, 0), "xyz": (1, 1, 1),
}


def c2_directional(lab: np.ndarray, mask: np.ndarray, direction: str, rmax: int,
                   spacing=None) -> dict:
    """Same-grain two-point probability C2(r) along a lattice direction.

    Returns r in physical units (if spacing given) and C2 for both endpoints valid.
    """
    step = STEP_VECTORS[direction]
    u = UNIT_DIRECTIONS[direction]
    sp = np.ones(3) if spacing is None else np.asarray(spacing, dtype=float)
    sp = np.where(np.isfinite(sp), sp, 1.0)
    # physical length per lattice step
    dstep = float(np.sqrt(sum((step[i] * sp[i]) ** 2 for i in range(3))))
    rs, vals, npairs = [], [], []
    for r in range(1, rmax + 1):
        s0 = tuple(slice(0, lab.shape[i] - r * step[i]) if step[i] else slice(None) for i in range(3))
        s1 = tuple(slice(r * step[i], lab.shape[i]) if step[i] else slice(None) for i in range(3))
        a = lab[s0]
        b = lab[s1]
        m = mask[s0] & mask[s1]
        if m.sum() == 0:
            break
        same = (a[m] == b[m])
        rs.append(r * dstep)
        vals.append(float(same.mean()))
        npairs.append(int(m.sum()))
    return {"r": np.array(rs), "c2": np.array(vals), "npairs": np.array(npairs),
            "direction": direction, "step_length": dstep, "u": u}


def c2_all(lab, mask, rmax, spacing=None, directions=None):
    directions = list(UNIT_DIRECTIONS) if directions is None else directions
    return {d: c2_directional(lab, mask, d, rmax, spacing) for d in directions}


def boundary_sv(lab: np.ndarray, mask: np.ndarray, spacing, directions=None) -> dict:
    """Directional projected boundary area per unit volume, S_V(u).

    Uses voxel faces between different grain labels; face area = product of the
    two in-plane spacings, normal along the face axis.
    """
    directions = UNIT_DIRECTIONS if directions is None else directions
    sp = np.asarray(spacing, dtype=float)
    sp = np.where(np.isfinite(sp), sp, 1.0)
    vol = float(np.prod(sp))
    face_area = {0: sp[1] * sp[2], 1: sp[0] * sp[2], 2: sp[0] * sp[1]}
    normals = {0: np.array([0, 0, 1.0]), 1: np.array([0, 1.0, 0]), 2: np.array([1.0, 0, 0])}
    counts = {}
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        a, b = lab[tuple(sl0)], lab[tuple(sl1)]
        m = mask[tuple(sl0)] & mask[tuple(sl1)] & (a > 0) & (b > 0) & (a != b)
        counts[axis] = int(m.sum())
    nvox = int(mask.sum())
    sv = {}
    for name, u in directions.items():
        s = sum(counts[a] * face_area[a] * abs(float(np.dot(normals[a], u))) for a in range(3))
        sv[name] = s / (nvox * vol)
    return {"SV": sv, "face_counts": counts, "voxel_volume": vol, "n_voxels": nvox}


def grain_caliper(lab: np.ndarray, direction: str, spacing=None) -> np.ndarray:
    """Per-grain caliper extent (max-min projected coordinate) along a direction."""
    step = np.array(STEP_VECTORS[direction], dtype=float)
    sp = np.ones(3) if spacing is None else np.asarray(spacing, dtype=float)
    sp = np.where(np.isfinite(sp), sp, 1.0)
    proj = step * sp
    idx = np.nonzero(lab > 0)
    proj_coord = idx[0] * proj[0] + idx[1] * proj[1] + idx[2] * proj[2]
    gid = lab[idx]
    out = np.zeros(int(lab.max()) + 1)
    np.maximum.at(out, gid, proj_coord)
    mins = np.full(int(lab.max()) + 1, np.inf)
    np.minimum.at(mins, gid, proj_coord)
    out[1:] -= mins[1:]
    out[0] = 0
    return out


def odf_histogram(quat: np.ndarray, mask: np.ndarray, bins: int = 24, weights=None) -> np.ndarray:
    """Marginal orientation distribution on a coarse Euler grid (first Euler angle excluded).

    Uses Rodrigues-space spherical coordinates (theta, phi) of the rotation axis and
    the rotation angle, which is a convenient symmetric representation for cubic
    symmetry; the histogram is a coarse ODF proxy, not a full ODF inversion.
    """
    q = quat[mask]
    if weights is not None:
        w = np.asarray(weights)[mask]
    else:
        w = np.ones(len(q))
    w = np.abs(q[:, 0])
    ang = 2 * np.arccos(np.clip(np.abs(q[:, 0]), 0, 1))
    v = q[:, 1:]
    n = np.linalg.norm(v, axis=1)
    ok = n > 1e-9
    ax = np.zeros(len(q)); ay = np.zeros(len(q)); az = np.zeros(len(q))
    ax[ok] = v[ok, 0] / n[ok]; ay[ok] = v[ok, 1] / n[ok]; az[ok] = v[ok, 2] / n[ok]
    theta = np.arccos(np.clip(az, -1, 1))
    phi = np.mod(np.arctan2(ay, ax), 2 * np.pi)
    H, _ = np.histogramdd(np.stack([np.degrees(theta), np.degrees(phi), np.degrees(ang)], 1),
                          bins=[bins, bins, bins], range=[[0, 180], [0, 360], [0, 62.8]],
                          weights=w)
    return H / H.sum()


def mdf_histogram(q: np.ndarray, mask: np.ndarray, pair_stride: int = 2, bins: int = 60,
                  rng=None) -> np.ndarray:
    """Misorientation distribution from neighbouring voxel pairs (proxy for MDF)."""
    import crystal as cr
    rng = np.random.default_rng(0) if rng is None else rng
    pairs = []
    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        m = mask[tuple(sl0)] & mask[tuple(sl1)]
        idx = np.nonzero(m)
        if idx[0].size == 0:
            continue
        sel = rng.choice(idx[0].size, size=min(idx[0].size, 200_000), replace=False)
        a = tuple(i[sel] for i in idx)
        b = tuple(i[sel] for i in idx)
        b = list(b); b[axis] = b[axis] + 1
        pairs.append((q[tuple(a)], q[tuple(b)]))
    qa = np.vstack([p[0] for p in pairs])
    qb = np.vstack([p[1] for p in pairs])
    ang = cr.misorientation_angle(qa, qb, chunk=200_000)
    H, edges = np.histogram(ang, bins=bins, range=(0, 62.8), density=True)
    return {"angle": ang, "hist": H, "edges": edges}
