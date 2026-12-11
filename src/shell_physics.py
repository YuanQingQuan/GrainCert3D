"""Boundary-shell physics: exactness propositions, 2D-only observables, spacing law.

Theory
------
1. **Plane exactness.**  A planar grain boundary has a signed distance that is
   linear in the sectioning depth z.  Linear interpolation of the per-section
   signed distance fields therefore reproduces the hidden interface *exactly*
   at every interior depth, up to voxel quantisation of the rasterised plane.
   Curvature, topological events (grains appearing/vanishing, triple lines) and
   measurement discretisation are the *only* sources of interpolation error.

2. **Curvature scaling.**  For a locally parabolic interface of curvature κ,
   the linear interpolation between traces at z = 0 and z = Δ misplaces the
   interface by the sagitta of the arc: mean absolute displacement κ Δ²/12
   (mean of x(1-x) on the unit interval is 1/12).  Hence the wrongly assigned
   volume fraction grows as S_v κ̄ Δ²/12 once the voxel floor is exceeded.

3. **2D-only observables.**  All predictors are measurable on *visible* 2D
   sections before any hidden slice exists:
     - axial boundary flux P_z(Δ): fraction of same-(y,x) columns whose tracked
       label changes between the two bracketing sections;
     - in-plane chord rates S_x, S_y via the r = 1 chord identity (1 - C2(1)),
       giving the projected boundary density S_v without any hidden data;
     - mean absolute trace curvature κ̄_2D of section boundaries;
     - triple-point density N_T of the section partition (stereologically
       L_V ≈ 2 N_T for isotropic assemblies);
     - grain-boundary disorientation contrast E[Δθ_GB] across in-section edges;
     - registration jitter σ_reg between consecutive visible sections.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from advected import signed_section_distance


# ---------------------------------------------------------------- synthetic --

def plane_volume(shape, normal, offset):
    """Two-grain volume split by the plane normal·r = offset (labels 1 / 2)."""
    zz, yy, xx = np.indices(shape, dtype=float)
    d = normal[0] * zz + normal[1] * yy + normal[2] * xx - offset
    return np.where(d <= 0, 1, 2).astype(np.int32)


def sphere_volume(shape, center, radius):
    """Ball grain 1 embedded in matrix grain 2."""
    zz, yy, xx = np.indices(shape, dtype=float)
    d2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return np.where(d2 <= radius * radius, 1, 2).astype(np.int32)


def wedge_volume(shape, centers, radius):
    """Three grains meeting along a triple line (worst-case topology test)."""
    zz, yy, xx = np.indices(shape, dtype=float)
    dists = np.stack([(yy - c[0]) ** 2 + (xx - c[1]) ** 2 for c in centers])
    lab = dists.argmin(axis=0).astype(np.int32) + 1
    return lab


def interpolate_plane_truth(labels, z0, z1):
    """Exact linear interpolation of per-grain signed distances between two sections.

    Returns the interpolated label volume for the open interval (z0, z1) using
    only the two end sections -- the idealised bounded transport without flow.
    """
    shape = (z1 - z0 + 1, *labels.shape[1:])
    out = np.zeros(shape, dtype=labels.dtype)
    out[0], out[-1] = labels[z0], labels[z1]
    grains = np.union1d(labels[z0][labels[z0] > 0], labels[z1][labels[z1] > 0])
    hidden = out[1:-1]
    best = np.full(hidden.shape, np.inf)
    for grain in grains:
        da, db = (signed_section_distance(labels[z] == grain) for z in (z0, z1))
        for depth in range(1, z1 - z0):
            t = depth / (z1 - z0)
            cost = (1 - t) * da + t * db
            win = cost < best[depth - 1]
            best[depth - 1][win] = cost[win]
            hidden[depth - 1][win] = grain
    return out


def displacement_stats(labels, z0, z1):
    """Per-depth mean absolute zero-level displacement vs the exact interpolation.

    Compares the true hidden interface with the linear prediction in the plane
    of each section: for every hidden section we measure the mean absolute
    difference of the signed distances to the *true* boundary, sampled at the
    predicted boundary pixels.  Positive values mean the prediction is off.
    """
    pred = interpolate_plane_truth(labels, z0, z1)
    rows = []
    for z in range(z0 + 1, z1):
        true_lab = labels[z]
        pred_lab = pred[z - z0]
        wrong = (true_lab != pred_lab) & (true_lab > 0) & (pred_lab > 0)
        inner = np.zeros_like(wrong)
        inner[4:-4, 4:-4] = True
        wrong &= inner
        rows.append({"z": int(z), "t": (z - z0) / (z1 - z0), "wrong_frac": float(wrong.sum() / max(inner.sum(), 1))})
    return rows


# ------------------------------------------------------- 2D-only observables --

def boundary_edges_2d(labels):
    """In-section boundary edges: boolean (2, ny, nx) for axis y=0, x=1 neighbours."""
    out = []
    for axis in (0, 1):
        lo = [slice(None)] * 2
        hi = [slice(None)] * 2
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        diff = (labels[lo] != labels[hi]) & (labels[lo] > 0) & (labels[hi] > 0)
        full = np.zeros(labels.shape, bool)
        full[lo] |= diff
        full[hi] |= diff
        out.append(full)
    return out


def chord_rate_2d(labels, axis):
    """1 - C2(1) along `axis` of a 2D section: boundary-crossing probability per unit step."""
    lo = [slice(None)] * 2
    hi = [slice(None)] * 2
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    a, b = labels[tuple(lo)], labels[tuple(hi)]
    use = (a > 0) & (b > 0)
    if not use.any():
        return 0.0
    return float((a[use] != b[use]).mean())


def trace_curvature_2d(labels):
    """Mean |mean curvature| of the zero level sets of every grain section.

    Curvature of the 2D interface is the divergence of the unit normal of the
    signed distance field, sampled on boundary pixels of all grains.
    """
    vals = []
    for grain in np.unique(labels):
        if grain <= 0:
            continue
        inside = labels == grain
        if inside.sum() < 8 or inside.all():
            continue
        d = signed_section_distance(inside).astype(np.float64)
        gy, gx = np.gradient(d)
        norm = np.hypot(gy, gx) + 1e-12
        ny, nx = gy / norm, gx / norm
        div = np.gradient(ny, axis=0) + np.gradient(nx, axis=1)
        edge = inside & (ndi.distance_transform_edt(inside) <= 1.5)
        if edge.any():
            vals.append(np.abs(div[edge]))
    if not vals:
        return 0.0
    return float(np.mean(np.concatenate(vals)))


def triple_density_2d(labels):
    """Triple points per unit area: 2x2 neighbourhoods holding >= 3 distinct positive labels."""
    ny, nx = labels.shape
    count = 0
    total = 0
    for dy in range(ny - 1):
        a = labels[dy, :-1]
        b = labels[dy, 1:]
        c = labels[dy + 1, :-1]
        d = labels[dy + 1, 1:]
        quad = np.stack((a, b, c, d))
        valid = (quad > 0).all(axis=0)
        nuniq = np.apply_along_axis(lambda v: len(np.unique(v)), 0, quad[:, valid]) if valid.any() else np.array([])
        count += int((nuniq >= 3).sum())
        total += int(valid.sum())
    return count / total if total else 0.0


def grain_boundary_contrast(labels, quat, misorientation):
    """Mean disorientation across in-section boundary edges (crystallographic contrast)."""
    angles = []
    for axis in (0, 1):
        lo = [slice(None)] * 2
        hi = [slice(None)] * 2
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        a, b = labels[tuple(lo)], labels[tuple(hi)]
        use = (a > 0) & (b > 0) & (a != b)
        if use.any():
            angles.append(misorientation(quat[tuple(lo)][use], quat[tuple(hi)][use]))
    if not angles or not sum(len(v) for v in angles):
        return 0.0
    return float(np.mean(np.concatenate(angles)))


def flux_pz(labels_a, labels_b):
    """P_z(Δ): fraction of same-(y,x) columns whose tracked label differs across a gap."""
    use = (labels_a > 0) & (labels_b > 0)
    if not use.any():
        return 0.0
    return float((labels_a[use] != labels_b[use]).mean())


def registration_jitter(flow_a, flow_b):
    """Median |flow| magnitude as a rigid+deformation displacement proxy (voxels)."""
    if flow_a is None:
        return 0.0
    mag = np.linalg.norm(flow_a, axis=0)
    return float(np.median(mag))


def section_features_2d(labels, quat, misorientation):
    """All hidden-free 2D observables of a single measured section."""
    return {
        "sx": chord_rate_2d(labels, 1),
        "sy": chord_rate_2d(labels, 0),
        "kappa2d": trace_curvature_2d(labels),
        "triple_density": triple_density_2d(labels),
        "gb_contrast": grain_boundary_contrast(labels, quat, misorientation),
    }


def gap_features_2d(measured, tracks, keep, misorientation, flow_stats=None):
    """Pool 2D-only observables over the visible sections of one window.

    measured : (nkeep, ny, nx, 4) orientations on kept sections
    tracks   : (nkeep, ny, nx) observed grain tracks (0 = invalid)
    keep     : absolute z positions of the kept sections (for Pz at true gaps)
    """
    per_section = [section_features_2d(tracks[i], measured[i], misorientation) for i in range(len(tracks))]
    pooled = {}
    for key in per_section[0]:
        vals = [s[key] for s in per_section]
        pooled[key] = float(np.mean(vals))
    pz = []
    for i in range(len(tracks) - 1):
        gap = keep[i + 1] - keep[i]
        if gap >= 2:
            pz.append((flux_pz(tracks[i], tracks[i + 1]), gap))
    pooled["pz_mean"] = float(np.mean([v for v, _ in pz])) if pz else 0.0
    pooled["pz_per_gap"] = [(round(v, 5), int(g)) for v, g in pz]
    if flow_stats is not None:
        pooled["sigma_reg"] = flow_stats
    return pooled


# ------------------------------------------------------------- spacing law --

def equivalent_diameter(chord_rate_x, chord_rate_y):
    """Mean intercept estimate d̂ = 2 / (S_x + S_y) in voxel units.

    For convex grains the mean lineal intercept L̄ relates to the boundary
    crossing rate per unit length P_L by L̄ = 1 / P_L; we use the directional
    average as the operative grain-scale measure.
    """
    rate = 0.5 * (chord_rate_x + chord_rate_y)
    return 1.0 / rate if rate > 0 else np.inf


def predict_naive(delta, d_eq):
    """M0: naive law f_wrong = Δ / d_eq (clipped)."""
    return min(delta / d_eq, 1.0)


def fit_linear(xmat, y, ridge=1e-6):
    """Small ridge regression with nonneg-ish stability; returns coefficients."""
    x = np.asarray(xmat, dtype=float)
    y = np.asarray(y, dtype=float)
    gram = x.T @ x + ridge * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ y)


def predict_m1(coef, sv, h, delta):
    """M1: f_wrong = c0·S_v·h + c1·S_v·Δ."""
    return coef[0] * sv * h + coef[1] * sv * delta


def predict_m2(coef, sv, h, delta, kappa, triple, contrast):
    """M2: geometry×crystallography factorised law.

    f_wrong = c0·S_v·h + c1·S_v·κ̄·Δ² + c2·N_T·Δ² + c3·S_v·Δ
    angle   = f_wrong · E[Δθ_GB] + e_intra
    """
    fw = (coef[0] * sv * h + coef[1] * sv * kappa * delta ** 2
          + coef[2] * triple * delta ** 2 + coef[3] * sv * delta)
    return fw
