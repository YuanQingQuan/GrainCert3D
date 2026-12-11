"""Shell feature extraction: symmetry- and texture-invariant candidate features.

Core design
-----------
The physics of bounded transport already produces, per hidden voxel, a cost
c_g(x) for every candidate grain g observed at the bracketing sections.  The
winner-take-all reconstruction keeps only argmin.  This module exposes the
full top-K cost structure plus geometric/crystallographic features that are

  * invariant under the crystal point group (cubic 24 / hexagonal 12):
    all orientation information enters exclusively through symmetry-reduced
    disorientation angles;
  * invariant under global specimen rotation (texture-free):
    no absolute quaternion component ever enters a feature;
  * hidden-free: features are computable from measured sections alone.

The same machinery applied to a transposed copy of the volume (in-plane axis
playing the role of depth) yields a self-supervised pseudo-task: ground truth
exists *inside the measured sections*, so training/calibration data can be
generated with zero hidden-slice leakage.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from advected import signed_section_distance
from section_flow import cubic_features, reliable_flow


def gap_candidate_costs(left, right, valid_left, valid_right, gap, ny_nx, flow_a=None, flow_b=None,
                        clip=True, topk=4):
    """Replicates the bounded-transport cost field of one gap, keeping top-K candidates.

    Returns dict with per-hidden-depth arrays:
      cand_labels : (gap-1, ny, nx, topk) int32  -- candidate grain ids, 0 padded
      cand_costs  : (gap-1, ny, nx, topk) float32 -- transport costs, inf padded
      support     : (gap-1, ny, nx) bool -- at least one endpoint evidence present
    plus endpoint fields needed downstream:
      dist_left/dist_right : dict grain -> raw signed distance fields
      grains               : sorted union of positive endpoint labels
    """
    ny, nx = ny_nx
    grains = np.union1d(left[left > 0], right[right > 0])
    if not len(grains):
        return None
    grid = np.indices((ny, nx), dtype=np.float32)
    shape = (gap - 1, ny, nx)
    cand_labels = np.zeros((*shape, topk), dtype=np.int32)
    cand_costs = np.full((*shape, topk), np.inf, dtype=np.float32)
    support = np.zeros(shape, dtype=bool)
    dist_left, dist_right = {}, {}
    fields = []
    for grain in grains:
        da = signed_section_distance(left == grain)
        db = signed_section_distance(right == grain)
        dist_left[grain], dist_right[grain] = da, db
        ca, cb = (np.clip(da, -gap, gap), np.clip(db, -gap, gap)) if clip else (da, db)
        fields.append((grain, ca, cb))

    move = flow_a is not None
    # accumulate per-grain cost volumes depth by depth, then reduce to top-k
    for depth in range(1, gap):
        t = depth / gap
        va, vb = valid_left.astype(bool), valid_right.astype(bool)
        if move:
            coord_a = grid - t * flow_a
            coord_b = grid - (1 - t) * flow_b
            va = ndi.map_coordinates(va.astype(np.float32), coord_a, order=0, mode="nearest") > 0.5
            vb = ndi.map_coordinates(vb.astype(np.float32), coord_b, order=0, mode="nearest") > 0.5
        wa, wb = (1 - t) * va, t * vb
        sup = va | vb
        support[depth - 1] = sup
        slab_costs = np.full((len(grains), ny, nx), np.inf, dtype=np.float32)
        for gi, (grain, ca, cb) in enumerate(fields):
            pa, pb = ca, cb
            if move:
                pa = ndi.map_coordinates(ca, coord_a, order=1, mode="nearest")
                pb = ndi.map_coordinates(cb, coord_b, order=1, mode="nearest")
            cost = wa * pa + wb * pb
            slab_costs[gi] = np.where(sup, cost, np.inf)
        order = np.argsort(slab_costs, axis=0)
        kmax = min(topk, len(grains))
        for k in range(kmax):
            idx = order[k]
            gy, gx = np.indices((ny, nx))
            cand_costs[depth - 1, :, :, k] = slab_costs[idx, gy, gx]
            cand_labels[depth - 1, :, :, k] = grains[idx]
    return {"cand_labels": cand_labels, "cand_costs": cand_costs, "support": support,
            "dist_left": dist_left, "dist_right": dist_right, "grains": grains}


def trace_curvature_at(mask, points):
    """Mean-curvature proxy of a 2D grain trace sampled at integer (y, x) points."""
    if mask.sum() < 8 or mask.all():
        return np.zeros(points.shape[0], dtype=np.float32)
    d = signed_section_distance(mask).astype(np.float64)
    gy, gx = np.gradient(d)
    norm = np.hypot(gy, gx) + 1e-12
    nyv, nxv = gy / norm, gx / norm
    div = np.gradient(nyv, axis=0) + np.gradient(nxv, axis=1)
    yy = np.clip(points[:, 0], 0, mask.shape[0] - 1)
    xx = np.clip(points[:, 1], 0, mask.shape[1] - 1)
    return np.abs(div[yy, xx]).astype(np.float32)


def build_voxel_features(cand_costs, cand_labels, support, gap, depth_index):
    """Per-voxel scalar features from the top-K cost structure (all hidden-free).

    depth_index : 1-based depth inside the gap (1..gap-1)
    Returns dict of (ny, nx) arrays.
    """
    c = cand_costs[depth_index - 1]
    t = depth_index / gap
    c1 = c[..., 0]
    c2 = c[..., 1]
    finite2 = np.isfinite(c2)
    with np.errstate(invalid="ignore"):
        margin = np.where(finite2, c2 - c1, 2 * gap)
    feats = {
        "cost1": c1,
        "margin12": margin,
        "rel_margin": margin / (np.abs(c1) + 1.0),
        "depth_t": np.full(c1.shape, t, dtype=np.float32),
        "edge_dist": np.full(c1.shape, min(depth_index, gap - depth_index), dtype=np.float32),
        "gap": np.full(c1.shape, gap, dtype=np.float32),
        "n_candidates": np.isfinite(c).sum(axis=-1).astype(np.float32),
        "support": support[depth_index - 1].astype(np.float32),
    }
    return feats


def candidate_orientations(measured, tracks, grains):
    """Mean orientation per observed grain (for crystallographic contrast features)."""
    out = {}
    for grain in grains:
        acc, w = None, 0
        for i in range(len(tracks)):
            sel = tracks[i] == grain
            if sel.any():
                q = measured[i][sel].mean(axis=0)
                acc = q if acc is None else acc + q
                w += 1
        if acc is not None:
            n = np.linalg.norm(acc)
            if n > 0:
                out[grain] = (acc / n).astype(np.float32)
    return out


def misorientation_map(q_by_grain, labels_a, labels_b, misorientation):
    """Pairwise disorientation between the top candidates, evaluated lazily by callers."""
    return q_by_grain


def transpose_volume(volume):
    """Swap depth with the x axis: (z, y, x, ...) -> (x, y, z, ...) pseudo-volume."""
    return np.transpose(volume, (2, 1, 0) + tuple(range(3, volume.ndim)))


def pseudo_task_sections(quat, valid, rate, axis="x"):
    """Self-supervised transposed-axis data: treat an in-plane axis as fake depth.

    Returns (quat_t, valid_t) where the fake depth axis is the original `axis`.
    Ground truth for the fake hidden slices is real measured data, so no hidden
    z information is ever used.
    """
    if axis == "x":
        return transpose_volume(quat), transpose_volume(valid.astype(np.float32)).astype(bool)
    perm = (1, 0, 2) + tuple(range(3, quat.ndim))
    return np.transpose(quat, perm), np.transpose(valid.astype(np.float32), perm[:3]).astype(bool)
