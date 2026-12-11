"""Physics-based evaluation metrics for reconstructed microstructures."""
from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from scipy.stats import ks_2samp, wasserstein_distance

import crystal as cr
import stats as st


def boundary_voxels(lab: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Voxels that touch a differently labelled neighbour (6-connectivity)."""
    lab = np.asarray(lab)
    was_2d = lab.ndim == 2
    if was_2d:
        lab = lab[None, ...]
    b = np.zeros(lab.shape, bool)
    for ax in range(3):
        d = np.diff(lab, axis=ax)
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        b[tuple(sl0)] |= d != 0
        b[tuple(sl1)] |= d != 0
    if mask is not None:
        b &= mask
    if was_2d:
        return b[0]
    return b


def boundary_scores(lab_rec, lab_true, mask, tol: int = 1) -> dict:
    br = boundary_voxels(lab_rec, mask)
    bt = boundary_voxels(lab_true, mask)
    if bt.sum() == 0 or br.sum() == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_dist": float("nan"),
                "count_ratio": float("nan")}
    bt_d = ndi.binary_dilation(bt, ndi.generate_binary_structure(3, 1), iterations=tol)
    br_d = ndi.binary_dilation(br, ndi.generate_binary_structure(3, 1), iterations=tol)
    prec = float((br & bt_d).sum() / br.sum())
    rec = float((bt & br_d).sum() / bt.sum())
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    dt = ndi.distance_transform_edt(~bt)
    md = float(dt[br].mean())
    return {"precision": prec, "recall": rec, "f1": f1, "mean_dist": md,
            "count_ratio": float(br.sum() / bt.sum())}


def interface_face_scores(rec, ref, mask, hidden, spacing=None):
    """Compare intergrain face centres with matching normals on common support."""
    tol = 1 if spacing is None else min(spacing)
    result = {}
    exact, rec_count, ref_count = 0, 0, 0
    for axis, name in enumerate("zyx"):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        eligible = mask[a] & mask[b] & (hidden[a] | hidden[b])
        hit = eligible & (rec[a] != rec[b])
        target = eligible & (ref[a] != ref[b])
        p, r = int(hit.sum()), int(target.sum())
        total = p + r
        matched = int((hit & target).sum())
        exact += matched
        rec_count += p
        ref_count += r
        row = {"exact_f1": 2 * matched / total if total else None,
               "predicted_faces": p, "reference_faces": r}
        if p and r:
            p_dist = ndi.distance_transform_edt(~target, sampling=spacing)[hit]
            r_dist = ndi.distance_transform_edt(~hit, sampling=spacing)[target]
            precision, recall = float((p_dist <= tol).mean()), float((r_dist <= tol).mean())
            row.update(tolerant_f1=2 * precision * recall / (precision + recall) if precision + recall else 0,
                       symmetric_mean_distance=float((p_dist.mean() + r_dist.mean()) / 2))
        result[name] = row
    return {"axes": result, "exact_f1_micro": 2 * exact / (rec_count + ref_count) if rec_count + ref_count else None,
            "distance_unit": "um" if spacing is not None else "voxel", "tolerance": tol}


def orientation_scores(q_rec, q_true, mask, lab_true=None, boundary=None) -> dict:
    ang = cr.misorientation_angle(q_rec, q_true)
    a = ang[mask]
    out = {"mean_deg": float(a.mean()), "median_deg": float(np.median(a)),
           "p95_deg": float(np.percentile(a, 95)),
           "frac_lt5": float((a < 5).mean()), "frac_lt10": float((a < 10).mean())}
    if boundary is not None:
        out["mean_deg_boundary"] = float(ang[mask & boundary].mean()) if (mask & boundary).any() else float("nan")
        out["mean_deg_interior"] = float(ang[mask & ~boundary].mean()) if (mask & ~boundary).any() else float("nan")
    return out


def euler_mape(e_rec: np.ndarray, e_true: np.ndarray, mask: np.ndarray) -> float:
    """Component-wise MAPE of Bunge Euler angles, periodic wrap for e1 and e3."""
    diff = e_rec[..., :3] - e_true[..., :3]
    diff[..., 0] = np.mod(diff[..., 0] + 180, 360) - 180
    diff[..., 2] = np.mod(diff[..., 2] + 180, 360) - 180
    diff[..., 1] = np.clip(diff[..., 1], -90, 90)
    denom = np.array([180.0, 90.0, 90.0])
    rel = np.abs(diff) / denom
    return float(100 * rel[mask].mean())


def grain_sizes(lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = lab[mask]
    vals = vals[vals >= 0]
    if vals.size == 0:
        return np.array([])
    uniq, cnt = np.unique(vals, return_counts=True)
    return (6.0 * cnt / np.pi) ** (1.0 / 3.0)


def grain_scores(lab_rec, lab_true, mask, min_vox: int = 8) -> dict:
    d_r = grain_sizes(lab_rec, mask)
    d_t = grain_sizes(lab_true, mask)
    if d_r.size == 0 or d_t.size == 0:
        return {}
    ks = ks_2samp(d_r, d_t)
    out = {"n_rec": int(d_r.size), "n_true": int(d_t.size),
           "deq_mean_rec": float(d_r.mean()), "deq_mean_true": float(d_t.mean()),
           "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
           "wasserstein": float(wasserstein_distance(d_r, d_t))}
    # sliver-free comparison: grains of at least min_vox voxels
    vals_r = lab_rec[mask]
    vals_t = lab_true[mask]
    ur, cr_ = np.unique(vals_r[vals_r >= 0], return_counts=True)
    ut, ct_ = np.unique(vals_t[vals_t >= 0], return_counts=True)
    dr = (6 * cr_[cr_ >= min_vox] / np.pi) ** (1 / 3)
    dt = (6 * ct_[ct_ >= min_vox] / np.pi) ** (1 / 3)
    if dr.size > 1 and dt.size > 1:
        ks_big = ks_2samp(dr, dt)
        out["n_big_rec"] = int(dr.size)
        out["n_big_true"] = int(dt.size)
        out["deq_big_rec"] = float(dr.mean())
        out["deq_big_true"] = float(dt.mean())
        out["ks_big"] = float(ks_big.statistic)
    return out


def directional_sv(lab, mask, spacing=(1, 1, 1)) -> dict:
    sv = st.boundary_sv(lab, mask, list(spacing))["SV"]
    return {k: float(v) for k, v in sv.items()}


def c2_profile(lab, mask, direction="x", rmax=32, spacing=(1, 1, 1)):
    out = st.c2_directional(lab, mask, direction, rmax, list(spacing))
    return out["r"], out["c2"]


def c2_error(lab_rec, lab_true, mask, direction="x", rmax=32) -> float:
    r1, c1 = c2_profile(lab_rec, mask, direction, rmax)
    r2, c2 = c2_profile(lab_true, mask, direction, rmax)
    n = min(len(c1), len(c2))
    return float(np.sqrt(np.mean((c1[:n] - c2[:n]) ** 2)))


def aggregate(recs: dict, q_true, lab_true, mask_true, e_true) -> dict:
    """Evaluate every reconstruction in ``recs`` = {name: (quat, lab, mask)}."""
    bt = boundary_voxels(lab_true, mask_true)
    out = {}
    for name, (q, lab, m) in recs.items():
        mm = m & mask_true
        d = {"orientation": orientation_scores(q, q_true, mm, boundary=bt),
             "boundary": boundary_scores(lab, lab_true, mm),
             "grains": grain_scores(lab, lab_true, mm),
             "sv": directional_sv(lab, mm),
             "c2_x_rmse": c2_error(lab, lab_true, mm, "x"),
             "c2_y_rmse": c2_error(lab, lab_true, mm, "y"),
             "c2_z_rmse": c2_error(lab, lab_true, mm, "z")}
        e_rec = cr.matrix_to_euler(q) if hasattr(cr, "matrix_to_euler") else None
        if e_rec is not None:
            d["euler_mape_pct"] = euler_mape(e_rec, e_true, mm)
        out[name] = d
    return out
