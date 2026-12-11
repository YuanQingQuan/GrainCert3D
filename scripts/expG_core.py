"""Shared per-window outputs of the frozen SymmShell3D model for the SA-CRC experiments.

The dev calibration (results/expG/oof_dev) and the blind evaluation go through the SAME functions, with the
deployed decision rule of the frozen protocol (confidence-gated swap, margin 0.40).  Per window:
  pairs : in-plane neighbour pairs of hidden slices, with predicted / true misorientation and the model's
          pair-level scores;  strata B (m_recon >= 5 deg, predicted boundary) / I (interior)
  voxels: hidden voxels with reference support; p_chosen / wrong under the gated rule
  stats : label-free numbers from the MEASURED sections only -- boundary-pair density D and the
          same-grain / different-grain neighbour misorientation distributions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import symm_shell_3d as s3d
from expB_shell_dataset import crop
from exp4_observed import track_sections
from observed import track_orientations
from recon import known_slices

RATE, GATE, TOL = 4, 0.40, 5.0
PAIR_FIELDS = ("m_true", "m_recon", "p_agree", "p_both", "p_min", "p_novel_any", "same_grain", "m_lo", "m_hi")


def window_context(q, valid, ref_lab, origin, sym_quats=None):
    qw, vw, rw = crop(q, origin), crop(valid, origin).astype(bool), crop(ref_lab, origin)
    keep = known_slices(qw.shape[0], RATE)
    measured = qw[keep].copy()
    measured[~vw[keep]] = (1.0, 0.0, 0.0, 0.0)
    tracks = track_sections(measured, vw[keep], sym_quats=sym_quats)
    return qw, vw, rw, keep, measured, tracks


def grain_orientations(measured, tracks, sym_quats=None):
    table = track_orientations(measured, tracks, sym_quats=sym_quats)
    return {int(g): table[int(g)].astype(np.float32) for g in np.unique(tracks[tracks > 0])}


def measured_stats(qw, vw, rw, keep, miso_fn):
    """Label-free: neighbour misorientation on the measured sections, split by same / different grain."""
    same, bnd = [], []
    for k in keep:
        ok = vw[k] & (rw[k] > 0)
        for ax in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax], b[ax] = slice(0, -1), slice(1, None)
            m = ok[tuple(a)] & ok[tuple(b)]
            ang = miso_fn(qw[k][tuple(a)][m], qw[k][tuple(b)][m]).astype(np.float32)
            diff = rw[k][tuple(a)][m] != rw[k][tuple(b)][m]
            same.append(ang[~diff])
            bnd.append(ang[diff])
    same, bnd = np.concatenate(same), np.concatenate(bnd)
    return {"m_same": same, "m_bnd": bnd, "density": float(len(bnd) / max(len(bnd) + len(same), 1))}


def adjacency_counts(tracks: np.ndarray) -> tuple[dict, list[dict]]:
    """Label-free: how often two tracks touch in-plane in the measured sections -- total and per section."""
    per_sec = []
    for t in tracks:
        cnt = {}
        for ax in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax], b[ax] = slice(0, -1), slice(1, None)
            x, y = t[tuple(a)].ravel(), t[tuple(b)].ravel()
            m = (x != y) & (x > 0) & (y > 0)
            lo_, hi_ = np.minimum(x[m], y[m]), np.maximum(x[m], y[m])
            keys, counts = np.unique(np.stack([lo_, hi_], axis=1), axis=0, return_counts=True)
            for p, c in zip(keys, counts):                       # both in-plane directions add up
                cnt[(int(p[0]), int(p[1]))] = cnt.get((int(p[0]), int(p[1])), 0) + int(c)
        per_sec.append(cnt)
    total = {}
    for cnt in per_sec:
        for k, c in cnt.items():
            total[k] = total.get(k, 0) + c
    return total, per_sec


def boundary_tolerance_error(zu, yu, xu, ax, m_recon, qw, vw, miso_fn, tol: float = TOL) -> np.ndarray:
    """Scoring only (uses the hidden truth).  Per predicted-boundary pair (u, v) at hidden slice zu: False iff some
    in-plane adjacent TRUE pair (a, b) -- a in the 3x3 neighbourhood of u, b in the 3x3 neighbourhood of v, both
    valid -- has a misorientation within `tol` of m_recon, i.e. the reconstructed boundary exists within one voxel
    of where it was predicted.  With sections 4x apart the voxel-exact position of a boundary in a hidden slice is
    not identifiable (results/expJ/dev_truth_stability.txt); this keeps false boundaries inside grains as errors."""
    zu, yu, xu, ax = (np.asarray(a) for a in (zu, yu, xu, ax))
    n, (ny, nx) = len(zu), qw.shape[1:3]
    yv, xv = yu + (1 - ax), xu + ax
    offs = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    hit = np.zeros(n, bool)
    for a in (0, 1):                                   # pair along +y (a = 0) or +x (a = 1): the admissible (o1, o2) differ
        sel = np.flatnonzero(ax == a)
        if not len(sel):
            continue
        qu, qv, vu, vv = {}, {}, {}, {}
        for o in offs:
            yy, xx = np.clip(yu[sel] + o[0], 0, ny - 1), np.clip(xu[sel] + o[1], 0, nx - 1)
            inb = (yu[sel] + o[0] >= 0) & (yu[sel] + o[0] < ny) & (xu[sel] + o[1] >= 0) & (xu[sel] + o[1] < nx)
            qu[o], vu[o] = qw[zu[sel], yy, xx], vw[zu[sel], yy, xx] & inb
            yy, xx = np.clip(yv[sel] + o[0], 0, ny - 1), np.clip(xv[sel] + o[1], 0, nx - 1)
            inb = (yv[sel] + o[0] >= 0) & (yv[sel] + o[0] < ny) & (xv[sel] + o[1] >= 0) & (xv[sel] + o[1] < nx)
            qv[o], vv[o] = qw[zu[sel], yy, xx], vw[zu[sel], yy, xx] & inb
        mr = np.asarray(m_recon, np.float64)[sel]
        h = np.zeros(len(sel), bool)
        for o1 in offs:
            for o2 in offs:
                d = (o1[0] - o2[0] - (1 - a), o1[1] - o2[1] - a)      # a-to-b offset (b = v + o2, a = u + o1)
                if abs(d[0]) + abs(d[1]) != 1:
                    continue
                ok = vu[o1] & vv[o2]
                if ok.any():
                    h[ok] |= np.abs(miso_fn(qu[o1][ok], qv[o2][ok]) - mr[ok]) <= tol
        hit[sel] = h
    return ~hit


def _win(n: int, d: int) -> tuple[slice, slice]:
    """Row / column windows comparing a[i] with its neighbour a[i + d]."""
    return slice(max(0, -d), n - max(0, d)), slice(max(0, d), n - max(0, -d))


def window_outputs(recs: list[dict], probs_all: list[np.ndarray], qg: dict, miso_fn, qw, vw, rw,
                   columns: dict | None = None) -> tuple[dict, dict]:
    """columns = {"tracks", "measured", "keep"} (the measured-section track ids, orientations and slice mask of the
    same window) adds label-free column / adjacency features of every predicted-boundary pair (expJ):
      gA, gB           predicted track ids at u and v;  zu  window slice of the pair;  ax  0 = +y, 1 = +x
      tb_*, ta_*       track ids in the same in-plane column on the measured slices below / above the gap
      d_b_*, d_a_*     misorientation (deg) between the predicted grain's orientation and the measured orientation
                       in that column (invalid measured voxels: track id 0)
      adj_all, adj_lo, adj_hi   number of in-plane contacts of the two tracks: all measured sections / the two
                       bracketing sections
    columns["ref_map"] (track id -> reference grain label, from the measured sections) additionally adds SCORING-ONLY
    voxel fields: tol_err (strictly wrong and the predicted grain occupies neither the voxel nor an in-plane
    neighbour), tol_err3 (same with the 26 neighbours, i.e. one slice above / below included), shell (a true in-plane
    neighbour has another grain), pred_ref, true_ref, zu.
    """
    pair = {n: [] for n in PAIR_FIELDS}
    vox = {n: [] for n in ("p_chosen", "wrong", "swapped", "p0", "p_win")}
    scoring = columns.get("ref_map") if columns is not None else None
    if scoring is not None:
        for n in ("tol_err", "tol_err3", "shell", "pred_ref", "true_ref", "zu"):
            vox[n] = []
    new = ("gA", "gB", "zu", "yu", "xu", "ax", "lo", "hi", "tb_u", "ta_u", "tb_v", "ta_v", "d_b_u", "d_a_u", "d_b_v", "d_a_v", "adj_all", "adj_lo", "adj_hi")
    if columns is not None:
        keep, tracks, measured = columns["keep"], columns["tracks"], columns["measured"]
        sec = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)   # window z of measured sections
        nz = qw.shape[0]
        tw = np.zeros((nz,) + qw.shape[1:3], np.int32)
        tw[sec] = tracks
        qm = np.zeros(qw.shape, np.float32)
        qm[sec] = measured
        pos = {int(z): i for i, z in enumerate(sec)}
        adj_total, adj_per = adjacency_counts(tracks)
        gmax = max([int(max(c["cand_ids"].max(), 0)) for c in recs] + [max(qg) if qg else 0])
        qtab = np.zeros((gmax + 1, 4), np.float32)
        qtab[:, 0] = 1.0
        for g, q in qg.items():
            if 0 <= int(g) <= gmax:
                qtab[int(g)] = q
        rtab = np.zeros(gmax + 1, np.int64)              # track id -> reference grain label (0 if unmapped)
        if scoring is not None:
            for g, lab in scoring.items():
                if 0 <= int(g) <= gmax:
                    rtab[int(g)] = int(lab)
        for n in new:
            pair[n] = []
    for r, probs in zip(recs, probs_all):
        lo, hi = r["lo"], r["hi"]
        p4 = probs[..., :4]
        k_best = np.argmax(p4, axis=-1)
        p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
        swapped = (p_best - p4[..., 0]) >= GATE
        pred_k = np.where(swapped, k_best, 0)
        pr = s3d.compute_pair_reliability(probs, pred_k, r["cand_ids"], qg, miso_fn, r["support"])
        if len(pr["m_recon"]):
            u, v = pr["u_zyx"], pr["v_zyx"]
            zu, yu, xu = u[:, 0] + lo + 1, u[:, 1], u[:, 2]
            zv, yv, xv = v[:, 0] + lo + 1, v[:, 1], v[:, 2]
            ok = vw[zu, yu, xu] & vw[zv, yv, xv] & (rw[zu, yu, xu] > 0) & (rw[zv, yv, xv] > 0)
            if ok.any():
                pair["m_true"].append(miso_fn(qw[zu[ok], yu[ok], xu[ok]], qw[zv[ok], yv[ok], xv[ok]]).astype(np.float32))
                src = {"p_agree": "p_grad_agree", "m_lo": "m_min_set", "m_hi": "m_max_set"}
                for n in PAIR_FIELDS[1:]:
                    pair[n].append(np.asarray(pr[src.get(n, n)])[ok])
                if columns is not None:
                    pred_gid = np.take_along_axis(r["cand_ids"], pred_k[..., None], axis=-1)[..., 0]
                    du, dv = u[:, 0], v[:, 0]
                    gA, gB = pred_gid[du, yu, xu], pred_gid[dv, yv, xv]
                    qa, qb = qtab[gA], qtab[gB]
                    tb_u, ta_u, tb_v, ta_v = tw[lo, yu, xu], tw[hi, yu, xu], tw[lo, yv, xv], tw[hi, yv, xv]
                    key = [(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in zip(gA, gB)]
                    get = lambda d, default: np.array([d.get(k, default) for k in key], np.int32)
                    vals = {"gA": gA.astype(np.int32), "gB": gB.astype(np.int32), "zu": zu.astype(np.int16),
                            "yu": yu.astype(np.int16), "xu": xu.astype(np.int16),      # in-plane position of u (v = u + the pair offset)
                            "ax": (yv == yu).astype(np.int8),      # 0 = pair along +y, 1 = along +x
                            "lo": np.full(len(u), lo, np.int16), "hi": np.full(len(u), hi, np.int16),
                            "tb_u": tb_u, "ta_u": ta_u, "tb_v": tb_v, "ta_v": ta_v,
                            "d_b_u": miso_fn(qa, qm[lo, yu, xu]).astype(np.float32), "d_a_u": miso_fn(qa, qm[hi, yu, xu]).astype(np.float32),
                            "d_b_v": miso_fn(qb, qm[lo, yv, xv]).astype(np.float32), "d_a_v": miso_fn(qb, qm[hi, yv, xv]).astype(np.float32),
                            "adj_all": get(adj_total, 0), "adj_lo": get(adj_per[pos[lo]], 0), "adj_hi": get(adj_per[pos[hi]], 0)}
                    for n in new:
                        pair[n].append(vals[n][ok])
        vt = r["valid_tgt"]
        if vt.any():
            vox["p_chosen"].append(np.where(swapped, p_best, p4[..., 0])[vt])
            vox["p0"].append(p4[..., 0][vt])
            vox["p_win"].append(p_best[vt])
            wrong = np.where(swapped, pred_k != r["target_cls"], r["correct1"] < 0.5)
            vox["wrong"].append(wrong[vt].astype(np.int8))
            vox["swapped"].append(swapped[vt])
            if scoring is not None and "ref_slice" in r:
                # scoring only (uses the hidden reference labels): tolerance-aware voxel error and a shell flag.
                # A strictly wrong voxel stays an error only if its predicted grain occupies neither the voxel
                # itself nor any in-plane neighbour of the same hidden slice (amendment 6).
                pred_gid = np.take_along_axis(r["cand_ids"], pred_k[..., None], axis=-1)[..., 0]
                pred_ref = rtab[pred_gid]
                ref_sl = r["ref_slice"]
                own = (pred_ref > 0) & (pred_ref == ref_sl)
                near = np.zeros_like(own)
                ny, nx = ref_sl.shape[1:]
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        yd, ys = _win(ny, dy)
                        xd, xs = _win(nx, dx)
                        near[:, yd, xd] |= ref_sl[:, ys, xs] == pred_ref[:, yd, xd]
                shell = np.zeros_like(own)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yd, ys = _win(ny, dy)
                    xd, xs = _win(nx, dx)
                    a, b = ref_sl[:, yd, xd], ref_sl[:, ys, xs]
                    both = (a > 0) & (b > 0)
                    shell[:, yd, xd] |= both & (a != b)
                    shell[:, ys, xs] |= both & (a != b)
                # three-dimensional +-1 voxel: additionally the same column and its 8 neighbours one hidden slice
                # above and below (the measured slices at the gap ends are the truth there)
                near3 = near.copy()
                ref_ext = rw[lo:hi + 1]
                for dz in (-1, 1):
                    src = ref_ext[1 + dz:1 + dz + ref_sl.shape[0]]
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            yd, ys = _win(ny, dy)
                            xd, xs = _win(nx, dx)
                            near3[:, yd, xd] |= src[:, ys, xs] == pred_ref[:, yd, xd]
                vox["tol_err"].append((wrong & ~(own | (near & (pred_ref > 0))))[vt].astype(np.int8))
                vox["tol_err3"].append((wrong & ~(own | (near3 & (pred_ref > 0))))[vt].astype(np.int8))
                vox["shell"].append(shell[vt].astype(np.int8))
                vox["pred_ref"].append(pred_ref[vt].astype(np.int32))
                vox["true_ref"].append(ref_sl[vt].astype(np.int32))
                vox["zu"].append((np.indices(ref_sl.shape)[0] + lo + 1)[vt].astype(np.int16))
    pair = {n: np.concatenate(v) if v else np.zeros(0, np.float32) for n, v in pair.items()}
    vox = {n: np.concatenate(v) if v else np.zeros(0, np.float32) for n, v in vox.items()}
    pair["err"] = (np.abs(pair["m_recon"] - pair["m_true"]) > TOL).astype(np.int8)
    pair["bnd"] = pair["m_recon"] >= TOL
    pair["spur"] = (pair["m_recon"] >= 10.0) & (pair["m_true"] < TOL)
    return pair, vox
