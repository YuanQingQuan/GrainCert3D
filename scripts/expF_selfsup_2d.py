"""True Zero-3D-Data Self-Supervised SymmShell3D + Pair-CRC.

Strict Zero-3D-Data protocol:
  - Uses ONLY the 16 measured 2D z-slices (`keep = 0, 4, ..., 60, 63`) of a SINGLE
    test specimen -- ZERO hidden z pixels and ZERO external 3D training volumes.
  - Segments each 2D slice in pure 2D, transposes (16, 64, 64) -> (64, 16, 64) so
    the in-plane x-axis acts as pseudo-depth, and trains/calibrates SymmShell3DNet +
    voxel CRC + Pair-CRC solely on those 2D pseudo-gaps.
  - Transfers the self-taught model + thresholds directly to real 3D z-gaps.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conformal_cert as cc
import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import window_grid
from expB_shell_dataset import crop, endpoint_reference_map
from expB_shell_test import specimen_registry
from expF_dev_and_freeze import eval_pair_metrics, fit_pair_crc, infer_window, train_model
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation
from observed import _section_labels, track_sections
from recon import known_slices

OUT = Path("results/expF")
OUT.mkdir(parents=True, exist_ok=True)
RATE = 4
SEED = 20261204


def extract_2d_only_pseudogaps(measured: np.ndarray, avail: np.ndarray, crystal: str):
    """Build 100% 2D-only self-supervised pseudo-gaps from measured z-slices only."""
    is_hex = crystal == "hexagonal"
    sym_quats = HEX_SYM_QUATS if is_hex else None
    miso_fn = hex_disorientation if is_hex else cr.misorientation_angle

    # 2D-only segmentation of each measured slice independently (no 3D z-linking needed for GT)
    ref_2d = np.zeros(avail.shape, dtype=np.int32)
    offset = 0
    for s in range(measured.shape[0]):
        lab_s = _section_labels(measured[s], avail[s], threshold=5.0, sym_quats=sym_quats)
        ref_2d[s] = np.where(avail[s] & (lab_s > 0), lab_s + offset, 0)
        offset += int(lab_s.max())

    # Transpose (S=16, Y=64, X=64) -> (X=64, S=16, Y=64) so X is pseudo-depth
    q_t = np.transpose(measured, (2, 0, 1, 3)).copy()
    v_t = np.transpose(avail, (2, 0, 1)).copy()
    r_t = np.transpose(ref_2d, (2, 0, 1)).copy()

    keep_x = known_slices(q_t.shape[0], RATE)
    m_x = q_t[keep_x].copy()
    a_x = v_t[keep_x].copy()
    m_x[~a_x] = (1, 0, 0, 0)
    tracks_x = track_sections(m_x, a_x, sym_quats=sym_quats)
    ref_map_x = endpoint_reference_map(tracks_x, r_t, keep_x)
    recs_x, _, qg_x = s3d.extract_gap_tensors(
        m_x, a_x, keep_x, crystal=crystal, ref_lab=r_t, ref_map=ref_map_x, tracks=tracks_x
    )
    return recs_x, q_t, v_t, r_t, keep_x, qg_x, miso_fn


def run_one_specimen(name: str, crystal: str, q, valid, ref_lab, max_windows: int = 2, epochs: int = 8):
    is_hex = crystal == "hexagonal"
    sym_quats = HEX_SYM_QUATS if is_hex else None
    miso_fn = hex_disorientation if is_hex else cr.misorientation_angle
    device = torch.device("cuda")

    results = {}
    done = 0
    for origin in window_grid(valid.shape):
        if done >= max_windows or crop(valid, origin).mean() < 0.8:
            continue
        key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
        t0 = perf_counter()
        qw = crop(q, origin)
        vw = crop(valid, origin).astype(bool)
        rw = crop(ref_lab, origin)
        keep = known_slices(qw.shape[0], RATE)
        measured = qw[keep].copy()
        avail = vw[keep].copy()
        measured[~avail] = (1, 0, 0, 0)

        # 1. Extract 2D-only pseudo-gaps (ZERO hidden z pixels!)
        recs_x, q_t, v_t, r_t, keep_x, qg_x, _ = extract_2d_only_pseudogaps(measured, avail, crystal)
        # Augment both x-axis and y-axis 2D-only pseudo-gaps for richer self-supervision
        q_m2 = np.transpose(measured, (1, 0, 2, 3)).copy()
        v_m2 = np.transpose(avail, (1, 0, 2)).copy()
        # Run same along y-axis as pseudo-depth
        ref_2d_y = np.zeros(avail.shape, dtype=np.int32)
        off = 0
        for s in range(measured.shape[0]):
            ls = _section_labels(measured[s], avail[s], threshold=5.0, sym_quats=sym_quats)
            ref_2d_y[s] = np.where(avail[s] & (ls > 0), ls + off, 0)
            off += int(ls.max())
        r_m2 = np.transpose(ref_2d_y, (1, 0, 2)).copy()
        keep_y = known_slices(q_m2.shape[0], RATE)
        m_y, a_y = q_m2[keep_y].copy(), v_m2[keep_y].copy()
        m_y[~a_y] = (1, 0, 0, 0)
        tracks_y = track_sections(m_y, a_y, sym_quats=sym_quats)
        recs_y, _, _ = s3d.extract_gap_tensors(
            m_y, a_y, keep_y, crystal=crystal, ref_lab=r_m2,
            ref_map=endpoint_reference_map(tracks_y, r_m2, keep_y), tracks=tracks_y
        )

        # Train self-supervised model solely on 2D measured slices
        model = train_model(recs_x + recs_y, epochs=epochs, batch_size=2, lr=1.5e-3, seed=SEED)

        # 2. Calibrate CRC + Pair-CRC thresholds solely on the 2D pseudo-gaps
        lgs_x = infer_window(model, recs_x, device)
        p_cal, y_cal = [], []
        pair_cal = {"m_recon": [], "m_true": [], "p_agree": [], "p_min": [], "m_lo": [], "m_hi": []}
        for r, lg in zip(recs_x, lgs_x):
            probs = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            pred_k = np.argmax(probs[..., :4], axis=-1)
            vt = r["valid_tgt"]
            if vt.any():
                p_win = np.take_along_axis(probs[..., :4], pred_k[..., None], axis=-1)[..., 0][vt]
                y_win = (pred_k[vt] == r["target_cls"][vt]).astype(np.float32)
                p_cal.append(p_win)
                y_cal.append(y_win)
            pr = s3d.compute_pair_reliability(probs, pred_k, r["cand_ids"], qg_x, miso_fn, r["support"])
            if len(pr["m_recon"]):
                lo_x = r["lo"]
                u, v = pr["u_zyx"], pr["v_zyx"]
                zu, yu, xu = u[:, 0] + lo_x + 1, u[:, 1], u[:, 2]
                zv, yv, xv = v[:, 0] + lo_x + 1, v[:, 1], v[:, 2]
                ok = v_t[zu, yu, xu] & v_t[zv, yv, xv] & (r_t[zu, yu, xu] > 0) & (r_t[zv, yv, xv] > 0)
                if ok.any():
                    mt = miso_fn(q_t[zu[ok], yu[ok], xu[ok]], q_t[zv[ok], yv[ok], xv[ok]])
                    pair_cal["m_recon"].append(pr["m_recon"][ok])
                    pair_cal["m_true"].append(mt)
                    pair_cal["p_agree"].append(pr["p_grad_agree"][ok])
                    pair_cal["p_min"].append(pr["p_min"][ok])
                    pair_cal["m_lo"].append(pr["m_min_set"][ok])
                    pair_cal["m_hi"].append(pr["m_max_set"][ok])

        p_cal_arr = np.concatenate(p_cal)
        y_cal_arr = np.concatenate(y_cal)
        tau_self = cc.risk_controlled_threshold(p_cal_arr, y_cal_arr, 0.10)
        tau_pair_self_05 = fit_pair_crc([{k: np.concatenate(v) for k, v in pair_cal.items()}], alpha=0.05)

        # 3. Apply directly to REAL 3D hidden z-gaps
        tracks_z = track_sections(measured, avail, sym_quats=sym_quats)
        ref_map_z = endpoint_reference_map(tracks_z, rw, keep)
        recs_z, _, qg_z = s3d.extract_gap_tensors(
            measured, avail, keep, crystal=crystal, ref_lab=rw, ref_map=ref_map_z, tracks=tracks_z
        )
        lgs_z = infer_window(model, recs_z, device)
        pz_list, yz_list, yb_list = [], [], []
        pair_z = {"m_recon": [], "m_true": [], "p_agree": [], "p_min": [], "m_lo": [], "m_hi": []}
        for r, lg in zip(recs_z, lgs_z):
            probs = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
            probs /= probs.sum(axis=-1, keepdims=True)
            pred_k = np.argmax(probs[..., :4], axis=-1)
            vt = r["valid_tgt"]
            if vt.any():
                pw = np.take_along_axis(probs[..., :4], pred_k[..., None], axis=-1)[..., 0][vt]
                yw = (pred_k[vt] == r["target_cls"][vt]).astype(np.float32)
                pz_list.append(pw)
                yz_list.append(yw)
                yb_list.append(r["correct1"][vt])
            pr = s3d.compute_pair_reliability(probs, pred_k, r["cand_ids"], qg_z, miso_fn, r["support"])
            if len(pr["m_recon"]):
                lo_z = r["lo"]
                u, v = pr["u_zyx"], pr["v_zyx"]
                zu, yu, xu = u[:, 0] + lo_z + 1, u[:, 1], u[:, 2]
                zv, yv, xv = v[:, 0] + lo_z + 1, v[:, 1], v[:, 2]
                ok = vw[zu, yu, xu] & vw[zv, yv, xv] & (rw[zu, yu, xu] > 0) & (rw[zv, yv, xv] > 0)
                if ok.any():
                    mt = miso_fn(qw[zu[ok], yu[ok], xu[ok]], qw[zv[ok], yv[ok], xv[ok]])
                    pair_z["m_recon"].append(pr["m_recon"][ok])
                    pair_z["m_true"].append(mt)
                    pair_z["p_agree"].append(pr["p_grad_agree"][ok])
                    pair_z["p_min"].append(pr["p_min"][ok])
                    pair_z["m_lo"].append(pr["m_min_set"][ok])
                    pair_z["m_hi"].append(pr["m_max_set"][ok])

        pz = np.concatenate(pz_list)
        yz = np.concatenate(yz_list)
        yb = np.concatenate(yb_list)
        cert = cc.evaluate_certificate(pz, yz, 1.0 - tau_self)
        pm = eval_pair_metrics({k: np.concatenate(v) for k, v in pair_z.items()}, tau_pair_self_05, tau_self)
        results[key] = {
            "crystal": crystal,
            "tau_self": float(tau_self),
            "tau_pair_self_05": tau_pair_self_05,
            "acc_base": float(yb.mean()),
            "acc_selfsup": float(yz.mean()),
            "auroc": float(roc_auc_score(yz, pz)),
            "coverage": cert["coverage"],
            "singleton_frac": cert["singleton_frac"],
            "spurious_flagged_pair_crc_05": pm["spurious_flagged_pair_crc"],
            "grad_interval_coverage": pm["grad_interval_coverage"],
            "runtime_s": round(perf_counter() - t0, 1),
        }
        print(f"  [2D-zero3D] {key}: acc {yb.mean():.4f}->{yz.mean():.4f} | AUROC={results[key]['auroc']:.4f} | "
              f"cov={cert['coverage']:.3f}/sing={cert['singleton_frac']:.3f} | "
              f"Pair05_flag={pm['spurious_flagged_pair_crc']}", flush=True)
        done += 1
    return results


def main():
    reg = specimen_registry()
    targets = [
        ("BeladiFerrite", "cubic", 2),
        ("SmallIN100", "cubic", 1),
        ("AA6014_IA_interior", "cubic", 1),
        ("Al1050", "cubic", 1),
        ("Ti64BisQue", "hexagonal", 1),
    ]
    all_res = {}
    for name, crystal, nw in targets:
        print(f"\n=== Pure-2D Zero-3D-Data Self-Supervision: {name} ===", flush=True)
        q, valid, ref = reg[name]["loader"]()
        all_res.update(run_one_specimen(name, crystal, q, valid, ref, max_windows=nw, epochs=8))
    (OUT / "selfsup_2d_zero3d.json").write_text(json.dumps(all_res, indent=2))
    print("\nSaved results/expF/selfsup_2d_zero3d.json")


if __name__ == "__main__":
    main()
