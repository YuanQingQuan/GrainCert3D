"""ONE-SHOT frozen blind-test evaluation of SymmShell3D + Pair-CRC on all 6 external specimens.

Consumes _audit/expF_freeze.json exactly as frozen (zero test-set tuning).
Evaluates on the exact 24 blind-test windows from shell_test_blind:
  - BeladiFerrite (12w, BCC, serial-EBSD) + full Beladi 12-window topology/C2 benchmark
  - AA6014_IA_interior (6w, FCC, serial-EBSD)
  - AA6014_NoIA (3w, FCC, serial-EBSD)
  - SmallIN100 (1w, FCC, serial-EBSD)
  - Al1050 (1w, FCC, LabDCT cross-modality)
  - Ti64BisQue (1w, HCP, TriBeam cross-symmetry)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conformal_cert as cc
import crystal as cr
import metrics as mx
import symm_shell_3d as s3d
from exp4_hybrid_indep import window_grid
from exp4_section_flow import sampled_c2
from exp7_frozen_4x_grain_geometry import components, contact_pairs, score_geometry, shapes
from expB_shell_dataset import crop, endpoint_reference_map
from expB_shell_test import specimen_registry
from grains import segment_grains
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation, transport_orientations
from observed import track_orientations, track_sections
from recon import known_slices
from section_flow import orientations_from_sections

OUT = Path("results/expF")
OUT.mkdir(parents=True, exist_ok=True)
RATE = 4


def reconstruct_orientations(measured, tracks, keep, lab, crystal):
    if crystal == "hexagonal":
        return transport_orientations(measured, tracks, keep, lab)
    return orientations_from_sections(measured, tracks, keep, lab)


def score_full_window(q_pred, q_true, valid, ref_lab, lab_pred, keep, common, hidden, miso_fn, crystal):
    use = common & hidden
    ang = miso_fn(q_pred[use], q_true[use])
    sym_quats = HEX_SYM_QUATS if crystal == "hexagonal" else None
    labels, _ = segment_grains(q_pred, common, threshold=5.0, min_voxels=16, sym_quats=sym_quats)
    ref_comp = components(np.where(common, ref_lab, 0), connectivity=1)
    edges = contact_pairs(ref_comp, hidden)
    sizes = shapes(ref_comp, hidden, (1.0, 1.0, 1.0))
    ref_c2 = sampled_c2(ref_lab, common, hidden)
    delta_c2 = sampled_c2(labels, common, hidden) - ref_c2
    return {
        "mean_angle_deg": float(ang.mean()),
        "p90_deg": float(np.percentile(ang, 90)),
        "strict_face_f1": float(mx.interface_face_scores(labels, ref_lab, common, hidden)["exact_f1_micro"]),
        "c2_rmse": float(np.sqrt(np.mean(delta_c2 ** 2))),
        **score_geometry(labels, ref_comp, common, hidden, (1.0, 1.0, 1.0), edges, sizes),
    }


@torch.inference_mode()
def main():
    freeze = json.loads(Path("_audit/expF_freeze.json").read_text())
    device = torch.device("cuda")
    model = s3d.SymmShell3DNet(dim=freeze["dim"], n_blocks=freeze["n_blocks"], topk=freeze["topk"]).to(device)
    model.load_state_dict(torch.load(freeze["model_ckpt"], map_location=device, weights_only=True))
    model.eval()

    swap_margin = freeze["swap_margin"]
    tau_vox = freeze["tau_vox_crc"]
    qhat_split = freeze["qhat_split"]
    tau_pair_10 = freeze["tau_pair_crc_10"]
    tau_pair_05 = freeze["tau_pair_crc_05"]

    reg = specimen_registry()
    spec_list = [
        ("BeladiFerrite", "cubic"),
        ("AA6014_IA_interior", "cubic"),
        ("AA6014_NoIA", "cubic"),
        ("SmallIN100", "cubic"),
        ("Al1050", "cubic"),
        ("Ti64BisQue", "hexagonal"),
    ]

    blind_report = {}
    all_window_pairs_10 = {}
    all_window_pairs_05 = {}
    sv_report = {}
    beladi_recon_rows = []

    for name, crystal in spec_list:
        print(f"\n[blind-test] {name} ({crystal})", flush=True)
        q, valid, ref_lab = reg[name]["loader"]()
        miso_fn = hex_disorientation if crystal == "hexagonal" else cr.misorientation_angle
        sym_quats = HEX_SYM_QUATS if crystal == "hexagonal" else None
        per_window = {}
        all_p_win, all_y_win, all_y_base = [], [], []
        all_p_novel, all_y_novel = [], []
        win_accs_b, win_accs_s, win_ang_b, win_ang_s, win_f1_b, win_f1_s = [], [], [], [], [], []

        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
            t0 = perf_counter()
            qw = crop(q, origin)
            vw = crop(valid, origin).astype(bool)
            rw = crop(ref_lab, origin)
            keep = known_slices(qw.shape[0], RATE)
            measured = qw[keep].copy()
            measured[~vw[keep]] = (1, 0, 0, 0)
            avail = vw[keep]
            tracks = track_sections(measured, avail, sym_quats=sym_quats)
            ref_map = endpoint_reference_map(tracks, rw, keep)

            recs, tracks, qg = s3d.extract_gap_tensors(
                measured, avail, keep, crystal=crystal, ref_lab=rw, ref_map=ref_map, tracks=tracks
            )

            lab_base = np.zeros(vw.shape, dtype=np.int32)
            lab_symm = np.zeros(vw.shape, dtype=np.int32)
            lab_base[keep] = tracks
            lab_symm[keep] = tracks

            p_win_list, y_win_list, y_base_list = [], [], []
            p_nov_list, y_nov_list = [], []
            pair_m_rec, pair_m_true, pair_agree, pair_p_min, pair_mlo, pair_mhi = [], [], [], [], [], []

            # For Sv interval coverage
            sv_cert_lab = np.zeros(vw.shape, dtype=np.int64)
            sv_cert_lab[keep] = tracks
            sv_ref_lab = rw.copy()
            sv_ambig = np.zeros(vw.shape, dtype=bool)
            sv_hidden = np.zeros(vw.shape, dtype=bool)

            for r in recs:
                lo, hi = r["lo"], r["hi"]
                cf = torch.from_numpy(r["cand_feats"][None]).to(device)
                gf = torch.from_numpy(r["glob_feats"][None]).to(device)
                cid = torch.from_numpy(r["cand_ids"][None]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(cf, gf, cid)[0].float().cpu().numpy()
                probs = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
                probs /= probs.sum(axis=-1, keepdims=True)
                p4 = probs[..., :4]
                k_best = np.argmax(p4, axis=-1)
                p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
                # Confidence-gated swap from bounded_flow cand0
                pred_k = np.where((p_best - p4[..., 0]) >= swap_margin, k_best, 0)
                p_chosen = np.take_along_axis(p4, pred_k[..., None], axis=-1)[..., 0]

                cand_ids = r["cand_ids"]
                sup = r["support"]
                gid_base = cand_ids[..., 0]
                gid_symm = np.take_along_axis(cand_ids, pred_k[..., None], axis=-1)[..., 0]
                lab_base[lo + 1 : hi] = np.where(sup, gid_base, 0)
                lab_symm[lo + 1 : hi] = np.where(sup, gid_symm, 0)

                vt = r["valid_tgt"]
                if vt.any():
                    tgt = r["target_cls"][vt]
                    y_win = (pred_k[vt] == tgt).astype(np.float32)
                    p_win = p_chosen[vt]
                    p_win_list.append(p_win)
                    y_win_list.append(y_win)
                    y_base_list.append(r["correct1"][vt])
                    p_nov_list.append(probs[..., 4][vt])
                    y_nov_list.append((tgt == 4).astype(np.float32))

                    cert_sl = p_chosen >= tau_vox
                    sv_cert_lab[lo + 1 : hi] = np.where(vt & cert_sl, gid_symm, 0)
                    sv_ambig[lo + 1 : hi] = vt & (~cert_sl)
                    sv_hidden[lo + 1 : hi] = vt

                pr = s3d.compute_pair_reliability(probs, pred_k, cand_ids, qg, miso_fn, sup)
                if len(pr["m_recon"]):
                    u, v = pr["u_zyx"], pr["v_zyx"]
                    zu, yu, xu = u[:, 0] + lo + 1, u[:, 1], u[:, 2]
                    zv, yv, xv = v[:, 0] + lo + 1, v[:, 1], v[:, 2]
                    ok_gt = vw[zu, yu, xu] & vw[zv, yv, xv] & (rw[zu, yu, xu] > 0) & (rw[zv, yv, xv] > 0)
                    if ok_gt.any():
                        mt = miso_fn(qw[zu[ok_gt], yu[ok_gt], xu[ok_gt]], qw[zv[ok_gt], yv[ok_gt], xv[ok_gt]])
                        pair_m_rec.append(pr["m_recon"][ok_gt])
                        pair_m_true.append(mt)
                        pair_agree.append(pr["p_grad_agree"][ok_gt])
                        pair_p_min.append(pr["p_min"][ok_gt])
                        pair_mlo.append(pr["m_min_set"][ok_gt])
                        pair_mhi.append(pr["m_max_set"][ok_gt])

            # Volume-level physical scoring
            q_base = reconstruct_orientations(measured, tracks, keep, lab_base, crystal)
            q_symm = reconstruct_orientations(measured, tracks, keep, lab_symm, crystal)
            hidden = np.ones(vw.shape, dtype=bool)
            hidden[keep] = False
            common = vw & (rw > 0) & (lab_base > 0) & (lab_symm > 0)
            use = hidden & common
            ang_b = float(miso_fn(q_base[use], qw[use]).mean())
            ang_s = float(miso_fn(q_symm[use], qw[use]).mean())

            seg_b, _ = segment_grains(q_base, common, threshold=5.0, min_voxels=16, sym_quats=sym_quats)
            seg_s, _ = segment_grains(q_symm, common, threshold=5.0, min_voxels=16, sym_quats=sym_quats)
            f1_b = float(mx.interface_face_scores(seg_b, rw, common, hidden)["exact_f1_micro"])
            f1_s = float(mx.interface_face_scores(seg_s, rw, common, hidden)["exact_f1_micro"])

            if name == "BeladiFerrite":
                full_b = score_full_window(q_base, qw, vw, rw, lab_base, keep, common, hidden, miso_fn, crystal)
                full_s = score_full_window(q_symm, qw, vw, rw, lab_symm, keep, common, hidden, miso_fn, crystal)
                beladi_recon_rows.append({"window": key, "bounded_flow": full_b, "symmshell3d": full_s})

            pw = np.concatenate(p_win_list)
            yw = np.concatenate(y_win_list)
            yb = np.concatenate(y_base_list)
            pn = np.concatenate(p_nov_list)
            yn = np.concatenate(y_nov_list)
            cert_crc = cc.evaluate_certificate(pw, yw, 1.0 - tau_vox)
            cert_split = cc.evaluate_certificate(pw, yw, qhat_split)
            m_win = {
                "auroc": float(roc_auc_score(yw, pw)),
                "brier": float(brier_score_loss(yw, pw)),
                "logloss": float(log_loss(yw, np.clip(pw, 1e-7, 1 - 1e-7))),
                "auroc_novel": float(roc_auc_score(yn, pn)) if 0 < yn.mean() < 1 else None,
                "acc_base": float(yb.mean()),
                "acc_symm": float(yw.mean()),
                "ang_base": ang_b,
                "ang_symm": ang_s,
                "strict_f1_base": f1_b,
                "strict_f1_symm": f1_s,
                "crc": cert_crc,
                "split": cert_split,
                "runtime_s": round(perf_counter() - t0, 1),
            }
            per_window[key] = m_win

            # Pair-CRC evaluation
            pair_bundle = {
                "m_recon": np.concatenate(pair_m_rec),
                "m_true": np.concatenate(pair_m_true),
                "p_agree": np.concatenate(pair_agree),
                "p_min": np.concatenate(pair_p_min),
                "m_lo": np.concatenate(pair_mlo),
                "m_hi": np.concatenate(pair_mhi),
            }
            from expF_dev_and_freeze import eval_pair_metrics
            all_window_pairs_10[key] = eval_pair_metrics(pair_bundle, tau_pair_10, tau_vox)
            all_window_pairs_05[key] = eval_pair_metrics(pair_bundle, tau_pair_05, tau_vox)

            # Sv interval coverage on hidden-hidden adjacencies
            n_pair = n_true = n_min = n_max = 0
            for ax in range(3):
                s0 = [slice(None)] * 3; s1 = [slice(None)] * 3
                s0[ax] = slice(0, -1); s1[ax] = slice(1, None)
                s0, s1 = tuple(s0), tuple(s1)
                ok_p = sv_hidden[s0] & sv_hidden[s1]
                if not ok_p.any():
                    continue
                n_pair += int(ok_p.sum())
                n_true += int((sv_ref_lab[s0][ok_p] != sv_ref_lab[s1][ok_p]).sum())
                la, lb = sv_cert_lab[s0][ok_p], sv_cert_lab[s1][ok_p]
                n_min += int(((la > 0) & (lb > 0) & (la != lb)).sum())
                n_max += int(((la != lb) | (la == 0) | (lb == 0)).sum())
            sv_t, sv_mn, sv_mx = n_true / n_pair, n_min / n_pair, n_max / n_pair
            sv_report[key] = {"sv_true": sv_t, "sv_min": sv_mn, "sv_max": sv_mx, "covered": bool(sv_mn <= sv_t <= sv_mx)}

            all_p_win.append(pw); all_y_win.append(yw); all_y_base.append(yb)
            all_p_novel.append(pn); all_y_novel.append(yn)
            win_accs_b.append(yb.mean()); win_accs_s.append(yw.mean())
            win_ang_b.append(ang_b); win_ang_s.append(ang_s)
            win_f1_b.append(f1_b); win_f1_s.append(f1_s)
            print(f"  {key}: acc {yb.mean():.4f}->{yw.mean():.4f} | ang {ang_b:.3f}->{ang_s:.3f} | "
                  f"F1 {f1_b:.3f}->{f1_s:.3f} | AUROC={m_win['auroc']:.4f} | "
                  f"CRC cov={cert_crc['coverage']:.3f}/sing={cert_crc['singleton_frac']:.3f} | "
                  f"Pair05_flag={all_window_pairs_05[key]['spurious_flagged_pair_crc']}", flush=True)

        pw_all = np.concatenate(all_p_win)
        yw_all = np.concatenate(all_y_win)
        yb_all = np.concatenate(all_y_base)
        pn_all = np.concatenate(all_p_novel)
        yn_all = np.concatenate(all_y_novel)
        blind_report[name] = {
            "pooled": {
                "crystal": crystal,
                "n_windows": len(per_window),
                "acc_base": float(yb_all.mean()),
                "acc_symm": float(yw_all.mean()),
                "ang_base": float(np.mean(win_ang_b)),
                "ang_symm": float(np.mean(win_ang_s)),
                "strict_f1_base": float(np.mean(win_f1_b)),
                "strict_f1_symm": float(np.mean(win_f1_s)),
                "auroc": float(roc_auc_score(yw_all, pw_all)),
                "auroc_novel": float(roc_auc_score(yn_all, pn_all)) if 0 < yn_all.mean() < 1 else None,
                "crc": cc.evaluate_certificate(pw_all, yw_all, 1.0 - tau_vox),
                "split": cc.evaluate_certificate(pw_all, yw_all, qhat_split),
            },
            "per_window": per_window,
        }

    # Aggregate summaries
    def agg_p(pl):
        sp_m_v = [m["spurious_flagged_vox"] for m in pl.values() if m["spurious_flagged_vox"] is not None]
        sp_m_p = [m["spurious_flagged_pair_crc"] for m in pl.values() if m["spurious_flagged_pair_crc"] is not None]
        tot_sp = sum(m["n_spurious"] for m in pl.values())
        pooled_p = sum((m["spurious_flagged_pair_crc"] or 0.0) * m["n_spurious"] for m in pl.values()) / max(tot_sp, 1)
        pooled_v = sum((m["spurious_flagged_vox"] or 0.0) * m["n_spurious"] for m in pl.values()) / max(tot_sp, 1)
        return {
            "total_spurious_pairs": int(tot_sp),
            "spurious_flagged_vox_mean": float(np.mean(sp_m_v)),
            "spurious_flagged_vox_pooled": float(pooled_v),
            "spurious_flagged_pair_crc_mean": float(np.mean(sp_m_p)),
            "spurious_flagged_pair_crc_pooled": float(pooled_p),
            "certified_pair_frac_mean": float(np.mean([m["certified_pair_frac"] for m in pl.values()])),
            "certified_pair_err_gt5_mean": float(np.mean([m["certified_pair_err_gt5"] for m in pl.values() if m["certified_pair_err_gt5"] is not None])),
            "certified_pair_gerr_mean": float(np.mean([m["certified_pair_gerr_mean"] for m in pl.values() if m["certified_pair_gerr_mean"] is not None])),
            "uncertified_pair_gerr_mean": float(np.mean([m["uncertified_pair_gerr_mean"] for m in pl.values() if m["uncertified_pair_gerr_mean"] is not None])),
            "grad_interval_coverage_mean": float(np.mean([m["grad_interval_coverage"] for m in pl.values()])),
            "grad_interval_width_mean": float(np.mean([m["grad_interval_width"] for m in pl.values()])),
        }

    beladi_summary = {}
    if beladi_recon_rows:
        for arm in ("bounded_flow", "symmshell3d"):
            keys = beladi_recon_rows[0][arm].keys()
            beladi_summary[arm] = {
                k: float(np.mean([r[arm][k] for r in beladi_recon_rows if r[arm][k] is not None]))
                for k in keys
            }

    pooled_specs = [v["pooled"] for v in blind_report.values()]
    overall = {
        "n_specimens": len(pooled_specs),
        "auroc_mean": float(np.mean([p["auroc"] for p in pooled_specs])),
        "auroc_min": float(np.min([p["auroc"] for p in pooled_specs])),
        "crc_coverage_mean": float(np.mean([p["crc"]["coverage"] for p in pooled_specs])),
        "crc_singleton_mean": float(np.mean([p["crc"]["singleton_frac"] for p in pooled_specs])),
        "split_coverage_mean": float(np.mean([p["split"]["coverage"] for p in pooled_specs])),
        "split_singleton_mean": float(np.mean([p["split"]["singleton_frac"] for p in pooled_specs])),
        "sv_interval_coverage": float(np.mean([v["covered"] for v in sv_report.values()])),
        "specimens_beating_bounded_ang": sum(p["ang_symm"] < p["ang_base"] for p in pooled_specs),
        "specimens_beating_bounded_f1": sum(p["strict_f1_symm"] > p["strict_f1_base"] for p in pooled_specs),
        "pair_crc_10": agg_p(all_window_pairs_10),
        "pair_crc_05": agg_p(all_window_pairs_05),
        "beladi_12w_benchmark": beladi_summary,
    }

    (OUT / "blind_test_full.json").write_text(json.dumps({
        "overall": overall,
        "specimens": blind_report,
        "beladi_rows": beladi_recon_rows,
        "pair_crc_10_per_window": all_window_pairs_10,
        "pair_crc_05_per_window": all_window_pairs_05,
        "sv_report": sv_report,
    }, indent=2, allow_nan=True))
    print("\n=== BLIND TEST OVERALL SUMMARY ===")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
