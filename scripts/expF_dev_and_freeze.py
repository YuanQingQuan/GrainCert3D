"""ExpF Dev: Extract 4-slice candidate tensors, run DEV LOSO CV for SymmShell3DNet + Pair-CRC, and freeze.

Strict protocol:
  - Uses ONLY dev specimens (PureIron, E309L, NIST_IN718).
  - Supports --extract-only, --loso-one <mat>, or full LOSO + freeze.
  - Compares reconstruction accuracy, angular error, strict face F1, AUROC,
    voxel CRC, and Boundary-Stratified Pair-CRC against bounded_flow & ShellCert v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conformal_cert as cc
import crystal as cr
import metrics as mx
import shell_model as sm
import symm_shell_3d as s3d
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import track_sections
from expB_shell_dataset import crop, endpoint_reference_map
from grains import segment_grains
from observed import track_orientations
from recon import known_slices
from section_flow import orientations_from_sections

DEV = ("PureIron", "E309L", "NIST_IN718")
CACHE = Path("data/processed/symmshell_dev")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path("results/expF")
OUT.mkdir(parents=True, exist_ok=True)
RATE = 4
SEED = 20261204


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_dev_cache():
    meta = {}
    for mat in DEV:
        q, valid, ref_lab = load_volume(mat)
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            key = f"{mat}_w{origin[0]}_{origin[1]}_{origin[2]}"
            fpath = CACHE / f"{key}.npz"
            meta[key] = {"material": mat, "origin": list(origin), "file": str(fpath)}
            if fpath.exists():
                continue
            t0 = perf_counter()
            qw = crop(q, origin)
            vw = crop(valid, origin).astype(bool)
            rw = crop(ref_lab, origin)
            keep = known_slices(qw.shape[0], RATE)
            measured = qw[keep]
            avail = vw[keep]
            tracks = track_sections(measured, avail)
            ref_map = endpoint_reference_map(tracks, rw, keep)
            recs, tracks, qg = s3d.extract_gap_tensors(
                measured, avail, keep, crystal="cubic", ref_lab=rw, ref_map=ref_map, tracks=tracks
            )
            # Pack into arrays by gap
            np.savez_compressed(
                fpath,
                n_gaps=len(recs),
                keep=keep,
                qg_keys=np.array(sorted(qg.keys()), dtype=np.int32),
                qg_vals=np.stack([qg[k] for k in sorted(qg.keys())]) if qg else np.zeros((0, 4), np.float32),
                **{f"g{i}_{k}": v for i, r in enumerate(recs) for k, v in r.items() if isinstance(v, np.ndarray)},
                gap_los=np.array([r["lo"] for r in recs], dtype=np.int32),
                gap_his=np.array([r["hi"] for r in recs], dtype=np.int32),
            )
            print(f"[extract] {key}: {len(recs)} gaps in {perf_counter()-t0:.1f}s", flush=True)
    (CACHE / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_cached_window(fpath: Path) -> tuple[list[dict], np.ndarray, dict[int, np.ndarray]]:
    with np.load(fpath) as z:
        n_gaps = int(z["n_gaps"])
        keep = z["keep"]
        qg = {int(k): v for k, v in zip(z["qg_keys"], z["qg_vals"])}
        los = z["gap_los"]
        his = z["gap_his"]
        recs = []
        fields = ("cand_feats", "glob_feats", "cand_ids", "cand_miso", "support", "target_cls", "valid_tgt", "correct1", "ref_slice")
        for i in range(n_gaps):
            r = {"lo": int(los[i]), "hi": int(his[i])}
            for f in fields:
                k = f"g{i}_{f}"
                if k in z.files:
                    r[f] = z[k]
            recs.append(r)
    return recs, keep, qg


def augment_d4(cf, gf, cid, tgt, vt, k_rot, flip):
    """Exact D4 spatial symmetry augmentation on (H, W) dimensions."""
    # shapes: cf (B, D, H, W, K, C), gf (B, D, H, W, Cg), cid (B, D, H, W, K), tgt/vt (B, D, H, W)
    if k_rot:
        cf = torch.rot90(cf, k_rot, dims=(2, 3))
        gf = torch.rot90(gf, k_rot, dims=(2, 3))
        cid = torch.rot90(cid, k_rot, dims=(2, 3))
        tgt = torch.rot90(tgt, k_rot, dims=(2, 3))
        vt = torch.rot90(vt, k_rot, dims=(2, 3))
    if flip:
        cf = torch.flip(cf, dims=(3,))
        gf = torch.flip(gf, dims=(3,))
        cid = torch.flip(cid, dims=(3,))
        tgt = torch.flip(tgt, dims=(3,))
        vt = torch.flip(vt, dims=(3,))
    return cf.contiguous(), gf.contiguous(), cid.contiguous(), tgt.contiguous(), vt.contiguous()


def train_model(train_recs: list[dict], epochs: int = 16, batch_size: int = 2, lr: float = 1.5e-3, seed: int = SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda")
    model = s3d.SymmShell3DNet(dim=48, n_blocks=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Group gaps by depth D so all items in a batch share D
    by_d: dict[int, list[dict]] = {}
    for r in train_recs:
        if r["valid_tgt"].any():
            by_d.setdefault(r["cand_feats"].shape[0], []).append(r)

    batches = []
    for d, items in by_d.items():
        # Pre-upload to pinned/GPU tensors? Keep on CPU float32 and move per batch (only ~200MB total)
        batches.append((d, items))

    total_steps = epochs * sum((len(items) + batch_size - 1) // batch_size for _, items in batches)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    t0 = perf_counter()
    for ep in range(epochs):
        step_items = []
        for d, items in batches:
            perm = rng.permutation(len(items))
            for start in range(0, len(perm), batch_size):
                step_items.append([items[idx] for idx in perm[start : start + batch_size]])
        rng.shuffle(step_items)
        ep_loss = 0.0
        ep_n = 0
        for grp in step_items:
            cf = torch.from_numpy(np.stack([g["cand_feats"] for g in grp])).to(device)
            gf = torch.from_numpy(np.stack([g["glob_feats"] for g in grp])).to(device)
            cid = torch.from_numpy(np.stack([g["cand_ids"] for g in grp])).to(device)
            tgt = torch.from_numpy(np.stack([g["target_cls"] for g in grp])).to(device)
            vt = torch.from_numpy(np.stack([g["valid_tgt"] for g in grp])).to(device)
            cf, gf, cid, tgt, vt = augment_d4(cf, gf, cid, tgt, vt, int(rng.integers(4)), bool(rng.integers(2)))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(cf, gf, cid)
                loss = F.cross_entropy(logits[vt], tgt[vt])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            n_v = int(vt.sum().item())
            ep_loss += float(loss.detach()) * n_v
            ep_n += n_v
        if (ep + 1) % 4 == 0 or ep == 0:
            print(f"  [ep {ep+1:02d}/{epochs}] loss={ep_loss/max(ep_n,1):.4f} ({perf_counter()-t0:.1f}s)", flush=True)
    return model


@torch.inference_mode()
def infer_window(model, recs: list[dict], device) -> list[np.ndarray]:
    model.eval()
    logits_list = []
    for r in recs:
        cf = torch.from_numpy(r["cand_feats"][None]).to(device)
        gf = torch.from_numpy(r["glob_feats"][None]).to(device)
        cid = torch.from_numpy(r["cand_ids"][None]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(cf, gf, cid)[0].float().cpu().numpy()
        logits_list.append(lg)
    return logits_list


def eval_window_reconstruction(mat: str, origin: tuple[int, int, int], recs: list[dict], logits_list: list[np.ndarray],
                               keep: np.ndarray, temp: float = 1.0, miso_fn=None):
    """Evaluate reconstruction + voxel uncertainty + Pair-CRC stats on one window."""
    if miso_fn is None:
        miso_fn = cr.misorientation_angle
    q, valid, ref_lab = load_volume(mat)
    qw = crop(q, origin)
    vw = crop(valid, origin).astype(bool)
    rw = crop(ref_lab, origin)
    measured = qw[keep].copy()
    measured[~vw[keep]] = (1, 0, 0, 0)
    tracks = track_sections(measured, vw[keep])
    qg_arr = track_orientations(measured, tracks)
    qg = {int(g): qg_arr[int(g)].astype(np.float32) for g in np.unique(tracks[tracks > 0])}

    lab_base = np.zeros(vw.shape, dtype=np.int32)
    lab_symm = np.zeros(vw.shape, dtype=np.int32)
    lab_base[keep] = tracks
    lab_symm[keep] = tracks

    all_p_win, all_y_win, all_y_c1 = [], [], []
    all_p_c1 = []
    pair_m_rec, pair_m_true, pair_agree, pair_p_both, pair_p_min, pair_same = [], [], [], [], [], []
    pair_m_lo, pair_m_hi = [], []
    probs_list = []

    for r, lg in zip(recs, logits_list):
        lo, hi = r["lo"], r["hi"]
        probs = np.exp((lg / temp) - np.max(lg / temp, axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        probs_list.append(probs)
        # Winner among top-4 candidates (exclude novel class 4 for label assignment)
        pred_k = np.argmax(probs[..., :4], axis=-1)
        cand_ids = r["cand_ids"]
        sup = r["support"]
        gid_symm = np.take_along_axis(cand_ids, pred_k[..., None], axis=-1)[..., 0]
        gid_base = cand_ids[..., 0]
        lab_base[lo + 1 : hi] = np.where(sup, gid_base, 0)
        lab_symm[lo + 1 : hi] = np.where(sup, gid_symm, 0)

        vt = r["valid_tgt"]
        if vt.any():
            tgt = r["target_cls"][vt]
            pk = pred_k[vt]
            p_win = np.take_along_axis(probs[..., :4], pred_k[..., None], axis=-1)[..., 0][vt]
            y_win = (pk == tgt).astype(np.float32)
            all_p_win.append(p_win)
            all_y_win.append(y_win)
            all_y_c1.append(r["correct1"][vt])
            all_p_c1.append(probs[..., 0][vt])

        # Pair-level gradient diagnostics
        pr = s3d.compute_pair_reliability(probs, pred_k, cand_ids, qg, miso_fn, sup)
        if len(pr["m_recon"]):
            u, v = pr["u_zyx"], pr["v_zyx"]
            # Filter to pairs where both voxels have valid truth support
            zu, yu, xu = u[:, 0] + lo + 1, u[:, 1], u[:, 2]
            zv, yv, xv = v[:, 0] + lo + 1, v[:, 1], v[:, 2]
            ok_gt = vw[zu, yu, xu] & vw[zv, yv, xv] & (rw[zu, yu, xu] > 0) & (rw[zv, yv, xv] > 0)
            if ok_gt.any():
                mt = miso_fn(qw[zu[ok_gt], yu[ok_gt], xu[ok_gt]], qw[zv[ok_gt], yv[ok_gt], xv[ok_gt]])
                pair_m_rec.append(pr["m_recon"][ok_gt])
                pair_m_true.append(mt)
                pair_agree.append(pr["p_grad_agree"][ok_gt])
                pair_p_both.append(pr["p_both"][ok_gt])
                pair_p_min.append(pr["p_min"][ok_gt])
                pair_same.append(pr["same_grain"][ok_gt])
                pair_m_lo.append(pr["m_min_set"][ok_gt])
                pair_m_hi.append(pr["m_max_set"][ok_gt])

    # Compute physical volume scores (angular error + strict face F1 + contact F1)
    q_base = orientations_from_sections(measured, tracks, keep, lab_base)
    q_symm = orientations_from_sections(measured, tracks, keep, lab_symm)
    hidden = np.ones(vw.shape, dtype=bool)
    hidden[keep] = False
    common = vw & (rw > 0) & (lab_base > 0) & (lab_symm > 0)
    use = hidden & common
    ang_base = float(miso_fn(q_base[use], qw[use]).mean())
    ang_symm = float(miso_fn(q_symm[use], qw[use]).mean())

    seg_base, _ = segment_grains(q_base, common, threshold=5.0, min_voxels=16)
    seg_symm, _ = segment_grains(q_symm, common, threshold=5.0, min_voxels=16)
    f1_base = mx.interface_face_scores(seg_base, rw, common, hidden)["exact_f1_micro"]
    f1_symm = mx.interface_face_scores(seg_symm, rw, common, hidden)["exact_f1_micro"]

    p_win = np.concatenate(all_p_win)
    y_win = np.concatenate(all_y_win)
    y_c1 = np.concatenate(all_y_c1)
    p_c1 = np.concatenate(all_p_c1)

    return {
        "acc_base": float(y_c1.mean()),
        "acc_symm": float(y_win.mean()),
        "ang_base": ang_base,
        "ang_symm": ang_symm,
        "strict_f1_base": float(f1_base),
        "strict_f1_symm": float(f1_symm),
        "auroc_win": float(roc_auc_score(y_win, p_win)),
        "auroc_c1": float(roc_auc_score(y_c1, p_c1)),
        "p_win": p_win,
        "y_win": y_win,
        "pair": {
            "m_recon": np.concatenate(pair_m_rec),
            "m_true": np.concatenate(pair_m_true),
            "p_agree": np.concatenate(pair_agree),
            "p_both": np.concatenate(pair_p_both),
            "p_min": np.concatenate(pair_p_min),
            "same_grain": np.concatenate(pair_same),
            "m_lo": np.concatenate(pair_m_lo),
            "m_hi": np.concatenate(pair_m_hi),
        },
    }


def fit_pair_crc(pair_list: list[dict], alpha: float = 0.10, err_tol: float = 5.0):
    """Calibrate boundary-stratified Pair-CRC thresholds on OOF dev pairs.

    Stratum B (boundary-active): m_recon >= 5 deg -- controls P(certified & |m_recon - m_true| > err_tol | B) <= alpha
    Stratum I (interior):        m_recon <  5 deg -- controls P(certified & |m_recon - m_true| > err_tol | I) <= alpha
    """
    mr = np.concatenate([p["m_recon"] for p in pair_list])
    mt = np.concatenate([p["m_true"] for p in pair_list])
    sc = np.concatenate([p["p_agree"] for p in pair_list])
    err = np.abs(mr - mt) > err_tol
    out = {}
    for name, mask in (("boundary", mr >= 5.0), ("interior", mr < 5.0)):
        s_m = sc[mask]
        e_m = err[mask]
        n = len(s_m)
        best = 1.0
        for tau in np.linspace(0.50, 0.999, 500):
            cert = s_m >= tau
            risk = float((cert & e_m).mean())
            if risk * n / max(n - 1, 1) + 1.0 / max(n, 1) <= alpha:
                best = float(tau)
                break
        out[name] = best
    return out


def eval_pair_metrics(pair: dict, tau_pair: dict[str, float], tau_vox: float):
    mr, mt, sc, pmin = pair["m_recon"], pair["m_true"], pair["p_agree"], pair["p_min"]
    mlo, mhi = pair["m_lo"], pair["m_hi"]
    spurious = (mr >= 10.0) & (mt < 5.0)
    # Baseline voxel marginal flagging: flag if min(p_u, p_v) < tau_vox
    flag_vox = pmin < tau_vox
    # Boundary-stratified Pair-CRC flagging
    thr = np.where(mr >= 5.0, tau_pair["boundary"], tau_pair["interior"])
    cert_pair = sc >= thr
    flag_pair = ~cert_pair
    gerr = np.abs(mr - mt)
    int_cov = float(((mlo <= mt + 1e-4) & (mt <= mhi + 1e-4)).mean())
    return {
        "n_spurious": int(spurious.sum()),
        "spurious_flagged_vox": float(flag_vox[spurious].mean()) if spurious.any() else None,
        "spurious_flagged_pair_crc": float(flag_pair[spurious].mean()) if spurious.any() else None,
        "certified_pair_frac": float(cert_pair.mean()),
        "certified_boundary_pair_frac": float(cert_pair[mr >= 5.0].mean()) if (mr >= 5.0).any() else None,
        "certified_pair_err_gt5": float((gerr > 5.0)[cert_pair].mean()) if cert_pair.any() else None,
        "certified_pair_gerr_mean": float(gerr[cert_pair].mean()) if cert_pair.any() else None,
        "uncertified_pair_gerr_mean": float(gerr[~cert_pair].mean()) if (~cert_pair).any() else None,
        "grad_interval_coverage": int_cov,
        "grad_interval_width": float((mhi - mlo).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--holdout", choices=DEV, default=None, help="Run single LOSO fold only")
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()

    meta = extract_dev_cache()
    if args.extract_only:
        print("Extraction done:", len(meta))
        return

    cached = {k: load_cached_window(Path(v["file"])) for k, v in meta.items()}
    device = torch.device("cuda")

    folds = [args.holdout] if args.holdout else list(DEV)
    loso_summary = {}
    oof_logits = {}
    oof_evals = {}

    for held in folds:
        print(f"\n=== DEV LOSO Fold: holdout={held} ===", flush=True)
        train_recs = [r for k, (recs, _, _) in cached.items() if meta[k]["material"] != held for r in recs]
        model = train_model(train_recs, epochs=args.epochs, seed=SEED)
        held_keys = [k for k in sorted(meta) if meta[k]["material"] == held]
        accs_b, accs_s, ang_b, ang_s, f1_b, f1_s, aucs_w, aucs_c = [], [], [], [], [], [], [], []
        for k in held_keys:
            recs, keep, qg = cached[k]
            lgs = infer_window(model, recs, device)
            oof_logits[k] = lgs
            ev = eval_window_reconstruction(meta[k]["material"], tuple(meta[k]["origin"]), recs, lgs, keep)
            oof_evals[k] = ev
            accs_b.append(ev["acc_base"]); accs_s.append(ev["acc_symm"])
            ang_b.append(ev["ang_base"]); ang_s.append(ev["ang_symm"])
            f1_b.append(ev["strict_f1_base"]); f1_s.append(ev["strict_f1_symm"])
            aucs_w.append(ev["auroc_win"]); aucs_c.append(ev["auroc_c1"])
            print(f"  {k}: acc {ev['acc_base']:.4f}->{ev['acc_symm']:.4f} | "
                  f"ang {ev['ang_base']:.3f}->{ev['ang_symm']:.3f} | "
                  f"F1 {ev['strict_f1_base']:.3f}->{ev['strict_f1_symm']:.3f} | "
                  f"AUROC_win={ev['auroc_win']:.4f}", flush=True)
        loso_summary[held] = {
            "acc_base": float(np.mean(accs_b)), "acc_symm": float(np.mean(accs_s)),
            "ang_base": float(np.mean(ang_b)), "ang_symm": float(np.mean(ang_s)),
            "strict_f1_base": float(np.mean(f1_b)), "strict_f1_symm": float(np.mean(f1_s)),
            "auroc_win": float(np.mean(aucs_w)), "auroc_c1": float(np.mean(aucs_c)),
        }
        del model
        torch.cuda.empty_cache()

    if args.holdout:
        # Quick single-fold Pair-CRC check on heldout
        tau_pair = fit_pair_crc([v["pair"] for v in oof_evals.values()], alpha=0.10)
        p_all = np.concatenate([v["p_win"] for v in oof_evals.values()])
        y_all = np.concatenate([v["y_win"] for v in oof_evals.values()])
        tau_vox = cc.risk_controlled_threshold(p_all, y_all, 0.10)
        pm = [eval_pair_metrics(v["pair"], tau_pair, tau_vox) for v in oof_evals.values()]
        print("\n[Single-fold summary]", json.dumps(loso_summary, indent=1))
        print("[Single-fold Pair-CRC]", {
            "tau_vox": tau_vox, "tau_pair": tau_pair,
            "spurious_flagged_vox": float(np.mean([m["spurious_flagged_vox"] for m in pm if m["spurious_flagged_vox"] is not None])),
            "spurious_flagged_pair_crc": float(np.mean([m["spurious_flagged_pair_crc"] for m in pm if m["spurious_flagged_pair_crc"] is not None])),
        })
        return

    # Full 3-fold OOF calibration + confidence-gate selection + freeze
    p_oof = np.concatenate([v["p_win"] for v in oof_evals.values()])
    y_oof = np.concatenate([v["y_win"] for v in oof_evals.values()])
    tau_vox_oof = cc.risk_controlled_threshold(p_oof, y_oof, 0.10)
    qhat_oof = cc.conformal_threshold(1.0 - p_oof, 0.10)
    tau_pair_10 = fit_pair_crc([v["pair"] for v in oof_evals.values()], alpha=0.10)
    tau_pair_05 = fit_pair_crc([v["pair"] for v in oof_evals.values()], alpha=0.05)

    # Select confidence-gated swap margin on OOF dev rows
    best_margin = 0.0
    best_acc = -1.0
    for m_gate in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        tot_ok = 0
        tot_n = 0
        for k, (recs, _, _) in cached.items():
            for r, lg in zip(recs, oof_logits[k]):
                vt = r["valid_tgt"]
                if not vt.any():
                    continue
                probs = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
                probs /= probs.sum(axis=-1, keepdims=True)
                p4 = probs[..., :4]
                k_best = np.argmax(p4, axis=-1)
                p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
                chosen = np.where((p_best - p4[..., 0]) >= m_gate, k_best, 0)
                tot_ok += int((chosen[vt] == r["target_cls"][vt]).sum())
                tot_n += int(vt.sum())
        acc_m = tot_ok / max(tot_n, 1)
        print(f"  [gate-search] margin={m_gate:.2f} -> dev_oof_acc={acc_m:.5f}", flush=True)
        if acc_m > best_acc:
            best_acc = acc_m
            best_margin = m_gate

    pair_loso_10 = {k: eval_pair_metrics(ev["pair"], tau_pair_10, tau_vox_oof) for k, ev in oof_evals.items()}
    pair_loso_05 = {k: eval_pair_metrics(ev["pair"], tau_pair_05, tau_vox_oof) for k, ev in oof_evals.items()}

    print("\n=== Training Final Frozen SymmShell3DNet on ALL 13 DEV Windows ===", flush=True)
    all_train_recs = [r for recs, _, _ in cached.values() for r in recs]
    final_model = train_model(all_train_recs, epochs=args.epochs, seed=SEED)
    ckpt_path = CACHE / "frozen_symmshell3d.pt"
    torch.save(final_model.state_dict(), ckpt_path)

    def agg_pair(pl):
        return {
            "spurious_flagged_vox": float(np.mean([m["spurious_flagged_vox"] for m in pl.values() if m["spurious_flagged_vox"] is not None])),
            "spurious_flagged_pair_crc": float(np.mean([m["spurious_flagged_pair_crc"] for m in pl.values() if m["spurious_flagged_pair_crc"] is not None])),
            "certified_pair_err_gt5": float(np.mean([m["certified_pair_err_gt5"] for m in pl.values() if m["certified_pair_err_gt5"] is not None])),
            "certified_pair_frac": float(np.mean([m["certified_pair_frac"] for m in pl.values()])),
            "grad_interval_coverage": float(np.mean([m["grad_interval_coverage"] for m in pl.values()])),
            "grad_interval_width": float(np.mean([m["grad_interval_width"] for m in pl.values()])),
        }

    freeze = {
        "version": "expF_symmshell3d_v2",
        "model_ckpt": str(ckpt_path),
        "model_sha256": sha256(ckpt_path),
        "n_params": int(sum(p.numel() for p in final_model.parameters())),
        "dim": 48,
        "n_blocks": 4,
        "topk": s3d.TOPK,
        "swap_margin": float(best_margin),
        "alpha": 0.10,
        "tau_vox_crc": float(tau_vox_oof),
        "qhat_split": float(qhat_oof),
        "tau_pair_crc_10": tau_pair_10,
        "tau_pair_crc_05": tau_pair_05,
        "dev_loso": loso_summary,
        "dev_pair_loso_10": agg_pair(pair_loso_10),
        "dev_pair_loso_05": agg_pair(pair_loso_05),
    }
    Path("_audit/expF_freeze.json").write_text(json.dumps(freeze, indent=2))
    (OUT / "dev_loso_results.json").write_text(json.dumps({
        "loso": loso_summary, "pair_loso_10": pair_loso_10, "pair_loso_05": pair_loso_05, "freeze": freeze
    }, indent=2))
    print("[FROZEN] _audit/expF_freeze.json")
    print(json.dumps(freeze["dev_loso"], indent=1))
    print("Pair-CRC@0.10:", json.dumps(freeze["dev_pair_loso_10"], indent=1))
    print("Pair-CRC@0.05:", json.dumps(freeze["dev_pair_loso_05"], indent=1))


if __name__ == "__main__":
    main()
