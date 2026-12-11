"""ExpG step 1: dump DEV LOSO out-of-fold probabilities + labelled pair arrays for every dev window.

Same folds / seed / epochs as the frozen expF protocol (scripts/expF_dev_and_freeze.py), so the
OOF logits are the ones the frozen thresholds were derived from.  Nothing here touches the blind
test specimens.  The dumps let every certificate-calibration variant be compared on dev without
retraining, and without any further access to held-out truth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import load_volume
from exp4_observed import track_sections
from expB_shell_dataset import crop
from expF_dev_and_freeze import DEV, SEED, load_cached_window
from expF_dev_and_freeze import train_model, infer_window
from observed import track_orientations
from recon import known_slices

RATE = 4
OUT = Path("results/expG/oof_dev")
OUT.mkdir(parents=True, exist_ok=True)


def window_qg(mat: str, origin: tuple[int, int, int], keep: np.ndarray):
    q, valid, _ = load_volume(mat)
    qw = crop(q, origin)
    vw = crop(valid, origin).astype(bool)
    measured = qw[keep].copy()
    measured[~vw[keep]] = (1, 0, 0, 0)
    tracks = track_sections(measured, vw[keep])
    qg_arr = track_orientations(measured, tracks)
    qg = {int(g): qg_arr[int(g)].astype(np.float32) for g in np.unique(tracks[tracks > 0])}
    return qg


def pair_block(probs: np.ndarray, pred_k: np.ndarray, rec: dict, qg: dict, miso_fn, qw: np.ndarray,
               vw: np.ndarray, rw: np.ndarray) -> dict:
    """Labelled in-plane pairs of one gap record (same definitions as expF eval)."""
    lo, hi = rec["lo"], rec["hi"]
    pr = s3d.compute_pair_reliability(probs, pred_k, rec["cand_ids"], qg, miso_fn, rec["support"])
    if not len(pr["m_recon"]):
        return {}
    u, v = pr["u_zyx"], pr["v_zyx"]
    zu, yu, xu = u[:, 0] + lo + 1, u[:, 1], u[:, 2]
    zv, yv, xv = v[:, 0] + lo + 1, v[:, 1], v[:, 2]
    ok = vw[zu, yu, xu] & vw[zv, yv, xv] & (rw[zu, yu, xu] > 0) & (rw[zv, yv, xv] > 0)
    mt = np.zeros(len(u), np.float32)
    mt[ok] = miso_fn(qw[zu[ok], yu[ok], xu[ok]], qw[zv[ok], yv[ok], xv[ok]])
    # same reference grain?  (true boundary pair flag)
    same_ref = (rw[zu, yu, xu] == rw[zv, yv, xv]).astype(np.float32)
    out = {
        "ok": ok, "m_true": mt, "same_ref": same_ref,
        "m_recon": pr["m_recon"], "p_agree": pr["p_grad_agree"], "p_both": pr["p_both"],
        "p_min": pr["p_min"], "p_novel_any": pr["p_novel_any"], "same_grain": pr["same_grain"],
        "m_lo": pr["m_min_set"], "m_hi": pr["m_max_set"], "u_zyx": u.astype(np.int16), "v_zyx": v.astype(np.int16),
    }
    # candidate-structure covariates at u and v (label-free)
    cf = rec["cand_feats"]
    cid = rec["cand_ids"]
    n_cand = (cid > 0).sum(axis=-1).astype(np.float32)
    margin = cf[..., 1, 0]  # cost gap cand0 -> cand1 (0 when no second candidate)
    cost0 = cf[..., 0, 1]
    area0 = cf[..., 0, 16]
    ent = -(probs[..., :4] * np.log(np.clip(probs[..., :4], 1e-7, 1))).sum(axis=-1)
    p_nov = probs[..., 4]
    for name, arr in (("n_cand", n_cand), ("margin", margin.astype(np.float32)), ("cost0", cost0),
                      ("area0", area0), ("ent", ent.astype(np.float32)), ("p_nov", p_nov.astype(np.float32))):
        out[f"{name}_u"] = arr[u[:, 0], u[:, 1], u[:, 2]]
        out[f"{name}_v"] = arr[v[:, 0], v[:, 1], v[:, 2]]
    # chosen-grain section area at u / v (winner candidate, label-free)
    return out


def main():
    meta = json.loads((Path("data/processed/symmshell_dev/meta.json")).read_text())
    cached = {k: load_cached_window(Path(v["file"])) for k, v in meta.items()}
    device = torch.device("cuda")
    miso_fn = cr.misorientation_angle
    summary = {}
    for held in DEV:
        print(f"\n=== OOF fold holdout={held} ===", flush=True)
        train_recs = [r for k, (recs, _, _) in cached.items() if meta[k]["material"] != held for r in recs]
        t0 = perf_counter()
        model = train_model(train_recs, epochs=14, seed=SEED)
        print(f"  trained in {perf_counter() - t0:.0f}s", flush=True)
        for k in sorted(meta):
            if meta[k]["material"] != held:
                continue
            recs, keep, _ = cached[k]
            lgs = infer_window(model, recs, device)
            q, valid, ref_lab = load_volume(meta[k]["material"])
            origin = tuple(meta[k]["origin"])
            qw = crop(q, origin)
            vw = crop(valid, origin).astype(bool)
            rw = crop(ref_lab, origin)
            qg = window_qg(meta[k]["material"], origin, keep)
            probs_all, blocks, vox = [], [], []
            for gi, (r, lg) in enumerate(zip(recs, lgs)):
                probs = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
                probs /= probs.sum(axis=-1, keepdims=True)
                probs_all.append(probs.astype(np.float32))
                pred_k = np.argmax(probs[..., :4], axis=-1)
                blk = pair_block(probs, pred_k, r, qg, miso_fn, qw, vw, rw)
                if blk:
                    blk["gap"] = np.full(len(blk["m_recon"]), gi, np.int16)
                    blocks.append(blk)
                vt = r["valid_tgt"]
                lo, hi = r["lo"], r["hi"]
                zz, yy, xx = np.nonzero(vt)
                p4 = probs[..., :4]
                p_win = np.take_along_axis(p4, pred_k[..., None], axis=-1)[..., 0]
                vox.append({
                    "gap": np.full(len(zz), gi, np.int16), "z": (zz + lo + 1).astype(np.int16),
                    "y": yy.astype(np.int16), "x": xx.astype(np.int16),
                    "p_win": p_win[vt], "p0": p4[..., 0][vt], "y_win": (pred_k[vt] == r["target_cls"][vt]).astype(np.float32),
                    "y_base": r["correct1"][vt], "target_cls": r["target_cls"][vt].astype(np.int8),
                    "n_cand": (r["cand_ids"] > 0).sum(axis=-1)[vt].astype(np.int8),
                    "margin": r["cand_feats"][..., 1, 0][vt], "cost0": r["cand_feats"][..., 0, 1][vt],
                    "area0": r["cand_feats"][..., 0, 16][vt], "p_nov": probs[..., 4][vt],
                    "same_ref_as_pred": ((rw[zz + lo + 1, yy, xx] > 0)).astype(np.int8),
                })
            pairs = {name: np.concatenate([b[name] for b in blocks]) for name in blocks[0]} if blocks else {}
            voxels = {name: np.concatenate([b[name] for b in vox]) for name in vox[0]}
            # gaps can differ in depth (end gaps), so keep one (D,H,W,5) array per gap
            np.savez_compressed(OUT / f"{k}.npz", probs=np.array(probs_all, dtype=object),
                                **{f"pair_{a}": b for a, b in pairs.items()},
                                **{f"vox_{a}": b for a, b in voxels.items()})
            summary[k] = {"n_pairs": int(len(pairs.get("m_recon", []))), "n_vox": int(len(voxels["p_win"])),
                          "acc_base": float(voxels["y_base"].mean()), "acc_symm": float(voxels["y_win"].mean())}
            print(f"  {k}: {summary[k]}", flush=True)
        del model
        torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
