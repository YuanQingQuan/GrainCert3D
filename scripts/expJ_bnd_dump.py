"""ExpJ step 1: label-free column / adjacency features of every pair (expG_core.window_outputs with columns=...).

Groups (run one at a time:  python scripts/expJ_bnd_dump.py dev|blind|confirm|hcp):
  dev      13 dev windows, OUT-OF-FOLD probabilities of expG_oof_dump.py joined with the cached candidate tensors
           (exactly the path of expG_dev_gated_dump.py) -- the only windows allowed to inform a design
  blind    the 24 expF blind windows, FROZEN model (path of expG_blind.dump)
  confirm  the 2 Zircaloy-beta confirmation windows, FROZEN model (path of expH_confirm.dump)
  hcp      the 5 disjoint HCP calibration windows, FROZEN model (path of expH_ti64_cal)
The model is not re-trained.  The base pair fields of every window must reproduce the stored dump exactly.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import load_volume, window_grid
from expB_shell_dataset import crop, endpoint_reference_map
from expB_shell_test import specimen_registry
from expF_dev_and_freeze import load_cached_window
from expG_core import boundary_tolerance_error, grain_orientations, measured_stats, window_context, window_outputs
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation

OUT = Path("results/expJ")
BASE = {"dev": Path("results/expG/dev_gated"), "blind": Path("results/expG/blind"),
        "confirm": Path("results/expH/confirm"), "hcp": Path("results/expG/ti64_cal")}
BLIND_SPECIMENS = [("BeladiFerrite", "cubic"), ("AA6014_IA_interior", "cubic"), ("AA6014_NoIA", "cubic"),
                   ("SmallIN100", "cubic"), ("Al1050", "cubic"), ("Ti64BisQue", "hexagonal")]
CONFIRM_FILES = ["data/processed/Zircaloy4Nb_beta_visible_189_200_200.npz", "data/processed/Zircaloy4Nb_beta_visible_189_8_200.npz"]
CHECK = ("m_true", "m_recon", "p_agree", "err", "bnd", "spur")


def frozen_model():
    freeze = json.loads(Path("_audit/expF_freeze.json").read_text())
    ckpt = Path(freeze["model_ckpt"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == freeze["model_sha256"], "frozen checkpoint hash mismatch"
    device = torch.device("cuda")
    model = s3d.SymmShell3DNet(dim=freeze["dim"], n_blocks=freeze["n_blocks"], topk=freeze["topk"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model, device


@torch.inference_mode()
def infer(model, device, recs):
    probs_all = []
    for r in recs:
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lg = model(torch.from_numpy(r["cand_feats"][None]).to(device),
                       torch.from_numpy(r["glob_feats"][None]).to(device),
                       torch.from_numpy(r["cand_ids"][None]).to(device))[0].float().cpu().numpy()
        p = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
        probs_all.append((p / p.sum(axis=-1, keepdims=True)).astype(np.float32))
    return probs_all


def save(group, key, pair, vox, probs_all, stats, material, crystal, origin, qw, vw, miso_fn):
    # scoring-only field: tolerance-aware boundary error (amendment 5); 0 outside the predicted-boundary stratum
    b = pair["bnd"]
    idx = np.flatnonzero(b)
    pair["err_tol"] = np.zeros(len(b), np.int8)
    if len(idx):
        pair["err_tol"][idx] = boundary_tolerance_error(pair["zu"][idx], pair["yu"][idx], pair["xu"][idx], pair["ax"][idx],
                                                        pair["m_recon"][idx], qw, vw, miso_fn)
    (OUT / group).mkdir(parents=True, exist_ok=True)
    with np.load(BASE[group] / f"{key}.npz") as z:                # the base fields must reproduce the stored dump
        worst = max([float(np.max(np.abs(z[f"pair_{n}"].astype(np.float64) - pair[n].astype(np.float64)))) for n in CHECK]
                    + [float(np.max(np.abs(z[f"vox_{n}"].astype(np.float64) - vox[n].astype(np.float64)))) for n in ("wrong", "p_chosen")])
    assert worst == 0.0, f"{key}: base fields differ from the stored dump (max abs diff {worst})"
    np.savez_compressed(OUT / group / f"{key}.npz", **{f"pair_{a}": b_ for a, b_ in pair.items()},
                        **{f"vox_{a}": b_ for a, b_ in vox.items()}, probs=np.array(probs_all, dtype=object),
                        density=stats["density"], material=material, crystal=crystal, origin=np.array(origin))
    print(f"[{group}] {key}: pairs {len(b)} predicted-boundary {int(b.sum())} strict error {pair['err'][idx].mean():.3f} "
          f"tolerance-aware error {pair['err_tol'][idx].mean():.3f} | voxels {len(vox['wrong'])} strict error {vox['wrong'].mean():.4f} "
          f"tolerance-aware in-plane {vox['tol_err'].mean():.4f} 3D {vox['tol_err3'].mean():.4f} shell {vox['shell'].mean():.3f} | base fields reproduced", flush=True)


def run_dev():
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    vols = {m: load_volume(m) for m in {v["material"] for v in meta.values()}}
    for k, v in meta.items():
        recs, keep, _ = load_cached_window(Path(v["file"]))
        with np.load(Path("results/expG/oof_dev") / f"{k}.npz", allow_pickle=True) as z:
            probs_all = [np.asarray(p, np.float32) for p in z["probs"]]
        q, valid, ref = vols[v["material"]]
        qw, vw, rw, keep2, measured, tracks = window_context(q, valid, ref, tuple(v["origin"]))
        qg = grain_orientations(measured, tracks)
        pair, vox = window_outputs(recs, probs_all, qg, cr.misorientation_angle, qw, vw, rw,
                                   columns={"tracks": tracks, "measured": measured, "keep": keep2,
                                            "ref_map": endpoint_reference_map(tracks, rw, keep2)})
        save("dev", k, pair, vox, probs_all, measured_stats(qw, vw, rw, keep2, cr.misorientation_angle), v["material"], "cubic", v["origin"],
             qw, vw, cr.misorientation_angle)


def run_model(group, jobs):
    model, device = frozen_model()
    for key, (q, valid, ref_lab, crystal, material, origin) in jobs:
        miso_fn = hex_disorientation if crystal == "hexagonal" else cr.misorientation_angle
        sym_quats = HEX_SYM_QUATS if crystal == "hexagonal" else None
        qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, sym_quats)
        ref_map = endpoint_reference_map(tracks, rw, keep)
        recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crystal, ref_lab=rw, ref_map=ref_map, tracks=tracks)
        probs_all = infer(model, device, recs)
        pair, vox = window_outputs(recs, probs_all, qg, miso_fn, qw, vw, rw,
                                   columns={"tracks": tracks, "measured": measured, "keep": keep, "ref_map": ref_map})
        save(group, key, pair, vox, probs_all, measured_stats(qw, vw, rw, keep, miso_fn), material, crystal, origin, qw, vw, miso_fn)


def jobs_blind():
    reg = specimen_registry()
    for name, crystal in BLIND_SPECIMENS:
        q, valid, ref_lab = reg[name]["loader"]()
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() >= 0.8:
                yield f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}", (q, valid, ref_lab, crystal, name, origin)


def jobs_confirm():
    for f in CONFIRM_FILES:
        with np.load(f) as z:
            q, valid, ref_lab = z["quat"], z["mask"].astype(bool), z["lab"]
        yield Path(f).stem, (q, valid, ref_lab, "cubic", "Zircaloy4Nb_beta_visible", (0, 0, 0))


def jobs_hcp():
    for path in sorted(Path("data/processed/ti64_cal").glob("Ti64Cal_*.npz")):
        with np.load(path) as z:
            q, valid, ref_lab = z["quat"], z["mask"].astype(bool), z["lab"]
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() >= 0.8:
                yield path.stem, (q, valid, ref_lab, "hexagonal", "Ti64R3_regions", origin)


def run_redo(group):
    """CPU only: rebuild the outputs of a dumped group from its cached probabilities (no model run)."""
    jobs = {k: v for k, v in {"blind": jobs_blind, "confirm": jobs_confirm, "hcp": jobs_hcp}[group]()}
    for path in sorted((OUT / group).glob("*.npz")):
        key = path.stem
        with np.load(path, allow_pickle=True) as z:
            probs_all = [np.asarray(p, np.float32) for p in z["probs"]]
        q, valid, ref_lab, crystal, material, origin = jobs[key]
        miso_fn = hex_disorientation if crystal == "hexagonal" else cr.misorientation_angle
        sym_quats = HEX_SYM_QUATS if crystal == "hexagonal" else None
        qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, sym_quats)
        ref_map = endpoint_reference_map(tracks, rw, keep)
        recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crystal, ref_lab=rw, ref_map=ref_map, tracks=tracks)
        pair, vox = window_outputs(recs, probs_all, qg, miso_fn, qw, vw, rw,
                                   columns={"tracks": tracks, "measured": measured, "keep": keep, "ref_map": ref_map})
        save(group, key, pair, vox, probs_all, measured_stats(qw, vw, rw, keep, miso_fn), material, crystal, origin, qw, vw, miso_fn)


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if g == "dev":
        run_dev()
    elif g.startswith("redo:"):
        run_redo(g.split(":", 1)[1])
    else:
        run_model(g, {"blind": jobs_blind, "confirm": jobs_confirm, "hcp": jobs_hcp}[g]())
