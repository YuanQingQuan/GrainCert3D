"""ExpH step 1: run the FROZEN model on the disjoint HCP calibration windows of the published Ti64 R3 volume.

Same pipeline as expG_blind.dump (frozen checkpoint, hexagonal symmetry, gated rule, labelled pairs / voxels,
measured-section statistics).  The frozen model was trained on cubic specimens only, so nothing here is in-sample
for it.  These windows are CALIBRATION data: they never enter a test score.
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
from exp4_hybrid_indep import window_grid
from expB_shell_dataset import crop, endpoint_reference_map
from expG_core import measured_stats, window_context, window_outputs
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation

OUT = Path("results/expG/ti64_cal")
OUT.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def main():
    freeze = json.loads(Path("_audit/expF_freeze.json").read_text())
    ckpt = Path(freeze["model_ckpt"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == freeze["model_sha256"], "frozen checkpoint hash mismatch"
    device = torch.device("cuda")
    model = s3d.SymmShell3DNet(dim=freeze["dim"], n_blocks=freeze["n_blocks"], topk=freeze["topk"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    miso_fn = hex_disorientation
    summary = {}
    for path in sorted(Path("data/processed/ti64_cal").glob("Ti64Cal_*.npz")):
        with np.load(path) as z:
            q, valid, ref_lab = z["quat"], z["mask"].astype(bool), z["lab"]
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, HEX_SYM_QUATS)
            ref_map = endpoint_reference_map(tracks, rw, keep)
            recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal="hexagonal",
                                                  ref_lab=rw, ref_map=ref_map, tracks=tracks)
            probs_all = []
            for r in recs:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(torch.from_numpy(r["cand_feats"][None]).to(device),
                               torch.from_numpy(r["glob_feats"][None]).to(device),
                               torch.from_numpy(r["cand_ids"][None]).to(device))[0].float().cpu().numpy()
                p = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
                probs_all.append((p / p.sum(axis=-1, keepdims=True)).astype(np.float32))
            pair, vox = window_outputs(recs, probs_all, qg, miso_fn, qw, vw, rw)
            stats = measured_stats(qw, vw, rw, keep, miso_fn)
            key = path.stem
            np.savez_compressed(OUT / f"{key}.npz", **{f"pair_{a}": b for a, b in pair.items()},
                                **{f"vox_{a}": b for a, b in vox.items()},
                                m_same=stats["m_same"], m_bnd=stats["m_bnd"], density=stats["density"],
                                material="Ti64R3_regions", crystal="hexagonal", origin=np.array(origin))
            summary[key] = {"density": stats["density"], "vox_acc": float(1 - vox["wrong"].mean()),
                            "bnd_err": float(pair["err"][pair["bnd"]].mean()), "int_err": float(pair["err"][~pair["bnd"]].mean()),
                            "bnd_share": float(pair["bnd"].mean()), "n_vox": int(len(vox["wrong"]))}
            print(key, summary[key], flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
