"""ExpG step 8: dev per-window outputs under the DEPLOYED gated rule (same code path as the blind test).

No model is re-run: the OOF probabilities dumped by expG_oof_dump.py are joined with the cached candidate
tensors; pairs and voxels are rebuilt through expG_core.window_outputs with the frozen swap gate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
from exp4_hybrid_indep import load_volume
from expF_dev_and_freeze import load_cached_window
from expG_core import grain_orientations, measured_stats, window_context, window_outputs

OOF = Path("results/expG/oof_dev")
OUT = Path("results/expG/dev_gated")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    vols = {m: load_volume(m) for m in {v["material"] for v in meta.values()}}
    summary = {}
    for k, v in meta.items():
        recs, keep, _ = load_cached_window(Path(v["file"]))
        with np.load(OOF / f"{k}.npz", allow_pickle=True) as z:
            probs_all = [np.asarray(p, np.float32) for p in z["probs"]]
        q, valid, ref = vols[v["material"]]
        qw, vw, rw, keep2, measured, tracks = window_context(q, valid, ref, tuple(v["origin"]))
        qg = grain_orientations(measured, tracks)
        pair, vox = window_outputs(recs, probs_all, qg, cr.misorientation_angle, qw, vw, rw)
        stats = measured_stats(qw, vw, rw, keep2, cr.misorientation_angle)
        np.savez_compressed(OUT / f"{k}.npz", **{f"pair_{a}": b for a, b in pair.items()},
                            **{f"vox_{a}": b for a, b in vox.items()},
                            m_same=stats["m_same"], m_bnd=stats["m_bnd"], density=stats["density"],
                            material=v["material"], origin=np.array(v["origin"]))
        summary[k] = {"n_pairs": int(len(pair["err"])), "n_vox": int(len(vox["wrong"])), "density": stats["density"],
                      "vox_acc": float(1 - vox["wrong"].mean()), "swapped": float(vox["swapped"].mean()),
                      "bnd_share": float(pair["bnd"].mean()), "bnd_err": float(pair["err"][pair["bnd"]].mean()),
                      "int_err": float(pair["err"][~pair["bnd"]].mean())}
        print(k, summary[k], flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
