"""ExpH step 4 (amendment 2): one-shot confirmation of SA-CRC on the only windows no expF/expG/expH run has used.

Zircaloy4Nb beta-phase "visible" windows (two 64^3 volumes, valid fraction 0.808 / 0.807; cubic).  They were used
by the exp5 / exp7 phase-partition lines, never by the certificate line.  Arms:
  (a) pre-registered SA-CRC with the frozen cubic calibration (_audit/expG_sa_freeze.json)
  (b) post-hoc amendment (crystal-group envelopes, window-level pair / voxel envelopes; _audit/expH_sa_freeze.json)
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
from expB_shell_dataset import endpoint_reference_map
from expG_certify import FROZEN, evaluate, load_window
from expG_core import measured_stats, window_context, window_outputs

OUT = Path("results/expH/confirm")
OUT.mkdir(parents=True, exist_ok=True)
FILES = ["data/processed/Zircaloy4Nb_beta_visible_189_200_200.npz", "data/processed/Zircaloy4Nb_beta_visible_189_8_200.npz"]


@torch.inference_mode()
def dump():
    ckpt = Path(FROZEN["model_ckpt"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == FROZEN["model_sha256"]
    device = torch.device("cuda")
    model = s3d.SymmShell3DNet(dim=FROZEN["dim"], n_blocks=FROZEN["n_blocks"], topk=FROZEN["topk"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    for f in FILES:
        with np.load(f) as z:
            q, valid, ref_lab = z["quat"], z["mask"].astype(bool), z["lab"]
        assert valid.shape == (64, 64, 64) and valid.mean() >= 0.8
        origin = (0, 0, 0)
        qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin)
        ref_map = endpoint_reference_map(tracks, rw, keep)
        recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal="cubic", ref_lab=rw, ref_map=ref_map, tracks=tracks)
        probs_all = []
        for r in recs:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(torch.from_numpy(r["cand_feats"][None]).to(device),
                           torch.from_numpy(r["glob_feats"][None]).to(device),
                           torch.from_numpy(r["cand_ids"][None]).to(device))[0].float().cpu().numpy()
            p = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
            probs_all.append((p / p.sum(axis=-1, keepdims=True)).astype(np.float32))
        pair, vox = window_outputs(recs, probs_all, qg, cr.misorientation_angle, qw, vw, rw)
        stats = measured_stats(qw, vw, rw, keep, cr.misorientation_angle)
        key = Path(f).stem
        np.savez_compressed(OUT / f"{key}.npz", **{f"pair_{a}": b for a, b in pair.items()},
                            **{f"vox_{a}": b for a, b in vox.items()},
                            m_same=stats["m_same"], m_bnd=stats["m_bnd"], density=stats["density"],
                            material="Zircaloy4Nb_beta_visible", crystal="cubic", origin=np.array(origin))
        print(f"[dump] {key}: density={stats['density']:.4f} vox_acc={1 - vox['wrong'].mean():.4f} "
              f"bnd_err={pair['err'][pair['bnd']].mean():.3f} int_err={pair['err'][~pair['bnd']].mean():.3f} n_vox={len(vox['wrong'])}", flush=True)


def score():
    wins = {p.stem: load_window(OUT, p.stem) for p in sorted(OUT.glob("*.npz"))}
    prereg = json.loads(Path("_audit/expG_sa_freeze.json").read_text())
    amended = json.loads(Path("_audit/expH_sa_freeze.json").read_text())
    a = evaluate(wins, prereg)
    b = evaluate(wins, amended)
    same = max(abs(a[k][f] - b[k][f]) for k in a for f in a[k] if f.startswith(("sa", "int", "base")))
    print(f"\n(a) pre-registered calibration vs (b) amended calibration on pre-registered fields: max abs diff = {same:.2e}")
    out = {}
    for label, fld, lim, below in (
        ("frozen expF  pair B a=.10", "base10_risk_B", 0.10, False), ("frozen expF  pair I a=.05", "base05_risk_I", 0.05, False),
        ("frozen expF  voxel cov", "base_vox_coverage", 0.90, True), ("frozen expF  interval cov", "base_int_coverage", 0.90, True),
        ("(a) pair B a=.10", "sa10_risk_B", 0.10, False), ("(a) pair I a=.10", "sa10_risk_I", 0.10, False),
        ("(a) pair B a=.05", "sa05_risk_B", 0.05, False), ("(a) pair I a=.05", "sa05_risk_I", 0.05, False),
        ("(a) voxel cov a=.10", "sa10_sqrt_coverage", 0.90, True), ("(a) voxel cov a=.05", "sa05_sqrt_coverage", 0.95, True),
        ("(a) interval cov", "int_coverage", 0.90, True),
        ("(b) pair B a=.05 window-level", "pw05_risk_B", 0.05, False), ("(b) voxel cov a=.10 window-level", "wv10_coverage", 0.90, True),
        ("(b) voxel cov a=.05 window-level", "wv05_coverage", 0.95, True)):
        v = np.array([r[fld] for r in b.values()])
        bad = int((v < lim).sum()) if below else int((v > lim).sum())
        print(f"  {label:36s} valid {len(v) - bad}/{len(v)}  worst {v.min() if below else v.max():.4f}  values {np.round(v, 4).tolist()}")
    for k, r in b.items():
        print(f"  {k[-13:]}: density {r['density']:.4f} ratio {r['density_ratio']:.2f} | cert I {r['sa10_cert_I']:.3f}/{r['sa05_cert_I']:.3f} B {r['sa10_cert_B']:.3f}/{r['sa05_cert_B']:.3f} "
              f"| spur flagged {r['base10_spur_flag']:.3f}->{r['sa10_spur_flag']:.3f} (a=.10), {r['base05_spur_flag']:.3f}->{r['sa05_spur_flag']:.3f} (a=.05) "
              f"| voxel singleton {r['base_vox_singleton']:.3f}->{r['sa10_sqrt_singleton']:.3f} (cov {r['base_vox_coverage']:.3f}->{r['sa10_sqrt_coverage']:.3f}) "
              f"| window-level voxel cov {r['wv10_coverage']:.4f} singleton {r['wv10_singleton']:.3f} | interval width {r['base_int_width']:.2f}->{r['int_width']:.2f}")
        out[k] = {"prereg": a[k], "amended": r}
    json.dump(out, open("results/expH/confirm.json", "w"), indent=1)


if __name__ == "__main__":
    (dump if len(sys.argv) < 2 or sys.argv[1] == "dump" else score)()
