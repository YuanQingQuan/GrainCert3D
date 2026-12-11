"""ExpG step 10b: ONE-SHOT blind dump + evaluation of SA-CRC on the 24 expF blind windows.

Consumes _audit/expF_freeze.json (frozen model, baseline thresholds) and _audit/expG_sa_freeze.json (frozen
SA-CRC calibration) exactly as frozen.  Pre-registration: _audit/expG_preregistration.md.
Each blind specimen contributes ONLY unlabelled model scores and measured-section statistics to the choice of
its thresholds; hidden truth is touched inside expG_certify.evaluate for scoring only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import window_grid
from expB_shell_dataset import crop, endpoint_reference_map
from expB_shell_test import specimen_registry
from expG_certify import evaluate, summarize
from expG_core import measured_stats, window_context, window_outputs
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation

DUMP = Path("results/expG/blind")
DUMP.mkdir(parents=True, exist_ok=True)
SPECIMENS = [("BeladiFerrite", "cubic"), ("AA6014_IA_interior", "cubic"), ("AA6014_NoIA", "cubic"),
             ("SmallIN100", "cubic"), ("Al1050", "cubic"), ("Ti64BisQue", "hexagonal")]


@torch.inference_mode()
def dump():
    freeze = json.loads(Path("_audit/expF_freeze.json").read_text())
    device = torch.device("cuda")
    model = s3d.SymmShell3DNet(dim=freeze["dim"], n_blocks=freeze["n_blocks"], topk=freeze["topk"]).to(device)
    ckpt = Path(freeze["model_ckpt"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == freeze["model_sha256"], "frozen checkpoint hash mismatch"
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    reg = specimen_registry()
    for name, crystal in SPECIMENS:
        t0 = perf_counter()
        q, valid, ref_lab = reg[name]["loader"]()
        miso_fn = hex_disorientation if crystal == "hexagonal" else cr.misorientation_angle
        sym_quats = HEX_SYM_QUATS if crystal == "hexagonal" else None
        n = 0
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
            qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, sym_quats)
            ref_map = endpoint_reference_map(tracks, rw, keep)
            recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crystal,
                                                  ref_lab=rw, ref_map=ref_map, tracks=tracks)
            probs_all = []
            for r in recs:
                cf = torch.from_numpy(r["cand_feats"][None]).to(device)
                gf = torch.from_numpy(r["glob_feats"][None]).to(device)
                cid = torch.from_numpy(r["cand_ids"][None]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(cf, gf, cid)[0].float().cpu().numpy()
                p = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
                probs_all.append((p / p.sum(axis=-1, keepdims=True)).astype(np.float32))
            pair, vox = window_outputs(recs, probs_all, qg, miso_fn, qw, vw, rw)
            stats = measured_stats(qw, vw, rw, keep, miso_fn)
            np.savez_compressed(DUMP / f"{key}.npz", **{f"pair_{a}": b for a, b in pair.items()},
                                **{f"vox_{a}": b for a, b in vox.items()},
                                m_same=stats["m_same"], m_bnd=stats["m_bnd"], density=stats["density"],
                                material=name, origin=np.array(origin))
            n += 1
        print(f"[dump] {name}: {n} windows in {perf_counter() - t0:.0f}s", flush=True)


def score():
    from expG_certify import load_window
    calib = json.loads(Path("_audit/expG_sa_freeze.json").read_text())
    all_rows, all_wins = {}, {}
    for name, _ in SPECIMENS:
        keys = [p.stem for p in sorted(DUMP.glob(f"{name}_w*.npz"))]
        wins = {k: load_window(DUMP, k) for k in keys}
        rows = evaluate(wins, calib)            # thresholds from unlabelled information only
        all_rows.update(rows)
        all_wins.update(wins)
        print("\n" + "=" * 118)
        for line in summarize(rows, wins):
            print(line)
        print("    per window (risk_B .10/.05 | risk_I .10/.05 | voxel cov .10/.05 | interval cov | density):")
        for k, r in rows.items():
            print(f"      {k.split('_w')[1]:>10s}  B {r['sa10_risk_B']:.3f}/{r['sa05_risk_B']:.3f} | I {r['sa10_risk_I']:.3f}/{r['sa05_risk_I']:.3f} | "
                  f"cov {r['sa10_sqrt_coverage']:.3f}/{r['sa05_sqrt_coverage']:.3f} | int {r['int_coverage']:.3f} | D={r['density']:.3f} ratio={r['density_ratio']:.2f}")
    print("\n" + "#" * 118)
    print("ALL 24 BLIND WINDOWS")
    for line in summarize(all_rows, all_wins):
        print(line)
    out = {"calibration_sha256": calib.get("sha256"), "rows": all_rows,
           "summary": summarize(all_rows, all_wins),
           "per_specimen": {m: summarize({k: r for k, r in all_rows.items() if all_wins[k]["material"] == m},
                                         {k: w for k, w in all_wins.items() if w["material"] == m}) for m, _ in SPECIMENS}}
    Path("results/expG/blind_sa_cert.json").write_text(json.dumps(out, indent=1))
    print("\n[saved] results/expG/blind_sa_cert.json")


if __name__ == "__main__":
    (dump if len(sys.argv) < 2 or sys.argv[1] == "dump" else score)()
