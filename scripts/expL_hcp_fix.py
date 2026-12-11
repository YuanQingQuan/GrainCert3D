"""ExpL step 6 (amendment 8): the frozen pipeline with ONE thing replaced on the HCP windows -- the grain sectioning.

Selection rule S1 (written before the hex2 / id5 results existed): the variant with the lowest pooled tolerance-aware
error of the transport winner on the five HCP calibration windows; ties within 0.5 pt resolved hex2 > id5 > cubic5 > hex5.
Everything else is the frozen pipeline: candidate extraction (extract_gap_tensors), the frozen network, gate 0.40.
  variant hex5  reproduces the frozen hexagonal pipeline (check: its voxel fields must equal results/expJ/<group>/<key>.npz
                and its blind certificate rows must equal results/expK/voxel_blind.json)
  hex2          hexagonal symmetry, 2 deg threshold
  id5           5 deg threshold, no symmetry reduction
  cubic5        cubic symmetry everywhere (cubic features, cubic disorientation)
Evaluation (scoring only): SA-CRC voxel form V0 (single specimen -> window-level envelope) calibrated on the five
calibration windows; leave-one-window-out inside them; then the blind Ti64 window once.
Usage: python scripts/expL_hcp_fix.py <variant> [--check-only]
"""
from __future__ import annotations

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
from expG_core import measured_stats, window_context, window_outputs
from expG_certify import load_window
from expJ_bnd_dump import frozen_model, infer, jobs_blind, jobs_hcp
from expK_voxel_eval import evaluate_group
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation

IDENTITY = np.array([[1.0, 0.0, 0.0, 0.0]])


def tracks_for(variant, measured, valid_keep):
    if variant == "hex5":
        return s3d.track_sections(measured, valid_keep, sym_quats=HEX_SYM_QUATS)
    if variant == "hex2":
        return s3d.track_sections(measured, valid_keep, 2.0, sym_quats=HEX_SYM_QUATS)
    if variant == "id5":
        return s3d.track_sections(measured, valid_keep, 5.0, sym_quats=IDENTITY)
    if variant == "cubic5":
        return s3d.track_sections(measured, valid_keep)
    raise ValueError(variant)


def dump(variant):
    model, device = frozen_model()
    root = Path("results/expL/hcp_fix") / variant
    for group, jobs in (("cal", {k: v for k, v in jobs_hcp()}), ("blind", {k: v for k, v in dict(jobs_blind()).items() if v[3] == "hexagonal"})):
        (root / group).mkdir(parents=True, exist_ok=True)
        for key, (q, valid, ref_lab, crystal, material, origin) in jobs.items():
            qw, vw, rw, keep, measured, _ = window_context(q, valid, ref_lab, origin, HEX_SYM_QUATS)
            crys = "cubic" if variant == "cubic5" else "hexagonal"
            miso_fn = hex_disorientation if crys == "hexagonal" else cr.misorientation_angle
            tracks = tracks_for(variant, measured, vw[keep])
            ref_map = endpoint_reference_map(tracks, rw, keep)
            recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crys, ref_lab=rw, ref_map=ref_map, tracks=tracks)
            probs_all = infer(model, device, recs)
            pair, vox = window_outputs(recs, probs_all, qg, miso_fn, qw, vw, rw,
                                       columns={"tracks": tracks, "measured": measured, "keep": keep, "ref_map": ref_map})
            n = len(vox["wrong"])
            line = (f"[{variant}] {group}/{key}: tracks {len(np.unique(tracks[tracks > 0]))} | voxel error strict {100 * vox['wrong'].mean():.2f}% "
                    f"tolerance-aware {100 * vox['tol_err3'].mean():.2f}% | swapped {100 * vox['swapped'].mean():.1f}%")
            if variant == "hex5":                                   # the frozen pipeline must be reproduced exactly
                with np.load(Path("results/expJ") / ("hcp" if group == "cal" else "blind") / f"{key}.npz") as z:
                    worst = max(float(np.max(np.abs(z[f"vox_{f}"].astype(np.float64) - vox[f].astype(np.float64)))) for f in ("wrong", "p_chosen", "tol_err3"))
                assert worst == 0.0, f"{key}: the hex5 variant does not reproduce the frozen dump (max diff {worst})"
                line += " | frozen dump reproduced (max diff 0)"
            np.savez_compressed(root / group / f"{key}.npz", **{f"pair_{a}": b for a, b in pair.items()},
                                **{f"vox_{a}": b for a, b in vox.items()}, density=measured_stats(qw, vw, rw, keep, miso_fn)["density"],
                                material=material, crystal=crystal, origin=np.array(origin))
            print(line, flush=True)


def evaluate(variant):
    root = Path("results/expL/hcp_fix") / variant
    cal = {p.stem: load_window(root / "cal", p.stem) for p in sorted((root / "cal").glob("*.npz"))}
    blind = {p.stem: load_window(root / "blind", p.stem) for p in sorted((root / "blind").glob("*.npz"))}
    # the envelope uses the density stored with the window: take the frozen dump's value (identical measured sections)
    for group, d in (("hcp", cal), ("blind", blind)):
        for k, w in d.items():
            with np.load(Path("results/expJ") / group / f"{k}.npz") as z:
                w["density"] = float(z["density"])
    loo = {}
    for h in sorted(cal):
        loo.update(evaluate_group({h: cal[h]}, {k: w for k, w in cal.items() if k != h}, single=True))
    rows = evaluate_group(blind, cal, single=True)
    out = [f"=== variant {variant}: SA-CRC voxel V0, calibration = 5 HCP calibration windows ===",
           "  leave-one-window-out inside the calibration windows (realized risk per held-out window; cov = 1 - risk)"]
    for ep in ("tol3", "strict"):
        for tag in ("10", "05"):
            v = np.array([loo[k][f"V0_{ep}_{tag}_risk"] for k in loo])
            out.append(f"    calibrated on {ep:6s} alpha=0.{tag}: viol {int((v > int(tag) / 100).sum())}/5 (worst {v.max():.4f}) | singleton {np.mean([loo[k][f'V0_{ep}_{tag}_singleton'] for k in loo]):.4f} | "
                       + " ".join(f"{k[-6:]} {100 * r[f'V0_{ep}_{tag}_singleton']:.0f}%" for k, r in loo.items()))
    out.append("  blind Ti64 window (one evaluation):")
    k, r = next(iter(rows.items()))
    for ep in ("tol3", "strict"):
        for tag in ("10", "05"):
            out.append(f"    calibrated on {ep:6s} alpha=0.{tag}: risk {r[f'V0_{ep}_{tag}_risk']:.4f} (cov {1 - r[f'V0_{ep}_{tag}_risk']:.4f}) singleton {r[f'V0_{ep}_{tag}_singleton']:.4f} "
                       f"| strict coverage of the same set {1 - r[f'V0_{ep}_{tag}_strict_risk']:.4f}")
    out.append(f"    voxel error of this reconstruction: strict {r['err_strict_all']:.4f} in-plane tolerance {r['err_tol_all']:.4f} 3D tolerance {r['err_tol3_all']:.4f}")
    if variant == "hex5":
        with_ref = json.loads(Path("results/expK/voxel_blind.json").read_text())
        stored = with_ref[k]
        d = max(abs(r[f"V0_{ep}_{tag}_{f}"] - stored[f"V0_{ep}_{tag}_{f}"]) for ep in ("tol3", "strict") for tag in ("10", "05") for f in ("risk", "singleton"))
        assert d == 0.0, f"hex5 does not reproduce results/expK/voxel_blind.json (max diff {d})"
        out.append("    check passed: identical to results/expK/voxel_blind.json")
    text = "\n".join(out)
    print(text)
    Path(f"results/expL/hcp_fix_{variant}.txt").write_text(text + "\n", encoding="utf-8")
    json.dump({"loo": loo, "blind": rows}, open(f"results/expL/hcp_fix_{variant}.json", "w"), indent=1)


if __name__ == "__main__":
    v = sys.argv[1]
    assert v in ("hex5", "hex2", "id5", "cubic5"), v
    if "--eval-only" not in sys.argv:
        dump(v)
    if "--check-only" not in sys.argv:
        evaluate(v)
