"""ExpL step 5 (HCP calibration windows, diagnostic): which grain-sectioning rule keeps the reference labels reachable?

expL_hcp_tracks.py: the frozen hexagonal sectioning merges different reference grains into one track (21 reference
grains of the blind window are nobody's dominant label; 10.8 % of hidden voxels carry a label no candidate offers),
a cubic-symmetry sectioning merges far less (3.2 %).  Variants compared here by the error of the transport winner
alone (no network, no certificate) on the five HCP calibration windows -- the only HCP data a design may use -- and,
descriptively, on the blind window:
  hex5     frozen: connected components of the <= 5 deg neighbour graph under hexagonal symmetry + cross-section links
  hex2     same with a 2 deg threshold
  id5      same with a 5 deg threshold and NO symmetry reduction (identity only)
  cubic5   cubic symmetry everywhere (the sectioning of the earlier LightGBM feature line)
Errors: pre-registered strict voxel error and amendment-6 tolerance-aware error (label level).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import symm_shell_3d as s3d
from expB_shell_dataset import endpoint_reference_map
from expB_shell_test import specimen_registry
from exp4_hybrid_indep import window_grid
from expG_core import window_context
from expK_voxel_diag import ref_table
from expL_hcp_stages import tol_arrays
from hexagonal import HEX_SYM_QUATS

IDENTITY = np.array([[1.0, 0.0, 0.0, 0.0]])


def cand0_error(q, valid, ref_lab, origin, variant):
    qw, vw, rw, keep, measured, _ = window_context(q, valid, ref_lab, origin)
    crys = "cubic" if variant == "cubic5" else "hexagonal"
    if variant == "hex5":
        tracks = s3d.track_sections(measured, vw[keep], sym_quats=HEX_SYM_QUATS)
    elif variant == "hex2":
        tracks = s3d.track_sections(measured, vw[keep], 2.0, sym_quats=HEX_SYM_QUATS)
    elif variant == "id5":
        tracks = s3d.track_sections(measured, vw[keep], 5.0, sym_quats=IDENTITY)
    else:
        tracks = s3d.track_sections(measured, vw[keep])
    ref_map = endpoint_reference_map(tracks, rw, keep)
    recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crys, ref_lab=rw, ref_map=ref_map, tracks=tracks)
    rtab = ref_table(recs, tracks, rw, keep)
    acc = {"n": 0, "strict": 0, "tol": 0, "novel": 0, "tracks": int(len(np.unique(tracks[tracks > 0])))}
    for r in recs:
        lo, hi = r["lo"], r["hi"]
        vt = r["valid_tgt"]
        _, tol = tol_arrays(r, rw, lo, hi, np.zeros_like(r["target_cls"]), rtab, r["correct1"] < 0.5)
        acc["n"] += int(vt.sum())
        acc["strict"] += int((vt & (r["correct1"] < 0.5)).sum())
        acc["tol"] += int((vt & tol).sum())
        acc["novel"] += int((vt & (r["target_cls"] >= 4)).sum())
    return acc


def main():
    reg = specimen_registry()
    jobs = []
    for path in sorted(Path("data/processed/ti64_cal").glob("Ti64Cal_*.npz")):
        with np.load(path) as z:
            jobs.append((path.stem, z["quat"], z["mask"].astype(bool), z["lab"], (0, 0, 0), "cal"))
    q, valid, ref_lab = reg["Ti64BisQue"]["loader"]()
    for origin in window_grid(valid.shape):
        jobs.append((f"Ti64BisQue_w{origin[0]}_{origin[1]}_{origin[2]}", q, valid, ref_lab, origin, "blind"))
    res = {}
    for name, q, valid, ref_lab, origin, group in jobs:
        res[name] = {"group": group}
        for variant in ("hex5", "hex2", "id5", "cubic5"):
            try:
                res[name][variant] = cand0_error(q, valid, ref_lab, origin, variant)
            except Exception as exc:                      # report, do not hide
                res[name][variant] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{name:24s} {variant:7s} {res[name][variant]}", flush=True)
    json.dump(res, open("results/expL/hcp_variants.json", "w"), indent=1)
    print("\ntransport-winner voxel error (strict / tolerance-aware / novel), % ; calibration windows first")
    for variant in ("hex5", "hex2", "id5", "cubic5"):
        print(f"  {variant}")
        for group in ("cal", "blind"):
            accs = [v[variant] for v in res.values() if v["group"] == group and "n" in v[variant]]
            if accs:
                n = sum(a["n"] for a in accs)
                print(f"    {group:5s} pooled {100 * sum(a['strict'] for a in accs) / n:6.2f} / {100 * sum(a['tol'] for a in accs) / n:6.2f} / {100 * sum(a['novel'] for a in accs) / n:6.2f}"
                      " | per-window tolerance-aware " + " ".join(f"{100 * a['tol'] / a['n']:.2f}" for a in accs) + f" | tracks {sum(a['tracks'] for a in accs)}")


if __name__ == "__main__":
    main()
