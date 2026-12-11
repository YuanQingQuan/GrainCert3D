"""ExpL step 7 (cubic dev windows, diagnostic): does a finer sectioning threshold reduce the tolerance-aware error?

expL found that the tolerance-aware residual is largely made of voxels whose reference label is no candidate's label
("novel": 51 % of NIST_IN718's residual), because tracks -- connected components of a <= 5 deg neighbour graph with
cross-section links -- merge reference grains.  Same test as expL_hcp_variants.py, on the cubic DEV windows only
(no blind window is touched): transport-winner error (no network, no certificate) under
  cub5   frozen: cubic symmetry, 5 deg
  cub2   cubic symmetry, 2 deg
  cub1   cubic symmetry, 1 deg
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import load_volume
from expB_shell_dataset import endpoint_reference_map
from expF_dev_and_freeze import load_cached_window
from expG_core import window_context
from expK_voxel_diag import ref_table
from expL_hcp_stages import tol_arrays

VARIANTS = {"cub5": 5.0, "cub2": 2.0, "cub1": 1.0}


def cand0_error(vol, origin, thr):
    qw, vw, rw, keep, measured, _ = window_context(vol[0], vol[1], vol[2], origin)
    tracks = s3d.track_sections(measured, vw[keep], thr)
    ref_map = endpoint_reference_map(tracks, rw, keep)
    recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal="cubic", ref_lab=rw, ref_map=ref_map, tracks=tracks)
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
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text(encoding="utf-8"))
    vols = {m: load_volume(m) for m in {v["material"] for v in meta.values()}}
    res = {}
    for k, v in meta.items():
        res[k] = {"material": v["material"]}
        for name, thr in VARIANTS.items():
            try:
                res[k][name] = cand0_error(vols[v["material"]], tuple(v["origin"]), thr)
            except Exception as exc:
                res[k][name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"{k:24s} {name:5s} {res[k][name]}", flush=True)
    json.dump(res, open("results/expL/cubic_variants_dev.json", "w"), indent=1)
    print("\ntransport-winner voxel error on the dev windows (strict / tolerance-aware / novel), %, pooled per specimen")
    mats = sorted({r["material"] for r in res.values()})
    print(f"   {'variant':6s} " + " ".join(f"{m[:10]:>26s}" for m in mats))
    for name in VARIANTS:
        cells = []
        for m in mats:
            accs = [r[name] for r in res.values() if r["material"] == m and "n" in r[name]]
            n = sum(a["n"] for a in accs)
            cells.append(f"{100 * sum(a['strict'] for a in accs) / n:7.2f} /{100 * sum(a['tol'] for a in accs) / n:6.2f} /{100 * sum(a['novel'] for a in accs) / n:6.2f}" if accs else "n/a")
        print(f"   {name:6s} " + " ".join(f"{c:>26s}" for c in cells))
    print("   per-window tolerance-aware error, cub5 -> cub2 -> cub1:")
    for k, r in res.items():
        print(f"     {k:24s} " + " -> ".join(f"{100 * r[name]['tol'] / r[name]['n']:.2f}" if "n" in r[name] else "ERR" for name in VARIANTS))


if __name__ == "__main__":
    main()
