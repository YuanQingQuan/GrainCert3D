"""ExpL step 4 (HCP, diagnostic): why does hexagonal grain sectioning lose reference grains?

expL_hcp_stages.py: with hexagonal sectioning 10.8 % of the blind window's hidden voxels carry a reference label
that is no candidate's label ("novel"), against 3.2 % with cubic sectioning; 97-99 % of the reference boundaries are
>= 5 deg under hexagonal symmetry too, so the labels themselves are not "sub-grains".  Tracks are built in two steps
(observed.track_sections): per-section connected components under a <= 5 deg neighbour graph, then reciprocal
best-overlap links between adjacent sections when the mean orientations are within 5 deg.  This script measures,
for both symmetries, how many reference grains disappear at each step (a grain is "lost" when no component / track
has it as its dominant reference label), and what the lost grains look like.
Reference labels and measured sections only; no reconstruction, no certificate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
from expB_shell_dataset import endpoint_reference_map
from expG_core import window_context
from hexagonal import HEX_SYM_QUATS, disorientation as hex_miso
from observed import _section_labels, track_sections


def lost(field, rw, sec, names):
    """Grains present on the measured sections that are nobody's dominant label; hidden voxels carrying them."""
    present = set()
    for z in sec:
        present |= set(np.unique(rw[z][rw[z] > 0]).tolist())
    dom = set(endpoint_reference_map(field, rw, sec).values())
    lost_ids = present - dom
    hid = np.ones(rw.shape[0], bool)
    hid[sec] = False
    hid_vox = hid[:, None, None] & np.ones(rw.shape[1:], bool)
    hid_vox = np.broadcast_to(hid[:, None, None], rw.shape)
    n_hidden_valid = int((hid_vox & (rw > 0)).sum())
    n_lost_hidden = int((hid_vox & np.isin(rw, list(lost_ids))).sum()) if lost_ids else 0
    return {"present": len(present), "lost": len(lost_ids), "lost_ids": sorted(int(i) for i in lost_ids),
            "hidden_lost_frac": n_lost_hidden / max(n_hidden_valid, 1), "n_hidden_valid": n_hidden_valid}


def main():
    reg = __import__("expB_shell_test").specimen_registry()
    jobs = []
    for path in sorted(Path("data/processed/ti64_cal").glob("Ti64Cal_*.npz")):
        with np.load(path) as z:
            jobs.append((path.stem, z["quat"], z["mask"].astype(bool), z["lab"], (0, 0, 0)))
    q, valid, ref_lab = reg["Ti64BisQue"]["loader"]()
    from exp4_hybrid_indep import window_grid
    for origin in window_grid(valid.shape):
        jobs.append((f"Ti64BisQue_w{origin[0]}_{origin[1]}_{origin[2]}", q, valid, ref_lab, origin))
    stages = json.loads(Path("results/expL/hcp_stages.json").read_text())
    out = {}
    print("reference grains on the measured sections that no component / track represents (dominant label), and the hidden voxels carrying them")
    print(f"   {'window':24s} {'sym':6s} {'grains':>6s} | {'2D comps':>8s} {'lost':>5s} {'hidden vox lost':>15s} | {'tracks':>6s} {'lost':>5s} {'hidden vox lost':>15s} | {'novel (cand.)':>12s}")
    for name, q, valid, ref_lab, origin in jobs:
        qw, vw, rw, keep, measured, _ = window_context(q, valid, ref_lab, origin)
        sec = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)
        res = {}
        for sname, sym in (("hex", HEX_SYM_QUATS), ("cubic", None)):
            comp = np.zeros(measured.shape[:3], np.int32)
            off = 0
            for i in range(len(sec)):
                local = _section_labels(measured[i], vw[sec[i]], 5.0, sym_quats=sym)
                comp[i] = local + off
                off += int(local.max())
            tr = track_sections(measured, vw[keep], sym_quats=sym)
            res[sname] = {"2d": lost(comp, rw, sec, None), "trk": lost(tr, rw, sec, None)}
        group = "hcp" if name.startswith("Ti64Cal") else "blind"
        nov = 100 * stages[f"{group}/{name}"]["hex"]["cand0"]["novel"] / stages[f"{group}/{name}"]["hex"]["cand0"]["n"]
        for sname in ("hex", "cubic"):
            a, b = res[sname]["2d"], res[sname]["trk"]
            print(f"   {name:24s} {sname:6s} {a['present']:6d} | {a['present'] - a['lost'] + a['lost']:8d} {a['lost']:5d} {100 * a['hidden_lost_frac']:14.2f}% | "
                  f"{b['present'] - b['lost'] + b['lost']:6d} {b['lost']:5d} {100 * b['hidden_lost_frac']:14.2f}% | {nov if sname == 'hex' else float('nan'):11.2f}%")
            # number of components / tracks
        out[name] = {s: {k: {kk: vv for kk, vv in v.items() if kk != "lost_ids"} for k, v in res[s].items()} for s in res}
    print("\n   (the '2D comps' / 'tracks' columns hold the number of reference grains present; component counts follow)")
    for name, q, valid, ref_lab, origin in jobs:
        qw, vw, rw, keep, measured, _ = window_context(q, valid, ref_lab, origin)
        sec = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)
        line = f"   {name:24s}"
        for sname, sym in (("hex", HEX_SYM_QUATS), ("cubic", None)):
            tr = track_sections(measured, vw[keep], sym_quats=sym)
            line += f"  {sname}: tracks {len(np.unique(tr[tr > 0]))}"
        print(line)
    json.dump(out, open("results/expL/hcp_tracks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
