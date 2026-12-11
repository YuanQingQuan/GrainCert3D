"""ExpL step 3 (HCP, diagnostic): which stage makes the hexagonal pipeline worse than a cubic-symmetry transport baseline?

expL_lgbm_tol.py found, on the one blind HCP window, that the transport winner of the earlier LightGBM feature line
(cubic-symmetry grain sectioning) has a voxel error of 18.2 % (strict) / 4.7 % (tolerance-aware), while the frozen
hexagonal pipeline (hex-symmetry sectioning + gated network) has 24.0 % / 12.6 %.  This script separates, on the five
HCP calibration windows (the only HCP data a design may use) and, descriptively, on the blind window:
  hex cand0        transport winner of the frozen hexagonal pipeline, network never applied
  hex gated        the frozen reconstruction (network swaps accepted when the margin passes GATE)
  hex argmax       the network's most probable candidate everywhere (no gate)
  cubic cand0      transport winner with cubic-symmetry sectioning and cubic disorientation everywhere
Errors are the pre-registered strict voxel error and the amendment-6 tolerance-aware error (label level, 26 neighbours).
No threshold, gate or certificate is selected here.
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
from expB_shell_dataset import endpoint_reference_map
from expG_core import GATE, _win, window_context
from expJ_bnd_dump import jobs_blind, jobs_hcp
from expK_voxel_diag import load_probs, ref_table
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation


def tol_arrays(r, rw, lo, hi, pred_k, rtab, wrong):
    """Strict (class level) and tolerance-aware (label level) error arrays of a per-voxel class choice `pred_k`."""
    ref_sl = r["ref_slice"]
    nz, ny, nx = ref_sl.shape
    pr = rtab[np.take_along_axis(r["cand_ids"], pred_k[..., None], axis=-1)[..., 0]]
    own = (pr > 0) & (pr == ref_sl)
    near = np.zeros_like(own)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yd, ys = _win(ny, dy)
            xd, xs = _win(nx, dx)
            near[:, yd, xd] |= ref_sl[:, ys, xs] == pr[:, yd, xd]
    ref_ext = rw[lo:hi + 1]
    for dz in (-1, 1):
        src = ref_ext[1 + dz:1 + dz + nz]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yd, ys = _win(ny, dy)
                xd, xs = _win(nx, dx)
                near[:, yd, xd] |= src[:, ys, xs] == pr[:, yd, xd]
    return wrong, wrong & ~own & ~(near & (pr > 0))


def run(job, group, key):
    q, valid, ref_lab, crystal, material, origin = job
    miso_fn = hex_disorientation
    qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, HEX_SYM_QUATS)
    out = {}
    probs_all = load_probs(group, key) if group == "blind" else None
    variants = (("hex", "hexagonal", tracks, HEX_SYM_QUATS), ("cubic", "cubic", s3d.track_sections(measured, vw[keep]), None))
    for vname, crys, tr, sym in variants:
        ref_map = endpoint_reference_map(tr, rw, keep)
        recs, _, qg = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crys, ref_lab=rw, ref_map=ref_map, tracks=tr)
        rtab = ref_table(recs, tr, rw, keep)
        acc = {s: {"n": 0, "strict": 0, "tol": 0, "chosen": 0, "novel": 0} for s in ("cand0", "gated", "argmax")}
        for i, r in enumerate(recs):
            lo, hi = r["lo"], r["hi"]
            vt = r["valid_tgt"]
            pk0 = np.zeros_like(r["target_cls"])
            strict0, tol0 = tol_arrays(r, rw, lo, hi, pk0, rtab, r["correct1"] < 0.5)
            acc["cand0"]["n"] += int(vt.sum())
            acc["cand0"]["strict"] += int((vt & strict0).sum())
            acc["cand0"]["tol"] += int((vt & tol0).sum())
            acc["cand0"]["novel"] += int((vt & (r["target_cls"] >= 4)).sum())
            if vname == "hex" and probs_all is not None:
                probs = probs_all[i]
                p4 = probs[..., :4]
                k_best = p4.argmax(axis=-1)
                p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
                for s, pk in (("gated", np.where((p_best - p4[..., 0]) >= GATE, k_best, 0)), ("argmax", k_best)):
                    wrong = np.where(pk != 0, pk != r["target_cls"], r["correct1"] < 0.5)
                    _, tol = tol_arrays(r, rw, lo, hi, pk, rtab, wrong)
                    acc[s]["n"] += int(vt.sum())
                    acc[s]["strict"] += int((vt & wrong).sum())
                    acc[s]["tol"] += int((vt & tol).sum())
                    acc[s]["chosen"] += int((vt & (pk != 0)).sum())
        out[vname] = acc
    return out


def main():
    res = {}
    for group, jobs in (("hcp", {k: v for k, v in jobs_hcp()}), ("blind", {k: v for k, v in jobs_blind() if v[3] == "hexagonal"})):
        for key, job in jobs.items():
            res[f"{group}/{key}"] = run(job, group, key)
            print(f"[{group}] {key} done", flush=True)
    print("\nvoxel error on HCP windows (%, over valid hidden voxels): strict / tolerance-aware; 'novel' = true label in no candidate")
    for key, out in res.items():
        print(f"  {key}")
        for vname, acc in out.items():
            n = acc["cand0"]["n"]
            print(f"    {vname:6s} " + " | ".join(f"{s} {100 * acc[s]['strict'] / acc[s]['n']:.2f} / {100 * acc[s]['tol'] / acc[s]['n']:.2f}" + (f" (swapped {100 * acc[s]['chosen'] / n:.1f}%)" if acc[s]["chosen"] else "") for s in acc if acc[s]["n"])
                  + f" | novel {100 * acc['cand0']['novel'] / n:.2f}%")
    json.dump(res, open("results/expL/hcp_stages.json", "w"), indent=1)


if __name__ == "__main__":
    main()
