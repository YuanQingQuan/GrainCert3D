"""ExpL step 10 (blind windows, diagnostic): how much of the voxel error is a reference-definition error?

expL step 9 measured, reconstruction free, that 48.5 % (BeladiFerrite) and 60.6 % (SmallIN100) of the reference
boundaries on the measured sections carry less than 2 deg of measured misorientation -- the reference segmentation
splits regions that the orientation field cannot tell apart (Al1050 0.7 %, Ti64 1.4 %).  This script asks the
matching question about the error itself: for every strictly wrong voxel, compare the mean measured orientation of
its TRUE reference label with that of its PREDICTED reference label.  A misorientation below 5 deg means no
orientation-based method could have chosen differently: the error is a reference-definition error, not a
reconstruction error.  Both endpoints (strict, 26-neighbour tolerance) are split this way.
Scoring only; nothing is selected or re-thresholded.  Blind windows are read through their cached dumps (results/expJ).
Usage: python scripts/expL_refdef.py [blind|dev]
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
from expB_shell_dataset import endpoint_reference_map
from expB_shell_test import load_al1050, specimen_registry
from expG_core import window_context
from expG_certify import load_window
from expK_voxel_eval import error
from hexagonal import disorientation as hex_miso

BLIND = ["BeladiFerrite", "AA6014_IA_interior", "AA6014_NoIA", "SmallIN100", "Al1050", "Ti64BisQue"]


def label_orientations(qw, vw, rw, keep, miso_fn):
    """Mean measured orientation per reference label, from the measured sections (labels seen there only).

    Vectorised: one sort by label over all measured sections, then a segmented mean.  No minimum size -- the
    sub-grains that the sectioning merges are small by definition.
    """
    sec = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)
    labs, quats = [], []
    for z in sec:
        ok = vw[z] & (rw[z] > 0)
        labs.append(rw[z][ok].astype(np.int64))
        quats.append(qw[z][ok].astype(np.float64))
    labs, quats = np.concatenate(labs), np.concatenate(quats)
    if not len(labs):
        return {}
    order = np.argsort(labs, kind="stable")
    labs, quats = labs[order], quats[order]
    ids, starts = np.unique(labs, return_index=True)
    sums = np.add.reduceat(quats, starts, axis=0)
    out = {}
    for lab, s in zip(ids, sums):
        n = np.linalg.norm(s)
        if n > 1e-9:
            out[int(lab)] = (s / n).astype(np.float32)
    return out


def volume(name):
    if name == "Al1050":
        return load_al1050()
    if name in ("PureIron", "E309L", "NIST_IN718"):
        return load_volume(name)
    return specimen_registry()[name]["loader"]()


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "blind"
    root = Path("results/expJ") / group
    rows, totals = {}, {}
    for p in sorted(root.glob("*.npz")):
        key = p.stem
        w = load_window(root, key)
        mat = w["material"]
        hexa = str(w.get("crystal", "cubic")) == "hexagonal"
        miso = hex_miso if hexa else cr.misorientation_angle
        q, valid, ref = volume(mat)
        origin = tuple(int(v) for v in w["origin"]) if "origin" in w else (0, 0, 0)
        qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref, origin, None)
        lab_q = label_orientations(qw, vw, rw, keep, miso)
        pred, true = w["vox_pred_ref"].astype(int), w["vox_true_ref"].astype(int)
        strict, tol = error(w, "strict"), error(w, "tol3")
        # vectorised: build a dense table over the labels present, then one misorientation call on the wrong voxels
        ids = sorted(set(pred.tolist()) | set(true.tolist()))
        table = {lab: i for i, lab in enumerate(ids)}
        qtab = np.zeros((len(ids), 4), np.float32)
        qtab[:, 0] = 1.0
        seen = np.zeros(len(ids), bool)
        for lab, q in lab_q.items():
            if lab in table:
                qtab[table[lab]] = q
                seen[table[lab]] = True
        pi, ti = np.array([table.get(int(v), -1) for v in pred]), np.array([table.get(int(v), -1) for v in true])
        ok = (pi >= 0) & (ti >= 0) & seen[np.maximum(pi, 0)] & seen[np.maximum(ti, 0)]
        invisible = np.zeros(len(pred), bool)
        idx = np.flatnonzero(ok)
        if len(idx):
            invisible[idx] = miso(qtab[pi[idx]], qtab[ti[idx]]) < 5.0
        r = {"material": mat, "n": int(len(pred)), "strict": int(strict.sum()), "tol": int(tol.sum()),
             "strict_inv": int((strict & invisible).sum()), "tol_inv": int((tol & invisible).sum()),
             "mis_pred": int((pred != true).sum())}
        rows[key] = r
        t = totals.setdefault(mat, {k: 0 for k in ("n", "strict", "tol", "strict_inv", "tol_inv", "mis_pred")})
        for k in t:
            t[k] += r[k]
        print(f"{key:24s} strict {100 * r['strict'] / r['n']:5.2f}% (invisible-label {100 * r['strict_inv'] / r['n']:5.2f}) "
              f"tolerance {100 * r['tol'] / r['n']:5.2f}% (invisible-label {100 * r['tol_inv'] / r['n']:5.2f})", flush=True)
    print("\nvoxel error split by whether the true and the predicted reference labels have the same mean orientation (<5 deg):")
    print(f"   {'specimen':20s} | {'strict error':>22s} | {'tolerance-aware error':>24s}")
    print(f"   {'':20s} | {'total':>7s} {'invisible':>7s} {'share':>7s} | {'total':>8s} {'invisible':>9s} {'share':>7s}")
    for mat, t in sorted(totals.items()):
        n = t["n"]
        print(f"   {mat:20s} | {100 * t['strict'] / n:6.2f}% {100 * t['strict_inv'] / n:7.2f}% {100 * t['strict_inv'] / max(t['strict'], 1):6.1f}% | "
              f"{100 * t['tol'] / n:7.2f}% {100 * t['tol_inv'] / n:8.2f}% {100 * t['tol_inv'] / max(t['tol'], 1):6.1f}%")
    json.dump({"rows": rows, "totals": totals}, open(f"results/expL/refdef_{group}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
