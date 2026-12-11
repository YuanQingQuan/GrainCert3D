"""ExpK step 1 (dev, diagnostic): how much of the voxel error is +-1 voxel position uncertainty?

A. Reconstruction free (reference grain labels only).  The most defensible label interpolations between two
   measured sections 4 slices apart are
     "column"  : the hidden voxel keeps the grain seen in the same in-plane column at BOTH measured slices
     "nearest" : the hidden voxel keeps the grain of the nearest measured slice in its column
   For every hidden voxel where the rule applies, measure how often the hidden reference label differs, and how
   often the rule's grain is nevertheless present within the 8 in-plane neighbours of the hidden slice.
B. With the frozen reconstruction (results/expJ/dev): strict voxel error vs the tolerance-aware one, split by
   shell (a true in-plane neighbour has another grain) and interior.
C. (dev only, diagnostic; no blind evaluation) The same column rule as a prior on the network's own top-4
   candidates: where the column holds one grain at BOTH measured slices and that grain is among the candidates,
   take it; elsewhere keep the network's choice.  Compares the network's grain choice with the rule on exactly
   the same voxels.  Uses the out-of-fold probabilities of results/expJ/dev.
D. (dev only, diagnostic) Direction of the +-1 voxel discrepancy.  A tolerance endpoint is defensible only if the
   discrepancy has no systematic direction: a reconstruction shifted by one voxel, or always lagging behind a
   moving boundary, should be repaired rather than tolerated.  In-plane: histogram of the 8 neighbour directions
   over the strictly wrong voxels whose predicted grain occupies that neighbour.  Along z: for the wrong voxels
   removed only by the 3D tolerance, whether the predicted grain sits in the slice below, above or both, by
   position inside the gap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from exp4_hybrid_indep import load_volume
from expB_shell_dataset import endpoint_reference_map
from expF_dev_and_freeze import load_cached_window
from expG_certify import load_window
from expG_core import GATE, _win, window_context

DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))     # (dy, dx) of the 8 in-plane neighbours


def near8(mask: np.ndarray) -> np.ndarray:
    """True where some 8-neighbour (not the voxel itself) is True."""
    p = np.pad(mask, 1)
    d = np.zeros_like(mask)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            d |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return d


def main():
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    vols = {m: load_volume(m) for m in {v["material"] for v in meta.values()}}
    keep = np.append(np.arange(0, 64, 4), 63)
    acc = {}
    for k, v in meta.items():
        q, valid, ref = vols[v["material"]]
        qw, vw, rw, *_ = window_context(q, valid, ref, tuple(v["origin"]))
        a = acc.setdefault(v["material"], {r: [0, 0, 0] for r in ("column", "nearest")})     # n, errors, errors with the grain within 1 voxel
        for lo, hi in zip(keep[:-1], keep[1:]):
            same = (rw[lo] == rw[hi]) & (rw[lo] > 0) & vw[lo] & vw[hi]
            for z in range(lo + 1, hi):
                near = lo if (z - lo) <= (hi - z) else hi
                for rule, grain, applies in (("column", rw[lo], same), ("nearest", rw[near], vw[near])):
                    ok = applies & vw[z]
                    err = ok & (rw[z] != grain)
                    a[rule][0] += int(ok.sum())
                    a[rule][1] += int(err.sum())
                    a[rule][2] += int((err & near8(rw[z] == grain)).sum())
    print("A. reconstruction free (dev windows, reference labels): voxel error of the two simplest interpolations")
    print("   rule      specimen   n          error   | of the errors: rule's grain within 1 in-plane voxel | residual (no such grain within 1 voxel)")
    for m, a in acc.items():
        for rule in ("column", "nearest"):
            n, e, p = a[rule]
            print(f"   {rule:9s}  {m:10s} {n:9d}  {100 * e / n:6.2f}%  | {100 * p / max(e, 1):5.1f}%  | {100 * (e - p) / n:.2f}% of voxels")
    print("\nB. with the reconstruction (results/expJ/dev): strict vs tolerance-aware voxel error, by shell / interior")
    print(f"   {'window':26s} {'n':>7s} {'shell%':>6s} | strict all / shell / interior | tolerant all / shell / interior | share of strict errors removed by tolerance")
    for k in meta:
        w = load_window(Path("results/expJ/dev"), k)
        e, t, sh = w["vox_wrong"].astype(bool), w["vox_tol_err"].astype(bool), w["vox_shell"].astype(bool)
        print(f"   {k:26s} {len(e):7d} {100 * sh.mean():6.1f} | {100 * e.mean():5.2f} / {100 * e[sh].mean():5.2f} / {100 * e[~sh].mean():5.2f} "
              f"| {100 * t.mean():5.2f} / {100 * t[sh].mean():5.2f} / {100 * t[~sh].mean():5.2f} | {100 * (e & ~t).sum() / max(e.sum(), 1):5.1f}% "
              f"(error mass in the shell: {100 * e[sh].sum() / max(e.sum(), 1):.1f}%)")
    print("\n   decomposition of the strict voxel error (all 13 dev windows pooled; % of all hidden voxels): shell = a true in-plane neighbour has another grain")
    tot = {n: 0 for n in ("n", "s_in", "s_3d", "s_res", "i_in", "i_3d", "i_res")}
    for k in meta:
        w = load_window(Path("results/expJ/dev"), k)
        e, t, t3, sh = (w[n].astype(bool) for n in ("vox_wrong", "vox_tol_err", "vox_tol_err3", "vox_shell"))
        parts = {"s_in": e & sh & ~t, "s_3d": e & sh & t & ~t3, "s_res": e & sh & t3, "i_in": e & ~sh & ~t, "i_3d": e & ~sh & t & ~t3, "i_res": e & ~sh & t3}
        tot["n"] += len(e)
        for n, f in parts.items():
            tot[n] += int(f.sum())
    n, e_all = tot["n"], sum(tot[c] for c in ("s_in", "s_3d", "s_res", "i_in", "i_3d", "i_res"))
    print(f"   {'':22s} {'removed by in-plane tolerance':>30s} {'removed only by the 3D tolerance':>33s} {'residual':>9s}")
    for row, pre in (("shell voxels", "s_"), ("interior voxels", "i_")):
        print(f"   {row:22s} " + " ".join(f"{100 * tot[pre + c] / n:14.2f}% ({100 * tot[pre + c] / e_all:4.1f}% of errors)" for c in ("in", "3d", "res")))
    json.dump(tot, open("results/expK/voxel_error_decomposition_dev.json", "w"), indent=1)
    json.dump(acc, open("results/expK/voxel_diag_dev.json", "w"), indent=1)
    print("\nC. the column rule as a prior on the network's own candidates (dev, out-of-fold probabilities)")
    print(f"   {'specimen':10s} {'rule applies to':>14s} | strict voxel error (class): network -> hybrid, on the rule voxels / all voxels | label error on the rule voxels: network / column rule / hybrid | overrides: network wrong -> hybrid wrong")
    col = {}
    for k, v in meta.items():
        a = column_prior(v, vols[v["material"]], k)
        c = col.setdefault(v["material"], {n: 0 for n in a})
        for n in a:
            c[n] += a[n]
    for m, c in col.items():
        n, ru = c["n"], c["rule"]
        print(f"   {m:10s} {100 * ru / n:13.1f}% | {100 * c['net_wrong_rule'] / ru:5.2f}% -> {100 * c['hyb_wrong_rule'] / ru:5.2f}% / {100 * c['net_wrong'] / n:5.2f}% -> {100 * c['hyb_wrong'] / n:5.2f}% | "
              f"{100 * c['net_lab_rule'] / ru:.2f}% / {100 * c['rule_lab_rule'] / ru:.2f}% / {100 * c['hyb_lab_rule'] / ru:.2f}% | "
              f"{100 * c['override'] / ru:.1f}% of the rule voxels: {100 * c['net_wrong_override'] / max(c['override'], 1):.1f}% -> {100 * c['hyb_wrong_override'] / max(c['override'], 1):.1f}%")
    json.dump(col, open("results/expK/voxel_column_prior_dev.json", "w"), indent=1)
    print("\nD. direction of the +-1 voxel discrepancy between the frozen reconstruction and the reference (dev)")
    print("   in-plane: share of the matched neighbour directions over strictly wrong voxels with the predicted grain in an in-plane neighbour")
    print(f"   {'specimen':10s} " + " ".join(f"({dy:+d},{dx:+d})".rjust(8) for dy, dx in DIRS) + " | -y vs +y | -x vs +x")
    disp = {}
    for k, v in meta.items():
        a = displacement(v, vols[v["material"]], k)
        for name in a:
            disp.setdefault(v["material"], {}).setdefault(name, np.zeros_like(a[name]))
            disp[v["material"]][name] += a[name]
    for m, a in disp.items():
        d, s = a["plane"], a["plane"].sum()
        colsum = lambda dx: d[[i for i, e in enumerate(DIRS) if e[1] == dx]].sum()
        rowsum = lambda dy: d[[i for i, e in enumerate(DIRS) if e[0] == dy]].sum()
        print(f"   {m:10s} " + " ".join(f"{100 * x / max(s, 1):7.1f}%" for x in d) + f" | {100 * rowsum(-1) / max(s, 1):4.1f} vs {100 * rowsum(1) / max(s, 1):4.1f} | {100 * colsum(-1) / max(s, 1):4.1f} vs {100 * colsum(1) / max(s, 1):4.1f}")
        bs = a["by_slice"]
        print(f"   {'':10s} per hidden slice, among the in-plane matches with that axis component: " + "; ".join(
            f"slice {j + 1}: -y/+y {100 * bs[j, 0, 0] / max(bs[j, 0].sum(), 1):.0f}/{100 * bs[j, 0, 1] / max(bs[j, 0].sum(), 1):.0f}, -x/+x {100 * bs[j, 1, 0] / max(bs[j, 1].sum(), 1):.0f}/{100 * bs[j, 1, 1] / max(bs[j, 1].sum(), 1):.0f} (n={int(bs[j].sum())})" for j in range(3) if bs[j].sum()))
        z = a["z"]
        print(f"   {'':10s} along z (wrong voxels removed only by the 3D tolerance), by position inside the gap: " + "; ".join(
            f"slice {j + 1}: below {100 * z[j, 0] / max(z[j].sum(), 1):.0f}% / above {100 * z[j, 1] / max(z[j].sum(), 1):.0f}% / both {100 * z[j, 2] / max(z[j].sum(), 1):.0f}% (n={int(z[j].sum())})" for j in range(3) if z[j].sum()))
    json.dump({m: {n: a[n].tolist() for n in a} for m, a in disp.items()}, open("results/expK/voxel_displacement_dev.json", "w"), indent=1)


def ref_table(recs: list, tracks, rw, keep) -> np.ndarray:
    """track id -> reference grain label on the measured sections (0 if unmapped)."""
    gmax = max(int(r["cand_ids"].max()) for r in recs)
    rtab = np.zeros(gmax + 1, np.int64)
    for g, lab in endpoint_reference_map(tracks, rw, keep).items():
        if 0 <= int(g) <= gmax:
            rtab[int(g)] = int(lab)
    return rtab


def load_probs(group: str, key: str) -> list:
    with np.load(Path("results/expJ") / group / f"{key}.npz", allow_pickle=True) as z:
        return [np.asarray(p, np.float32) for p in z["probs"]]


def network_choice(probs: np.ndarray, r: dict):
    """The network's class per voxel and its strict error, exactly as in expG_core.window_outputs."""
    p4 = probs[..., :4]
    k_best = p4.argmax(axis=-1)
    p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
    pred_k = np.where((p_best - p4[..., 0]) >= GATE, k_best, 0)
    wrong = np.where(pred_k != 0, pred_k != r["target_cls"], r["correct1"] < 0.5)
    pred_ref_tab = np.take_along_axis(r["cand_ids"], pred_k[..., None], axis=-1)[..., 0]
    return pred_k, wrong, pred_ref_tab


def displacement(v: dict, vol, key: str) -> dict:
    """Counts for part D over one dev window: "plane" = in-plane direction histogram, "z" = (gap position, below/above/both)."""
    recs, _, _ = load_cached_window(Path(v["file"]))
    q, valid, ref = vol
    qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref, tuple(v["origin"]))
    rtab = ref_table(recs, tracks, rw, keep)
    out = {"plane": np.zeros(len(DIRS), np.int64), "z": np.zeros((3, 3), np.int64), "by_slice": np.zeros((3, 2, 2), np.int64)}   # by_slice: (gap position, (y, x), (toward -, +))
    for r, probs in zip(recs, load_probs("dev", key)):
        lo, hi = r["lo"], r["hi"]
        _, wrong, pred_gid = network_choice(probs, r)
        ref_sl = r["ref_slice"]
        pred_ref = rtab[pred_gid]
        # strictly wrong voxels with a VALID reference label only (r["valid_tgt"]): voxels whose truth is unindexed
        # would otherwise be counted whenever a neighbour carries the predicted grain, i.e. along the edge of every
        # unindexed region -- a spurious, window-specific direction (correction of 2026-12-05, see expL)
        base = wrong & r["valid_tgt"] & (pred_ref > 0) & (pred_ref != ref_sl)
        ny, nx = ref_sl.shape[1:]
        near = np.zeros_like(base)
        for i, (dy, dx) in enumerate(DIRS):
            yd, ys = _win(ny, dy)
            xd, xs = _win(nx, dx)
            m = np.zeros_like(base)
            m[:, yd, xd] = base[:, yd, xd] & (ref_sl[:, ys, xs] == pred_ref[:, yd, xd])
            near |= m
            out["plane"][i] += int(m.sum())
            for j in range(ref_sl.shape[0]):                      # the same count per hidden slice, toward - / + of each axis
                if dy:
                    out["by_slice"][j, 0, int(dy > 0)] += int(m[j].sum())
                if dx:
                    out["by_slice"][j, 1, int(dx > 0)] += int(m[j].sum())
        ref_ext = rw[lo:hi + 1]
        nz, below, above = ref_sl.shape[0], np.zeros_like(base), np.zeros_like(base)
        for dy, dx in ((0, 0),) + DIRS:
            yd, ys = _win(ny, dy)
            xd, xs = _win(nx, dx)
            below[:, yd, xd] |= ref_ext[:nz][:, ys, xs] == pred_ref[:, yd, xd]
            above[:, yd, xd] |= ref_ext[2:2 + nz][:, ys, xs] == pred_ref[:, yd, xd]
        for j in range(nz):
            zin = base[j] & ~near[j]
            out["z"][j] += (int((zin & below[j] & ~above[j]).sum()), int((zin & above[j] & ~below[j]).sum()), int((zin & below[j] & above[j]).sum()))
    return out


def column_prior(v: dict, vol, key: str) -> dict:
    """Counts for part C over one dev window (every number is a number of valid hidden voxels)."""
    recs, _, _ = load_cached_window(Path(v["file"]))
    q, valid, ref = vol
    qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref, tuple(v["origin"]))
    rtab = ref_table(recs, tracks, rw, keep)
    names = ("n", "rule", "net_wrong", "hyb_wrong", "net_wrong_rule", "hyb_wrong_rule", "net_lab_rule", "hyb_lab_rule", "rule_lab_rule",
             "override", "net_wrong_override", "hyb_wrong_override")
    c = {n: 0 for n in names}
    for r, probs in zip(recs, load_probs("dev", key)):
        lo, hi = r["lo"], r["hi"]
        pred_k, _, pred_gid = network_choice(probs, r)
        cand_ref = rtab[r["cand_ids"]]
        col = rw[lo]
        col_ok = (rw[lo] == rw[hi]) & (rw[lo] > 0) & vw[lo] & vw[hi]                     # the rule applies in this column
        hit = (cand_ref == col[None, ..., None]) & (cand_ref > 0)
        use = col_ok[None] & hit.any(axis=-1)                                             # ... and its grain is a candidate
        pred_h = np.where(use, hit.argmax(axis=-1), pred_k)
        wrong = lambda pk: np.where(pk != 0, pk != r["target_cls"], r["correct1"] < 0.5)
        ref_net = rtab[pred_gid]
        ref_hyb = rtab[np.take_along_axis(r["cand_ids"], pred_h[..., None], axis=-1)[..., 0]]
        net_wrong, hyb_wrong = wrong(pred_k), wrong(pred_h)
        vt = r["valid_tgt"] & (r["ref_slice"] > 0)                                         # valid voxels with a valid reference label
        ru = vt & use
        ov = ru & (pred_h != pred_k)
        for n, f in {"n": vt, "rule": ru, "net_wrong": vt & net_wrong, "hyb_wrong": vt & hyb_wrong,
                     "net_wrong_rule": ru & net_wrong, "hyb_wrong_rule": ru & hyb_wrong,
                     "net_lab_rule": ru & (ref_net != r["ref_slice"]), "hyb_lab_rule": ru & (ref_hyb != r["ref_slice"]),
                     "rule_lab_rule": ru & (col[None] != r["ref_slice"]),
                     "override": ov, "net_wrong_override": ov & net_wrong, "hyb_wrong_override": ov & hyb_wrong}.items():
            c[n] += int(f.sum())
    return c


if __name__ == "__main__":
    Path("results/expK").mkdir(exist_ok=True)
    main()
