"""ExpK step 1b (reconstruction free): does the reference itself move boundaries in a preferred direction?

Part D of expK_voxel_diag.py found that the +-1 voxel mismatch between the frozen reconstruction and the reference
is directionally uneven on PureIron (+x) and E309L (+y) and even on NIST_IN718.  A tolerance endpoint is defensible
only if that unevenness is a property of the data (the reconstruction lagging behind a boundary that really moves,
or a sub-voxel drift between slices), not a directional bias of the reconstruction.  This script uses the reference
labels only (no model, no reconstruction) on the dev and the expF blind volumes; the confirmation set is not read.

A. Boundaries present at the SAME place at slices z and z+4 with the same two grains (A left, B right): in the
   three hidden slices the pair reads (A,B) in place, (A,A) displaced toward +x, (B,B) toward -x, or something else.
   Same for +y pairs.  A sub-voxel drift between slices or a direction of boundary motion shows up as a sign
   imbalance.
B. Columns that change grain between z and z+4 (A at z, B at z+4): where inside the gap does the reference switch,
   and is it monotone.  Bounds what any interpolation from the two measured slices can know.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from exp4_hybrid_indep import load_volume
from expB_shell_test import load_al1050, specimen_registry

MONOTONE = ("A A A", "A A B", "A B B", "B B B")      # switch after hidden slice 3, 2, 1, 0 (i.e. right after z)


def volume(name):
    reg = specimen_registry()
    if name in ("PureIron", "E309L", "NIST_IN718"):
        q, valid, lab = load_volume(name)
    elif name == "Al1050":
        q, valid, lab = load_al1050()
    else:
        q, valid, lab = reg[name]["loader"]()
    return q, valid, lab


def analyse(L: np.ndarray, V: np.ndarray) -> dict:
    nz = L.shape[0]
    out = {"stable": {"x": np.zeros(4, np.int64), "y": np.zeros(4, np.int64)}, "n_stable": {"x": 0, "y": 0},
           "from": {"x": np.zeros((2, 3, 4), np.int64), "y": np.zeros((2, 3, 4), np.int64)},     # (from below / above, distance 1..3, -,+ ,in place, other)
           "switch": {k: 0 for k in MONOTONE + ("non-monotone", "other")}, "n_change": 0}

    def read(p, s, A, B):
        """first / second voxel of a pair in a hidden or measured slice -> (toward first side, toward second side, in place, other)."""
        first, second, place = (p == B) & (s == B), (p == A) & (s == A), (p == A) & (s == B)
        return np.array([int(first.sum()), int(second.sum()), int(place.sum()), int((~first & ~second & ~place).sum())])

    for z in range(nz - 4):
        a, b = L[z], L[z + 4]
        ok = V[z] & V[z + 4] & (a > 0) & (b > 0)
        for ax in ("x", "y"):
            sl_a, sl_b = ((slice(None), slice(None, -1)), (slice(None), slice(1, None))) if ax == "x" else ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))
            okp = ok[sl_a] & ok[sl_b] & (a[sl_a] != a[sl_b])
            st = okp & (b[sl_a] == a[sl_a]) & (b[sl_b] == a[sl_b])          # same boundary, same two grains at both slices
            A, B = a[sl_a][st], a[sl_b][st]
            out["n_stable"][ax] += 3 * int(st.sum())
            for d in (1, 2, 3):
                out["stable"][ax] += read(L[z + d][sl_a][st], L[z + d][sl_b][st], A, B)
            # every boundary of the lower slice read in the hidden slices (from below), and of the upper slice (from above)
            oka = V[z][sl_a] & V[z][sl_b] & (a[sl_a] > 0) & (a[sl_b] > 0)
            bd = oka & (a[sl_a] != a[sl_b])
            okb = V[z + 4][sl_a] & V[z + 4][sl_b] & (b[sl_a] > 0) & (b[sl_b] > 0)
            bu = okb & (b[sl_a] != b[sl_b])
            for i, d in enumerate((1, 2, 3)):
                out["from"][ax][0, i] += read(L[z + d][sl_a][bd], L[z + d][sl_b][bd], a[sl_a][bd], a[sl_b][bd])
                out["from"][ax][1, i] += read(L[z + 4 - d][sl_a][bu], L[z + 4 - d][sl_b][bu], b[sl_a][bu], b[sl_b][bu])
        ch = ok & (a != b)
        A, B = a[ch], b[ch]
        pat = np.array(["A" if x == aa else "B" if x == bb else "?" for x, aa, bb in zip(L[z + 1][ch], A, B)]).reshape(1, -1)
        for d in (2, 3):
            pat = np.vstack([pat, np.array(["A" if x == aa else "B" if x == bb else "?" for x, aa, bb in zip(L[z + d][ch], A, B)])])
        out["n_change"] += int(ch.sum())
        for k in MONOTONE:
            out["switch"][k] += int((pat == np.array(k.split())[:, None]).all(axis=0).sum())
        other = (pat == "?").any(axis=0)
        out["switch"]["other"] += int(other.sum())
        out["switch"]["non-monotone"] += int((~other & ~(pat == np.array(MONOTONE[0].split())[:, None]).all(axis=0)
                                              & ~(pat == np.array(MONOTONE[1].split())[:, None]).all(axis=0)
                                              & ~(pat == np.array(MONOTONE[2].split())[:, None]).all(axis=0)
                                              & ~(pat == np.array(MONOTONE[3].split())[:, None]).all(axis=0)).sum())
    return out


def main():
    names = ["PureIron", "E309L", "NIST_IN718", "BeladiFerrite", "SmallIN100", "AA6014_IA_interior", "AA6014_NoIA", "Al1050", "Ti64BisQue"]
    out = {}
    print("reconstruction free (reference labels only); dev and expF blind volumes; gaps of 4 slices")
    print("A. boundaries at the same place at z and z+4 with the same two grains: where are they in the three hidden slices?")
    print(f"   {'volume':20s} {'hidden pairs':>12s} | {'x pairs: in place / toward -x / +x / other':>42s} | {'-x vs +x':>12s} | {'y pairs: in place / toward -y / +y / other':>42s} | {'-y vs +y':>12s}")
    for name in names:
        q, valid, lab = volume(name)
        r = analyse(lab, valid)
        out[name] = {"stable": {ax: r["stable"][ax].tolist() for ax in "xy"}, "n_stable": r["n_stable"], "switch": r["switch"], "n_change": r["n_change"],
                     "from": {ax: r["from"][ax].tolist() for ax in "xy"}}
        x, y = r["stable"]["x"], r["stable"]["y"]
        nx, ny = x.sum(), y.sum()
        out[name]["imbalance"] = {"x": float((x[1] - x[0]) / (x[0] + x[1])), "y": float((y[1] - y[0]) / (y[0] + y[1]))}
        print(f"   {name[:20]:20s} {nx:12d} | {100 * x[2] / nx:9.2f}% {100 * x[0] / nx:9.2f}% {100 * x[1] / nx:7.2f}% {100 * x[3] / nx:6.2f}% | {100 * x[0] / (x[0] + x[1]):5.2f} vs {100 * x[1] / (x[0] + x[1]):5.2f} | "
              f"{100 * y[2] / ny:9.2f}% {100 * y[0] / ny:9.2f}% {100 * y[1] / ny:7.2f}% {100 * y[3] / ny:6.2f}% | {100 * y[0] / (y[0] + y[1]):5.2f} vs {100 * y[1] / (y[0] + y[1]):5.2f}")
    print("\nA2. every boundary of a measured slice, read in the hidden slices: share displaced toward the first / second side (among displaced)")
    print("   lag model = a reconstruction that follows the NEAREST measured slice: hidden slice 1 reads distance 1 from below, slice 3 distance 1 from above, slice 2 distance 2 from either")
    print(f"   {'volume':20s} | {'x: lag model -x vs +x':>22s} | {'y: lag model -y vs +y':>22s} | from below d=1,2,3 (-x vs +x) | from above d=1,2,3")
    for name in names:
        cells = []
        for ax, sgn in (("x", "x"), ("y", "y")):
            f = np.array(out[name]["from"][ax])                  # (2, 3, 4)
            below, above = f[0], f[1]
            lag = (below[0] + above[0]) / 2 + (below[1] + above[1]) / 4 + (below[2] + above[2]) / 4     # weights: slice 1, slice 3, two half weights for slice 2
            disp = lag[0] + lag[1]
            cells.append(f"{100 * lag[0] / disp:9.2f} vs {100 * lag[1] / disp:8.2f}%")
        share = lambda a: f"{100 * a[0] / max(int(a[0] + a[1]), 1):5.1f}/{100 * a[1] / max(int(a[0] + a[1]), 1):5.1f}"
        for ax, sgn in (("x", "-x/+x"), ("y", "-y/+y")):
            fa = np.array(out[name]["from"][ax])
            print(f"   {name[:20] if ax == 'x' else '':20s} {sgn:7s} from below d=1,2,3: " + " ".join(share(a) for a in fa[0]) + " | from above d=3,2,1 (i.e. hidden slice 1,2,3): " + " ".join(share(a) for a in fa[1][::-1]))
        out[name]["lag_model"] = {ax: [float(v) for v in ((lambda f: ((f[0][0] + f[1][0]) / 2 + (f[0][1] + f[1][1]) / 4 + (f[0][2] + f[1][2]) / 4))(np.array(out[name]["from"][ax]))[:2])] for ax in "xy"}
    print("\nB. columns that change grain between z and z+4: the reference labels in the three hidden slices")
    print(f"   {'volume':20s} {'columns':>9s} | " + " | ".join(f"{k:>11s}" for k in MONOTONE) + " | non-monotone |  other")
    for name in names:
        s, n = out[name]["switch"], out[name]["n_change"]
        print(f"   {name[:20]:20s} {n:9d} | " + " | ".join(f"{100 * s[k] / n:10.2f}%" for k in MONOTONE) + f" | {100 * s['non-monotone'] / n:11.2f}% | {100 * s['other'] / n:6.2f}%")
        print(f"   {'':20s} nearest-measured-slice rule on these columns: error {100 * (s['A B B'] + s['A A B'] + s['A A A']) / n:.2f}%")
    json.dump(out, open("results/expK/truth_drift.json", "w"), indent=1)


if __name__ == "__main__":
    Path("results/expK").mkdir(exist_ok=True)
    main()
