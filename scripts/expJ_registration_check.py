"""ExpJ step 3: is the reference truth consistently registered slice to slice?

Found while diagnosing why column-verified boundary pairs are still erroneous (results/expJ/dev_truth_stability.txt):
for the same two in-plane columns, the share that is an orientation boundary goes 100 % (measured slice lo)
-> ~33 % (lo+1) -> ~66 % (lo+2) -> ~37 % (lo+3) -> 100 % (hi) on the coarse dev specimens.  This script measures,
per volume and without any reconstruction, (a) label / orientation agreement of consecutive slices at zero shift and
(b) the in-plane integer shift (-3..3) that maximises it, separately for even->odd and odd->even transitions.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
from exp4_hybrid_indep import load_volume
from expB_shell_test import load_al1050, specimen_registry
from hexagonal import disorientation as hex_disorientation

SH = 3
SHIFTS = [(dy, dx) for dy in range(-SH, SH + 1) for dx in range(-SH, SH + 1)]


def _win(n, d):
    """Row/col windows comparing a[i] with b[i + d]."""
    return slice(max(0, -d), n - max(0, d)), slice(max(0, d), n - max(0, -d))


def agree(lab_a, lab_b, dy, dx):
    ya, yb = _win(lab_a.shape[0], dy)
    xa, xb = _win(lab_a.shape[1], dx)
    a, b = lab_a[ya, xa], lab_b[yb, xb]
    ok = (a > 0) & (b > 0)
    return float((a[ok] == b[ok]).mean()) if ok.any() else 0.0


def miso_mean(q_a, q_b, dy, dx, fn, sub=4):
    ya, yb = _win(q_a.shape[0], dy)
    xa, xb = _win(q_a.shape[1], dx)
    a, b = q_a[ya, xa][::sub, ::sub], q_b[yb, xb][::sub, ::sub]
    return float(np.mean(fn(a, b)))


def check(name, q, valid, lab, fn):
    nz = lab.shape[0]
    rows = []
    for z in range(nz - 1):
        a0 = agree(lab[z], lab[z + 1], 0, 0)
        best = max(SHIFTS, key=lambda s: agree(lab[z], lab[z + 1], *s))
        ab = agree(lab[z], lab[z + 1], *best)
        m0, mb = miso_mean(q[z], q[z + 1], 0, 0, fn), miso_mean(q[z], q[z + 1], *best, fn)
        # skip-one comparison: agreement of z with z+2 at zero shift (does an in-between slice carry extra change?)
        a2 = agree(lab[z], lab[z + 2], 0, 0) if z + 2 < nz else float("nan")
        rows.append((z, a0, best, ab, m0, mb, a2))
    print(f"\n=== {name}: shape {lab.shape}, valid {valid.mean():.3f}, grains {len(np.unique(lab[lab > 0]))} ===")
    for parity, label in ((0, "even -> odd"), (1, "odd -> even")):
        rs = [r for r in rows if r[0] % 2 == parity]
        a0 = np.mean([r[1] for r in rs]); ab = np.mean([r[3] for r in rs])
        cnt = Counter(r[2] for r in rs).most_common(3)
        print(f"  {label}: n={len(rs):3d}  label agreement zero-shift {a0:.4f}  best-shift {ab:.4f} (gain {ab - a0:+.4f})  "
              f"mean misorientation zero-shift {np.mean([r[4] for r in rs]):.2f} deg, best-shift {np.mean([r[5] for r in rs]):.2f}  | "
              f"best shifts {cnt}  nonzero shift in {100 * np.mean([r[2] != (0, 0) for r in rs]):.0f}% of transitions")
    a1_even = np.mean([r[1] for r in rows if r[0] % 2 == 0]); a1_odd = np.mean([r[1] for r in rows if r[0] % 2 == 1])
    print(f"  zero-shift consecutive agreement: transitions starting at even z {a1_even:.4f}, at odd z {a1_odd:.4f}; "
          f"skip-one (z vs z+2) agreement {np.nanmean([r[6] for r in rows]):.4f}")
    return {"shape": list(lab.shape), "rows": [(int(r[0]), r[1], list(r[2]), r[3], r[4], r[5], r[6] if r[6] == r[6] else None) for r in rows]}


def main():
    reg = specimen_registry()
    out = {}
    vols = [("PureIron", *load_volume("PureIron"), cr.misorientation_angle), ("E309L", *load_volume("E309L"), cr.misorientation_angle),
            ("NIST_IN718", *load_volume("NIST_IN718"), cr.misorientation_angle)]
    for name, miso in (("BeladiFerrite", cr.misorientation_angle), ("SmallIN100", cr.misorientation_angle),
                       ("AA6014_IA_interior", cr.misorientation_angle), ("AA6014_NoIA", cr.misorientation_angle),
                       ("Ti64BisQue", hex_disorientation)):
        vols.append((name, *reg[name]["loader"](), miso))
    vols.append(("Al1050", *load_al1050(), cr.misorientation_angle))
    for f in ("Zircaloy4Nb_beta_visible_189_200_200", "Zircaloy4Nb_beta_visible_189_8_200"):
        with np.load(f"data/processed/{f}.npz") as z:
            vols.append((f.replace("Zircaloy4Nb_beta_visible_", "Zircaloy_beta_"), z["quat"], z["mask"].astype(bool), z["lab"], cr.misorientation_angle))
    which = sys.argv[1:] or [v[0] for v in vols]
    for name, q, valid, lab, fn in vols:
        if name in which:
            out[name] = check(name, q, valid, lab, fn)
    Path("results/expJ").mkdir(exist_ok=True)
    import json
    json.dump(out, open("results/expJ/registration_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
