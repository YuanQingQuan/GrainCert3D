"""Experiment 3: predictive power of the compatibility budget.

Ground truth for a target triple (S_x, w, Lc) is obtained by bisecting the
generator's matrix grain size d in [2, n/2] and asking whether S_x can be met
within 5%.  The analytic budget
    S_x = a w(1-w)/Lc + b (1-w)/d
supplies a predicted d and a verdict (budget exceeded / resolution infeasible /
field-of-view infeasible / feasible).  We compare verdict with ground truth,
which separates genuine mathematical infeasibility from a limitation of the
generator or of the working box.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as gen  # noqa: E402
import stats as st  # noqa: E402
import budget as bg  # noqa: E402

OUT = Path("results/exp3")
OUT.mkdir(parents=True, exist_ok=True)
N = 96
A, B = bg.load_constants()
TOL = 0.05


def sx_of(w, lc, d, seed):
    s = gen.cell_cluster_structure(N, w, lc, d, rng=np.random.default_rng(seed))
    lab = s["labels"]
    sv = st.boundary_sv(lab, np.ones(lab.shape, bool), [1, 1, 1])["SV"]["x"]
    return float(sv), s


rows = []
targets = [(sx, w, lc)
           for sx in (0.015, 0.032)
           for w in (0.10, 0.20, 0.35, 0.50)
           for lc in (8, 12, 16, 24, 32, 48)]

for i, (sx, w, lc) in enumerate(targets):
    lo, hi = 2.0, N / 2
    best = None
    for it in range(7):
        mid = 0.5 * (lo + hi)
        val, s = sx_of(w, lc, mid, seed=500 + 13 * i + it)
        err = abs(val / sx - 1)
        if best is None or err < best[0]:
            best = (err, mid, val, s["n_grains"])
        if val > sx:
            lo = mid
        else:
            hi = mid
    err, d_star, sx_star, ng = best
    realisable = err <= TOL
    verdict = bg.classify(sx, w, lc, N, A, B)
    rows.append({"sx_target": sx, "w": w, "lc": lc, "d_star": float(d_star),
                 "sx_star": float(sx_star), "best_rel": float(sx_star / sx - 1),
                 "realisable": bool(realisable), "predicted": verdict["status"],
                 "d_pred": verdict["d"], "n_grains": int(ng)})
    print(f"Sx*={sx:.3f} w={w:.2f} Lc={lc:2d}: d*={d_star:5.1f} err={sx_star/sx-1:+.1%} "
          f"{'OK ' if realisable else 'NO '} | pred={verdict['status']}"
          f"{'' if verdict['d'] is None else f' d_pred={verdict["d"]:.1f}'}")

real = [r for r in rows if r["realisable"]]
nreal = [r for r in rows if not r["realisable"]]
print(f"\nrealisable {len(real)} / {len(rows)}; "
      f"not realisable {len(nreal)}")
agree = sum((r["realisable"] and r["predicted"] == "feasible") or
            ((not r["realisable"]) and r["predicted"] != "feasible") for r in rows)
print(f"verdict agreement {agree}/{len(rows)} = {agree/len(rows):.0%}")

feas = [r for r in rows if r["predicted"] == "feasible"]
if feas:
    ratio = np.array([r["d_star"] / r["d_pred"] for r in feas])
    print(f"on predicted-feasible cases: d*/d_pred median {np.median(ratio):.2f}, "
          f"iqr {np.percentile(ratio,25):.2f}-{np.percentile(ratio,75):.2f}")

# false positives: predicted feasible but not realisable
fp = [r for r in rows if r["predicted"] == "feasible" and not r["realisable"]]
fn = [r for r in rows if r["predicted"] != "feasible" and r["realisable"]]
print("false feasible:", len(fp), " false infeasible:", len(fn))
print("status counts:", dict(Counter(r["predicted"] for r in rows)))

with open(OUT / "extrapolation_grid.json", "w", encoding="utf-8") as f:
    json.dump({"a": A, "b": B, "N": N, "tol": TOL,
               "agreement": agree / len(rows), "rows": rows}, f, indent=1)
print("saved", OUT / "extrapolation_grid.json")
