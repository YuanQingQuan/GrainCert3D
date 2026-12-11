"""Calibrate a, b of S_x = a w(1-w)/lc + b (1-w)/d in the connected-matrix regime."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as gen  # noqa: E402
import stats as st  # noqa: E402

N = 96
U, Y, meta = [], [], []
grid = [(w, lc, d) for w in (0.10, 0.20, 0.35, 0.50)
        for lc in (8, 12, 16, 24, 32, 48)
        for d in (6, 8, 12, 16, 24, 32)]
for w, lc, d in grid:
    s = gen.cell_cluster_structure(N, w, lc, d, rng=np.random.default_rng(5))
    lab = s["labels"]
    sv = st.boundary_sv(lab, np.ones(lab.shape, bool), [1, 1, 1])["SV"]
    U.append([w * (1 - w) / lc, (1 - w) / d])
    Y.append(float(sv["x"]))
    meta.append((w, lc, d))

U, Y = np.array(U), np.array(Y)
coef, *_ = np.linalg.lstsq(U, Y, rcond=None)
pred = U @ coef
rel = Y / pred - 1
ss_res, ss_tot = ((Y - pred) ** 2).sum(), ((Y - Y.mean()) ** 2).sum()
print(f"cases {len(Y)}  a={coef[0]:.3f}  b={coef[1]:.3f}  R2={1-ss_res/ss_tot:.3f}  "
      f"rel mean {rel.mean():+.1%}  sd {rel.std():.1%}  |rel| max {np.abs(rel).max():.1%}")

# hold-out: refit on half the design, test on the rest
rng = np.random.default_rng(0)
idx = rng.permutation(len(Y))
tr, te = idx[: len(Y) // 2], idx[len(Y) // 2:]
c2, *_ = np.linalg.lstsq(U[tr], Y[tr], rcond=None)
rel_te = Y[te] / (U[te] @ c2) - 1
print(f"hold-out refit a={c2[0]:.3f} b={c2[1]:.3f}  test |rel| mean {np.abs(rel_te).mean():.1%} "
      f"max {np.abs(rel_te).max():.1%}")

Path("results/exp3").mkdir(parents=True, exist_ok=True)
with open("results/exp3/directional_identity_fit.json", "w", encoding="utf-8") as f:
    json.dump({"a": float(coef[0]), "b": float(coef[1]), "r2": float(1 - ss_res / ss_tot),
               "rel_mean": float(rel.mean()), "rel_sd": float(rel.std()),
               "rel_absmax": float(np.abs(rel).max()), "n_cases": int(len(Y)),
               "regime": "connected matrix, w<=0.5", "N": N,
               "holdout": {"a": float(c2[0]), "b": float(c2[1]),
                           "abs_rel_mean": float(np.abs(rel_te).mean())}}, f, indent=1)

worst = np.argsort(-np.abs(rel))[:6]
for i in worst:
    w, lc, d = meta[i]
    print(f"  worst w={w} lc={lc} d={d}: Sx={Y[i]:.3f} pred={pred[i]:.3f} rel={rel[i]:+.0%}")
