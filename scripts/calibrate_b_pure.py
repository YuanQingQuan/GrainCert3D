"""Independent calibration of b on pure Voronoi structures at large d.

No clusters are involved, so this calibration is independent of the feasibility
grid of experiment 3 and cannot be tuned to its outcomes.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as gen  # noqa: E402
import stats as st  # noqa: E402

N = 96
vals = []
for d in (16, 24, 32):
    for seed in (1, 2, 3):
        s = gen.cell_cluster_structure(N, 0.0, 4.0, float(d), rng=np.random.default_rng(seed))
        lab = s["labels"]
        sx = float(st.boundary_sv(lab, np.ones(lab.shape, bool), [1, 1, 1])["SV"]["x"])
        deq = float((6 * np.mean(np.bincount(lab.ravel())[1:]) / np.pi) ** (1 / 3))
        vals.append({"d": d, "seed": seed, "sx": sx, "deq": deq, "b": sx * deq})
        print(f"d={d} seed={seed}: Sx={sx:.4f} deq={deq:.1f} b=Sx*deq={sx*deq:.3f}")
b = float(np.mean([v["b"] for v in vals]))
sd = float(np.std([v["b"] for v in vals]))
print(f"b = {b:.3f} +- {sd:.3f}  (k = 2b = {2*b:.3f})")
fit = Path("results/exp3/directional_identity_fit.json")
d = json.loads(fit.read_text(encoding="utf-8")) if fit.exists() else {}
d["b_pure"] = b
d["b_pure_sd"] = sd
d["calibration_pure"] = vals
fit.parent.mkdir(parents=True, exist_ok=True)
fit.write_text(json.dumps(d, indent=1), encoding="utf-8")
print("updated", fit)
