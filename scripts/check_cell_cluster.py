"""Check the directional identity S_x = 4w(1-w)/lc + (k/2)(1-w)/d."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as gen  # noqa: E402
import stats as st  # noqa: E402

N = 96
print(f"{'w':>4} {'lc':>4} {'d':>4} {'Sx_meas':>8} {'Sx_pred':>8} {'rel':>7} {'sc':>7} {'sm':>7}")
rels = []
for w in (0.2, 0.35, 0.5, 0.65, 0.8):
    for lc in (12, 24, 48):
        for d in (8, 16, 32):
            s = gen.cell_cluster_structure(N, w, lc, d, rng=np.random.default_rng(5))
            lab = s["labels"]
            sx = float(st.boundary_sv(lab, np.ones(lab.shape, bool), [1, 1, 1])["SV"]["x"])
            pred = s["sv_cluster_theory"] + s["sv_matrix_theory"]
            rels.append(sx / pred - 1)
            print(f"{w:4.2f} {lc:4d} {d:4d} {sx:8.3f} {pred:8.3f} {sx/pred-1:+7.1%} "
                  f"{s['sv_cluster_theory']:7.3f} {s['sv_matrix_theory']:7.3f}")
r = np.array(rels)
print(f"relative error mean {r.mean():+.3f}  sd {r.std():.3f}  min {r.min():+.3f}  max {r.max():+.3f}")
