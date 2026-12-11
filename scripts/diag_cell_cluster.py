"""Diagnose why the measured S_V of the cell-cluster model is below prediction."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import generate as gen  # noqa: E402
import stats as st  # noqa: E402

N = 96
w, lc, d = 0.5, 48.0, 8.0
s = gen.cell_cluster_structure(N, w, lc, d, rng=np.random.default_rng(5))
lab = s["labels"]
in_cl = lab < s["n_clusters"]
print("cells", s["n_cells"], "n_clusters", s["n_clusters"], "w_real", round(float(in_cl.mean()), 3))
mat = ~in_cl
uniq, cnt = np.unique(lab[mat], return_counts=True)
print("matrix distinct labels", len(uniq), "seeds intended",
      int(round((1 - w) * N ** 3 / d ** 3 * 1.4)))
print("matrix grain volume mean/min/max", cnt.mean().round(1), cnt.min(), cnt.max())
print("equivalent diameter", (6 * cnt.mean() / np.pi) ** (1 / 3))
sv_all = st.boundary_sv(lab, np.ones(lab.shape, bool), [1, 1, 1])["SV"]
sv_mat = st.boundary_sv(lab, mat, [1, 1, 1])["SV"]
print("SV all", {k: round(float(v), 4) for k, v in sv_all.items()})
print("SV matrix-only", {k: round(float(v), 4) for k, v in sv_mat.items()})
