import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

for name in ["PureIron_full", "E309L_full"]:
    v = np.load(f"data/processed/{name}.npz")
    s = np.load(f"data/processed/{name}_seg.npz")
    lab, mask = s["lab"], v["mask"]
    n = lab.max()
    rng = np.random.default_rng(1)
    colors = np.vstack([[1, 1, 1], rng.random((n, 3))])
    z = lab.shape[0] // 2
    img = colors[lab[z]]
    img[~mask[z]] = 1
    plt.figure(figsize=(6, 5))
    plt.imshow(img, origin="lower")
    plt.title(f"{name} z={z}, grains={n}")
    plt.tight_layout()
    plt.savefig(f"results/figs/labels_{name}.png", dpi=120)
    plt.close()
    # grain size histogram
    deq = s["deq"]
    print(name, "n", n, "deq quantiles", np.percentile(deq, [5, 25, 50, 75, 90, 99]).round(1),
          "volume top5 share", np.sort(deq**3)[-5:].sum() / (deq**3).sum())
