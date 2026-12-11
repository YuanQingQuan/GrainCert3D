import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr
import grains as gr

for name in ["PureIron_96", "E309L_80"]:
    d = np.load(f"data/processed/{name}.npz")
    q, mask = d["quat"], d["mask"]
    print("=" * 60, name, q.shape)
    # 2D slice diagnostics
    for z in [q.shape[0] // 3, q.shape[0] // 2]:
        qs = q[z]
        ms = mask[z]
        ang = np.zeros((qs.shape[0], qs.shape[1] - 1), dtype=np.float32)
        valid = ms[:, :-1] & ms[:, 1:]
        idx = np.nonzero(valid)
        ang[idx] = cr.misorientation_angle(qs[:, :-1][idx], qs[:, 1:][idx])
        print(f" z={z} valid={ms.mean():.2f} boundary frac(>5deg)={ (ang[valid]>5).mean():.3f} "
              f"p50={np.percentile(ang[valid],[50,90,99]).round(2)}")
        # IPF-like colour by Euler1
        rgb = np.zeros(ms.shape + (3,))
        rgb[..., 0] = (np.mod(qs[..., 0] * 57.3, 360) / 360)
        rgb[..., 1] = (qs[..., 2] * 0.5 + 0.5)
        rgb[..., 2] = (qs[..., 3] * 0.5 + 0.5)
        img = (rgb * 255).astype(np.uint8)
        img[~ms] = 255
        plt.figure(figsize=(5, 5))
        plt.imshow(img, origin="lower")
        plt.title(f"{name} z={z} colour=(quat components)")
        plt.tight_layout()
        plt.savefig(f"results/figs/diag_{name}_z{z}.png", dpi=110)
        plt.close()
    # 3D boundary fraction along each axis
    for axis in range(3):
        ang = gr.axis_misorientation(q, mask, axis)
        v = ang > 0
        print(f" axis{axis}: pairs>5deg fraction={ (ang[v]>5).mean():.3f} mean={ang[v].mean():.2f}")
