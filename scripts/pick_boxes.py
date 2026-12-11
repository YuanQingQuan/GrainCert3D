"""Pick 64^3 boxes rich in grains from the full segmented volumes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

for name in ("PureIron", "E309L"):
    d = np.load(f"data/processed/{name}_full_seg.npz")
    lab = d["lab"]
    nz, ny, nx = lab.shape
    b = 64
    best = []
    for z0 in range(4, nz - b - 4, 8):
        for y0 in range(4, ny - b - 4, 16):
            for x0 in range(4, nx - b - 4, 16):
                sub = lab[z0:z0 + b, y0:y0 + b, x0:x0 + b]
                if (sub < 0).any():
                    continue
                uniq, cnt = np.unique(sub, return_counts=True)
                big = (cnt >= 16).sum()
                best.append((int(big), z0, y0, x0, float(cnt.mean())))
    best.sort(reverse=True)
    print(name, "top boxes (grains>=16 voxels, z0,y0,x0, mean volume)")
    for r in best[:5]:
        print("   ", r)
