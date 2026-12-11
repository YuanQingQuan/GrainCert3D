import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr

for name in ["PureIron_full", "E309L_full"]:
    d = np.load(f"data/processed/{name}.npz")
    q, mask, e = d["quat"], d["mask"], d["euler"]
    print("=" * 50, name)
    print("Euler std per axis (valid):", [round(float(e[..., i][mask].std()), 2) for i in range(3)])
    print("Euler min/max:", [(round(float(e[..., i][mask].min()), 1), round(float(e[..., i][mask].max()), 1)) for i in range(3)])
    # adjacent Euler differences
    for axis, nm in [(2, "x"), (1, "y"), (0, "z")]:
        sl0 = [slice(None)] * 4; sl1 = [slice(None)] * 4
        sl0[axis] = slice(0, -1); sl1[axis] = slice(1, None)
        m = mask.copy()
        m0 = np.take(mask, np.arange(mask.shape[axis] - 1), axis=axis)
        m1 = np.take(mask, np.arange(1, mask.shape[axis]), axis=axis)
        ok = m0 & m1
        de = np.abs(e[tuple(sl0)][..., 0] - e[tuple(sl1)][..., 0])[ok]
        print(f"  {nm}: dEuler1 p50/p95/p99/max = {np.percentile(de,[50,95,99]).round(2)} {de.max():.1f}")
    # global orientation spread: angle to volume mean
    qv = q[mask]
    sample = qv[:: max(1, len(qv) // 5000)]
    qm = cr.symmetric_mean(sample)
    ang = cr.misorientation_angle(qm[None], sample)
    print("  angle to global mean: p50/p90/p99/max", np.percentile(ang, [50, 90, 99]).round(2), ang.max().round(1))
