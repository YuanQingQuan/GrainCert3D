import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr

rng = np.random.default_rng(4)
q = cr.euler_to_quat(np.array([12.0]), np.array([30.0]), np.array([80.0]))[0]
print("q", q)
for i, s in enumerate(cr.CUBIC_SYM_QUATS):
    qv = cr.quat_mul(q, s)
    ang = cr.misorientation_angle(qv[None], q[None])[0]
    if i < 6 or ang > 1e-3:
        print(i, np.round(s, 3), "ang", ang)

variants = np.vstack([q, cr.quat_mul(np.repeat(q[None], 3, 0), cr.CUBIC_SYM_QUATS[[2, 7, 19]])])
print("variants", np.round(variants, 4))
print("pairwise", cr.misorientation_angle(variants[:, None], variants[None, :]))
qm = cr.symmetric_mean(variants)
print("mean", qm, "angle to q", cr.misorientation_angle(qm[None], q[None]))
print("angle to variants", cr.misorientation_angle(np.repeat(qm[None], 4, 0), variants))
