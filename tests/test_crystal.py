import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr  # noqa: E402


def test_symmetry_group():
    assert cr.CUBIC_SYM_MATRICES.shape == (24, 3, 3)
    dets = np.linalg.det(cr.CUBIC_SYM_MATRICES)
    assert np.allclose(np.abs(dets), 1)
    assert np.all(dets > 0)


def test_rotation_roundtrip():
    rng = np.random.default_rng(1)
    e1, e2, e3 = rng.uniform(0, 360, 200), rng.uniform(0, 180, 200), rng.uniform(0, 360, 200)
    q = cr.euler_to_quat(e1, e2, e3)
    assert np.allclose(np.linalg.norm(q, axis=1), 1)
    assert np.abs(cr.euler_to_matrix(e1, e2, e3) - cr.quat_to_matrix(q)).max() < 1e-9


def test_misorientation_zero_and_symmetry():
    rng = np.random.default_rng(2)
    e = (rng.uniform(0, 360, 50), rng.uniform(0, 180, 50), rng.uniform(0, 360, 50))
    q = cr.euler_to_quat(*e)
    assert np.allclose(cr.misorientation_angle(q, q), 0, atol=1e-4)
    for s in cr.CUBIC_SYM_QUATS[:5]:
        q2 = cr.quat_mul(q, s)
        assert np.allclose(cr.misorientation_angle(q, q2), 0, atol=1e-4)


def test_misorientation_maximum():
    rng = np.random.default_rng(3)
    q = cr.random_quaternions(2000, rng)
    angles = cr.misorientation_angle(q[:1], q[1:])
    assert angles.max() <= 62.8 + 1e-3
    assert 20 < angles.mean() < 50


def test_symmetric_mean_idempotent():
    """Mean of one orientation and its symmetry-equivalent copies must return that orientation."""
    rng = np.random.default_rng(4)
    e = (np.array([12.0]), np.array([30.0]), np.array([80.0]))
    q = cr.euler_to_quat(*e)
    variants = np.vstack([q, cr.quat_mul(np.repeat(q, 3, axis=0), cr.CUBIC_SYM_QUATS[[2, 7, 19]])])
    qm = cr.symmetric_mean(variants)
    err = cr.misorientation_angle(np.repeat(qm[None], len(variants), 0), variants)
    assert err.max() < 1e-3
