from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from section_flow import cr, cubic_features, reconstruct_bounded, reconstruct_flow


def test_crystal_features_ignore_cubic_representative():
    q = cr.random_quaternions(17, np.random.default_rng(105))
    transformed = cr.quat_mul(q, cr.CUBIC_SYM_QUATS[8])
    np.testing.assert_allclose(cubic_features(q), cubic_features(transformed), atol=2e-7)


def test_blend_clamps_observations_and_accepts_compatible_grains():
    q = np.broadcast_to([1., 0., 0., 0.], (2, 4, 4, 4)).copy()
    q[1] = cr.CUBIC_SYM_QUATS[4]
    labels = np.ones((2, 4, 4), dtype=int)
    result, tracked = reconstruct_flow(q, labels, np.array([0, 2]), (3, 4, 4), move=False)
    np.testing.assert_array_equal(result[[0, 2]], q)
    assert tracked.min() == 1
    np.testing.assert_allclose(cr.misorientation_angle(result[1], q[0]), 0., atol=1e-5)


def test_bounded_interpolation_respects_missing_evidence():
    labels = np.ones((2, 5, 7), dtype=int)
    labels[0, :, 4:] = 2
    labels[1, :, 2:] = 2
    labels[:, 0, 0] = 0
    labels[1, 2, 0] = 0
    table = np.array([[1., 0, 0, 0], [1., 0, 0, 0], [.9238795325, 0, 0, .3826834324]])
    q = table[labels]
    keep = np.array([0, 4])
    result, tracked = reconstruct_bounded(q, labels, keep, (5, 5, 7))
    np.testing.assert_array_equal(result[keep], q)
    np.testing.assert_array_equal(tracked[keep], labels)
    assert np.all(tracked[:, 0, 0] == 0)
    assert np.all(tracked[1:4, 2, 0] == 1)
    assert tracked[1, 2, 3] == 1 and tracked[3, 2, 3] == 2
    np.testing.assert_allclose(result[3, 2, 3], table[2], atol=1e-8)
