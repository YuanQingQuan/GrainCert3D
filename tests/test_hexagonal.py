from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr
from hexagonal import HEX_SYM_QUATS, components, disorientation, invariant_features


def test_hexagonal_rotations_are_proper_distinct_and_closed():
    sym = HEX_SYM_QUATS
    matrices = cr.quat_to_matrix(sym)
    np.testing.assert_allclose(np.linalg.det(matrices), 1, atol=1e-12)
    np.testing.assert_allclose(abs(sym @ sym.T).max(axis=1), 1, atol=1e-12)
    assert np.all(abs(sym @ sym.T)[~np.eye(12, dtype=bool)] < 1)
    prod = cr.quat_mul(sym[:, None], sym[None])
    np.testing.assert_allclose(abs(prod @ sym.T).max(axis=-1), 1, atol=1e-12)


def test_hexagonal_features_respect_all_representatives_and_do_not_use_cubic_angles():
    q = cr.random_quaternions(4, np.random.default_rng(715))
    variants = cr.quat_mul(q[:, None], HEX_SYM_QUATS[None])
    expected = np.broadcast_to(invariant_features(q)[:, None], (4, 12, 22))
    np.testing.assert_allclose(invariant_features(variants), expected, atol=2e-6)
    ninety = cr.euler_to_quat(90, 0, 0)
    np.testing.assert_allclose(disorientation([1, 0, 0, 0], ninety), 30, atol=1e-5)
    np.testing.assert_allclose(cr.misorientation_angle([1, 0, 0, 0], ninety), 0, atol=1e-5)


def test_hcp_segmentation_does_not_create_boundaries_between_euler_representatives():
    q = HEX_SYM_QUATS[[0, 1, 2, 3]].reshape(2, 2, 4)
    np.testing.assert_array_equal(components(q, np.ones((2, 2), dtype=bool)), np.ones((2, 2), dtype=int))
