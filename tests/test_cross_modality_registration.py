from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp7_pure_iron_cross_modality import GEOMETRY_STEP, correlation_seeds, paired_frame
from exp4_observed import cr


def test_boundary_correlation_recovers_exact_inserted_native_translation():
    rng = np.random.default_rng(141)
    template = rng.normal(size=(5, 7, 7)).astype(np.float32)
    outer = np.zeros((9, 13, 12), dtype=np.float32)
    offset = np.array([2, 4, 3])
    target = tuple(slice(i, i + n) for i, n in zip(offset, template.shape))
    outer[target] = template
    best, rotation, translation = correlation_seeds(outer, np.ones_like(outer, dtype=bool), template,
                                                    np.ones_like(template, dtype=bool))[0]
    np.testing.assert_allclose(best, 1, atol=1e-6)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-8)
    np.testing.assert_allclose(translation, offset * GEOMETRY_STEP, atol=1e-8)


def test_frame_fit_preserves_pairwise_cubic_choices():
    rng = np.random.default_rng(159)
    q = cr.random_quaternions(12, rng)
    moved = cr.quat_mul(np.array([.8, .6, 0, 0]), q)
    moved = cr.quat_mul(moved, cr.CUBIC_SYM_QUATS[np.arange(len(q))])
    frame, passing = paired_frame(q, moved)
    assert passing == 1
    np.testing.assert_allclose(cr.misorientation_angle(cr.quat_mul(frame, q), moved), 0, atol=1e-4)
