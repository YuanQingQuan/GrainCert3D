from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from partition_constraints import four_point_marginals, nearest_partition_marginals, target_ray_limit, triangle_ray_limit


def test_four_point_membership_excludes_a_triangle_feasible_target():
    q = np.full(6, .5)
    direction = np.array([0, 0, 0, -1, -1, -1])
    np.testing.assert_allclose(target_ray_limit(q, direction), 1 / 3)
    assert triangle_ray_limit(q, direction) == .5


def test_stencil_uses_shared_anchors_for_masked_pairs():
    labels = np.array([[[1, 1], [2, 9]], [[1, 8], [7, 6]]])
    valid = np.ones_like(labels, dtype=bool)
    counts, anchors = four_point_marginals(labels, valid, (1, 1, 1))
    assert anchors == 1
    np.testing.assert_array_equal(counts, [1, 0, 1, 0, 1, 0])


def test_projection_changes_an_inconsistent_target_and_keeps_feasible_targets():
    target = np.array([.5, .5, .5, 0., 0., 0.])
    p = nearest_partition_marginals(target)
    np.testing.assert_allclose(np.abs(p - target).sum(), .5)
    assert p[:3].sum() - p[3:].sum() <= 1 + 1e-10
    np.testing.assert_array_equal(nearest_partition_marginals(p), p)
