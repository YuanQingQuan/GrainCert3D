from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp7_cap_selection import face_counts, f1
from endpoint_paths import choose_endpoints, depth_from_border


def test_stationary_two_endpoint_choice_has_one_switch_and_keeps_single_support():
    left = np.array([1, 3, 0, 0, 5])
    right = np.array([2, 0, 4, 0, 5])
    da = np.array([3., 4., 0., 0., 2.])
    db = np.array([1., 0., 1., 0., 3.])
    result = np.stack([choose_endpoints(left, right, da, db, t) for t in np.linspace(0, 1, 9)])
    np.testing.assert_array_equal(result[:, 0], [1, 1, 1, 1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(result[:, 1:], np.broadcast_to([3, 4, 0, 5], (9, 4)))


def test_depth_uses_true_label_footprint_and_missing_pixels():
    lab = np.ones((7, 7), dtype=int)
    lab[3, 3] = 0
    d = depth_from_border(lab)
    assert d[3, 3] == 0 and d[3, 2] == 1
    assert d[1, 1] == 2


def test_visible_face_comparison_excludes_invalid_endpoints():
    first = np.array([[1, 1, 2], [1, 1, 2]])
    second = np.array([[1, 1, 2], [3, 3, 2]])
    support = np.array([[True, True, True], [False, True, True]])
    np.testing.assert_array_equal(face_counts(first, second, support), [2, 3, 2])
    assert f1(face_counts(first, second, support)) == .8
