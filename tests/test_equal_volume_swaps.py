from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp3_equal_volume_swaps import contact_constraints, marked_counts
from exp5_stereology import stable_selection
from exp5_stereology import stable_selection


def test_polynomial_matches_direct_count_including_same_swap_pairs():
    mark = np.array([False, False, True, False, True, True])
    swaps = np.array([[1, 2], [3, 4]])
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    a = np.array([1, 2, 3, 3, 4, 5, 5, 2, 1])
    b = np.array([4, 2, 4, 2, 5, 3, 5, 1, 5])
    expected = []
    for state in states:
        marks = mark.copy()
        marks[swaps[state.astype(bool)].ravel()] ^= True
        expected.append(int((marks[a] & marks[b]).sum()))
    np.testing.assert_array_equal(marked_counts(a, b, mark, swaps, states), expected)


def test_contact_gate_rejects_a_new_low_angle_boundary():
    radians = np.radians([0, 0, 20, 22]) / 2
    q = np.c_[np.cos(radians), np.zeros((4, 2)), np.sin(radians)]
    labels = np.array([[[1, 2, 3]]])
    gate, bins = contact_constraints(q, labels, np.array([[1, 3]]), np.array([[0], [1]]))
    np.testing.assert_array_equal(gate, [True, False])
    np.testing.assert_array_equal(bins, [True, False])


def test_stability_gate_requires_twice_the_measured_target_radius():
    assert stable_selection(1, [.10, .075], .01) == 1
    assert stable_selection(1, [.10, .075], .02) == 0
