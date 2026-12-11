from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from phase_distance import clipped_distance, distance_interval, minimax_regret_choice, phase_codomain


def test_censored_distance_extrema_match_every_compatible_completion():
    inside = np.array([[True, False, False], [False, False, False]])
    unknown = np.array([[False, True, True], [False, True, False]])
    low, high = distance_interval(inside, unknown, 3)
    all_fields = []
    for completion in product((False, True), repeat=3):
        field = inside.copy()
        field[unknown] = completion
        all_fields.append(clipped_distance(field, 3))
    np.testing.assert_allclose(low, np.min(all_fields, axis=0))
    np.testing.assert_allclose(high, np.max(all_fields, axis=0))
    assert np.all(low <= high)


def test_regret_against_distinct_candidates_matches_product_interval_enumeration():
    low = np.array([[0., 0.], [1., 0.], [1., 1.]])
    high = np.array([[9., 1.], [2., 2.], [3., 4.]])
    for row in range(2):
        outcomes = np.array(list(product(*zip(low[:, row], high[:, row]))))
        losses = outcomes - outcomes.min(axis=1, keepdims=True)
        assert minimax_regret_choice(low, high)[row] == losses.max(axis=0).argmin()


def test_phase_controls_preserve_measured_beta_and_per_section_counts():
    phase = np.array([[[1, 0, 2], [0, 0, 2]], [[1, 2, 2], [0, 1, 1]]], dtype=np.uint8)
    controls = phase_codomain(phase, seed=173)
    assert not controls["shuffled"][phase == 2].any()
    np.testing.assert_array_equal(controls["shuffled"].sum(axis=(1, 2)), (phase == 0).sum(axis=(1, 2)))
    np.testing.assert_array_equal(controls["unknown"], phase != 2)
