from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chord_exchange import constrained_exchange, lineal_count, swap_deltas


def test_batched_chord_delta_is_exact_at_grid_edges_and_holes():
    rng = np.random.default_rng(84)
    labels = rng.integers(0, 3, (12, 12, 12))
    a = np.array([[0, 0, 0], [6, 5, 5]])
    step = np.array([1, 0, 0])
    b = a + step
    labels[tuple(a.T)] = 1
    labels[tuple(b.T)] = 2
    after = labels.copy()
    after[tuple(a.T)], after[tuple(b.T)] = 2, 1
    for axis in range(3):
        for lag in (1, 4):
            delta = swap_deltas(np.pad(labels, 4), a + 4, b + 4, axis, lag, 0)
            assert delta.sum() == lineal_count(after, axis, lag)[0] - lineal_count(labels, axis, lag)[0]


def test_exchange_retains_volume_connectivity_and_observed_values():
    labels = np.ones((12, 12, 12), dtype=np.int32)
    labels[6:] = 2
    fixed = np.zeros_like(labels, dtype=bool)
    fixed[0] = True
    target = np.array([.90, .80, 1., .60, .70, 1.])
    result, take, info = constrained_exchange(labels, fixed, target, 47, 100, finite_chords=True)
    assert info["accepted"] > 0
    np.testing.assert_array_equal(result, labels.ravel()[take])
    np.testing.assert_array_equal(np.sort(take.ravel()), np.arange(labels.size))
    np.testing.assert_array_equal(result[fixed], labels[fixed])
    assert ndi.label(result == 1)[1] == ndi.label(result == 2)[1] == 1
