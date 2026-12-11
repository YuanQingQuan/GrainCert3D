from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp5_plane_budget_calibration import section_features, spectral_matrix


def test_spectral_bound_includes_all_small_masked_partitions():
    length = 5
    possible = length - np.arange(1, length)
    spectral = spectral_matrix(length)
    for line in product((0, 1, 2), repeat=length):
        a = np.asarray(line)
        same = np.array([np.count_nonzero((a[:-lag] == a[lag:]) & (a[:-lag] > 0))
                         for lag in range(1, length)])
        assert np.all(spectral @ (same / possible) <= (a > 0).mean() + 1e-12)


def test_spectral_bound_excludes_a_pointwise_legal_nonphysical_curve():
    assert np.any(spectral_matrix(4) @ [1., 0., 0.] > 1)


def test_section_estimates_do_not_access_the_volume_reference():
    shape = (25, 25, 25)
    planes = [np.ones(shape, dtype=int) for _ in range(3)]
    first = section_features(np.ones(shape, dtype=int), 1, planes)
    second = section_features(np.zeros(shape, dtype=int), 1, planes)
    for a, b in zip(first[:2], second[:2]):
        np.testing.assert_array_equal(a, b)
    assert first[2][-1] == 1
    assert second[2][-1] == 0
