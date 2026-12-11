from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from linked_sections import finite_unmatched_distances, linked_sections
from prep_external_al6014 import cr, register


def test_missing_section_does_not_imply_arbitrarily_large_distance():
    interior = np.zeros((16, 16), dtype=bool)
    interior[1:-1, 1:-1] = True
    present, absent = finite_unmatched_distances(interior, 4)
    assert present[8, 8] == -4
    np.testing.assert_array_equal(absent, 4)
    assert (0.75 * present + 0.25 * absent)[8, 8] < 0
    assert (0.25 * present + 0.75 * absent)[8, 8] > 0


def test_linked_boundary_moves_and_measured_sections_are_preserved():
    labels = np.ones((2, 8, 10), dtype=int)
    labels[0, :, 4:] = 2
    labels[1, :, 6:] = 2
    labels[:, 0, 0] = 0
    keep = np.array([0, 4])
    result = linked_sections(None, labels, keep, (5, 8, 10))
    np.testing.assert_array_equal(result[keep], labels)
    assert np.all(result[:, 0, 0] == 0)
    assert np.all(result[2, 1:, :5] == 1)
    assert np.all(result[2, 1:, 5:] == 2)


def test_external_visible_registration_is_independent_of_hidden_orientations():
    rng = np.random.default_rng(79)
    q = cr.random_quaternions(128 * 468, rng).reshape(128, 468, 4).astype(np.float32)
    raw = np.stack([np.roll(q, i, axis=0) for i in range(5)])
    valid = np.ones(raw.shape[:-1], dtype=bool)
    observed = np.array([0, 2, 4])
    first, _, offsets, _ = register(raw, valid, observed=observed)
    np.testing.assert_array_equal(offsets[observed], [[-2, 0], [0, 0], [2, 0]])
    raw[1::2] = (1, 0, 0, 0)
    second, _, modified, _ = register(raw, valid, observed=observed)
    np.testing.assert_array_equal(first[observed], second[observed])
    np.testing.assert_array_equal(offsets[observed], modified[observed])
