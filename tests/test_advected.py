from pathlib import Path
from itertools import product
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from advected import interpolate_tracks, minimum_crossing_path
from exp4_orientation_floor import cr, dictionary_floor
from metrics import interface_face_scores


def test_moving_grain_has_a_transported_core_and_unchanged_observations():
    sections = np.zeros((2, 20, 20), dtype=np.int32)
    sections[0, 6:12, 2:7] = 1
    sections[1, 6:12, 12:17] = 1
    keep = np.array([0, 4])
    shape = (5, 20, 20)
    moved, claims = interpolate_tracks(sections, keep, shape, transport=True, chords=True)
    stationary, _ = interpolate_tracks(sections, keep, shape, transport=False, chords=False)
    np.testing.assert_array_equal(moved[keep], sections)
    assert np.all(moved[2, 7:11, 8:11] == 1)
    assert np.all(claims[2, 7:11, 8:11] == 1)
    assert np.all(stationary[2, 7:11, 8:11] == 0)
    assert not np.any(claims[keep])


def test_void_is_not_a_grain_with_chord_support():
    sections = np.zeros((2, 4, 4), dtype=np.int32)
    result, claims = interpolate_tracks(sections, [0, 2], (3, 4, 4), transport=True, chords=True)
    assert not result.any()
    assert not claims.any()


def test_orientation_floor_matches_exhaustive_cubic_minimum():
    rng = np.random.default_rng(3)
    q = cr.random_quaternions(10, rng)
    choices = cr.random_quaternions(7, rng)
    expected = cr.misorientation_angle(q[:, None], choices[None]).min(axis=1)
    np.testing.assert_allclose(dictionary_floor(q, choices), expected, atol=1e-5)


def test_crossing_path_reaches_exhaustive_minimum_for_each_column():
    rng = np.random.default_rng(13)
    labels = rng.integers(0, 4, (4, 3, 2, 2))
    costs = rng.uniform(size=labels.shape)
    left, right = rng.integers(0, 4, (2, 2, 2))
    penalty = 0.6
    path = minimum_crossing_path(labels, costs, left, right, penalty)
    for y, x in product(range(2), repeat=2):
        minimum = np.inf
        returned = np.inf
        for choices in product(range(3), repeat=4):
            ix = (np.arange(4), choices, y, x)
            seq = labels[ix]
            crossings = np.count_nonzero(np.diff(np.r_[left[y, x], seq, right[y, x]]))
            energy = costs[ix].sum() + penalty * crossings
            minimum = min(energy, minimum)
            if np.array_equal(seq, path[:, y, x]):
                returned = min(energy, returned)
        np.testing.assert_allclose(returned, minimum)


def test_face_scoring_distinguishes_exact_localization_and_tolerance():
    labels = np.ones((3, 3, 4), dtype=np.int32)
    labels[:, :, 2:] = 2
    rec = np.ones_like(labels)
    rec[:, :, 3:] = 2
    mask = np.ones(labels.shape, dtype=bool)
    scores = interface_face_scores(rec, labels, mask, mask)
    assert scores["axes"]["x"]["tolerant_f1"] == 1
    assert scores["exact_f1_micro"] == 0
    assert scores["axes"]["x"]["symmetric_mean_distance"] == 1
