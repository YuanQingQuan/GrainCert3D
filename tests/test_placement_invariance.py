"""Tests for the rigid equal-shape placement witness."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp3_placement_invariance import (grain_shapes, exchangeable_pairs,
                                       swap_positions, geometric_counts)


def _volume():
    labels = np.zeros((64, 64, 64), np.int32)
    block = np.ones((3, 3, 3), bool)
    labels[20:23, 20:23, 20:23] = 1
    labels[30:33, 30:33, 30:33] = 2
    labels[40:43, 40:44, 40:43] = 3  # different shape
    return labels


def test_equal_shape_pairs_found():
    labels = _volume()
    shapes = grain_shapes(labels)
    pairs = exchangeable_pairs(shapes)
    assert (1, 2) in pairs or (2, 1) in pairs
    assert all(3 not in p for p in pairs)


def test_swap_preserves_geometry_and_mask():
    labels = _volume()
    shapes = grain_shapes(labels)
    before = geometric_counts(labels)
    swapped = swap_positions(labels, shapes, [(1, 2)])
    assert np.array_equal(swapped > 0, labels > 0)
    assert geometric_counts(swapped) == before
    # the two grains actually moved
    assert swapped[20, 20, 20] == 2 and swapped[30, 30, 30] == 1


def test_swap_moves_orientation_assignment():
    labels = _volume()
    shapes = grain_shapes(labels)
    swapped = swap_positions(labels, shapes, [(1, 2)])
    # label identity at a fixed position changed -> orientation field changes
    assert not np.array_equal(swapped, labels)
    assert np.array_equal(np.sort(np.unique(swapped)), np.sort(np.unique(labels)))