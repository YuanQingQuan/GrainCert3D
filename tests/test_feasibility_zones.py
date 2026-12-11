"""Tests for the three-zone feasibility construction."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp3_feasibility_zones import classify, split_into_tiles
from finite_window import chord_histogram


def _field():
    f = np.zeros((16, 16, 16), np.int32)
    f[2:10, 2:6, 2:6] = 1
    f[2:10, 6:10, 2:6] = 2   # adjacent different grain along y
    f[10:14, 2:10, 2:6] = 3
    return f


def test_width64_reproduces_original():
    f = _field()
    w = split_into_tiles(f, 0, 64)
    # same partition up to relabeling: equal-label pair structure identical
    assert np.array_equal(w > 0, f > 0)
    assert np.array_equal(w == w[2, 2, 2], f == f[2, 2, 2])
    assert np.array_equal(w == w[2, 7, 2], f == f[2, 7, 2])


def test_split_preserves_axial_runs():
    f = _field()
    base = chord_histogram(np.moveaxis(f, 0, 0))
    for width in (1, 2, 4, 8):
        w = split_into_tiles(f, 0, width)
        assert np.array_equal(chord_histogram(w), base)
        assert np.array_equal(w > 0, f > 0)


def test_split_never_merges_different_grains():
    f = _field()
    w = split_into_tiles(f, 0, 1)
    # voxels of grain 1 and grain 2 must carry different witness labels
    assert w[2, 2, 2] != w[2, 7, 2]


def test_chord_witness_does_not_certify_fixed_grain_geometry():
    zone = {"pairs": 100, "measured_count": 40, "lower_count": 30, "upper_count": 60,
            "chord_witness_counts": [20, 35, 40]}
    counts, chord_count = classify([zone], deltas=(-.2, -.05, 0, .1, .3))
    assert counts == {"excluded": 2, "measured_witness": 1, "unresolved": 2}
    assert chord_count == 3
