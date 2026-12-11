from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from directional_pair_moments import directional_budgets, moment_interval, pair_moment_feasible


def test_directional_budgets_include_returning_grains_and_valid_endpoint_pairs():
    for line in product((0, 1, 2), repeat=5):
        labels = np.asarray(line)[:, None, None]
        mask = np.ones_like(labels, dtype=bool)
        mask[2] = False
        lengths = [b - a for a, b in combinations(range(len(line)), 2)
                   if mask[a, 0, 0] and mask[b, 0, 0] and line[a] == line[b] > 0]
        expected = len(lengths), sum(lag ** 2 for lag in lengths)
        for axis in range(3):
            assert directional_budgets(np.moveaxis(labels, 0, axis), np.moveaxis(mask, 0, axis), axis) == expected


def test_moment_interval_extrema_match_exhaustive_small_integer_boxes():
    lower = np.array([1, 0, 2, 1])
    weights = np.arange(1, 5) ** 2
    for delta in product(range(3), repeat=4):
        upper = lower + delta
        by_mass = {}
        for counts in product(*(range(lo, hi + 1) for lo, hi in zip(lower, upper))):
            by_mass.setdefault(sum(counts), []).append(int(weights @ counts))
        for mass, moments in by_mass.items():
            assert moment_interval(lower, upper, mass) == (min(moments), max(moments))
        assert moment_interval(lower, upper, int(upper.sum()) + 1) is None


def test_individually_feasible_targets_can_fail_together():
    lower, upper = np.zeros(3, dtype=int), np.full(3, 2)
    assert pair_moment_feasible(lower, np.array([0, 2, 2]), 2, 10)
    assert pair_moment_feasible(lower, np.array([2, 0, 2]), 2, 10)
    assert not pair_moment_feasible(lower, np.array([0, 0, 2]), 2, 10)
