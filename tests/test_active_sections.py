from pathlib import Path
from itertools import combinations
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_active_sections import acquisitions, crossing_gain, cr, optimal_static_allocation, uniform_keeps
from exp4_online_sampling import causal_keeps


def test_crossing_utility_equals_brute_force_posterior_risk():
    def sum_loss(values):
        return np.abs(values - np.median(values)).sum() if len(values) else 0

    for lo, hi in ((1, 8), (2, 7), (3, 3), (2, 11)):
        values = np.arange(lo, hi + 1)
        for q in range(1, 12):
            posterior = sum_loss(values[values <= q]) + sum_loss(values[values > q])
            np.testing.assert_allclose(crossing_gain(lo, hi, q), (sum_loss(values) - posterior) / len(values))


def test_policy_reveals_only_the_initial_planes_and_selected_budget():
    fixed = (0, 8, 16)
    q = cr.euler_to_quat(np.arange(17) * 2., np.zeros(17), np.zeros(17))
    called = []

    def read(z):
        called.append(z)
        return np.broadcast_to(q[z], (8, 8, 4)), np.ones((8, 8), dtype=bool)

    keep, events = acquisitions(read, fixed, 2, conditional=True)
    assert called[:3] == list(fixed)
    assert called[3:] == [e["z"] for e in events]
    assert len(set(called)) == len(called) == len(keep) == 5
    initial = (*range(0, 64, 8), 63)
    u, v = uniform_keeps(initial, 4)
    assert len(set(u) & set(v)) == len(initial)


def test_exact_static_budget_matches_exhaustive_search():
    initial = (0, 6, 13, 17)
    contrast = (1., 2.5, .8)
    selectable = [i for i in range(1, 17) if i not in initial]

    def utility(cuts):
        total = 0
        for a, b, w in zip(initial[:-1], initial[1:], contrast):
            spans = np.diff([a, *(z for z in cuts if a < z < b), b])
            total += w * (((b - a) ** 2 // 4) - np.sum(spans ** 2 // 4)) / (b - a)
        return total

    expected = max(utility(cuts) for cuts in combinations(selectable, 4))
    chosen, value = optimal_static_allocation(initial, contrast, 4)
    np.testing.assert_allclose(value, expected)
    np.testing.assert_allclose(utility(chosen), expected)


def test_causal_sampling_never_reads_backwards_or_exceeds_its_budget():
    q = cr.euler_to_quat(np.linspace(0, 50, 64) ** 1.1, np.zeros(64), np.zeros(64))
    called = []

    def read(z):
        called.append(z)
        return q[z][None, None], np.ones((1, 1), bool)

    keep, rates = causal_keeps(read, last=63, total=13)
    assert list(keep) == called == sorted(set(called))
    assert keep[0] == 0 and keep[-1] == 63 and len(keep) == 13 and len(rates) == 12
    assert np.min(np.diff(keep)) >= 3 and np.max(np.diff(keep)) <= 8
