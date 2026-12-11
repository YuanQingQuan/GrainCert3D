"""SA-CRC primitives: tail counts, pooled threshold, envelope monotonicity and threshold admissibility."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sa_cert as sa


def test_lower_tail_counts_matches_direct_computation():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=5000).astype(np.float32)
    e = (rng.uniform(size=5000) < s).astype(np.int8)
    n_t, k_t = sa.lower_tail(s, e)
    for tau in (0.1, 0.5, 0.9):
        i = int(np.argmin(np.abs(sa.GRID - tau)))
        assert n_t[i] == int((s <= sa.GRID[i]).sum())
        assert k_t[i] == int(((s <= sa.GRID[i]) & (e > 0)).sum())
    assert np.all(np.diff(n_t) >= 0) and np.all(np.diff(k_t) >= 0)


def test_pooled_threshold_is_the_largest_admissible():
    rng = np.random.default_rng(1)
    s = rng.uniform(size=200000).astype(np.float32)
    e = (rng.uniform(size=200000) < s).astype(np.int8)
    tau = sa.crc_pooled([s[:100000], s[100000:]], [e[:100000], e[100000:]], 0.10)
    assert tau > 0
    assert sa.risk_at(s, e, tau) <= 0.10 + 1e-9
    assert sa.risk_at(s, e, min(tau + 0.002, 0.999)) > 0.10 - 1e-9


def test_range_scale_is_one_inside_the_calibration_density_range():
    assert sa.range_scale(0.030, 0.0225) == 1.0          # inside the range
    assert sa.range_scale(0.171, 0.0225) == 1.0          # denser than the range
    assert sa.range_scale(0.0036, 0.0225) == 0.0225 / 0.0036          # below it: linear distance to the range
    assert abs(sa.range_scale(0.0036, 0.0225, 0.5) - (0.0225 / 0.0036) ** 0.5) < 1e-12
    assert sa.range_scale(0.0036, float("nan")) == 1.0 and sa.range_scale(0.0, 0.0225) == 1.0


def test_envelope_dominates_every_calibration_specimen_and_threshold_is_admissible():
    rng = np.random.default_rng(2)
    tails = []
    for bias in (0.0, 0.05):
        s = rng.uniform(size=120000).astype(np.float32)
        e = (rng.uniform(size=120000) < s + bias).astype(np.int8)
        tails.append(sa.lower_tail(s, e))
    g = sa.envelope(tails, n_min=200, cp_level=0.95)
    for n_t, k_t in tails:
        raw = np.divide(k_t, np.maximum(n_t, 1))
        ok = n_t >= 200
        assert np.all(g[ok] >= raw[ok] - 1e-12)
    # a new specimen drawn from the harder calibration population
    s_new = rng.uniform(size=400000).astype(np.float32)
    e_new = (rng.uniform(size=400000) < s_new + 0.05).astype(np.int8)
    for alpha in (0.10, 0.05):
        tau = sa.sa_threshold(s_new, g, alpha)
        assert 0 < tau < 1
        assert sa.risk_at(s_new, e_new, tau) <= alpha
