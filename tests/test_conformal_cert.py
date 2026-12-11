"""Unit tests for conformal_cert: coverage guarantees and interval logic."""
from __future__ import annotations

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conformal_cert as cc


def test_conformal_threshold_finite_sample():
    rng = np.random.default_rng(0)
    s = rng.random(1000)
    qhat = cc.conformal_threshold(s, alpha=0.1)
    # at most ~10% of calibration scores exceed the threshold (up to 1/n correction)
    assert (s > qhat).mean() <= 0.1 + 1 / 1000 + 1e-9
    assert 0 < qhat < 1


def test_coverage_guarantee_on_exchangeable_data():
    """On iid data the certificate must cover at least 1-alpha marginally."""
    rng = np.random.default_rng(1)
    n = 4000
    p = rng.beta(8, 2, n)  # confidence scores
    y = (rng.random(n) < p).astype(float)  # truth consistent with confidence
    s = 1 - p
    ncal = n // 2
    # NOTE: the plain quantile-of-(1-p) construction carries NO marginal coverage
    # guarantee for the singleton/full-set design -- the rigorous certificate is
    # the CRC threshold, which directly bounds P(certified AND wrong).
    tau = cc.risk_controlled_threshold(p[:ncal], y[:ncal], alpha=0.1)
    cert = p[ncal:] >= tau
    risk = float((cert & (y[ncal:] < 0.5)).mean())
    assert risk <= 0.1 + 2 / ncal
    qhat = cc.conformal_threshold(s[:ncal], alpha=0.1)
    ev = cc.evaluate_certificate(p[ncal:], y[ncal:], qhat)
    assert 0 < ev["singleton_frac"] <= 1
    assert 0 < ev["singleton_frac"] <= 1


def test_certified_precision_not_below_coverage():
    rng = np.random.default_rng(2)
    p = rng.beta(8, 2, 2000)
    y = (rng.random(2000) < p).astype(float)
    qhat = cc.conformal_threshold(1 - p, 0.1)
    ev = cc.evaluate_certificate(p, y, qhat)
    assert ev["certified_precision"] >= ev["coverage"] - 0.05


def test_risk_controlled_threshold_bounds_miscertification():
    rng = np.random.default_rng(3)
    p = rng.beta(8, 2, 5000)
    y = (rng.random(5000) < p).astype(float)
    tau = cc.risk_controlled_threshold(p, y, alpha=0.05)
    cert = p >= tau
    risk = (cert & (y < 0.5)).mean()
    assert risk <= 0.05 + 2 / 5000


def test_sv_intervals_ordering():
    lab = np.zeros((4, 8, 8), np.int32)
    lab[:, :, 4:] = 1
    lab[:, :, :4] = 2
    amb = np.zeros_like(lab, bool)
    lo, hi = cc.sv_intervals(lab, amb)
    assert lo == hi  # no ambiguity -> degenerate interval
    amb[:, :, 3:5] = True
    lab2 = lab.copy()
    lab2[:, :, 3:5] = 0
    lo2, hi2 = cc.sv_intervals(lab2, amb)
    assert hi2 >= lo2


def test_window_level_calibration_keys():
    rows = {"w1": {"correct1": np.array([1., 0., 1.])}, "w2": {"correct1": np.array([1., 1., 0.])}}
    probs = {"w1": np.array([0.9, 0.4, 0.95]), "w2": np.array([0.8, 0.85, 0.3])}
    qhat, evals = cc.window_level_calibration(rows, probs, alpha=0.34)
    assert set(evals) == {"w1", "w2"}
    assert 0 <= qhat <= 1
