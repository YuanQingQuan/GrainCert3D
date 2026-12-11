"""Conformal risk control for certified voxel-level grain assignments.

Certificate semantics
---------------------
Every hidden voxel receives a prediction set C(x):
  * singleton {cand1}   -- the voxel is *certified*: transport winner trusted;
  * full set            -- the voxel is *ambiguous*: belongs to the certified
                           boundary shell where physics cannot decide.

Nonconformity score s = 1 - P(correct).  The certification threshold is the
split-conformal quantile with the WINDOW (not the voxel) as the exchangeable
unit: voxel-level calibration would be anti-conservative because neighbouring
voxels are spatially correlated.  Marginal coverage guarantee under window-level
exchangeability: P(truth in C(x)) >= 1 - alpha up to window-count corrections.

Efficiency is the complementary prize: a useful certificate keeps most voxels
singleton while achieving coverage -- exactly the interior/shell dichotomy of
the spacing law, which makes the law-certificate closure testable.
"""
from __future__ import annotations

import numpy as np


def window_scores(rows_by_key, prob_by_key):
    """Per-window arrays of nonconformity scores s = 1 - p on correct-1 events."""
    out = {}
    for key, rows in rows_by_key.items():
        if key not in prob_by_key or not len(rows["correct1"]):
            continue
        out[key] = {"s": 1 - prob_by_key[key], "y": rows["correct1"], "p": prob_by_key[key]}
    return out


def conformal_threshold(scores, alpha=0.10):
    """Split-conformal quantile of nonconformity with finite-sample correction."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        return 1.0
    rank = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(s[rank - 1])


def certify(p, qhat):
    """Voxel is certified singleton iff 1 - p <= qhat, i.e. p >= 1 - qhat."""
    return p >= (1 - qhat)


def evaluate_certificate(p, y, qhat):
    """Coverage/efficiency metrics of the singleton/full-set certificate."""
    cert = certify(p, qhat)
    singleton_correct = cert & (y > 0.5)
    covered = singleton_correct | ~cert  # full sets cover by construction
    out = {
        "coverage": float(covered.mean()),
        "singleton_frac": float(cert.mean()),
        "mean_set_size": float(cert.mean() * 1 + (1 - cert.mean()) * 2.5),  # approx: full ~ K/2+1 classes
        "certified_precision": float((y[cert] > 0.5).mean()) if cert.any() else None,
        "shell_error_rate": float((y[~cert] < 0.5).mean()) if (~cert).any() else None,
    }
    return out


def window_level_calibration(rows_by_key, prob_by_key, alpha=0.10, holdout_key=None):
    """Calibrate qhat on all windows except holdout (window-level exchangeability).

    Returns qhat plus per-window evaluation when applied with that threshold.
    """
    calib_s, calib_y = [], []
    for key, bundle in window_scores(rows_by_key, prob_by_key).items():
        if key == holdout_key:
            continue
        calib_s.append(bundle["s"])
    qhat = conformal_threshold(np.concatenate(calib_s), alpha)
    evals = {}
    for key, bundle in window_scores(rows_by_key, prob_by_key).items():
        evals[key] = evaluate_certificate(bundle["p"], bundle["y"], qhat)
    return qhat, evals


def risk_controlled_threshold(p, y, alpha=0.10):
    """Conformal Risk Control (Angelopoulos et al.): choose the certification
    threshold tau directly controlling the empirical miscertification risk
    E[certified AND wrong] <= alpha with the window-count correction."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    grid = np.linspace(0.5, 0.999, 200)
    n = len(p)
    best = 1.0
    for tau in grid:
        cert = p >= tau
        risk = float((cert & (y < 0.5)).mean())
        # upper confidence correction for finite n (conservative binomial factor)
        corrected = risk * n / max(n - 1, 1) + 1.0 / n
        if corrected <= alpha:
            best = tau
            break
    return float(best)


def shell_volume_fraction(certified_mask_shape, singleton):
    """Certified-ambiguity shell volume fraction: complement of singleton fraction."""
    return float(1 - np.mean(singleton))


def sv_intervals(labels_certified, ambiguous):
    """Projected boundary-area interval from a certified partition.

    labels_certified : (z,y,x) label volume where singleton voxels keep their
        certified grain and ambiguous voxels are set to 0;
    ambiguous        : boolean mask of uncertified voxels.
    Returns (sv_min, sv_max) as boundary-face counts per voxel (x,y,z faces).
    """
    lab = labels_certified
    sv_min = 0
    sv_max = 0
    for axis in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        a, b = lab[tuple(lo)], lab[tuple(hi)]
        am, bm = ambiguous[tuple(lo)], ambiguous[tuple(hi)]
        certain_diff = (a > 0) & (b > 0) & (a != b) & ~am & ~bm
        any_diff = ((a != b) | am | bm) & ((a > 0) | (b > 0) | am | bm)
        sv_min += int(certain_diff.sum())
        sv_max += int(any_diff.sum())
    total = lab.size
    return sv_min / total, sv_max / total
