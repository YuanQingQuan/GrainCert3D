"""Shift-Aware Conformal Risk Control (SA-CRC): a certificate whose threshold follows the specimen.

Why
---
Split CRC calibrates one threshold on pooled calibration data.  Pairs / voxels of different specimens are
not exchangeable: the score distribution changes with grain size and boundary density, and the calibration
pool is dominated by whichever specimen contributes most units.  On dev OOF data this makes the pooled
Pair-CRC *invalid in the boundary stratum* on two of three specimens (risk 20-27 % at alpha = 10 %) while
being 6x over-conservative on the third, and it certifies 99.6 % of the voxels of the finest specimen at
80 % coverage.

What
----
Let s be an ERROR score (higher = more likely wrong); a unit is certified iff s <= tau.  Write the risk as

    R_w(tau) = P_w(s <= tau) * P_w(err | s <= tau).

  * P_w(s <= tau) is a property of the specimen's own UNLABELLED scores and is measured exactly.
  * P_w(err | s <= tau) is not observable at test time.  SA-CRC bounds it by the calibration envelope

        G(tau) = max_m U_m(tau)  +  max_{m,m'} | g_m(tau) - g_m'(tau) |

    where g_m(tau) is calibration specimen m's empirical tail error rate, U_m its one-sided Clopper-Pearson
    bound and the second term is the largest disagreement ever observed between two calibration specimens
    at the same score (a new specimen is allowed to differ from the hardest one as much as the calibration
    specimens differ from each other).

  * tau_w is the largest threshold with  P_w(s <= tau) * min(1, scale_w * G(tau)) <= alpha.

Validity assumption (weaker than exchangeability, and testable): the new specimen is, at equal score, no
harder than the hardest calibration specimen by more than the observed between-specimen disagreement.
`scale_w` is an optional, label-free multiplier for strata whose error level is known to grow with an
observable quantity (interior-pair missed boundaries grow with the measured boundary-pair density).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

GRID = np.round(np.linspace(0.0, 0.999, 1000), 4)


def lower_tail(s: np.ndarray, e: np.ndarray, grid: np.ndarray = GRID):
    """Counts of (units, erroneous units) with error score <= t for every grid point t."""
    order = np.argsort(s, kind="stable")
    ss, ee = s[order], np.asarray(e, dtype=np.int64)[order]
    idx = np.searchsorted(ss, grid, side="right")
    cum = np.cumsum(ee)
    n_t = idx
    k_t = np.where(idx > 0, cum[np.clip(idx - 1, 0, len(ee) - 1)], 0)
    return n_t.astype(np.int64), k_t.astype(np.int64)


def cp_upper(k, n, level: float) -> np.ndarray:
    """One-sided Clopper-Pearson upper bound, elementwise; 1.0 where n == 0."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    out = np.ones(np.broadcast(k, n).shape)
    ok = (n > 0) & (k < n)
    out[ok] = beta.ppf(level, k[ok] + 1, n[ok] - k[ok])
    return out


def envelope(tails: list[tuple[np.ndarray, np.ndarray]], n_min: int = 200, cp_level: float = 0.95) -> np.ndarray:
    """G(tau) from per-specimen (n_t, k_t) tail counts of the calibration specimens."""
    raws = np.array([np.divide(k, np.maximum(n, 1)) for n, k in tails])
    sup = np.array([n >= n_min for n, _ in tails])
    ups = np.array([np.where(m, cp_upper(k, n, cp_level), 0.0) for (n, k), m in zip(tails, sup)])
    any_sup = sup.any(axis=0)
    both = sup.sum(axis=0) >= 2
    worst = np.where(any_sup, np.max(np.where(sup, ups, 0.0), axis=0), 1.0)
    lo = np.where(both, np.min(np.where(sup, raws, np.inf), axis=0), np.inf)
    hi = np.where(both, np.max(np.where(sup, raws, -np.inf), axis=0), -np.inf)
    gap = np.where(both, hi - lo, 0.0)
    const_gap = float(np.max(gap[both])) if both.any() else 0.0
    g = np.where(any_sup, np.minimum(worst + np.where(both, gap, const_gap), 1.0), 1.0)
    return g


def sa_threshold(s_unlabeled: np.ndarray, g: np.ndarray, alpha: float, scale: float = 1.0,
                 grid: np.ndarray = GRID) -> float:
    """Largest admissible threshold (most efficient) on the specimen's own unlabelled score distribution."""
    n = len(s_unlabeled)
    if n == 0:
        return -1.0
    a = np.sort(s_unlabeled)
    p_low = np.searchsorted(a, grid, side="right") / n
    ok = np.nonzero(p_low * np.minimum(g * scale, 1.0) <= alpha)[0]
    return float(grid[ok[-1]]) if len(ok) else -1.0


def range_scale(d_test: float, d_lo: float, gamma: float = 1.0) -> float:
    """Multiplier of the boundary-stratum envelope for a specimen of measured boundary-pair density `d_test`
    when every calibration window is denser than it (`d_lo` = lowest calibration-window density).

    Inside the calibration density range the specimen-level envelope already covers the hardest calibration
    specimen, so the multiplier is 1.  Below the range the precision of the predicted boundaries drops (dev:
    Spearman +0.8 over a 7x density range; dense -> coarse stress fold 5/5 -> 0/5 violating windows) and the
    envelope is inflated linearly by the distance to the range (dev single-specimen stress folds: 0/26 violating
    with gamma = 1, 1/26 with gamma = 0.5).  Denser than the range, or densities unavailable: 1.
    """
    if not (np.isfinite(d_test) and np.isfinite(d_lo)) or d_test <= 0 or d_lo <= 0:
        return 1.0
    return float(max(d_lo / d_test, 1.0) ** gamma)


def crc_pooled(s_list: list[np.ndarray], e_list: list[np.ndarray], alpha: float, grid: np.ndarray = GRID) -> float:
    """expF rule in error-score convention: largest grid tau with corrected P(s <= tau AND err) <= alpha."""
    n = sum(len(s) for s in s_list)
    n_t = np.zeros(len(grid), np.int64)
    k_t = np.zeros(len(grid), np.int64)
    for s, e in zip(s_list, e_list):
        a, b = lower_tail(s, e, grid)
        n_t += a
        k_t += b
    risk = k_t * (n / max(n - 1, 1)) / n + 1.0 / n
    ok = np.nonzero(risk <= alpha)[0]
    return float(grid[ok[-1]]) if len(ok) else -1.0


def risk_at(s: np.ndarray, e: np.ndarray, tau: float) -> float:
    if tau < 0:
        return 0.0
    c = s <= tau
    return float((c & (np.asarray(e) > 0)).mean())
