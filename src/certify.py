"""Local-global compatibility certificates.

Theory (see report for assumptions and proof):

(I) Directional slope identity.  For a stationary polycrystal with rectifiable
grain boundaries of finite area density and finite curvature density,

        -dC2(r,u)/dr |_{r=0+} = S_V(u),

    where C2(r,u) = P(grain(x) = grain(x + r u)) and S_V(u) is the grain-boundary
    area per unit volume projected onto the direction u.

(II) Markov band.  For every r >= 0,
        1 - C2(r,u) <= r S_V(u).

(III) Finite support.  C2(r,u) = 0 for r > D_max(u), the largest grain caliper
    diameter along u.

(IV) Correlation budget.  If C2 = sum_i w_i exp(-r/lambda_i), then
        S_V(u) = sum_i w_i / lambda_i .
    Writing a clustered microstructure as a fraction w of clusters of size L_c
    embedded in a matrix of grain size d,
        S_V = (1-w)/d + w/L_c,
    so the cluster capacity at fixed local grain size is
        w <= S_V L_c ,
    with equality when the matrix contribution vanishes (for w < 1,
    only in the limit d -> infinity). An exponential fit is a surrogate:
    its nonzero tail cannot satisfy exact finite caliper support.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


def fit_exponential_mixture(r: np.ndarray, c2: np.ndarray, n_terms: int = 2,
                            lam_min: float = 1.0, lam_max: float | None = None,
                            n_grid: int = 40) -> dict:
    """Fit C2(r) = sum_i w_i exp(-r/lambda_i) with w>=0, sum w = 1.

    For two terms a grid over (lambda_1, lambda_2) is used with an equality
    constraint enforced by an augmented least-squares row; the best grid point
    is then refined locally.  For one term the weight is fixed to 1.
    """
    r = np.asarray(r, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    if lam_max is None:
        lam_max = max(4.0 * r.max(), 10.0)
    lams = np.geomspace(lam_min, lam_max, n_grid)
    mu = 10.0

    def solve_pair(l1, l2):
        A = np.stack([np.exp(-r / l1), np.exp(-r / l2)], 1)
        Aa = np.vstack([A, mu * np.ones((1, 2))])
        ba = np.concatenate([c2, [mu]])
        w, _ = nnls(Aa, ba)
        s = w.sum()
        if s > 0:
            w = w / s
        resid = float(np.sum((A @ w - c2) ** 2))
        return w, resid

    if n_terms == 1:
        A = np.exp(-r / lams[:, None]).T
        sse = np.sum((A - c2[:, None]) ** 2, axis=0)
        k = int(np.argmin(sse))
        w = np.array([1.0])
        lam = np.array([lams[k]])
    else:
        best = (np.inf, None, None, None)
        for i in range(n_grid):
            for j in range(i + 1, n_grid):
                w, resid = solve_pair(lams[i], lams[j])
                if resid < best[0]:
                    best = (resid, w, lams[i], lams[j])
        _, w, l1, l2 = best
        # local refinement of the two lengths
        from scipy.optimize import minimize
        def obj(x):
            a, b = np.sort(np.exp(x))
            ww, rr = solve_pair(a, b)
            return rr
        res = minimize(obj, np.log([l1, l2]), method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-12, "maxiter": 200})
        l1, l2 = np.sort(np.exp(res.x))
        w, _ = solve_pair(l1, l2)
        lam = np.array([l1, l2])
    order = np.argsort(lam)
    w, lam = w[order], lam[order]
    A = np.exp(-r[:, None] / lam[None, :])
    pred = A @ w
    sv_fit = float(np.sum(w / lam))
    leff = float(np.sum(w * lam))
    return {"w": w, "lam": lam, "sv_fit": sv_fit, "l_eff": leff,
            "w_sum": float(w.sum()), "rmse": float(np.sqrt(np.mean((pred - c2) ** 2))),
            "pred": pred}


def l_eff_integral(r: np.ndarray, c2: np.ndarray, floor: float = 0.02) -> float:
    """Integral correlation length L_eff = trapz(C2 dr) up to C2 < floor."""
    r = np.asarray(r, float)
    c2 = np.asarray(c2, float)
    stop = len(r)
    below = np.nonzero(c2 < floor)[0]
    if below.size:
        stop = min(len(r), below[0] + 1)
    return float(np.trapezoid(c2[:stop], r[:stop]))


@dataclass
class CompatibilityReport:
    sv: float
    dmax: float
    l_eff: float
    slope_measured: float
    slope_relative_error: float
    band_max_violation: float
    cluster_capacity: float
    lambda_eff: float

    def as_dict(self):
        return self.__dict__


def certificate(sv: float, c2_r1: float, r1: float, c2: np.ndarray, r: np.ndarray,
                dmax: float, l_eff: float) -> CompatibilityReport:
    slope = (1.0 - c2_r1) / r1
    band = float(np.max((1.0 - c2) - r * sv))
    lam_eff = 1.0 / sv if sv > 0 else float("inf")
    return CompatibilityReport(
        sv=float(sv), dmax=float(dmax), l_eff=float(l_eff),
        slope_measured=float(slope),
        slope_relative_error=float(slope / sv - 1.0) if sv > 0 else float("nan"),
        band_max_violation=band,
        cluster_capacity=float(sv * dmax),
        lambda_eff=float(lam_eff),
    )


def target_infeasibility(target: dict, sv: float, dmax: float) -> dict:
    """Check a target two-point model against the necessary conditions.

    target = {'w': [...], 'lam': [...]} mixture weights and lengths.
    Returns violation ratios; >1 means a necessary condition is violated.
    """
    w = np.asarray(target["w"], dtype=float)
    lam = np.asarray(target["lam"], dtype=float)
    sv_target = float(np.sum(w / lam))
    slope_ratio = sv_target / sv if sv > 0 else np.inf
    l_eff = float(np.sum(w * lam))
    support_ratio = l_eff / dmax if dmax > 0 else np.inf
    # cluster capacity: the fraction with lambda > local lambda_eff is the cluster fraction
    lam_local = 1.0 / sv if sv > 0 else np.inf
    w_cluster = float(np.sum(w[lam > lam_local]))
    cap_ratio = w_cluster / (sv * float(np.max(lam))) if sv > 0 and np.max(lam) > 0 else np.inf
    return {"sv_target": sv_target, "slope_ratio": slope_ratio,
            "support_ratio": support_ratio, "cluster_capacity_ratio": cap_ratio,
            "feasible_necessary": bool(slope_ratio <= 1 + 1e-9 and support_ratio <= 1 + 1e-9 and cap_ratio <= 1 + 1e-9)}


def psd_check(corr_fn, n: int = 12, spacing: float = 1.0) -> dict:
    """Check positive semi-definiteness of a 3D stationary covariance on an n^3 grid.

    corr_fn(dx,dy,dz) returns the target covariance.  The block-Toeplitz matrix
    must be PSD for any realisable field.
    """
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    d = (idx[:, None, :] - idx[None, :, :]) * spacing
    C = corr_fn(d[..., 0], d[..., 1], d[..., 2])
    ev = np.linalg.eigvalsh(C)
    return {"min_eig": float(ev.min()), "max_eig": float(ev.max()),
            "n_negative": int((ev < -1e-8 * max(1.0, abs(ev).max())).sum()),
            "psd": bool(ev.min() >= -1e-8 * max(1.0, abs(ev).max()))}
