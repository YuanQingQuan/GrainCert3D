"""Analytic budget for bimodal structures: S_x = a w(1-w)/Lc + b (1-w)/d.

Constants are calibrated on the cell-cluster construction in the connected-matrix
regime (w <= 0.5) and stored in results/exp3/directional_identity_fit.json.
The identity is the quantitative form of the local-global compatibility
condition: for a target directional boundary density S_x, cluster fraction w and
cluster size Lc, the matrix grain size is *forced* to
    d = b (1-w) / (S_x - a w(1-w)/Lc),
so a coarse matrix is incompatible with dense coarse clusters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FIT = Path("results/exp3/directional_identity_fit.json")


def load_constants(default=(2.55, 1.24)) -> tuple[float, float]:
    if FIT.exists():
        d = json.loads(FIT.read_text(encoding="utf-8"))
        return float(d["a"]), float(d["b"])
    return default


def sx_pred(w: float, lc: float, d: float, a: float, b: float) -> float:
    return a * w * (1 - w) / lc + b * (1 - w) / d


def d_required(sx: float, w: float, lc: float, a: float, b: float) -> float:
    """Matrix grain size forced by the budget; <=0 means the budget is exceeded."""
    denom = sx - a * w * (1 - w) / lc
    if denom <= 0:
        return float("inf")
    return b * (1 - w) / denom


def lc_max(sx: float, w: float, d_min: float, a: float, b: float) -> float:
    """Largest cluster size that still leaves room for a matrix grain of d_min."""
    rem = sx - b * (1 - w) / d_min
    if rem <= 0:
        return 0.0
    return a * w * (1 - w) / rem


def classify(sx: float, w: float, lc: float, n: int, a: float, b: float,
             d_min: float = 2.0) -> dict:
    """Feasibility verdict for a target triple inside an n^3 box."""
    if sx <= a * w * (1 - w) / lc:
        return {"status": "budget_exceeded", "d": None,
                "reason": "clusters alone need more boundary than the target"}
    d = d_required(sx, w, lc, a, b)
    if d < d_min:
        return {"status": "resolution_infeasible", "d": d,
                "reason": f"required matrix grain {d:.1f} < {d_min} voxels"}
    if d > n / 2:
        return {"status": "field_of_view_infeasible", "d": d,
                "reason": f"required matrix grain {d:.1f} > n/2 = {n/2:.0f}"}
    return {"status": "feasible", "d": d, "reason": ""}


def cluster_cap(w: float, lc: float, d: float) -> float:
    """Confined-matrix regime: grains cannot outgrow the cluster cells."""
    return min(d, lc) if w > 0.6 else d
