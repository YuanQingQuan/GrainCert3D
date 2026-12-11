"""Audit joint directional C2 constraints on existing measured volumes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exp3_feasibility_zones import load_window
from directional_pair_moments import directional_budget_columns, pair_moment_feasible
from finite_window import correlation_envelope


def window_sources():
    for name in ("PureIron", "E309L", "SmallIN100", "BeladiFerrite", "NIST_IN718"):
        yield name, None, load_window(name)
    for name, suffix in (("AA6014_NoIA", "remote"), ("AA6014_IA_interior", "")):
        stem = f"{name}_{suffix}" if suffix else name
        result = Path(f"results/exp4/linked_sections_{name}_4x.json")
        windows = json.loads(result.read_text(encoding="utf-8"))["windows"]
        with np.load(f"data/processed/{stem}.npz") as volume:
            field = np.where(volume["mask"], volume["lab"], 0)
        for row in windows:
            origin = row["origin_zyx"]
            tile = tuple(slice(o, o + 64) for o in origin)
            yield name, origin, field[tile]


def axis_inputs(field, axis):
    mask = field > 0
    count = field.shape[axis] - 1
    rows = correlation_envelope(field, mask, axis, count)
    pairs, measured, lower, upper = np.zeros((4, count), dtype=np.int64)
    for row in rows:
        i = row["lag_vox"] - 1
        pairs[i] = row["pairs"]
        measured[i] = row["same_grain_count"]
        lower[i] = max(row["lineal_count"], row["aggregate_lower_count"])
        upper[i] = row["caliper_morphology_upper_count"]
    columns = directional_budget_columns(field, mask, axis)
    return pairs, measured, lower, upper, columns


def plane_position_audit(columns, measured, lower, upper):
    """Exact finite-population errors for independent uniform normal positions."""
    result = {}
    sampled = []
    for label, budget in zip(("pair_count", "squared_distance"), columns):
        truth = int(budget.sum())
        row = budget.shape[0] * budget.sum(axis=1)
        col = budget.shape[1] * budget.sum(axis=0)
        estimates = (row[:, None] + col[None, :]) / 2
        sampled.append(estimates.ravel())
        if abs(float(estimates.mean()) - truth) > 1e-6:
            raise AssertionError("Plane estimator must be unbiased under uniform sampling")
        if truth:
            errors = abs(estimates / truth - 1.)
            result[label] = {"position_pairs": int(errors.size),
                             "absolute_relative_error_quantiles": np.quantile(errors, [.5, .9, 1.]).tolist(),
                             "within_five_percent": float((errors <= .05).mean())}
    # Treat the true first 24 lags as fixed and test whether any real-valued
    # completion fits the two plane estimates, used here as exact constraints.
    lo, hi = lower.copy(), upper.copy()
    lo[:24] = hi[:24] = measured[:24]
    pair_count, distance = sampled
    weights = np.arange(1, len(lo) + 1, dtype=np.int64) ** 2
    capacity = hi - lo
    mass = pair_count - lo.sum()
    moment = distance - lo @ weights
    filled_low = np.clip(mass[:, None] - (np.cumsum(capacity) - capacity), 0, capacity)
    descending = capacity[::-1]
    filled_high = np.clip(mass[:, None] - (np.cumsum(descending) - descending), 0, descending)
    survives = ((mass >= 0) & (mass <= capacity.sum()) & (moment >= filled_low @ weights) &
                (moment <= filled_high @ weights[::-1]))
    result["true_curve_rejected_by_exact_plugin_fraction"] = float(1. - survives.mean())
    return result


def extrapolation_width(pairs, measured, lower, upper, budgets):
    # Known short-lag targets and long-band objective match the existing split.
    lower, upper = lower.copy(), upper.copy()
    lower[:12] = upper[:12] = measured[:12]
    support = np.flatnonzero(pairs[12:24]) + 12
    if not support.size:
        raise ValueError("No valid pairs in the held-out lag band")
    objective = np.zeros(len(pairs))
    objective[support] = 1.0 / (len(support) * pairs[support])
    equality = np.stack([np.ones(len(pairs)), np.arange(1, len(pairs) + 1) ** 2])
    original = [float(objective @ lower), float(objective @ upper)]
    real = float(objective @ measured)
    report = {"pointwise": original, "pointwise_width": original[1] - original[0], "measured": real}
    for label, selected in (("pair_count_only", [0]), ("squared_distance_only", [1]), ("joint", [0, 1])):
        extrema = [linprog(sign * objective, A_eq=equality[selected], b_eq=np.asarray(budgets)[selected],
                           bounds=list(zip(lower, upper)), method="highs") for sign in (1, -1)]
        if not all(result.success for result in extrema):
            raise AssertionError([result.message for result in extrema])
        interval = [float(extrema[0].fun), float(-extrema[1].fun)]
        if not interval[0] - 1e-9 <= real <= interval[1] + 1e-9:
            raise AssertionError("Envelope rejected the measured field")
        report[label] = interval
        report[f"{label}_width"] = interval[1] - interval[0]
    return report


def score_axes(field):
    axes = [axis_inputs(field, axis) for axis in range(3)]
    result = {}
    for axis, name in enumerate("zyx"):
        pairs, measured, lower, upper, columns = axes[axis]
        budgets = tuple(map(int, columns.sum(axis=(1, 2))))
        weights = np.arange(1, len(pairs) + 1, dtype=np.int64) ** 2
        if budgets != (int(measured.sum()), int(measured @ weights)):
            raise AssertionError("Independent voxel and lag calculations disagree")
        band = slice(12, 24)
        perturbations = []
        for endpoint, sign in ((lower, "lower"), (upper, "upper")):
            for fraction in (.25, .5, .75, 1.):
                target = measured[band] + np.rint(fraction * (endpoint[band] - measured[band])).astype(int)
                perturbations.append((sign, fraction, target))
        transfers = []
        for source, direction in enumerate("zyx"):
            if source == axis:
                continue
            source_pairs, source_count, *_ = axes[source]
            if np.all(source_pairs[band] > 0):
                transplant = np.rint(pairs[band] * source_count[band] / source_pairs[band]).astype(int)
                transfers.append((direction, None, transplant))

        def classify(cases):
            scored = []
            for label, fraction, target in cases:
                lo, hi = lower.copy(), upper.copy()
                lo[:12] = hi[:12] = measured[:12]
                pointwise = bool(np.all((lo[band] <= target) & (target <= hi[band])))
                lo[band] = hi[band] = target
                joint = pointwise and pair_moment_feasible(lo, hi, *budgets)
                scored.append({"label": label, "fraction": fraction, "pointwise": pointwise,
                               "joint": joint, "changed": bool(np.any(target != measured[band])),
                               "target_counts": target.tolist()})
            return scored

        result[name] = {"pair_count": budgets[0], "squared_distance": budgets[1],
                        "pairs": pairs.tolist(), "measured_counts": measured.tolist(),
                        "lower_counts": lower.tolist(), "upper_counts": upper.tolist(),
                        "orthogonal_planes_uniform_position_audit": plane_position_audit(columns, measured, lower, upper),
                        "mean_c2_lags_13_to_24": extrapolation_width(pairs, measured, lower, upper, budgets),
                        "within_pointwise_band_perturbations": classify(perturbations),
                        "cross_axis_transfers": classify(transfers)}
    return result


def main():
    output = []
    for name, origin, field in window_sources():
        output.append({"material": name, "origin_zyx": origin,
                       "label_window_sha256": hashlib.sha256(field.tobytes(order="C")).hexdigest(),
                       "positive_voxels": int(np.count_nonzero(field)), "axes": score_axes(field)})
        print(name, origin, flush=True)
    path = Path("results/exp3/directional_pair_moments.json")
    path.write_text(json.dumps({"observed_lags": [1, 12], "target_lags": [13, 24],
                               "windows": output}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
