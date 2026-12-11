"""Bound long-range lineal statistics from short-range chord moments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exp4_hybrid_indep import MATERIALS
from exp4_observed import BOXES, SIZE, load_reference, track_sections
from exp5_stereology import CENTRAL, POSITIONS, CHECK_POSITIONS
from chord_exchange import lineal_count


SHORT = (1, 4, 8, 12)
LONG = (16, 24)


def chord_kernel(lengths, lags):
    return np.maximum(0, 1 - np.asarray(lags)[:, None] / np.asarray(lengths))


def bounds(max_length, short, lower, upper, long):
    """Sharp linear-program bounds for the relaxed volume-weighted chord law."""
    lengths = np.arange(1, max_length + 1)
    kernel = chord_kernel(lengths, short)
    constraints = np.vstack((kernel, -kernel))
    limits = np.r_[upper, -np.asarray(lower)]
    output = []
    for lag, row in zip(long, chord_kernel(lengths, long)):
        solutions = [linprog(sign * row, A_ub=constraints, b_ub=limits,
                             A_eq=np.ones((1, len(lengths))), b_eq=[1], method="highs")
                     for sign in (1., -1.)]
        if not all(solution.success for solution in solutions):
            raise ValueError("The supplied short chord moments admit no normalized chord law")
        output.append({"lag": lag, "lower": float(solutions[0].fun), "upper": float(-solutions[1].fun),
                       "extremal_laws": [[[int(k), float(p)] for k, p in zip(lengths, solution.x) if p > 1e-9]
                                          for solution in solutions]})
    return output


def lineal_per_voxel(field, axis, lags):
    denom = np.count_nonzero(field > 0)
    return np.asarray([lineal_count(field, axis, r)[0] / denom for r in lags])


def same_per_voxel(field, axis, lag):
    field = np.moveaxis(field, axis, 0)
    return float(np.count_nonzero((field[lag:] == field[:-lag]) & (field[:-lag] > 0)) /
                 np.count_nonzero(field > 0))


def exact_short_moment_witness():
    """Two connected two-grain fields, equal volumes and exact short-axis moments."""
    first = np.ones((48, 6, 4), dtype=np.int32)
    first[24:] = 2
    second = first.copy()
    second[:, :2] = 1
    second[:, 4:] = 2
    for i in range(4):
        second[12 * i:12 * (i + 1), 2:4] = 1 + i % 2
    np.testing.assert_array_equal(np.bincount(first.ravel()), np.bincount(second.ravel()))
    statistics = [lineal_per_voxel(field, 0, (*SHORT, *LONG)) for field in (first, second)]
    np.testing.assert_allclose(statistics[0][:len(SHORT)], statistics[1][:len(SHORT)], atol=1e-12)
    return {"type": "synthetic mathematical witness", "shape": first.shape, "grain_volumes": [576, 576],
            "short_equal": statistics[0][:len(SHORT)].tolist(),
            "long_lineal": [values[len(SHORT):].tolist() for values in statistics],
            "long_same": [[same_per_voxel(field, 0, lag) for lag in LONG] for field in (first, second)]}


def evaluate(q, mask, reference, positions):
    observed = [track_sections(q.take(p, axis)[None], mask.take(p, axis)[None])[0]
                for axis, p in enumerate(positions)]
    rows = []
    for axis in range(3):
        estimates = np.stack([lineal_per_voxel(lab, axis - (axis > normal), SHORT)
                              for normal, lab in enumerate(observed) if normal != axis])
        measured_short = lineal_per_voxel(reference, axis, SHORT)
        measured_long = lineal_per_voxel(reference, axis, LONG)
        same = np.asarray([same_per_voxel(reference, axis, r) for r in LONG])
        obs_interval = bounds(reference.shape[axis], SHORT, estimates.min(axis=0), estimates.max(axis=0), LONG)
        true_interval = bounds(reference.shape[axis], SHORT, measured_short, measured_short, LONG)
        rows.append({"axis": "zyx"[axis], "section_short": estimates.tolist(),
                     "reference_short": measured_short.tolist(), "reference_long_lineal": measured_long.tolist(),
                     "reference_long_same": same.tolist(), "reference_long_non_lineal": (same - measured_long).tolist(),
                     "section_interval": obs_interval, "exact_short_interval": true_interval})
    return rows


def main():
    output = {}
    for material in MATERIALS:
        if material == "NIST_IN718":
            with np.load("data/processed/NIST_IN718.npz") as archive:
                q, valid, labels = (archive[k] for k in ("quat", "mask", "lab"))
        else:
            q, valid, labels = load_reference(material)
        origin = CENTRAL.get(material, BOXES.get(material))
        window = tuple(slice(i, i + SIZE) for i in origin)
        field = np.where(valid[window], labels[window], 0)
        runs = []
        for pos in (*POSITIONS, *CHECK_POSITIONS):
            results = evaluate(q[window], valid[window], field, pos)
            runs.append({"positions": pos, "axes": results})
        output[material] = {"origin": origin, "runs": runs}
        print(material, len(runs), flush=True)
    path = Path("results/exp5/chord_moment_envelopes.json")
    path.write_text(json.dumps({"short": SHORT, "long": LONG, "witness": exact_short_moment_witness(),
                                "materials": output}, indent=2, allow_nan=False),
                    encoding="utf-8")


if __name__ == "__main__":
    main()
