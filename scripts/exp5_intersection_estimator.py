"""Test an orthogonal-section C2 estimator corrected by the shared line."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_scout_planes import cases
from observed import _section_labels


LABDCT_TEST = ("Al1050", "Al6016-T4")


def line_bands(labels, axis):
    lines = np.moveaxis(labels, axis, 0)
    bands = np.zeros(lines.shape[1:], dtype=np.float64)
    for lag in range(13, 25):
        bands += ((lines[:-lag] == lines[lag:]) & (lines[:-lag] > 0)).mean(axis=0)
    return bands / 12


def local_labels(q, valid):
    volumes = []
    for normal in range(3):
        quat = np.moveaxis(q, normal, 0)
        mask = np.moveaxis(valid, normal, 0)
        labels = np.stack([_section_labels(section, indexed, 5.) for section, indexed in zip(quat, mask)])
        volumes.append(np.moveaxis(labels, 0, normal))
    return volumes


def predictors(from_rows, from_columns):
    row = from_rows.mean(axis=1)[:, None]
    column = from_columns.mean(axis=0)[None, :]
    intersection = (from_rows + from_columns) / 2
    mean = (row + column) / 2
    return mean, mean - intersection


def anova(field):
    center = field.mean()
    row = field.mean(axis=1)[:, None] - center
    column = field.mean(axis=0)[None, :] - center
    residual = field - center - row - column
    return float(np.mean(row**2 + column**2) / 4), float(np.mean(residual**2))


def summarize(mean, adjustment, truth, weight):
    estimate = mean + weight * adjustment
    error = estimate - truth
    return {"bias": float(error.mean()), "rmse": float(np.sqrt((error**2).mean())),
            "mae": float(np.abs(error).mean()),
            "clipped_rmse": float(np.sqrt(np.mean((np.clip(estimate, 0, 1) - truth)**2))),
            "within_0p02": float((np.abs(error) <= .02).mean())}


def prepare(arrays):
    q, valid, label = arrays
    labels = local_labels(q, valid)
    known = np.where(valid, label, 0)
    axes = []
    for axis in range(3):
        row_normal, column_normal = [normal for normal in range(3) if normal != axis]
        truth = line_bands(known, axis)
        row_lines = line_bands(labels[row_normal], axis)
        column_lines = line_bands(labels[column_normal], axis)
        axes.append((truth, row_lines, column_lines))
    return axes


def coefficient(axes):
    # Mean over all axes and uniformly chosen plane positions within each specimen.
    moments = []
    for truth, row_lines, column_lines in axes:
        mean, delta = predictors(row_lines, column_lines)
        moments.append(((delta * (truth.mean() - mean)).mean(), (delta**2).mean()))
    return np.mean(moments, axis=0)


def calibration_radius(axes, weight):
    errors = []
    for truth, rows, columns in axes:
        mean, delta = predictors(rows, columns)
        errors.append(np.abs(mean + weight * delta - truth.mean()).ravel())
    return float(np.quantile(np.concatenate(errors), .9, method="higher"))


def validation_interval(mean, adjustment, truth, weight, radius):
    estimate = mean + weight * adjustment
    lower = np.clip(estimate - radius, 0, 1)
    upper = np.clip(estimate + radius, 0, 1)
    return {"radius": radius, "coverage": float(((lower <= truth) & (truth <= upper)).mean()),
            "width": float((upper - lower).mean())}


def main():
    specimens = [(name, origin, prepare(arrays)) for name, origin, arrays in cases()]
    populations = {name: axes for name, _, axes in specimens}
    coefficients = {name: coefficient(axes) for name, axes in populations.items()}
    rows = []
    for name, origin, axes in specimens:
        # LabDCT sources never enter the fit. When holding out an AA6014 specimen,
        # exclude the other specimen from the same data source as well.
        training = [other for other in coefficients
                    if other not in LABDCT_TEST and other != name
                    and not (other.startswith("AA6014") and name.startswith("AA6014"))]
        covariance, variance = np.mean([coefficients[other] for other in training], axis=0)
        weight = float(np.clip(covariance / variance, 0., 1.)) if variance else 0.0
        baseline_radius = max(calibration_radius(populations[other], 0.) for other in training)
        corrected_radius = max(calibration_radius(populations[other], weight) for other in training)
        for direction, (truth, row_lines, column_lines) in zip("zyx", axes):
            mean, delta = predictors(row_lines, column_lines)
            oracle_mean, oracle_delta = predictors(truth, truth)
            additive, interaction = anova(truth)
            mean_oracle = summarize(oracle_mean, oracle_delta, truth.mean(), 0)
            full_oracle = summarize(oracle_mean, oracle_delta, truth.mean(), 1)
            assert abs(mean_oracle["rmse"]**2 - additive) < 1e-12
            assert abs(full_oracle["rmse"]**2 - interaction) < 1e-12
            rows.append({"specimen": name, "origin_zyx": origin, "axis": direction,
                         "training_specimens": training, "intersection_weight": weight,
                         "positions": int(truth.size), "reference": float(truth.mean()),
                         "oracle_additive_variance": additive, "oracle_interaction_variance": interaction,
                         "oracle_ideal_weight": additive / (additive + interaction) if additive + interaction else 0.0,
                         "local_plane_mean": summarize(mean, delta, truth.mean(), 0),
                         "local_full_correction": summarize(mean, delta, truth.mean(), 1),
                         "local_calibrated": summarize(mean, delta, truth.mean(), weight),
                         "plane_mean_interval": validation_interval(mean, delta, truth.mean(), 0, baseline_radius),
                         "calibrated_interval": validation_interval(mean, delta, truth.mean(), weight, corrected_radius)})
        print(name, round(weight, 4), flush=True)
    path = Path("results/exp5/intersection_c2_estimator.json")
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
