"""Leave-specimen-out audit of extrapolation from unregistered orthogonal planes."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exp3_directional_pair_moments import window_sources
from exp3_feasibility_zones import ORIGINS
from exp4_observed import BOXES, load_reference
from observed import _section_labels


SHORT = 12
LONG = slice(12, 24)
TARGET_COVERAGE = .90
RNG_SEED = 781027
N_POSITION_PAIRS = 64
MODES = ("short_only", "short_plus_count", "short_plus_two_moments", "direct_long",
         "short_plus_spectral", "moments_plus_spectral", "direct_plus_spectral")


def section_features(field, axis, plane_labels=None):
    """Axial features of each measured plane and of the volume for scoring.

    Normalize by all lattice endpoint pairs. Invalid endpoints contribute zero.
    Plane profiles require only labels from the individual observed planes.
    """
    lines = np.moveaxis(field, axis, 0)
    transverse = [normal for normal in range(3) if normal != axis]
    row_view, column_view = (lines, lines) if plane_labels is None else (
        np.moveaxis(plane_labels[normal], axis, 0) for normal in transverse)
    length, rows, columns = lines.shape
    lags = np.arange(1, length)
    possible = (length - lags) * rows * columns
    row_counts = np.empty((rows, len(lags)))
    column_counts = np.empty((columns, len(lags)))
    truth_counts = np.empty(len(lags))
    for i, lag in enumerate(lags):
        row_pairs = (row_view[:-lag] == row_view[lag:]) & (row_view[:-lag] > 0)
        column_pairs = (column_view[:-lag] == column_view[lag:]) & (column_view[:-lag] > 0)
        row_counts[:, i] = row_pairs.sum(axis=(0, 2)) * rows
        column_counts[:, i] = column_pairs.sum(axis=(0, 1)) * columns
        truth_counts[i] = np.count_nonzero((lines[:-lag] == lines[lag:]) & (lines[:-lag] > 0))

    def project(counts):
        return (counts / possible) @ operators.T

    operators = np.zeros((SHORT + 3, len(lags)))
    operators[:SHORT, :SHORT] = np.eye(SHORT)
    operators[-3] = possible / possible.sum()
    operators[-2] = possible * lags**2 / (possible @ lags**2)
    operators[-1, LONG] = 1 / (LONG.stop - LONG.start)
    return project(row_counts), project(column_counts), project(truth_counts), operators


def local_plane_labels(name, origin, shape):
    if name.startswith("AA6014") or name in ("NIST_IN718", "Zircaloy4Nb_beta"):
        stem = "AA6014_NoIA_remote" if name == "AA6014_NoIA" else name
        with np.load(f"data/processed/{stem}.npz") as volume:
            quat, mask = volume["quat"], volume["mask"]
    else:
        quat, mask, _ = load_reference(name)
    origin = ORIGINS.get(name, BOXES.get(name)) if origin is None else origin
    tile = tuple(slice(o, o + side) for o, side in zip(origin, shape))
    quat, mask = quat[tile], mask[tile]
    digest = hashlib.sha256(quat.tobytes() + mask.tobytes()).hexdigest()
    fields = []
    for normal in range(3):
        sections = np.moveaxis(quat, normal, 0), np.moveaxis(mask, normal, 0)
        segmented = np.stack([_section_labels(q, valid, 5.) for q, valid in zip(*sections)])
        fields.append(np.moveaxis(segmented, 0, normal))
    return fields, digest


def external_zircaloy_windows():
    source = Path("data/processed/Zircaloy4Nb_beta.npz")
    audit = json.loads(Path("_audit/zircaloy_beta_4x.json").read_text())
    from exp4_external import sha256
    if sha256(source) != audit["processed_sha256"]:
        raise ValueError("External volume checksum is different from the acquisition audit")
    with np.load(source) as volume:
        labels = np.where(volume["mask"], volume["lab"], 0)
    for x in audit["fixed_x_origins"]:
        yield "Zircaloy4Nb_beta", (0, 0, x), labels[:, :, x:x + 64]


def measurement_models(first, second):
    mean = (first[:, None] + second[None, :]) / 2
    measured_disagreement = abs(first[:, None] - second[None, :]) / 2
    scale = np.maximum(mean, .01)
    return mean, {"relative": scale, "plane_disagreement": .05 * scale + measured_disagreement}


def split_scores(mean, scale, truth):
    errors = abs(mean - truth) / scale
    return np.stack((errors[..., :SHORT].max(axis=-1),
                     errors[..., :SHORT + 1].max(axis=-1),
                     errors[..., :SHORT + 2].max(axis=-1), errors[..., -1]), axis=-1)


def spectral_matrix(length):
    """Negative off-zero spectrum of zero-padded column autocorrelations."""
    lags = np.arange(1, length)
    frequencies = np.arange(1, length + 1)[:, None] / (2 * length)
    return -2 * (1 - lags / length) * np.cos(2 * np.pi * frequencies * lags)


def interval(operators, spectral, mean, scale, quantile, mode):
    if mode == "direct_long":
        return np.clip(mean[-1] + np.array([-1., 1.]) * scale[-1] * quantile, 0., 1.), True
    count = {"short_plus_count": 1, "short_plus_two_moments": 2, "moments_plus_spectral": 2}.get(mode, 0)
    active = np.array([-1]) if mode == "direct_plus_spectral" else np.arange(SHORT + count)
    measured_matrix = operators[active]
    center = mean[active]
    slack = scale[active] * quantile
    matrix = np.vstack((measured_matrix, -measured_matrix))
    constraint = np.r_[center + slack, -center + slack]
    if mode.endswith("_spectral"):
        matrix = np.vstack((matrix, spectral))
        constraint = np.r_[constraint, np.ones(len(spectral))]
    objective = operators[-1]
    result = [linprog(sign * objective, A_ub=matrix,
                      b_ub=constraint, bounds=(0, 1), method="highs")
              for sign in (1, -1)]
    if all(out.success for out in result):
        return np.array([result[0].fun, -result[1].fun]), True
    if not any(out.status == 2 for out in result):
        raise RuntimeError([out.message for out in result])
    return np.array([0., 1.]), False


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--global-label-control", action="store_true")
    mode.add_argument("--external-zircaloy", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(RNG_SEED)
    groups = defaultdict(lambda: defaultdict(list))
    windows = []
    sources = [(name, origin, field, True) for name, origin, field in window_sources()]
    if args.external_zircaloy:
        sources.extend((name, origin, field, False) for name, origin, field in external_zircaloy_windows())
    for name, origin, field, use_for_calibration in sources:
        local_labels, orientation_sha = ((None, None) if args.global_label_control
                                         else local_plane_labels(name, origin, field.shape))
        axes = []
        for axis in range(3):
            first, second, truth, operators = section_features(field, axis, local_labels)
            mean, scales = measurement_models(first, second)
            if use_for_calibration:
                for model, scale in scales.items():
                    scores = split_scores(mean, scale, truth).reshape(-1, 4)
                    groups[name][model].append(scores)
            # Balanced over either plane's positions with a predeclared random pairing.
            axes.append((truth, operators, mean, scales, rng.permutation(len(second))))
        if use_for_calibration != args.external_zircaloy:
            windows.append((name, origin, hashlib.sha256(field.tobytes()).hexdigest(), orientation_sha, axes))

    cutoffs = {name: {model: np.quantile(np.concatenate(scores), TARGET_COVERAGE,
                                        axis=0, method="higher") for model, scores in by_model.items()}
               for name, by_model in groups.items()}
    score_index = (0, 1, 2, 3, 0, 2, 3)
    results = []
    for name, origin, digest, orientation_sha, axes in windows:
        calibrators = [other for other in cutoffs if other != name]
        thresholds = {model: np.maximum.reduce([cutoffs[other][model] for other in calibrators])
                      for model in cutoffs[calibrators[0]]}
        rows = []
        for axis, (truth, operators, means, scales, positions) in enumerate(axes):
            spectral = spectral_matrix(operators.shape[1] + 1)
            if len(positions) != N_POSITION_PAIRS or len(means) != N_POSITION_PAIRS:
                raise ValueError("Position protocol expects two 64-voxel normal dimensions")
            for row, col in enumerate(positions):
                record = {"axis": "zyx"[axis], "normal_positions": [row, int(col)], "truth": float(truth[-1])}
                for model, values in scales.items():
                    mean, scale = means[row, col], values[row, col]
                    record[model] = {}
                    for key, index in zip(MODES, score_index):
                        bounds, feasible = interval(operators, spectral, mean, scale, thresholds[model][index], key)
                        covered = bool(bounds[0] - 1e-9 <= truth[-1] <= bounds[1] + 1e-9)
                        record[model][key] = {"bounds": bounds.tolist(), "contains_truth": covered,
                                              "feasible": feasible,
                                              "width": float(bounds[1] - bounds[0])}
                rows.append(record)
        results.append({"specimen": name, "origin_zyx": origin, "input_sha256": digest,
                        "orientation_and_mask_sha256": orientation_sha,
                        "calibration_specimens": calibrators,
                        "thresholds": {key: val.tolist() for key, val in thresholds.items()}, "rows": rows})
        print(name, origin, flush=True)

    by_specimen = defaultdict(list)
    for result in results:
        by_specimen[result["specimen"]].extend(result["rows"])
    measures = ("contains_truth", "width", "feasible")
    group_summary = {
        name: {model: {mode: {metric: float(np.mean([row[model][mode][metric] for row in rows]))
                              for metric in measures} for mode in MODES} for model in thresholds}
        for name, rows in by_specimen.items()
    }
    macro = {model: {mode: {metric: float(np.mean([group[model][mode][metric]
                                                   for group in group_summary.values()]))
                           for metric in measures} for mode in MODES} for model in thresholds}
    suffix = "_global_label_control" if args.global_label_control else "_external_zircaloy" if args.external_zircaloy else ""
    output = Path(f"results/exp5/plane_budget_calibration{suffix}.json")
    output.write_text(json.dumps({"nominal_calibration_quantile_per_specimen": TARGET_COVERAGE,
                                 "position_pairs_per_axis": N_POSITION_PAIRS, "random_seed": RNG_SEED,
                                 "plane_label_source": "global_reference_control" if args.global_label_control
                                 else "isolated_2d_segmentation_at_5_degrees",
                                 "equal_specimen_summary": macro, "by_specimen_summary": group_summary,
                                 "windows": results}, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
