"""Select fixed three-section transport candidates using long-lag estimates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from exp4_external import sha256
from exp4_observed import cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_intersection_estimator import LABDCT_TEST, line_bands
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_section_reach import off_axis_errors
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains
from observed import _section_labels
from section_reach import directional_chord_scales


CALIBRATION = Path("results/exp5/intersection_c2_estimator.json")
OUTPUT = Path("results/exp5/intersection_reconstruction.json")
UNIT = "unit_transport"
CHORD = "chord_transport"
KINDS = {"plane_mean": "plane_mean_interval", "intersection": "calibrated_interval"}
DISTANCE_FACTOR = 1.5


def targets_from_planes(sections, masks, positions, weight):
    labels = [_section_labels(q, valid, 5.) for q, valid in zip(sections, masks)]
    average, corrected = [], []
    for axis in range(3):
        first, second = [normal for normal in range(3) if normal != axis]
        a = line_bands(labels[first], axis - (axis > first))
        b = line_bands(labels[second], axis - (axis > second))
        mean = (a.mean() + b.mean()) / 2
        intersection = (a[positions[second]] + b[positions[first]]) / 2
        average.append(mean)
        corrected.append(mean + weight * (mean - intersection))
    return {"plane_mean": np.asarray(average), "intersection": np.asarray(corrected)}


def candidate_scales(labels):
    scales = {UNIT: np.ones(3), CHORD: 1 / directional_chord_scales(labels)}
    for axis, direction in enumerate("zyx"):
        for exponent, name in ((-1, "lower"), (1, "higher")):
            weights = np.ones(3)
            weights[axis] = DISTANCE_FACTOR**exponent
            scales[f"{direction}_{name}"] = weights
    return scales


def score_upper(candidate, baseline, center, radius):
    """Worst allowed increase in squared loss relative to baseline."""
    step = candidate - baseline
    lower = np.clip(center - radius, 0, 1)
    upper = np.clip(center + radius, 0, 1)
    adverse_target = np.where(step >= 0, lower, upper)
    return float(step @ (candidate + baseline - 2 * adverse_target))


def choose(profiles, targets, radii):
    selected = {}
    for kind, target in targets.items():
        selected[f"{kind}_point"] = min(profiles, key=lambda n: np.sum((profiles[n] - target)**2))
        selected[f"{kind}_robust"] = min(
            profiles, key=lambda n: score_upper(profiles[n], profiles[UNIT], target, radii[kind]))
    return selected


def evaluate(q, valid, reference, positions, weight, radii):
    sections = [q.take(pos, axis) for axis, pos in enumerate(positions)]
    masks = [valid.take(pos, axis) for axis, pos in enumerate(positions)]
    start = perf_counter()
    tracks, local = section_tracks(sections, masks, positions)
    targets = targets_from_planes(sections, masks, positions, weight)
    scales = candidate_scales(local)
    candidates = {}
    profiles = {}
    for name, scale in scales.items():
        nearest = nearest_planes(sections, masks, positions, scale)
        prediction, support = transported_planes(sections, masks, positions, nearest, tracks, scale)
        field, _ = segment_grains(prediction, support, threshold=5., min_voxels=16)
        candidates[name] = prediction, field
        profiles[name] = np.array([line_bands(field, axis).mean() for axis in range(3)])
    selected = {"baseline": UNIT, "chord": CHORD, **choose(profiles, targets, radii)}
    elapsed = perf_counter() - start

    exposure = geometry_exposure(valid.shape, positions)
    common = valid & (reference > 0)
    hidden = ~exposure
    measured = valid & exposure
    for prediction, part in candidates.values():
        common &= part > 0
        np.testing.assert_array_equal(prediction[measured], q[measured])
    use = common & hidden
    truth = np.array([line_bands(np.where(valid, reference, 0), a).mean() for a in range(3)])
    # Oracle is evaluated only after candidate generation and observed-only selection.
    selected["oracle_band"] = min(profiles, key=lambda n: np.sum((profiles[n] - truth)**2))
    scores = {}
    for name, (prediction, field) in candidates.items():
        scores[name] = {
            "scale_zyx": scales[name].tolist(),
            "full_band_zyx": profiles[name].tolist(),
            "full_band_rmse": float(np.sqrt(np.mean((profiles[name] - truth)**2))),
            "hidden_deg": float(cr.misorientation_angle(prediction[use], q[use]).mean()),
            "face_f1": mx.interface_face_scores(field, reference, common, hidden)["exact_f1_micro"],
            "hidden_axis_c2_rmse": long_range_scores(field, reference, common, hidden),
            "hidden_off_axis_c2_rmse": off_axis_errors(field, reference, common, hidden),
            "hidden_coverage": float((field[valid & hidden] > 0).mean()),
        }
    return {"positions_zyx": positions, "shared_hidden_voxels": int(use.sum()), "seconds": elapsed,
            "target_zyx": {key: target.tolist() for key, target in targets.items()},
            "reference_band_zyx": truth.tolist(), "selected": selected, "candidates": scores}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--labdct-only", action="store_true")
    args = cli.parse_args()
    rows = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    calibration = {name: [row for row in rows if row["specimen"] == name]
                   for name in {row["specimen"] for row in rows}}
    result = {"calibration_sha256": sha256(CALIBRATION), "axis_distance_factor": DISTANCE_FACTOR,
              "nominal_positions": (*POSITIONS, *CHECK_POSITIONS), "specimens": []}
    output = OUTPUT.with_name(OUTPUT.stem + "_labdct.json") if args.labdct_only else OUTPUT
    for name, origin, arrays in cases():
        if args.labdct_only and name not in LABDCT_TEST:
            continue
        records = calibration[name]
        if [r["axis"] for r in records] != list("zyx") or any(name in r["training_specimens"] for r in records):
            raise ValueError(f"Expected held-out estimation settings for {name}")
        weights = {row["intersection_weight"] for row in records}
        if len(weights) != 1:
            raise ValueError("Expected the same calibrated weight on every axis")
        weight = weights.pop()
        radii = {kind: np.array([r[key]["radius"] for r in records]) for kind, key in KINDS.items()}
        specimen = {"specimen": name, "origin_zyx": origin,
                    "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
                    "calibration_specimens": records[0]["training_specimens"],
                    "intersection_weight": weight, "radii_zyx": {k: r.tolist() for k, r in radii.items()},
                    "rows": []}
        result["specimens"].append(specimen)
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            positions = tuple(round(pos * (length - 1) / 63) for pos, length in zip(nominal, arrays[1].shape))
            row = evaluate(*arrays, positions, weight, radii)
            specimen["rows"].append(row)
            print(name, positions, row["selected"], flush=True)
            staged = output.with_suffix(".tmp")
            staged.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
            staged.replace(output)


if __name__ == "__main__":
    main()
