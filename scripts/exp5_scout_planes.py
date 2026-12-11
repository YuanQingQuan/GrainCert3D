"""Choose two orthogonal cuts using only the first measured section."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import WINDOWS, window_data
from exp5_observed import nearest_planes
from exp5_section_reach import off_axis_errors
from exp7_al1050_labdct import al6016_data, cube, source_data
from grains import segment_grains
from observed import _section_labels


METHODS = ("center", "scout_cover", "reflected")
SCOUT_FRACTIONS = ((1, 3), (1, 2), (2, 3))


def scout_positions(labels, z):
    """Maximize scout area belonging to grains hit by either prospective cut."""
    height, width = labels.shape
    center = (height // 2, width // 2)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    row_ids = [np.unique(line) for line in labels]
    col_ids = [np.unique(line) for line in labels.T]
    bounds = [(side // 4, side - 1 - side // 4) for side in labels.shape]
    covered_y = np.zeros((height, len(sizes)), dtype=np.int8)
    covered_x = np.zeros((width, len(sizes)), dtype=np.int8)
    for y, ids in enumerate(row_ids):
        covered_y[y, ids] = 1
    for x, ids in enumerate(col_ids):
        covered_x[x, ids] = 1
    # Inclusion–exclusion lets all pairs be scored from the one known raster.
    weighted_y = covered_y * sizes
    score = weighted_y.sum(axis=1)[:, None] + (covered_x @ sizes)[None, :] - weighted_y @ covered_x.T
    candidates = [(y, x) for y in range(bounds[0][0], bounds[0][1] + 1)
                  for x in range(bounds[1][0], bounds[1][1] + 1)]
    y, x = min(candidates, key=lambda p: (-score[p], (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2, p))
    positions = {"center": (z, *center), "scout_cover": (z, y, x),
                 "reflected": (z, height - 1 - y, width - 1 - x)}
    fractions = {key: float(score[yz, xz] / max(sizes.sum(), 1)) for key, (_, yz, xz) in positions.items()}
    return positions, fractions


def long_probability(labels, axis):
    counts = []
    for lag in range(13, 25):
        a, b = np.take(labels, np.arange(labels.shape[axis] - lag), axis), np.take(
            labels, np.arange(lag, labels.shape[axis]), axis)
        counts.append(np.mean((a == b) & (a > 0)))
    return float(np.mean(counts))


def fields_from_planes(sections, masks, positions):
    tracks, labels = section_tracks(sections, masks, positions)
    nearest = nearest_planes(sections, masks, positions)
    prediction, support = transported_planes(sections, masks, positions, nearest, tracks)
    partition, _ = segment_grains(prediction, support, threshold=5., min_voxels=16)
    # Estimate each direction from the two planes that contain it.
    profile = [
        float(np.mean([long_probability(labels[normal], sum(i != normal for i in range(axis)))
                       for normal in range(3) if normal != axis]))
        for axis in range(3)
    ]
    return prediction, partition, profile


def geometry_exposure(shape, positions):
    exposure = np.zeros(shape, dtype=bool)
    for axis, pos in enumerate(positions):
        np.moveaxis(exposure, axis, 0)[pos] = True
    return exposure


def evaluate(q, valid, reference, z):
    scout = _section_labels(q[z], valid[z], 5.)
    positions, cover = scout_positions(scout, z)
    baseline = valid & (reference > 0)
    common = baseline.copy()
    hidden = np.ones(valid.shape, dtype=bool)
    candidates = {}
    for name, position in positions.items():
        sections = [q.take(p, axis=a) for a, p in enumerate(position)]
        masks = [valid.take(p, axis=a) for a, p in enumerate(position)]
        prediction, labels, profile = fields_from_planes(sections, masks, position)
        exposure = geometry_exposure(valid.shape, position)
        np.testing.assert_array_equal(prediction[exposure & valid], q[exposure & valid])
        common &= labels > 0
        hidden &= ~exposure
        candidates[name] = prediction, labels, exposure, profile

    budgets = {int(exposure.sum()) for _, _, exposure, _ in candidates.values()}
    if len(budgets) != 1:
        raise AssertionError("Three orthogonal allocations must use equal attempted voxels")
    use = common & hidden
    known = np.where(baseline, reference, 0)
    truth = np.array([long_probability(known, axis) for axis in range(3)])
    all_ids = np.unique(known[baseline])
    scout_ids = np.unique(known[z][baseline[z]])
    metrics = {}
    for name, (prediction, labels, exposure, profile) in candidates.items():
        measured = exposure & baseline
        measured_ids = np.unique(known[measured])
        missing = np.setdiff1d(all_ids, measured_ids)
        metrics[name] = {
            "positions": positions[name], "scout_grain_area_fraction": cover[name],
            "observed_grain_count": len(measured_ids),
            "new_grains_beyond_scout": len(np.setdiff1d(measured_ids, scout_ids)),
            "hidden_volume_of_unseen_grains": float(np.isin(reference[use], missing).mean()),
            "valid_observations": int(measured.sum()),
            "hidden_prediction_coverage": float((labels[hidden & baseline] > 0).mean()),
            "hidden_deg": float(cr.misorientation_angle(prediction[use], q[use]).mean()),
            "face_f1": mx.interface_face_scores(labels, reference, common, hidden)["exact_f1_micro"],
            "long_estimate_abs_error_zyx": np.abs(profile - truth).tolist(),
            "axial_c2_rmse": long_range_scores(labels, reference, common, hidden),
            "off_axis_c2_rmse": off_axis_errors(labels, reference, common, hidden),
        }
    return {"shared_hidden_voxels": int(use.sum()), "attempted_voxels": budgets.pop(), "metrics": metrics}


def cases():
    for specimen in WINDOWS:
        _, origin, arrays = window_data(specimen)
        yield specimen, origin, arrays
    for name, load in (("Al1050", source_data), ("Al6016-T4", al6016_data)):
        arrays, _ = load()
        side = min(64, *arrays[1].shape)
        origin = tuple((dim - side) // 2 for dim in arrays[1].shape)
        yield name, origin, cube(arrays, origin, side)


def main():
    results = {"scout_fractions": SCOUT_FRACTIONS, "methods": METHODS, "specimens": []}
    output = Path("results/exp5/scout_planes_equal_budget.json")
    for specimen, origin, arrays in cases():
        rows = []
        for numer, denom in SCOUT_FRACTIONS:
            row = evaluate(*arrays, numer * arrays[1].shape[0] // denom)
            rows.append(row)
            print(specimen, {k: (v["positions"], round(v["hidden_deg"], 3), round(v["face_f1"], 4))
                              for k, v in row["metrics"].items()}, flush=True)
        results["specimens"].append({"specimen": specimen, "origin_zyx": origin,
                                     "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
                                     "rows": rows})
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
