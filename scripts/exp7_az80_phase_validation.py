"""Independent phase-only validation on the authors' serial-PFIB AZ80 segmentation."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import h5py
import numpy as np

from exp4_external import sha256
from exp4_observed import mx, rc
from exp7_phase_volume_swap import budgeted_swaps, phase_transport_costs
from phase_distance import clipped_distance


SOURCE = Path("data/raw/az80_7112791_dataset.dream3d")
SOURCE_SHA256 = "233a5f7240b63d21eb853edef65396ec5b97d0ca0f92781f491e5a166fa66535"
ORIGINS = tuple((1, y, x) for y, x in itertools.product((48, 208, 368), (48, 216, 384)))
SIZE = 64


def static_phase_cost(exposed, keep, shape, ratio):
    distance = np.zeros(shape, dtype=np.float32)
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        cap = (hi - lo) * ratio
        a, b = (clipped_distance(plane, cap) for plane in exposed[i:i + 2])
        for z in range(lo + 1, hi):
            t = (z - lo) / (hi - lo)
            distance[z] = (1 - t) * a + t * b
    return distance


def proposals(observed, keep, shape, ratio):
    hidden = np.ones(shape, dtype=bool)
    hidden[keep] = False
    nearest = np.abs(np.arange(shape[0])[:, None] - keep).argmin(axis=1)
    baseline = observed[nearest]
    static = static_phase_cost(observed, keep, shape, ratio)
    phases = np.where(observed, 2, 1)
    lower, upper, _, _ = phase_transport_costs(phases, keep, shape, axial_in_plane_ratio=ratio)
    mid = (lower + upper) / 2
    # Both cost models use the same union of candidate occupied pixels.
    candidate = baseline | (static < 0) | (mid < 0)
    result = {"nearest": baseline}
    for key, costs in (("static_distance", static), ("transported_distance", mid)):
        unconstrained = costs < 0
        unconstrained[keep] = observed
        fixed_mass, _ = budgeted_swaps(baseline, candidate, costs, costs, keep)
        result[key] = unconstrained
        result[f"matched_{key}"] = fixed_mass
    return hidden, result


def two_point_errors(prediction, reference, hidden):
    values = []
    for axis in range(3):
        a, b, m = (np.moveaxis(v, axis, 0) for v in (prediction, reference, hidden))
        error = []
        for lag in (4, 8, 12, 16):
            use = m[lag:] | m[:-lag]
            error.append((a[lag:] & a[:-lag])[use].mean() - (b[lag:] & b[:-lag])[use].mean())
        values.append(float(np.sqrt(np.mean(np.square(error)))))
    return values


def phase_scores(prediction, reference, hidden):
    support = np.ones_like(hidden)
    measured = reference[hidden]
    predicted = prediction[hidden]
    found = int((predicted & measured).sum())
    beta_count = int(predicted.sum())
    reference_count = int(measured.sum())
    total = beta_count + reference_count
    faces = mx.interface_face_scores(prediction.astype(np.uint8), reference.astype(np.uint8), support, hidden)
    return {"predicted_precipitate": beta_count, "reference_precipitate": reference_count, "precipitate_hits": found,
            "occupancy_f1": 2 * found / total if total else None, "phase_face_f1": faces["exact_f1_micro"],
            "phase_face_f1_zyx": [faces["axes"][a]["exact_f1"] for a in "zyx"],
            "two_point_phase_rmse_zyx": two_point_errors(prediction, reference, hidden)}


def main():
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("The published AZ80 segmentation differs from the audited file")
    container = "DataContainers/ImageDataContainer"
    output = {"source_doi": "10.5281/zenodo.7112791", "source_sha256": SOURCE_SHA256,
              "source_is_registered_sem_segmentation": True, "rows": [], "unscored": []}
    with h5py.File(SOURCE, "r") as file:
        field = file[f"{container}/CellData/ImageData"]
        spacing = file[f"{container}/_SIMPL_GEOMETRY/SPACING"][:]
        output["native_shape_zyx"] = list(field.shape[:3])
        output["spacing_xyz_nm"] = spacing.tolist()
        ratio = float(spacing[2] / np.sqrt(spacing[0] * spacing[1]))
        for origin in ORIGINS:
            z, y, x = origin
            for rate in (2, 4, 8):
                keep = rc.known_slices(SIZE, rate)
                raw_visible = field[z + keep, y:y+SIZE, x:x+SIZE, 0]
                if not np.isin(raw_visible, (0, 255)).all():
                    raise ValueError("Unexpected published image intensities")
                visible = raw_visible == 255
                fraction = float(visible.mean())
                row = {"origin_zyx": origin, "rate": rate, "keep_relative_z": keep.tolist(),
                       "visible_precipitate_fraction": fraction}
                if not .03 <= fraction <= .75:
                    output["unscored"].append(row)
                    continue
                hidden, predictions = proposals(visible, keep, (SIZE,) * 3, ratio)
                reference = field[z:z+SIZE, y:y+SIZE, x:x+SIZE, 0] == 255
                scores = {name: phase_scores(p, reference, hidden) for name, p in predictions.items()}
                output["rows"].append({**row, "metrics": scores})
                print(origin, rate, {k: (round(v["occupancy_f1"], 4), round(v["phase_face_f1"], 4))
                                    for k, v in scores.items()}, flush=True)
    path = Path("results/exp4/phase_validation_AZ80_registered_sem.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
