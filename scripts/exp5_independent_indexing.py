"""Stress three-plane registration using independent perturbations of measured EBSD recuts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from exp4_observed import cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import WINDOWS, off_axis_errors, shared_lattice_offsets, window_data
from exp5_observed import nearest_planes
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains
from section_reach import directional_chord_scales


# Per-component standard deviations in degrees, followed by independent dropout.
CONDITIONS = {"clean": (0., 0., 0.), "dropout": (0., 0., .25),
              "mild": (.6, .4, .10), "strong": (1.4, 1., .25)}
NOMINAL_SIGMA_DEG = 3.
CONTAMINATION = .20
SEED = 94628


def observed_planes(q, mask, positions, condition, seed):
    rng = np.random.default_rng(seed)
    pixel_sigma, plane_sigma, dropout = CONDITIONS[condition]
    sections, masks = [], []
    for axis, position in enumerate(positions):
        section = q.take(position, axis)
        valid = mask.take(position, axis) & (rng.random(section.shape[:2]) >= dropout)
        if pixel_sigma or plane_sigma:
            vector = rng.normal(size=(*valid.shape, 3)) * pixel_sigma
            vector += rng.normal(size=3) * plane_sigma
            rotation = Rotation.from_rotvec(np.deg2rad(vector.reshape(-1, 3))).as_quat(scalar_first=True)
            section = cr.quat_mul(rotation.reshape(section.shape), section)
        section = section.copy()
        section[~valid] = (1., 0., 0., 0.)
        sections.append(section)
        masks.append(valid)
    return sections, masks


def intersection_scores(a, b, ma, mb):
    shape = (len(a), len(b), a.shape[1])
    valid = ma[:, None] & mb[None, :]
    angles = np.full(shape, 62.8, dtype=np.float32)
    angles[valid] = cr.misorientation_angle(np.broadcast_to(a[:, None], (*shape, 4))[valid],
                                           np.broadcast_to(b[None, :], (*shape, 4))[valid])
    scores = np.zeros(shape, dtype=float)
    if valid.any():
        k = np.exp(-.5 * (angles[valid].astype(float) / NOMINAL_SIGMA_DEG) ** 2)
        background = max(float(k.mean()), np.finfo(float).tiny)
        scores[valid] = np.log(CONTAMINATION + (1 - CONTAMINATION) * k / background)
    return -angles[..., ::4].mean(axis=-1).T, -angles.mean(axis=-1).T, scores.sum(axis=-1).T, valid.sum(axis=-1).T


def register(sections, masks):
    z, y, x = sections
    mz, my, mx_ = masks
    yz = intersection_scores(z, y, mz, my)
    xz = intersection_scores(z.transpose(1, 0, 2), x, mz.T, mx_)
    xy = intersection_scores(y.transpose(1, 0, 2), x.transpose(1, 0, 2), my.T, mx_.T)
    original, full, evidence, overlap = (a[:, :, None] + b[:, None, :] + c[None, :, :]
                                         for a, b, c in zip(yz, xz, xy))
    result = {}
    for name, array in (("legacy_stride4", original), ("legacy_full", full), ("evidence", evidence)):
        best = int(array.argmax())
        pos = tuple(map(int, np.unravel_index(best, array.shape)))
        far = sum(np.abs(np.ogrid[tuple(slice(n) for n in array.shape)][axis] - p)
                  for axis, p in enumerate(pos)) >= 4
        result[name] = {"offset": pos, "score": float(array[pos]), "overlap": int(overlap[pos]),
                        "gap_to_distant": float(array[pos] - array[far].max()) if far.any() else None}
    pos, diagnostics = shared_lattice_offsets(sections, masks)
    result["exact_lattice"] = {"offset": pos, **diagnostics}
    return result


def score_reconstruction(q, mask, reference, true_positions, sections, masks, registration):
    methods = {"legacy_unit": (registration["legacy_stride4"]["offset"], False),
               "evidence_unit": (registration["evidence"]["offset"], False),
               "evidence_chord": (registration["evidence"]["offset"], True),
               "known_unit_control": (true_positions, False), "known_chord_control": (true_positions, True)}
    common = mask & (reference > 0)
    hidden = np.ones_like(mask)
    for pos in {true_positions, *(p for p, _ in methods.values())}:
        for axis, coordinate in enumerate(pos):
            np.moveaxis(hidden, axis, 0)[coordinate] = False
    fields, prepared, predictions = {}, {}, {}
    for name, key in methods.items():
        position, use_chord = key
        if position not in prepared:
            prepared[position] = section_tracks(sections, masks, position)
        if key not in predictions:
            tracks, labels = prepared[position]
            scales = 1 / directional_chord_scales(labels) if use_chord else (1., 1., 1.)
            nearest = nearest_planes(sections, masks, position, scales)
            pred, available = transported_planes(sections, masks, position, nearest, tracks, scales)
            field, _ = segment_grains(pred, available, threshold=5., min_voxels=16)
            predictions[key] = pred, field, available
        pred, field, available = predictions[key]
        common &= available & (field > 0)
        fields[name] = pred, field, available
    use = common & hidden
    rows = {}
    for name, (pred, field, available) in fields.items():
        rows[name] = {"hidden_deg": float(cr.misorientation_angle(pred[use], q[use]).mean()),
                      "face_f1": mx.interface_face_scores(field, reference, common, hidden)["exact_f1_micro"],
                      "axial_c2_rmse_13_24": long_range_scores(field, reference, common, hidden),
                      "off_axis_c2_rmse": off_axis_errors(field, reference, common, hidden),
                      "hidden_coverage": float(available[mask & hidden].mean())}
    return {"hidden_voxels": int(use.sum()), "metrics": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specimen", choices=WINDOWS, required=True)
    args = parser.parse_args()
    specimen = args.specimen
    source, origin, (q, mask, labels) = window_data(specimen)
    output = Path(f"results/exp5/independent_indexing_{specimen}.json")
    result = {"specimen": specimen, "source": source, "origin_zyx": origin, "synthetic_perturbation": True,
              "settings": CONDITIONS, "seed": SEED, "nominal_sigma_degrees": NOMINAL_SIGMA_DEG,
              "contamination": CONTAMINATION, "input_hashes": [hashlib.sha256(a.tobytes()).hexdigest()
                                                               for a in (q, mask, labels)], "rows": []}
    for j, positions in enumerate((*POSITIONS, *CHECK_POSITIONS)):
        for condition in CONDITIONS:
            sections, masks = observed_planes(q, mask, positions, condition, SEED + j)
            registration = register(sections, masks)
            row = {"condition": condition, "positions": positions, "registration": registration,
                   "coverage_zyx": [float(m.mean()) for m in masks]}
            if condition == "strong":
                row["reconstruction"] = score_reconstruction(q, mask, labels, positions, sections, masks, registration)
            result["rows"].append(row)
            print(specimen, j, condition, {k: v["offset"] for k, v in registration.items()}, flush=True)
        staged = output.with_suffix(".tmp")
        staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)


if __name__ == "__main__":
    main()
