"""Fit the mixed term of a two-trace interface graph from the third measured plane."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import correct, fit_patches, interface_samples, PATCH_RADIUS, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_trace_continuation import continue_graphs, patch_charts
from grains import segment_grains


OUTPUT = Path("results/exp5/third_trace_curvature.json")
SPECIMENS = {"E309L", "NIST_IN718", "BeladiFerrite", "Al1050", "Al6016-T4"}
MIN_MOMENT_ARM = 12.
RADIUS = 2 * PATCH_RADIUS
MAX_COEFFICIENT = 1 / 16
MIN_POINTS = 6
MAX_ERROR_RATIO = .8


def interpolate_trace(trace, coordinate):
    floor = np.floor(coordinate).astype(int)
    ceil = np.ceil(coordinate).astype(int)
    t = coordinate - floor
    return (1 - t) * trace[floor] + t * trace[ceil]


def fit_mixed_term(points, anchor, axes, charts):
    """Check the curvature on spatially separate parts of the third trace."""
    a, b, c = axes
    pa, pb = points[:, a], points[:, b]
    ua, ub = pa - anchor[a], pb - anchor[b]
    product = ua * ub
    height = interpolate_trace(charts[0], pa) + interpolate_trace(charts[1], pb) - anchor[c]
    within = ((np.sum((points - anchor)**2, axis=1) <= RADIUS**2)
              & (np.abs(product) >= MIN_MOMENT_ARM) & np.isfinite(height))
    points = points[within]
    product = product[within]
    residual = points[:, c] - height[within]
    if len(points) < MIN_POINTS:
        return 0., {"usable_faces": len(points), "accepted": False}
    longest = a if np.ptp(points[:, a]) >= np.ptp(points[:, b]) else b
    order = np.argsort(points[:, longest], kind="stable")
    left, right = np.array_split(order, 2)
    if points[left[-1], longest] == points[right[0], longest]:
        midpoint = (points[order[0], longest] + points[order[-1], longest]) / 2
        left = order[points[order, longest] <= midpoint]
        right = order[points[order, longest] > midpoint]
    if min(len(left), len(right)) < 3:
        return 0., {"usable_faces": len(points), "accepted": False}
    ratio, coefficients = [], []
    for train, check in ((left, right), (right, left)):
        slope = float(product[train] @ residual[train] / (product[train] @ product[train]))
        coefficients.append(slope)
        before = float(np.linalg.norm(residual[check]))
        after = float(np.linalg.norm(residual[check] - slope * product[check]))
        ratio.append(after / before if before else 1.)
    allowed = (coefficients[0] * coefficients[1] > 0 and max(map(abs, coefficients)) <= MAX_COEFFICIENT
               and max(ratio) <= MAX_ERROR_RATIO)
    coefficient = float(product @ residual / (product @ product)) if allowed else 0.
    return coefficient, {"usable_faces": len(points), "accepted": allowed,
                         "split_coefficients": coefficients, "held_trace_error_ratios": ratio}


def infer_mixed_terms(tracks, offsets, patches, sources, charts):
    faces = [interface_samples(track, a, offsets[a]) for a, track in enumerate(tracks)]
    coefficients, diagnostics = [], []
    for patch, axes, chart in zip(patches, sources, charts):
        anchor, grains, _, _, _, _ = patch
        points = faces[axes[2]].get(tuple(sorted(grains)))
        if points is None or np.any(np.abs(anchor - offsets) > RADIUS):
            coefficient, outcome = 0., {"usable_faces": 0, "accepted": False}
        else:
            coefficient, outcome = fit_mixed_term(points, anchor, axes, chart)
        coefficients.append(coefficient)
        diagnostics.append(outcome)
    return coefficients, diagnostics


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    locked = np.zeros_like(exposure)
    for axis, offset in enumerate(offsets):
        np.moveaxis(locked, axis, 0)[offset] |= masks[axis]
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    patches, crossings, sources = fit_patches(sections, tracks, offsets, return_sources=True)
    charts = patch_charts(patches, sources, tracks, offsets)
    coefficients, diagnostics = infer_mixed_terms(tracks, offsets, patches, sources, charts)
    local, _ = correct(base, assignment, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    additive, add_region = continue_graphs(base, assignment, exposure, patches, sources, charts, RADIUS)
    additive = np.where(add_region[..., None], additive, local)
    candidates = {"transport": base, "local_tangent": local, "additive": additive}
    if any(coefficients):
        mixed, region = continue_graphs(base, assignment, exposure, patches, sources, charts, RADIUS,
                                        mixed_coefficients=coefficients)
        mixed = np.where(region[..., None], mixed, local)
    else:
        mixed = additive
    common = valid & (truth > 0)
    partitions = {}
    for name, pred in candidates.items():
        np.testing.assert_array_equal(pred[locked], nearest[0][locked])
        part, _ = segment_grains(pred, support, threshold=5., min_voxels=16)
        partitions[name] = part
        common &= part > 0
    if mixed is not additive:
        np.testing.assert_array_equal(mixed[locked], nearest[0][locked])
        part, _ = segment_grains(mixed, support, threshold=5., min_voxels=16)
        partitions["mixed"] = part
        common &= part > 0
    metrics = {name: score(pred, partitions[name], q, truth, common, hidden) for name, pred in candidates.items()}
    metrics["mixed"] = metrics["additive"] if mixed is additive else score(mixed, partitions["mixed"], q, truth, common, hidden)
    return {
        "positions": positions, "offsets": offsets, "registration": registration, "crossings": crossings,
        "patches": len(patches), "coefficients": coefficients, "third_trace": diagnostics,
        "hidden_common_voxels": int((hidden & common).sum()),
        "mixed_changes": int((hidden & common & np.any(mixed != additive, axis=-1)).sum()),
        "methods": metrics,
    }


def main():
    result = {"max_coefficient": MAX_COEFFICIENT, "min_moment_arm": MIN_MOMENT_ARM, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin,
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "rows": []}
        result["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, sum(bool(c) for c in row["coefficients"]), row["mixed_changes"],
                  {k: round(v["face_f1"], 4) for k, v in row["methods"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
