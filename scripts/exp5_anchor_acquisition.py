"""Allocate two cuts using visible interface crossings on the first section."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp4_observed import mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_trace_continuation import continue_graphs, patch_charts
from grains import segment_grains
from observed import _section_labels


OUTPUT = Path("results/exp5/anchor_acquisition.json")


def crossing_disks(labels, axis, radius):
    """Potential interface anchors with two indexed voxels on either side."""
    rows = np.moveaxis(labels, axis, 0)
    change = np.zeros(rows.shape, dtype=bool)
    left, right = rows[:, 1:-2], rows[:, 2:-1]
    change[:, 2:-1] = ((left > 0) & (right > 0) & (left != right)
                       & (left == rows[:, :-3]) & (right == rows[:, 3:]))
    disks = []
    for index, crossings in enumerate(change):
        mask = np.zeros_like(rows, dtype=bool)
        mask[index] = crossings
        disk = distance_transform_edt(~mask) <= radius if crossings.any() else mask
        disks.append(np.moveaxis(disk, 0, axis))
    return np.stack(disks)


def select_positions(scout, z):
    height, width = scout.shape
    cy, cx = height // 2, width // 2
    y_regions = crossing_disks(scout, 0, PATCH_RADIUS)
    x_regions = crossing_disks(scout, 1, PATCH_RADIUS)
    candidates = [(y, x) for y in range(height // 4, height - height // 4)
                  for x in range(width // 4, width - width // 4)]
    areas = {p: int(np.count_nonzero((y_regions[p[0]] | x_regions[p[1]]) & (scout > 0))) for p in candidates}
    y, x = min(candidates, key=lambda p: (-areas[p], (p[0] - cy)**2 + (p[1] - cx)**2, p))
    positions = {"center": (z, cy, cx), "anchor": (z, y, x), "reflected": (z, height - 1 - y, width - 1 - x)}
    visible = max(np.count_nonzero(scout > 0), 1)
    return positions, {key: areas[p[1:]] / visible for key, p in positions.items()}


def reconstruction(sections, masks, *, combined_only=False):
    inferred, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, inferred)
    nearest = nearest_planes(sections, masks, inferred)
    base, support, assignment = transported_planes(sections, masks, inferred, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(support.shape, inferred)
    patches, crossings, sources = fit_patches(sections, tracks, inferred, return_sources=True)
    measured_traces = patch_charts(patches, sources, tracks, inferred)
    planar, plane_support = correct(base, assignment, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    traced, trace_support = continue_graphs(base, assignment, exposure, patches, sources,
                                            measured_traces, 2 * PATCH_RADIUS)
    combined = np.where(trace_support[..., None], traced, planar)
    partitioned = {}
    variants = (("baseline", base), ("plane", planar), ("combined", combined))
    for name, prediction in (variants[-1:] if combined_only else variants):
        np.testing.assert_array_equal(prediction[exposure], base[exposure])
        labels, _ = segment_grains(prediction, support, threshold=5., min_voxels=16)
        partitioned[name] = prediction, labels
    return partitioned, inferred, registration, int(crossings), len(patches), plane_support | trace_support


def evaluate(q, valid, reference, z):
    scout = _section_labels(q[z], valid[z], 5.)
    choices, utilities = select_positions(scout, z)
    common = valid & (reference > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    fitted = {}
    output = {}
    budgets = set()
    for name, positions in choices.items():
        slices = [q.take(p, axis=a) for a, p in enumerate(positions)]
        masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
        variants, inferred, registration, crossings, patches, active = reconstruction(slices, masks)
        actual = geometry_exposure(valid.shape, positions)
        hidden &= ~(actual | geometry_exposure(valid.shape, inferred))
        budgets.add(int(actual.sum()))
        for _, labels in variants.values():
            common &= labels > 0
        fitted[name] = variants, active
        output[name] = {"positions": positions, "inferred": inferred, "registration": registration,
                        "scout_crossing_coverage": utilities[name], "valid_measurements": int((actual & valid).sum()),
                        "matched_crossings": crossings, "fitted_patches": patches}
    if len(budgets) != 1:
        raise AssertionError("Allocation must preserve the total attempted voxel count")
    patch_mask = np.logical_or.reduce([active for _, active in fitted.values()]) & common & hidden
    for name, (variants, active) in fitted.items():
        metrics = {}
        for method, (prediction, field) in variants.items():
            metrics[method] = {
                **score(prediction, field, q, reference, common, hidden),
                "patch_union_face_f1": mx.interface_face_scores(field, reference, common, patch_mask)["exact_f1_micro"]
                if patch_mask.any() else None,
            }
        output[name]["common_covered_voxels"] = int((active & common & hidden).sum())
        output[name]["metrics"] = metrics
    return {"attempted": budgets.pop(), "shared_hidden": int((hidden & common).sum()), "placements": output}


def main():
    output = {"scout_fractions": SCOUT_FRACTIONS, "specimens": []}
    for name, origin, arrays in cases():
        entry = {"specimen": name, "origin": origin,
                 "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "rows": []}
        output["specimens"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            row = evaluate(*arrays, len(arrays[0]) * num // den)
            entry["rows"].append(row)
            print(name, {k: (v["positions"], v["inferred"], v["fitted_patches"], v["metrics"]["combined"]["face_f1"])
                         for k, v in row["placements"].items()}, flush=True)
            staged = OUTPUT.with_suffix(".tmp")
            staged.write_text(json.dumps(output, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
            staged.replace(OUTPUT)


if __name__ == "__main__":
    main()
