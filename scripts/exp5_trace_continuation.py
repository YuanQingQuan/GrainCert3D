"""Continue measured intersecting traces as a separable local interface graph."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains


OUTPUT = Path("results/exp5/trace_continuation.json")
MAX_STEP = 2.5
HALF_FACE = .5
MIXED_CURVATURE_LIMIT = 1 / 32


def follow_trace(track, normal, crossing, row0, height0, grains):
    """Track a unique ordered boundary outward, halting at a gap or ambiguity."""
    lines = np.moveaxis(track, crossing - (crossing > normal), -1)
    faces = (lines[:, :-1] == grains[0]) & (lines[:, 1:] == grains[1])
    heights = np.full(len(lines), np.nan)
    anchor = int(np.floor(height0))
    if height0 != anchor + .5 or not faces[row0, anchor]:
        raise ValueError("Expected a measured ordered interface at the anchor")
    heights[row0] = height0
    for step, stop in ((-1, -1), (1, len(lines))):
        previous = height0
        for i in range(row0 + step, stop, step):
            candidates = np.flatnonzero(faces[i]) + .5
            nearby = candidates[np.abs(candidates - previous) <= MAX_STEP]
            if len(nearby) != 1:
                break
            previous = nearby[0]
            heights[i] = previous
    return heights


def patch_charts(patches, sources, tracks, positions):
    charts = []
    for patch, (first, second, cross) in zip(patches, sources):
        anchor, grains, _, _, _, _ = patch
        across_first = follow_trace(tracks[second], second, cross, positions[first], anchor[cross], grains)
        across_second = follow_trace(tracks[first], first, cross, positions[second], anchor[cross], grains)
        charts.append((across_first, across_second))
    return charts


def open_axis(values, axis):
    shape = [1, 1, 1]
    shape[axis] = len(values)
    return values.reshape(shape)


def continue_graphs(base, assignment, exposure, patches, sources, charts, radius, mixed_bound=None,
                    mixed_coefficients=None):
    result = base.copy()
    closest = np.full(assignment.shape, np.inf)
    coverage = np.zeros_like(exposure)
    coefficients = np.zeros(len(patches)) if mixed_coefficients is None else mixed_coefficients
    for patch, axes, (trace_a, trace_b), coefficient in zip(patches, sources, charts, coefficients):
        anchor, grains, orientations, normal, _, residual = patch
        a, b, cross = axes
        lo = np.maximum(0, np.ceil(anchor - radius).astype(int))
        hi = np.minimum(assignment.shape, np.floor(anchor + radius).astype(int) + 1)
        tile = tuple(slice(x, y) for x, y in zip(lo, hi))
        offsets = [coords - p for coords, p in zip(np.ogrid[tile], anchor)]
        distance = sum(offset**2 for offset in offsets)
        graph = open_axis(trace_a[tile[a]], a) + open_axis(trace_b[tile[b]], b) - anchor[cross]
        if coefficient:
            graph += coefficient * offsets[a] * offsets[b]
        signed = offsets[cross] + anchor[cross] - graph
        threshold = HALF_FACE + residual / normal[cross]
        if mixed_bound is not None:
            # Independent digitization uncertainty from the two traces and the anchor.
            threshold = 3 * HALF_FACE + mixed_bound * np.abs(offsets[a] * offsets[b])
        labels = assignment[tile]
        eligible = ((distance <= radius**2) & ~exposure[tile] & (np.abs(signed) > threshold)
                    & ((labels == grains[0]) | (labels == grains[1])))
        coverage[tile] |= eligible
        take = eligible & (distance < closest[tile])
        closest[tile][take] = distance[take]
        result[tile][take] = orientations[(signed[take] > 0).astype(int)]
        same = take & (((signed > 0) & (labels == grains[1])) | ((signed < 0) & (labels == grains[0])))
        result[tile][same] = base[tile][same]
    return result, coverage


def local_f1(partition, reference, common, region):
    if not region.any():
        return None
    return mx.interface_face_scores(partition, reference, common, region)["exact_f1_micro"]


def evaluate(q, valid, reference, positions):
    sections = [q.take(i, axis) for axis, i in enumerate(positions)]
    masks = [valid.take(i, axis) for axis, i in enumerate(positions)]
    tracks, _ = section_tracks(sections, masks, positions)
    nearest = nearest_planes(sections, masks, positions)
    base, support, assignment = transported_planes(sections, masks, positions, nearest, tracks, return_tracks=True)
    patches, crossings, sources = fit_patches(sections, tracks, positions, return_sources=True)
    charts = patch_charts(patches, sources, tracks, positions)
    exposure = geometry_exposure(valid.shape, positions)
    methods = {"baseline": (base, np.zeros_like(exposure))}
    for radius in (PATCH_RADIUS, 2 * PATCH_RADIUS):
        methods[f"plane_{radius}"] = correct(base, assignment, exposure, patches, paired=True, radius=radius, margin=True)
        methods[f"graph_{radius}"] = continue_graphs(base, assignment, exposure, patches, sources, charts, radius)
    methods["graph_guarded"] = continue_graphs(
        base, assignment, exposure, patches, sources, charts, 2 * PATCH_RADIUS, MIXED_CURVATURE_LIMIT)

    common = valid & (reference > 0)
    partitions = {}
    for name, (prediction, _) in methods.items():
        np.testing.assert_array_equal(prediction[valid & exposure], q[valid & exposure])
        parts, _ = segment_grains(prediction, support, threshold=5., min_voxels=16)
        partitions[name] = parts
        common &= parts > 0
    hidden = ~exposure
    middle = methods[f"graph_{2 * PATCH_RADIUS}"][1] & common & hidden
    extension = middle & ~methods[f"plane_{PATCH_RADIUS}"][1]
    results = {}
    for name, (prediction, active) in methods.items():
        field = partitions[name]
        changed = np.any(prediction != base, axis=-1) & hidden & common
        results[name] = {
            **score(prediction, field, q, reference, common, hidden),
            "chart_face_f1": local_f1(field, reference, common, middle),
            "extension_face_f1": local_f1(field, reference, common, extension),
            "covered": int((active & common & hidden).sum()),
            "changed": int(changed.sum()),
            "before_deg_changed": float(cr.misorientation_angle(base[changed], q[changed]).mean()) if changed.any() else None,
            "after_deg_changed": float(cr.misorientation_angle(prediction[changed], q[changed]).mean())
            if changed.any() else None,
        }
    return {"positions": positions, "crossings": crossings, "charts": len(charts), "scored": int((hidden & common).sum()),
            "chart_support": int(middle.sum()), "extension_support": int(extension.sum()), "methods": results}


def main():
    results = {"max_trace_step": MAX_STEP, "mixed_curvature_limit_per_voxel": MIXED_CURVATURE_LIMIT, "specimens": []}
    for name, origin, arrays in cases():
        entry = {"specimen": name, "origin": origin, "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
                 "rows": []}
        results["specimens"].append(entry)
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            positions = tuple(round(pos * (side - 1) / 63) for pos, side in zip(nominal, arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, row["chart_support"], row["extension_support"], row["methods"]["graph_16"]["face_f1"],
                  flush=True)
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
            tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
