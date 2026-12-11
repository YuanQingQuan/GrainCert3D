"""Use two intersecting grain-boundary traces to estimate a local 3D tangent."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import FERRITE, cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import shared_lattice_offsets
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_section_reach import off_axis_errors
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from exp7_al1050_labdct import al6016_data, cube
from grains import segment_grains


OUTPUT = Path("results/exp5/interface_tangents.json")
FIT_RADIUS = 5.
PATCH_RADIUS = 8
MIN_SIGNAL = .35
MAX_TRACE_RESIDUAL = .8


def interface_samples(section, normal, position):
    """Collect voxel-face centers by the unordered pair of adjacent tracked grains."""
    points = defaultdict(list)
    along = [axis for axis in range(3) if axis != normal]
    for i, axis in enumerate(along):
        front = np.moveaxis(section, i, 0)
        left, right = front[:-1], front[1:]
        line, across = np.nonzero((left > 0) & (right > 0) & (left != right))
        for j, k in zip(line, across):
            pair = tuple(sorted((left[j, k], right[j, k])))
            point = np.empty(3)
            point[normal], point[axis], point[along[1-i]] = position, j + .5, k
            points[pair].append(point)
    return {key: np.asarray(values) for key, values in points.items()}


def fit_normal(points, crossing_axis):
    _, singular, axes = np.linalg.svd(points, full_matrices=False)
    if len(singular) < 3 or singular[1] < 1.:
        return None
    normal = axes[-1]
    if abs(normal[crossing_axis]) < .2:
        return None
    return normal * np.sign(normal[crossing_axis])


def fit_patches(sections, tracks, positions, *, return_sources=False):
    face_maps = [interface_samples(track, axis, positions[axis]) for axis, track in enumerate(tracks)]
    patches = []
    sources = []
    crossings = 0
    for first, second in combinations(range(3), 2):
        third = 3 - first - second
        first_dim, second_dim = second - (second > first), first - (first > second)
        a = tracks[first].take(positions[second], first_dim)
        b = tracks[second].take(positions[first], second_dim)
        orient_a = sections[first].take(positions[second], first_dim)
        shared = (a > 0) & (a == b)
        changes = np.flatnonzero(shared[:-1] & shared[1:] & (a[:-1] != a[1:]))
        crossings += len(changes)
        for site in changes:
            anchor = np.array(positions, dtype=float)
            anchor[third] = site + .5
            pair = tuple(sorted(a[site:site + 2]))
            traces = []
            for axis in (first, second):
                offsets = face_maps[axis][pair] - anchor
                traces.append(offsets[(offsets**2).sum(axis=1) <= FIT_RADIUS**2])
            if min(map(len, traces)) < 3:
                continue
            # Equal geometric weight for the two traces, even with different voxel stair lengths.
            weighted = np.concatenate([trace / np.sqrt(len(trace)) for trace in traces])
            normal = fit_normal(weighted * np.sqrt(min(map(len, traces))), third)
            if normal is None:
                continue
            residual = max(float(np.sqrt(np.mean((trace @ normal)**2))) for trace in traces)
            if residual > MAX_TRACE_RESIDUAL:
                continue
            # In the control, prohibit guessing the missing out-of-plane slope.
            extrusion = fit_normal(np.vstack([traces[0], np.eye(3)[first] * FIT_RADIUS]), third)
            if extrusion is None:
                continue
            patches.append((anchor, a[site:site + 2], orient_a[site:site + 2], normal, extrusion, residual))
            if return_sources:
                sources.append((first, second, third))
    if return_sources:
        return patches, crossings, sources
    return patches, crossings


def correct(base, assignment, exposure, patches, *, paired, radius, margin):
    result = base.copy()
    closest = np.full(assignment.shape, np.inf)
    covered = np.zeros_like(exposure)
    radii = np.broadcast_to(radius, (len(patches),))
    for (anchor, grains, orientations, normal, extrusion, residual), radius in zip(patches, radii):
        lower = np.maximum(0, np.ceil(anchor - radius).astype(int))
        upper = np.minimum(assignment.shape, np.floor(anchor + radius).astype(int) + 1)
        tile = tuple(slice(a, b) for a, b in zip(lower, upper))
        offsets = np.ogrid[tile]
        offsets = [offset - center for offset, center in zip(offsets, anchor)]
        distance = sum(offset**2 for offset in offsets)
        labels = assignment[tile]
        region = ((distance <= radius**2) & ~exposure[tile]
                  & ((labels == grains[0]) | (labels == grains[1])))
        signed = sum(offset * k for offset, k in zip(offsets, normal if paired else extrusion))
        # Keep the observed reconstruction when the inferred sign is within fitting uncertainty.
        evidence = region & (np.abs(signed) >= (MIN_SIGNAL + residual if margin else 1e-9))
        covered[tile] |= evidence
        take = evidence & (distance < closest[tile])
        closest[tile][take] = distance[take]
        result[tile][take] = orientations[(signed[take] > 0).astype(int)]
        # Where the sign agrees with the old grain, preserve its local measured orientation.
        agree = take & (((signed > 0) & (labels == grains[1])) | ((signed < 0) & (labels == grains[0])))
        result[tile][agree] = base[tile][agree]
    return result, covered


def score(q, labels, truth_q, truth, common, hidden):
    use = common & hidden
    b = mx.interface_face_scores(labels, truth, common, hidden)
    return {"hidden_deg": float(cr.misorientation_angle(q[use], truth_q[use]).mean()),
            "face_f1": b["exact_f1_micro"],
            "axis_c2_rmse": long_range_scores(labels, truth, common, hidden),
            "off_axis_c2_rmse": off_axis_errors(labels, truth, common, hidden)}


def evaluate(q, valid, reference, positions, *, infer_offsets=False):
    sections = [q.take(pos, axis) for axis, pos in enumerate(positions)]
    masks = [valid.take(pos, axis) for axis, pos in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks) if infer_offsets else (positions, None)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    if not np.array_equal(assignment > 0, support):
        raise AssertionError("Transported observations and grain identities disagree")
    exposure = geometry_exposure(valid.shape, offsets)
    patches, crossings = fit_patches(sections, tracks, offsets)
    methods = {"baseline": (base, np.zeros_like(exposure))}
    configs = (("one_trace", False, PATCH_RADIUS, True), ("two_traces", True, PATCH_RADIUS, True),
               ("two_traces_broad", True, 2 * PATCH_RADIUS, True),
               ("two_traces_no_margin", True, PATCH_RADIUS, False))
    if infer_offsets:
        configs = configs[:2]
    for label, paired, radius, margin in configs:
        methods[label] = correct(base, assignment, exposure, patches, paired=paired, radius=radius, margin=margin)
    outputs, common = {}, valid & (reference > 0)
    partitions = {}
    locked = exposure & support if infer_offsets else exposure & valid
    expected = nearest[0] if infer_offsets else q
    for label, (pred, _) in methods.items():
        np.testing.assert_array_equal(pred[locked], expected[locked])
        parts, _ = segment_grains(pred, support, threshold=5., min_voxels=16)
        partitions[label] = parts
        common &= parts > 0
    hidden = ~geometry_exposure(valid.shape, positions)
    primary_covered = methods["two_traces"][1] & hidden & common
    for label, (pred, covered) in methods.items():
        parts = partitions[label]
        changed = np.any(pred != base, axis=-1) & hidden & common
        outputs[label] = {
            **score(pred, parts, q, reference, common, hidden),
            "primary_patch_face_f1": mx.interface_face_scores(parts, reference, common, primary_covered)[
                "exact_f1_micro"] if primary_covered.any() else None,
            "covered_voxels": int((covered & common).sum()),
            "changed_voxels": int(changed.sum()),
            "old_deg_changed": float(cr.misorientation_angle(base[changed], q[changed]).mean()) if changed.any() else None,
            "new_deg_changed": float(cr.misorientation_angle(pred[changed], q[changed]).mean()) if changed.any() else None,
        }
    return {"positions": positions, "estimated_positions": offsets, "registration": registration,
            "shared_crossings": crossings, "accepted_patches": len(patches),
            "primary_patch_voxels": int(primary_covered.sum()), "scored_hidden_voxels": int((common & hidden).sum()),
            "methods": outputs}


def new_windows():
    arrays, _ = al6016_data()
    side = min(64, *arrays[1].shape)
    origin = tuple((n - side) // 2 for n in arrays[1].shape)
    earlier = (origin[0] - side, *origin[1:])
    yield "Al6016-T4", earlier, cube(arrays, earlier, side)
    with np.load("data/processed/BeladiFerrite_full.npz") as archive:
        arrays = tuple(archive[k] for k in ("quat", "mask", "lab"))
    origin = (0, 64, 128)
    yield FERRITE, origin, cube(arrays, origin, 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-offsets", action="store_true",
                        help="Use disjoint windows with normal positions inferred from the shared lattice")
    args = parser.parse_args()
    output = OUTPUT.with_name("interface_tangents_hidden_disjoint.json") if args.hidden_offsets else OUTPUT
    results = {"fit_radius": FIT_RADIUS, "patch_radius": PATCH_RADIUS, "specimens": []}
    for name, origin, arrays in (new_windows() if args.hidden_offsets else cases()):
        specimen = {"specimen": name, "origin": origin,
                    "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "rows": []}
        results["specimens"].append(specimen)
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            positions = tuple(round(pos * (side - 1) / 63) for pos, side in zip(nominal, arrays[1].shape))
            row = evaluate(*arrays, positions, infer_offsets=args.hidden_offsets)
            specimen["rows"].append(row)
            m = row["methods"]["two_traces"]
            print(name, positions, row["accepted_patches"], m["changed_voxels"], m["face_f1"], flush=True)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
            tmp.replace(output)


if __name__ == "__main__":
    main()
