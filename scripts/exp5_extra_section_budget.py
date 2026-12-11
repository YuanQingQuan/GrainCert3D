"""Compare a fourth section with equal-budget distributed probes in measured volumes."""
from __future__ import annotations

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import correct, fit_patches, PATCH_RADIUS, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import paired_slices
from grains import segment_grains


OUTPUT = Path("results/exp5/extra_section_budget.json")
SPECIMENS = {"E309L", "NIST_IN718", "BeladiFerrite", "Al1050", "Al6016-T4"}


def planes_seen(shape, offsets, masks):
    seen = np.zeros(shape, dtype=bool)
    for a, p in enumerate(offsets):
        np.moveaxis(seen, a, 0)[p] |= masks[a]
    return seen


def boundary_band(assignment):
    boundary = np.zeros_like(assignment, dtype=bool)
    for axis in range(3):
        a, b = paired_slices(axis)
        face = (assignment[a] > 0) & (assignment[b] > 0) & (assignment[a] != assignment[b])
        boundary[a] |= face
        boundary[b] |= face
    return distance_transform_edt(~boundary) <= 1 if boundary.any() else boundary


def probe_masks(shape, offsets, seen, assignment):
    zs = tuple((shape[0] * p) // 8 for p in (1, 3, 5, 7))
    if len(set(zs)) != 4 or offsets[0] in zs:
        raise ValueError("Four distinct supplemental levels are required")
    rows, cols = (np.array_split(np.delete(np.arange(n), i), 2)
                  for n, i in zip(shape[1:], offsets[1:]))
    quadrants = [np.ix_(yy, xx) for yy in rows for xx in cols]
    risk = boundary_band(assignment) * distance_transform_edt(~seen)
    value = np.array([[float(risk[z][region].sum()) for z in zs] for region in quadrants])
    placement = max(permutations(range(4)), key=lambda p: sum(value[a, z] for a, z in enumerate(p)))
    output = {key: np.zeros(shape, dtype=bool) for key in ("fourth_plane", "fixed_quadrants", "boundary_quadrants")}
    z = max((i for i in range(shape[0]) if i != offsets[0]), key=lambda i: (
        min(abs(i - offsets[0]), i, shape[0] - 1 - i), -abs(i - shape[0] // 2), -i))
    output["fourth_plane"][z][np.ix_(np.concatenate(rows), np.concatenate(cols))] = True
    for i, region in enumerate(quadrants):
        output["fixed_quadrants"][zs[i]][region] = True
        output["boundary_quadrants"][zs[placement[i]]][region] = True
    return output, {"quadrant_levels_fixed": zs, "quadrant_levels_boundary": [zs[i] for i in placement],
                    "fourth_plane_level": z, "selection_scores": value.tolist()}


def assimilate(base, support, old_distance, acquired, q):
    """Replace the baseline only where a new indexed measurement is nearer."""
    if not acquired.any():
        return base, support
    distance, indices = distance_transform_edt(~acquired, return_indices=True)
    taken = distance < old_distance
    result = base.copy()
    result[taken] = q[tuple(axis[taken] for axis in indices)]
    return result, support | taken


def measured_faces(label, valid):
    count = 0
    for axis in (1, 2):
        a, b = paired_slices(axis)
        count += np.count_nonzero(valid[a] & valid[b] & (label[a] != label[b]))
    return int(count)


def evaluate(q, valid, truth, positions, *, reflected_control=False):
    sections = [q.take(z, axis=a) for a, z in enumerate(positions)]
    masks = [valid.take(z, axis=a) for a, z in enumerate(positions)]
    offsets, info = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    fitted, _ = fit_patches(sections, tracks, offsets)
    exposure = geometry_exposure(valid.shape, offsets)
    base, _ = correct(base, assignment, exposure, fitted, paired=True, radius=PATCH_RADIUS, margin=True)
    seen = planes_seen(valid.shape, offsets, masks)
    probes, allocation = probe_masks(valid.shape, offsets, seen, assignment)
    geometrical_budget = (valid.shape[1] - 1) * (valid.shape[2] - 1)
    assert all(int(p.sum()) == geometrical_budget and not (p & exposure).any() for p in probes.values())
    old_distance = distance_transform_edt(~seen)
    common = valid & (truth > 0)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    fields = {"three_plane": (base, support)}
    measurements = {}
    if reflected_control:
        fourth = probes["fourth_plane"] & valid
        symmetric = fourth & fourth[:, ::-1, ::-1]
        inputs = (("positioned", symmetric, q), ("reflected", symmetric, q[:, ::-1, ::-1]))
    else:
        inputs = ((name, attempt, q) for name, attempt in probes.items())
    for name, attempt, values in inputs:
        acquired = attempt & valid
        field, populated = assimilate(base, support, old_distance, acquired, values)
        np.testing.assert_array_equal(field[seen], nearest[0][seen])
        np.testing.assert_array_equal(field[acquired], values[acquired])
        fields[name] = field, populated
        measurements[name] = {"attempted": int(attempt.sum()), "indexed": int(acquired.sum()),
                              "measured_in_plane_reference_faces": measured_faces(truth, acquired & (truth > 0))}
        hidden &= ~attempt
    partitions = {}
    for name, (pred, populated) in fields.items():
        lab = segment_grains(pred, populated, threshold=5., min_voxels=16)[0]
        partitions[name] = lab
        common &= lab > 0
    return {
        "positions": positions, "estimated": offsets, "registration": info, **allocation,
        "shared_hidden": int((common & hidden).sum()), "measurements": measurements,
        "methods": {name: score(pred, partitions[name], q, truth, common, hidden)
                    for name, (pred, _) in fields.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reflected-control", action="store_true")
    args = parser.parse_args()
    output = OUTPUT.with_name("extra_section_budget_reflected.json") if args.reflected_control else OUTPUT
    fractions = ((1, 2),) if args.reflected_control else SCOUT_FRACTIONS
    result = {"specimens": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["specimens"].append(entry)
        for num, den in fractions:
            positions = tuple(n * num // den if axis == 0 else n // 2 for axis, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions, reflected_control=args.reflected_control)
            entry["rows"].append(row)
            print(name, positions, {k: round(v["face_f1"], 4) for k, v in row["methods"].items()}, flush=True)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(output)


if __name__ == "__main__":
    main()
