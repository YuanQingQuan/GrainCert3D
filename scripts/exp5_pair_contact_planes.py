"""Use paired measured contacts as local boundaries between tracked grains."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import representatives
from exp5_unseen_grain_births import SPECIMENS
from grains import segment_grains


OUTPUT = Path("results/exp5/pair_contact_planes.json")
MIN_CONTACTS = 4
MAX_FACE_RMSE = .85
MIN_ORIENTED_SUPPORT = .75
MAX_DEPTH = 6.
HULL_PADDING = 3.


def contacts_for_plane(labels, axis, position):
    """Return ordered adjacent voxel centers for each measured grain pair."""
    result = defaultdict(list)
    plane_axes = [i for i in range(3) if i != axis]
    for dim, direction in enumerate(plane_axes):
        moved = np.moveaxis(labels, dim, 0)
        a, b = moved[:-1], moved[1:]
        for i, j in zip(*np.nonzero((a > 0) & (b > 0) & (a != b))):
            left, right = int(a[i, j]), int(b[i, j])
            midpoint = np.empty(3)
            midpoint[axis], midpoint[direction], midpoint[plane_axes[1-dim]] = position, i + .5, j
            step = np.zeros(3)
            step[direction] = 1 if left < right else -1
            result[tuple(sorted((left, right)))].append((midpoint, step))
    return {pair: np.asarray(items) for pair, items in result.items()}


def fit_separator(planes):
    """Fit a plane to measured contact faces and verify both sides in each view."""
    points = [p[:, 0] for p in planes]
    center = np.mean([p.mean(axis=0) for p in points], axis=0)
    normalized = np.concatenate([(p - center) / np.sqrt(len(p)) for p in points])
    _, s, basis = np.linalg.svd(normalized, full_matrices=False)
    if s[1] < 1:
        return None
    normal = basis[2]
    if sum(np.mean(p[:, 1] @ normal) for p in planes) < 0:
        normal *= -1
    residuals, fractions = [], []
    for p in planes:
        delta = (p[:, 0] - center) @ normal
        half = .5 * (p[:, 1] @ normal)
        residuals.append(float(np.sqrt(np.mean(delta**2))))
        fractions.append(float(np.mean((delta - half <= 0) & (delta + half >= 0) & (half > 0))))
    if max(residuals) > MAX_FACE_RMSE or min(fractions) < MIN_ORIENTED_SUPPORT:
        return None
    tangents = basis[:2]
    points = np.concatenate(points)
    projected = (points - center) @ tangents.T
    try:
        hull = ConvexHull(projected)
    except QhullError:
        return None
    return center, normal, tangents, hull.equations, max(residuals), points[hull.vertices]


def models(tracks, offsets):
    samples = [contacts_for_plane(t, a, p) for a, (t, p) in enumerate(zip(tracks, offsets))]
    pairs = sorted({key for source in samples for key in source})
    fitted = {}
    attempted = 0
    for pair in pairs:
        selected = [source[pair] for source in samples if pair in source and len(source[pair]) >= MIN_CONTACTS]
        if len(selected) < 2:
            continue
        attempted += 1
        shape = fit_separator(selected)
        if shape is not None:
            fitted[pair] = shape
    return attempted, fitted


def propose(local, support, prior, locked, quaternion, fits, padding):
    new = np.zeros_like(prior)
    conflicts = np.zeros_like(support)
    shape = prior.shape
    for (left, right), (center, normal, tangents, hull, error, vertices) in fits.items():
        radius = MAX_DEPTH + padding + 1.
        lo = np.maximum(0, np.floor(vertices.min(axis=0) - radius).astype(int))
        hi = np.minimum(shape, np.ceil(vertices.max(axis=0) + radius).astype(int) + 1)
        region = tuple(slice(a, b) for a, b in zip(lo, hi))
        old = prior[region]
        if not np.any((old == left) | (old == right)):
            continue
        delta = [g - c for g, c in zip(np.ogrid[region], center)]
        distance = sum(a * b for a, b in zip(delta, normal))
        u, v = [sum(a * b for a, b in zip(delta, direction)) for direction in tangents]
        interior = np.ones(old.shape, dtype=bool)
        for a, b, c in hull:
            interior &= a*u + b*v + c <= padding + 1e-7
        wanted = np.where(distance < 0, left, right)
        switch = ((old == left) | (old == right)) & (old != wanted)
        use = (interior & support[region] & ~locked[region] & switch
               & (np.abs(distance) > max(.5, error)) & (np.abs(distance) <= MAX_DEPTH))
        saved = new[region]
        conflicts[region] |= use & (saved > 0) & (saved != wanted)
        saved[use] = wanted[use]
    change = (new > 0) & ~conflicts
    field = local.copy()
    field[change] = quaternion[new[change]]
    return field, int(change.sum()), int(conflicts.sum())


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    local, _ = correct(base, prior, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    locked = exposure | np.any(local != base, axis=-1)
    dictionary = representatives(sections, tracks)
    tried, fitted = models(tracks, offsets)
    crossing_pairs = {tuple(sorted(patch[1])) for patch in patches}
    fields, changed = {"local": local}, {}
    for key, padding in (("within_contact_hull", 0.), ("extended_contact_hull", HULL_PADDING)):
        field, updates, conflicts = propose(local, support, prior, locked, dictionary, fitted, padding)
        fields[key] = field
        changed[key] = {"updated": updates, "conflicts": conflicts}
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    common = valid & (truth > 0)
    partitions = {}
    for key, field in fields.items():
        np.testing.assert_array_equal(field[locked], local[locked])
        existing = next((part for k, part in partitions.items() if np.array_equal(field, fields[k])), None)
        lab = existing if existing is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        partitions[key] = lab
        common &= lab > 0
    return {
        "positions": positions, "offsets": offsets, "registration": registration,
        "attempted_pairs": tried, "fitted_pairs": len(fitted),
        "pairs_without_accepted_local_patch": sum(pair not in crossing_pairs for pair in fitted),
        "effects": changed, "hidden_common": int((hidden & common).sum()),
        "methods": {key: score(field, partitions[key], q, truth, common, hidden) for key, field in fields.items()},
    }


def main():
    result = {"max_face_rmse": MAX_FACE_RMSE, "min_side_agreement": MIN_ORIENTED_SUPPORT,
              "max_depth": MAX_DEPTH, "extended_hull_padding": HULL_PADDING, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k * m // n if a == 0 else k // 2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, row["attempted_pairs"], row["fitted_pairs"],
                  {k: round(v["face_f1"], 4) for k, v in row["methods"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
