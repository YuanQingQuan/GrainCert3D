"""Reconstruct observed grain silhouettes with identifiable local quadrics."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, interface_samples, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import representatives
from exp5_unseen_grain_births import SPECIMENS
from grains import segment_grains


OUTPUT = Path("results/exp5/visible_grain_quadrics.json")
MIN_FACES = 8
MIN_IOU = .65
CORE = .85**2
EXTERIOR = 1.15**2
CROSS_TERMS = ((0, 1), (0, 2), (1, 2))


def outline_bank(tracks, offsets):
    outlines = defaultdict(dict)
    for axis, labels in enumerate(tracks):
        per_grain = defaultdict(list)
        for pair, points in interface_samples(labels, axis, offsets[axis]).items():
            for grain in pair:
                per_grain[int(grain)].append(points)
        for grain, pieces in per_grain.items():
            face = np.concatenate(pieces)
            if len(face) >= MIN_FACES:
                outlines[grain][axis] = face
    return outlines


def fit_quadric(points, offsets, *, tilted):
    axes = tuple(points)
    all_points = np.concatenate(list(points.values()))
    origin = all_points.mean(axis=0)
    for axis in axes:
        origin[axis] = offsets[axis]
    scale = float(np.sqrt(np.mean(np.sum((all_points - origin)**2, axis=-1))))
    if scale < 1:
        return None
    cross = [ab for ab in CROSS_TERMS if tilted and not (len(axes) == 2 and ab == tuple(sorted(axes)))]
    designs, targets = [], []
    for face in points.values():
        p = (face - origin) / scale
        # Trace(Q)=1 fixes the homogeneous scale. Equalize the measured views.
        w = 1 / np.sqrt(len(p))
        designs.append(w * np.column_stack([p[:, 0]**2 - p[:, 2]**2, p[:, 1]**2 - p[:, 2]**2,
                                            *[2*p[:, a]*p[:, b] for a, b in cross],
                                            *p.T, np.ones(len(p))]))
        targets.append(-w * p[:, 2]**2)
    coef, _, rank, singular = np.linalg.lstsq(np.concatenate(designs), np.concatenate(targets), rcond=None)
    if rank != len(coef) or singular[-1] < .02 * singular[0]:
        return None
    q = np.diag([coef[0], coef[1], 1 - coef[0] - coef[1]])
    for (a, b), x in zip(cross, coef[2:-4]):
        q[a, b] = q[b, a] = x
    eigenvalues = np.linalg.eigvalsh(q)
    if eigenvalues[0] < .04:
        return None
    center = np.linalg.solve(q, -.5 * coef[-4:-1])
    radius2 = center @ q @ center - coef[-1]
    if radius2 <= 0:
        return None
    return origin + scale * center, q / (scale**2 * radius2)


def radial(components, quadratic):
    value = sum(quadratic[a, a] * components[a]**2 for a in range(3))
    return value + sum(2 * quadratic[a, b] * components[a] * components[b] for a, b in CROSS_TERMS)


def accepted_quadrics(tracks, offsets, outlines, tilted):
    accepted = {}
    tried = 0
    for grain, points in outlines.items():
        if len(points) < 2:
            continue
        tried += 1
        model = fit_quadric(points, offsets, tilted=tilted)
        if model is None:
            continue
        center, quadratic = model
        ious = []
        for axis in points:
            labels = tracks[axis]
            coords = iter(np.ogrid[:labels.shape[0], :labels.shape[1]])
            d = [offsets[a] - center[a] if a == axis else next(coords) - center[a] for a in range(3)]
            predicted = radial(d, quadratic) <= 1
            measured = labels == grain
            complete = labels > 0
            ious.append(float((measured & predicted).sum() / (((measured | predicted) & complete).sum())))
        if min(ious) >= MIN_IOU:
            accepted[grain] = center, quadratic, ious
    return tried, accepted


def extend(local, support, locked, prior, dictionary, accepted):
    shape = support.shape
    old_radius = np.full(shape, np.nan)
    winner = np.zeros(shape, dtype=prior.dtype)
    best = np.full(shape, CORE)
    for grain, (center, quadratic, _) in accepted.items():
        held = np.argwhere(prior == grain)
        if len(held):
            old_radius[tuple(held.T)] = radial((held - center).T, quadratic)
        widths = np.sqrt(np.diag(np.linalg.inv(quadratic))) * np.sqrt(CORE)
        lo = np.maximum(0, np.ceil(center - widths).astype(int))
        hi = np.minimum(shape, np.floor(center + widths).astype(int) + 1)
        if np.any(hi <= lo):
            continue
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        d = [g - c for g, c in zip(np.ogrid[box], center)]
        r = radial(d, quadratic)
        use = (r < best[box]) & support[box] & ~locked[box]
        best[box][use] = r[use]
        winner[box][use] = grain
    unilateral = (winner > 0) & (winner != prior)
    paired = unilateral & (old_radius > EXTERIOR)
    outputs = []
    for mask in (unilateral, paired):
        result = local.copy()
        result[mask] = dictionary[winner[mask]]
        outputs.append(result)
    return outputs, [int(unilateral.sum()), int(paired.sum())]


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
    lock = exposure | np.any(base != local, axis=-1)
    dictionary = representatives(sections, tracks)
    outlines = outline_bank(tracks, offsets)
    tried, diagonal = accepted_quadrics(tracks, offsets, outlines, tilted=False)
    _, tilted = accepted_quadrics(tracks, offsets, outlines, tilted=True)
    diagonal_fields, d_actions = extend(local, support, lock, prior, dictionary, diagonal)
    tilt_fields, t_actions = extend(local, support, lock, prior, dictionary, tilted)
    fields = {"local": local, "diagonal": diagonal_fields[0],
              "tilted": tilt_fields[0], "tilted_paired": tilt_fields[1]}
    common = valid & (truth > 0)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    parts = {}
    for name, field in fields.items():
        np.testing.assert_array_equal(field[lock], local[lock])
        existing = next((p for k, p in parts.items() if np.array_equal(field, fields[k])), None)
        part = existing if existing is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        parts[name] = part
        common &= part > 0
    return {
        "positions": positions, "offsets": offsets, "registration": registration, "tried": tried,
        "diagonal_models": len(diagonal), "tilted_models": len(tilted), "diagonal_action_counts": d_actions,
        "tilted_action_counts": t_actions, "hidden_common": int((common & hidden).sum()),
        "metrics": {name: score(field, parts[name], q, truth, common, hidden)
                    for name, field in fields.items()},
    }


def main():
    result = {"min_contour_faces": MIN_FACES, "min_section_iou": MIN_IOU,
              "inside_radius_squared": CORE, "outside_radius_squared": EXTERIOR, "windows": []}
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
            print(name, positions, (row["tried"], row["diagonal_models"], row["tilted_models"]),
                  {k: round(v["face_f1"], 4) for k, v in row["metrics"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
