"""Reconstruct hidden grain contacts with maximum-margin quadratic separators."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_pair_contact_planes import HULL_PADDING, MAX_DEPTH, MIN_CONTACTS, SPECIMENS, contacts_for_plane
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_screened_partition import representatives
from grains import segment_grains


OUTPUT = Path("results/exp5/pair_contact_curves.json")
MIN_MARGIN = 1e-7
MIN_DISTANCE = .5
CROSS = ((0, 1), (0, 2), (1, 2))
ARMS = ("linear", "quadratic_free", "quadratic_monotone", "quadratic_matched")


def features(p, degree):
    if degree == 1:
        return p
    return np.column_stack([p, p**2, *[p[:, a] * p[:, b] for a, b in CROSS]])


def directional_features(p, direction, degree):
    linear = np.broadcast_to(direction, p.shape)
    if degree == 1:
        return linear
    return np.column_stack([linear, 2 * p * direction,
                            *[p[:, a]*direction[b] + p[:, b]*direction[a] for a, b in CROSS]])


def chart(samples):
    contacts = np.concatenate(samples)
    center = np.mean([p[:, 0].mean(axis=0) for p in samples], axis=0)
    normalized = np.concatenate([(p[:, 0] - center)/np.sqrt(len(p)) for p in samples])
    _, spread, basis = np.linalg.svd(normalized, full_matrices=False)
    if spread[1] < 1:
        return None
    normal = basis[-1].copy()
    if sum(np.mean(p[:, 1] @ normal) for p in samples) < 0:
        normal *= -1
    tangents = basis[:2]
    vertices = (contacts[:, 0] - center) @ tangents.T
    try:
        hull = ConvexHull(vertices)
    except QhullError:
        return None
    # The reconstruction uses the padded hull, so certify monotonicity there too.
    a, b, c = hull.equations.T
    corners = []
    for i in range(len(a)):
        for j in range(i):
            matrix = np.array([[a[i], b[i]], [a[j], b[j]]])
            if abs(np.linalg.det(matrix)) < 1e-8:
                continue
            u, v = np.linalg.solve(matrix, HULL_PADDING - c[[i, j]])
            if np.all(a*u + b*v + c <= HULL_PADDING + 1e-7):
                corners.append((u, v))
    if not corners:
        return None
    points = np.asarray(corners) @ tangents
    guards = np.concatenate([points + side * MAX_DEPTH * normal for side in (-1., 1.)])
    ends = np.r_[contacts[:, 0] - .5*contacts[:, 1], contacts[:, 0] + .5*contacts[:, 1]] - center
    scale = max(1., float(np.linalg.norm(ends, axis=1).max()))
    sign = np.r_[np.ones(len(contacts)), -np.ones(len(contacts))]
    return center, normal, tangents, hull.equations, guards, ends, scale, sign


def constraint_program(data, degree, monotone):
    _, normal, _, _, guards, ends, scale, sign = data
    x = features(ends / scale, degree) * sign[:, None]
    n = x.shape[1]
    rows = [np.column_stack([x, -x, sign, np.ones(len(x))])]
    if monotone:
        g = directional_features(guards / scale, normal, degree)
        rows.append(np.column_stack([-g, g, np.zeros(len(g)), np.ones(len(g))]))
    rows.append(np.r_[np.ones(2*n), 0., 0.][None, :])
    lhs = np.concatenate(rows)
    return lhs, np.r_[np.zeros(len(lhs)-1), 1.], [(0., None)]*(2*n) + [(None, None), (0., None)]


def fit(data, degree, monotone):
    lhs, rhs, bounds = constraint_program(data, degree, monotone)
    n = (lhs.shape[1] - 2) // 2
    result = linprog(np.r_[np.zeros(2*n+1), -1.], A_ub=lhs, b_ub=rhs,
                     bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    if result.x[-1] <= MIN_MARGIN:
        return None
    coef = result.x[:n] - result.x[n:2*n]
    return coef, result.x[-2], result.x[-1]


def eligible_sites(data, support, prior, locked, pair):
    center, normal, tangents, hull, guards, _, scale, _ = data
    lo = np.maximum(0, np.floor((center + guards).min(axis=0)).astype(int))
    hi = np.minimum(support.shape, np.ceil((center + guards).max(axis=0)).astype(int) + 1)
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    old = prior[region]
    d = [g - c for g, c in zip(np.ogrid[region], center)]
    plane_height = sum(x * y for x, y in zip(d, normal))
    u, v = [sum(x * y for x, y in zip(d, tangent)) for tangent in tangents]
    eligible = support[region] & ~locked[region] & ((old == pair[0]) | (old == pair[1]))
    eligible &= np.abs(plane_height) <= MAX_DEPTH + 1e-7
    for a, b, c in hull:
        eligible &= a*u + b*v + c <= HULL_PADDING + 1e-7
    xyz = np.column_stack([np.broadcast_to(x, old.shape)[eligible] for x in d]) / scale
    return region, eligible, xyz


def classify(xyz, scale, solution, degree, pair):
    coef, constant, _ = solution
    signed = features(xyz, degree) @ coef + constant
    slope = np.column_stack([directional_features(xyz, axis, degree) @ coef
                             for axis in np.eye(3)])
    distance = np.abs(signed) * scale / np.linalg.norm(slope, axis=1).clip(min=1e-10)
    return np.where(signed < 0, pair[0], pair[1]), (distance > MIN_DISTANCE) & (distance <= MAX_DEPTH)


def candidates(local, support, prior, locked, dictionary, tracked, offsets):
    maps = [contacts_for_plane(plane, a, offsets[a]) for a, plane in enumerate(tracked)]
    pairs = sorted(set().union(*maps))
    fitted = {name: 0 for name in ARMS}
    assignment = {name: np.zeros_like(prior) for name in ARMS}
    conflicts = {name: np.zeros_like(support) for name in ARMS}
    tried = charted = 0
    for pair in pairs:
        samples = [m[pair] for m in maps if pair in m and len(m[pair]) >= MIN_CONTACTS]
        if len(samples) < 2:
            continue
        tried += 1
        data = chart(samples)
        if data is None:
            continue
        charted += 1
        linear, free, mono = fit(data, 1, True), fit(data, 2, False), fit(data, 2, True)
        region, eligible, xyz = eligible_sites(data, support, prior, locked, pair)
        old = prior[region]
        for name, solution, degree in (("linear", linear, 1), ("quadratic_free", free, 2),
                                       ("quadratic_monotone", mono, 2),
                                       ("quadratic_matched", mono if linear is not None else None, 2)):
            if solution is None:
                continue
            fitted[name] += 1
            owner, near = classify(xyz, data[-2], solution, degree, pair)
            use = (old[eligible] != owner) & near
            update = eligible.copy()
            update[eligible] = use
            out = assignment[name][region]
            conflicts[name][region][update] |= (out[update] != owner[use]) & (out[update] > 0)
            out[update] = owner[use]
    fields, actions = {}, {}
    for name in ARMS:
        replace = (assignment[name] > 0) & ~conflicts[name]
        field = local.copy()
        field[replace] = dictionary[assignment[name][replace]]
        fields[name] = field
        actions[name] = {"fitted_pairs": fitted[name], "updates": int(replace.sum()),
                         "conflicts": int(conflicts[name].sum())}
    return fields, {"pairs_attempted": tried, "pairs_with_chart": charted, "arms": actions}


def evaluate(q, valid, reference, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposed = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    local, _ = correct(base, prior, exposed, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    locked = exposed | np.any(local != base, axis=-1)
    dictionary = representatives(sections, tracks)
    altered, counts = candidates(local, support, prior, locked, dictionary, tracks, offsets)
    fields = {"local": local, **altered}
    common = valid & (reference > 0)
    hidden = ~(exposed | geometry_exposure(valid.shape, positions))
    partitions = {}
    for name, field in fields.items():
        np.testing.assert_array_equal(field[locked], local[locked])
        same = next((part for k, part in partitions.items() if np.array_equal(field, fields[k])), None)
        part = same if same is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        partitions[name] = part
        common &= part > 0
    return {
        "positions": positions, "offsets": offsets, "registration": registration, **counts,
        "hidden_common": int((hidden & common).sum()),
        "metrics": {name: score(field, partitions[name], q, reference, common, hidden)
                    for name, field in fields.items()},
    }


def main():
    result = {"minimum_margin": MIN_MARGIN, "minimum_distance_voxels": MIN_DISTANCE,
              "chart_depth_voxels": MAX_DEPTH, "chart_padding_voxels": HULL_PADDING, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if axis == 0 else k//2 for axis, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, {k: round(v["face_f1"], 4) for k, v in row["metrics"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
