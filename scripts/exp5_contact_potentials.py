"""Compare independent contact fits to cycle-consistent grain potentials."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr
from scipy.spatial import cKDTree

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_pair_contact_planes import MIN_CONTACTS, contacts_for_plane, SPECIMENS
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_screened_partition import representatives
from grains import segment_grains


OUTPUT = Path("results/exp5/contact_potentials.json")
RIDGE = .01
MIN_AGREEMENT = .70
CONTACT_REACH = 8.
MIN_SIGNAL = .3
CROSS = ((0, 1), (0, 2), (1, 2))
METHODS = ("independent", "joint", "independent_matched", "joint_matched")


def monomials(coords, center, radius):
    p = (coords - center) / radius
    return np.column_stack([np.ones(len(p)), p, p**2, *[p[:, a] * p[:, b] for a, b in CROSS]])


def contact_data(tracks, offsets, center, radius):
    maps = [contacts_for_plane(t, a, p) for a, (t, p) in enumerate(zip(tracks, offsets))]
    data = {}
    for pair in sorted(set().union(*maps)):
        views = [m[pair] for m in maps if pair in m and len(m[pair]) >= MIN_CONTACTS]
        if len(views) < 2:
            continue
        coords, rows, target, groups = [], [], [], []
        for view in views:
            mid, unit = view[:, 0], view[:, 1]
            start, stop = mid - .5*unit, mid + .5*unit
            block = monomials(np.r_[start, stop], center, radius)
            scale = np.sqrt(1 / len(block))
            labels = np.r_[-np.ones(len(mid)), np.ones(len(mid))]
            rows.append(block * scale)
            target.append(labels * scale)
            groups.append((block, labels))
            coords.append(mid)
        data[pair] = np.concatenate(rows), np.concatenate(target), groups, np.concatenate(coords)
    return data


def solve(data):
    """Fit each observed contact alone, and as a difference of two grain fields."""
    labels = sorted({g for pair in data for g in pair})
    if not labels:
        return {}, {}, 0, 0
    label_index = {g: j for j, g in enumerate(labels)}
    independent = {}
    row, cols, entries, y = [], [], [], []
    next_row = 0
    width = next(iter(data.values()))[0].shape[1]
    penalty = RIDGE * np.eye(width)
    for pair, (x, rhs, _, _) in data.items():
        independent[pair] = np.linalg.solve(x.T @ x + penalty, x.T @ rhs)
        # Penalize edge differences identically in both fits. Node regularization
        # would couple even tree edges, confounding the cycle comparison.
        x = np.vstack((x, np.sqrt(RIDGE) * np.eye(width)))
        rhs = np.r_[rhs, np.zeros(width)]
        n = len(x)
        observations = np.repeat(np.arange(next_row, next_row + n), width)
        next_row += n
        row.extend((observations, observations))
        for grain, sign in zip(pair, (-1., 1.)):
            cols.append(np.tile(label_index[grain] * width + np.arange(width), n))
            entries.append(sign * x.ravel())
        y.append(rhs)
    matrix = coo_matrix((np.concatenate(entries), (np.concatenate(row), np.concatenate(cols))),
                        shape=(next_row, len(labels) * width)).tocsr()
    result = lsmr(matrix, np.concatenate(y), atol=1e-9, btol=1e-9, maxiter=512)
    if result[1] == 7:
        raise RuntimeError("Cycle-consistent least squares reached its iteration limit")
    coef = result[0].reshape(len(labels), width)
    joint = {pair: coef[label_index[pair[1]]] - coef[label_index[pair[0]]] for pair in data}
    endpoints = np.array([(label_index[a], label_index[b]) for a, b in data])
    graph = coo_matrix((np.ones(len(endpoints)), tuple(endpoints.T)), shape=(len(labels), len(labels))).tocsr()
    components = connected_components(graph, directed=False, return_labels=False)
    return independent, joint, int(result[2]), len(data) - len(labels) + components


def minimum_plane_accuracy(coef, groups):
    return min(float(np.mean((block @ coef) * sign > 0.)) for block, sign in groups)


def cycle_residuals(independent, joint):
    keys = set(independent)
    records = []
    upper = {}
    for a, b in keys:
        upper.setdefault(a, set()).add(b)
    for a, b in sorted(keys):
        for c in sorted(upper.get(a, set()) & upper.get(b, set())):
            ab, bc, ac = (a, b), (b, c), (a, c)
            records.append([float(np.linalg.norm(m[ab] + m[bc] - m[ac])) for m in (independent, joint)])
    return records


def support_sites(support, prior, locked, pair, points):
    lo = np.maximum(0, np.floor(points.min(axis=0) - CONTACT_REACH).astype(int))
    hi = np.minimum(support.shape, np.ceil(points.max(axis=0) + CONTACT_REACH).astype(int) + 1)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    ids = prior[box]
    possible = np.argwhere(support[box] & ~locked[box] & ((ids == pair[0]) | (ids == pair[1]))) + lo
    if len(possible):
        distance, _ = cKDTree(points).query(possible)
        possible = possible[distance <= CONTACT_REACH]
    return possible


def reconstruct(local, prior, support, locked, dictionary, tracks, offsets):
    center = (np.asarray(support.shape) - 1) / 2
    radius = float(max(support.shape) / 2)
    data = contact_data(tracks, offsets, center, radius)
    independent, joint, iterations, cycle_rank = solve(data)
    cycles = cycle_residuals(independent, joint)
    fields = {name: np.zeros_like(prior) for name in METHODS}
    conflict = {name: np.zeros_like(support) for name in METHODS}
    accepted = dict.fromkeys(METHODS, 0)
    plane_accuracy = []
    for pair, (_, _, groups, points) in data.items():
        accuracy = [minimum_plane_accuracy(m[pair], groups) for m in (independent, joint)]
        plane_accuracy.append(accuracy)
        both = min(accuracy) >= MIN_AGREEMENT
        votes = (accuracy[0] >= MIN_AGREEMENT, accuracy[1] >= MIN_AGREEMENT, both, both)
        if not any(votes):
            continue
        xyz = support_sites(support, prior, locked, pair, points)
        design = monomials(xyz, center, radius)
        index = tuple(xyz.T)
        for name, admit, coef in zip(METHODS, votes, (independent[pair], joint[pair],
                                                   independent[pair], joint[pair])):
            if not admit:
                continue
            accepted[name] += 1
            signal = design @ coef
            winner = np.where(signal > 0, pair[1], pair[0])
            replace = (np.abs(signal) >= MIN_SIGNAL) & (winner != prior[index])
            pos = tuple(xyz[replace].T)
            target = winner[replace]
            existing = fields[name][pos]
            conflict[name][pos] |= (existing > 0) & (existing != target)
            fields[name][pos] = target
    predictions = {}
    stats = {}
    for name, winner in fields.items():
        apply = (winner > 0) & ~conflict[name]
        predictions[name] = local.copy()
        predictions[name][apply] = dictionary[winner[apply]]
        stats[name] = {"accepted_pairs": accepted[name], "updates": int(apply.sum()),
                       "conflicts": int(conflict[name].sum())}
    return predictions, {"pairs": len(data), "iterations": iterations, "cycle_rank": cycle_rank,
                         "triangle_residuals": cycles,
                         "minimum_plane_accuracies": plane_accuracy, "actions": stats}


def evaluate(q, valid, reference, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    local, _ = correct(base, prior, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    locked = exposure | np.any(base != local, axis=-1)
    dictionary = representatives(sections, tracks)
    fields, diagnostics = reconstruct(local, prior, support, locked, dictionary, tracks, offsets)
    fields = {"local": local, **fields}
    common = valid & (reference > 0)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    parts = {}
    for name, field in fields.items():
        np.testing.assert_array_equal(field[locked], local[locked])
        same = next((part for k, part in parts.items() if np.array_equal(field, fields[k])), None)
        lab = same if same is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        parts[name] = lab
        common &= lab > 0
    return {"positions": positions, "offsets": offsets, "registration": registration, **diagnostics,
            "hidden_common": int((common & hidden).sum()),
            "metrics": {name: score(field, parts[name], q, reference, common, hidden)
                        for name, field in fields.items()}}


def main():
    result = {"ridge": RIDGE, "min_plane_accuracy": MIN_AGREEMENT, "max_contact_distance_voxels": CONTACT_REACH,
              "min_score_margin": MIN_SIGNAL, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for n, d in SCOUT_FRACTIONS:
            positions = tuple(k * n // d if a == 0 else k // 2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, row["pairs"], row["cycle_rank"],
                  {k: round(v["face_f1"], 4) for k, v in row["metrics"].items()}, flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
