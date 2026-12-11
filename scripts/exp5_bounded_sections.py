"""Evaluate clipped cross-section evidence with hidden orthogonal offsets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from exp4_hybrid_indep import MATERIALS
from exp4_observed import BOXES, SIZE, cr, load_reference, mx, track_sections
from exp5_observed import consensus_planes, nearest_planes, rank_offsets, section_scores, texture_l1
from exp5_stereology import CENTRAL, CHECK_POSITIONS, POSITIONS
from advected import signed_section_distance
from grains import grain_neighbors, segment_grains


def section_tracks(sections, masks, offsets, *, sym_quats=None):
    """Join reciprocal, orientation-compatible components on visible intersection lines."""
    labels = [track_sections(q[None], m[None], sym_quats=sym_quats)[0] for q, m in zip(sections, masks)]
    sizes = np.asarray([lab.max() for lab in labels])
    starts = np.r_[0, sizes.cumsum()]
    parent = np.arange(starts[-1] + 1)
    axes = np.r_[0, np.repeat(1 << np.arange(3), sizes)]
    edges = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        ia, ib = b - (b > a), a - (a > b)
        left = labels[a].take(offsets[b], axis=ia)
        right = labels[b].take(offsets[a], axis=ib)
        qa = sections[a].take(offsets[b], axis=ia)
        qb = sections[b].take(offsets[a], axis=ib)
        valid = (left > 0) & (right > 0)
        agree = cr.misorientation_angle(qa[valid], qb[valid], sym_quats=sym_quats) <= 5
        pairs, counts = np.unique(np.column_stack((left[valid][agree], right[valid][agree])),
                                  return_counts=True, axis=0)
        if not pairs.size:
            continue
        # Larger intersection support wins, with a deterministic tie order.
        seen_a, seen_b = set(), set()
        for i in np.argsort(-counts, kind="stable"):
            la, lb = pairs[i]
            if la not in seen_a and lb not in seen_b:
                edges.append((int(counts[i]), la + starts[a], lb + starts[b]))
            seen_a.add(la)
            seen_b.add(lb)

    def root(g):
        while parent[g] != g:
            g = parent[g]
        return g

    for _, a, b in sorted(edges, reverse=True):
        ra, rb = root(a), root(b)
        if not axes[ra] & axes[rb]:
            parent[rb] = ra
            axes[ra] |= axes[rb]
    roots = np.array([root(g) for g in range(len(parent))])
    return [roots[np.where(lab > 0, lab + starts[a], 0)] for a, lab in enumerate(labels)], labels


def projected_evidence(sections, masks, offsets, nearest, tracks, cap):
    """Choose a projected measurement using signed distances to the same grain."""
    baseline, valid = nearest
    shape = valid.shape
    grid = np.ogrid[tuple(slice(n) for n in shape)]
    areas = [np.bincount(lab.ravel())[lab[m]] for lab, m in zip(tracks, masks)]
    radius = max(1., np.sqrt(np.median(np.concatenate(areas)) / np.pi))
    far = radius if cap else np.hypot(*shape[1:])
    distances = [np.abs(g - offset) for g, offset in zip(grid, offsets)]
    available = [np.expand_dims(m, a) for a, m in enumerate(masks)]
    weights = [m / (1 + d / radius) ** 2 for m, d in zip(available, distances)]
    penalty = sum(weights) * far
    fields = []
    for lab in tracks:
        raw = {g: signed_section_distance(lab == g) for g in np.unique(lab) if g > 0}
        fields.append({g: np.clip(v, -radius, radius) for g, v in raw.items()} if cap else raw)
    q = baseline.copy()
    best = np.full(shape, np.inf)
    best_distance = best.copy()
    measured = np.logical_or.reduce([np.broadcast_to(m & (d == 0), shape)
                                     for m, d in zip(available, distances)])
    for a, lab in enumerate(tracks):
        score = penalty.copy()
        own = np.zeros(lab.shape)
        for g, field in fields[a].items():
            own[lab == g] = field[lab == g] - far
        score += weights[a] * np.expand_dims(own, a)
        projected = np.broadcast_to(np.expand_dims(lab, a), shape)
        for b in range(3):
            if b == a:
                continue
            for g in fields[a].keys() & fields[b].keys():
                match = projected == g
                field = np.expand_dims(fields[b][g] - far, b) * weights[b]
                score[match] += field[match]
        d = distances[a]
        choose = available[a] & ~measured & ((score < best) | ((score == best) & (d < best_distance)))
        q[choose] = np.broadcast_to(np.expand_dims(sections[a], a), q.shape)[choose]
        best[choose] = score[choose]
        best_distance[choose] = np.broadcast_to(d, shape)[choose]
    return q, valid


def line_displacement(left, right, source_grains, depth):
    """Map a matched orthogonal chord back into its source chord."""
    coords = np.arange(len(left))
    displacement = np.zeros(len(left))
    support_radius = np.ones(len(left))
    for grain in np.intersect1d(left, right):
        if grain == 0 or grain not in source_grains:
            continue
        a, b = coords[left == grain], coords[right == grain]
        if len(a) < 2 or len(b) < 2 or np.any(np.diff(a) != 1) or np.any(np.diff(b) != 1):
            continue
        mapped = np.interp(b, b[[0, -1]], a[[0, -1]])
        delta = mapped - b
        if np.max(np.abs(delta)) > abs(depth) + 1:
            continue
        displacement[b] = delta
        support_radius[b] = np.sqrt(source_grains[grain] / np.pi)
    return displacement, support_radius


def transported_planes(sections, masks, offsets, nearest, tracks, axis_scale=(1, 1, 1), *, return_tracks=False):
    """Transport each nearest-plane projection using visible orthogonal chord tracks."""
    baseline, valid = nearest
    shape = valid.shape
    result = baseline.copy()
    coordinates = np.ogrid[tuple(slice(n) for n in shape)]
    distances = [np.abs(coordinate - p) for coordinate, p in zip(coordinates, offsets)]
    distances = np.stack([np.where(np.expand_dims(m, a), d * axis_scale[a], np.inf)
                          for a, (m, d) in enumerate(zip(masks, distances))])
    nearest_axis = distances.argmin(axis=0)
    measured = distances.min(axis=0) == 0
    if return_tracks:
        assignment = np.zeros(shape, dtype=tracks[0].dtype)
    for a, (section, mask) in enumerate(zip(sections, masks)):
        local_axes = [axis for axis in range(3) if axis != a]
        grid = np.indices(mask.shape, dtype=float)
        grains, sizes = np.unique(tracks[a][mask], return_counts=True)
        area = dict(zip(grains, sizes))
        result_a, source_a = np.moveaxis(result, a, 0), np.moveaxis(nearest_axis, a, 0)
        measured_a = np.moveaxis(measured, a, 0)
        if return_tracks:
            assignment_a = np.moveaxis(assignment, a, 0)
            owns = (source_a == a) & np.moveaxis(valid, a, 0)
            np.copyto(assignment_a, np.broadcast_to(tracks[a], assignment_a.shape), where=owns)
        for index in range(shape[a]):
            update = (source_a[index] == a) & ~measured_a[index]
            if not update.any():
                continue
            coords = grid.copy()
            for local_b, b in enumerate(local_axes):
                local_c = 1 - local_b
                axis_a_on_b = a - (a > b)
                initial = tracks[b].take(offsets[a], axis=axis_a_on_b)
                target = tracks[b].take(index, axis=axis_a_on_b)
                shift, radius = line_displacement(initial, target, area, index - offsets[a])
                depth = np.abs(grid[local_b] - offsets[b])
                at = grid[local_c].astype(int)
                coords[local_c] += shift[at] * np.maximum(0, 1 - depth / radius[at])
            yy, xx = np.rint(coords).astype(int)
            yy = np.clip(yy, 0, mask.shape[0] - 1)
            xx = np.clip(xx, 0, mask.shape[1] - 1)
            update &= mask[yy, xx] & mask
            result_a[index][update] = section[yy[update], xx[update]]
            if return_tracks:
                assignment_a[index][update] = tracks[a][yy[update], xx[update]]
    if return_tracks:
        return result, valid, assignment
    return result, valid


def candidates(sections, masks, transport):
    offsets = rank_offsets(sections, masks, count=1)[0][0]
    nearest = nearest_planes(sections, masks, offsets)
    tracks, labels = section_tracks(sections, masks, offsets)
    output = {"nearest": nearest, "consensus": consensus_planes(sections, masks, offsets, nearest)}
    if transport:
        output["transport"] = transported_planes(sections, masks, offsets, nearest, tracks)
    else:
        output["unclipped"] = projected_evidence(sections, masks, offsets, nearest, tracks, cap=False)
        output["clipped"] = projected_evidence(sections, masks, offsets, nearest, tracks, cap=True)
    return output, offsets, labels


def evaluate(q, mask, reference, positions, transport=False):
    sections = [q.take(i, axis) for axis, i in enumerate(positions)]
    masks = [mask.take(i, axis) for axis, i in enumerate(positions)]
    started = perf_counter()
    choices, offsets, labels = candidates(sections, masks, transport)
    elapsed = perf_counter() - started
    hidden = np.ones(mask.shape, bool)
    for axis, pos in enumerate(positions):
        hidden[tuple(pos if j == axis else slice(None) for j in range(3))] = False
    predictions = {}
    common = mask & (reference > 0)
    for name, (guess, valid) in choices.items():
        lab, _ = segment_grains(guess, valid, threshold=5., min_voxels=16)
        predictions[name] = guess, valid, lab
        common &= valid & (lab > 0)
    use = common & hidden
    rows = {}
    for name, (guess, valid, lab) in predictions.items():
        angle = cr.misorientation_angle(guess[use], q[use])
        distant = []
        for axis in "zyx":
            p, t = (mx.c2_profile(v, common, axis, 24)[1][12:] for v in (lab, reference))
            distant.append(float(np.sqrt(np.mean((p - t) ** 2))))
        rows[name] = {
            "hidden_deg": float(angle.mean()),
            "exact_face_f1": mx.interface_face_scores(lab, reference, common, hidden)["exact_f1_micro"],
            "texture_l1": texture_l1(guess, q, use),
            "c2_13_to_24_rmse_zyx": distant,
            "grain_sizes": mx.grain_scores(lab, reference, common),
            "grain_contacts": len(grain_neighbors(lab, common)),
            "observed_sections": section_scores(guess, valid, sections, masks, offsets,
                                                [part[None] for part in labels]),
        }
    central = predictions["transport" if transport else "clipped"][0][use]
    spread = np.mean([cr.misorientation_angle(g[use], central) for g, _, _ in predictions.values()], axis=0)
    error = cr.misorientation_angle(central, q[use])
    corr = spearmanr(spread, error).statistic if np.ptp(spread) > 0 else None
    return {"true_positions": positions, "estimated_positions": offsets,
            "hidden_voxels": int(use.sum()), "seconds_generation": elapsed, "scores": rows,
            "reference_grain_contacts": len(grain_neighbors(reference, common)),
            "candidate_spread_deg": float(spread.mean()),
            "spread_error_spearman": float(corr) if corr is not None and np.isfinite(corr) else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=MATERIALS, required=True)
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--transport", action="store_true")
    args = parser.parse_args()
    material = args.material
    if material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as archive:
            arrays = [archive[k] for k in ("quat", "mask", "lab")]
    else:
        arrays = load_reference(material)
    origin = CENTRAL.get(material, BOXES.get(material))
    box = tuple(slice(o, o + SIZE) for o in origin)
    arrays = [a[box] for a in arrays]
    suffix = "_first" if args.first else ""
    mode = "transported" if args.transport else "bounded"
    out = Path(f"results/exp5/{mode}_sections_{material}{suffix}.json")
    records = {"material": material, "origin": origin, "runs": []}
    for positions in POSITIONS[:1] if args.first else (*POSITIONS, *CHECK_POSITIONS):
        row = evaluate(*arrays, positions, transport=args.transport)
        records["runs"].append(row)
        out.write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
        print(material, positions, row["estimated_positions"],
              {k: (round(v["hidden_deg"], 3), round(v["exact_face_f1"], 3))
               for k, v in row["scores"].items()}, flush=True)


if __name__ == "__main__":
    main()
