"""Propose unobserved grain instances from three measured sections alone."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_edit_oracle import face_edit_scores
from exp5_interface_tangents import correct, fit_patches, PATCH_RADIUS
from exp5_observed import nearest_planes
from exp5_rooted_partition import SPECIMENS
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import representatives
from exp5_section_reach import off_axis_errors
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_grain_births.json")
SEEDS = (147, 251)
RETRIES = 24
CHOICES = 8


def population(tracks, shape, offsets, rng):
    """Estimate sphere radii and birth counts, correcting plane-hit size bias."""
    counts = [np.bincount(section.ravel())[1:] for section in tracks]
    area = np.concatenate(counts)
    area = area[area > 0]
    radius = np.maximum(1., np.sqrt(1.5 * area / np.pi))
    bins = np.rint(2 * radius).astype(int)
    unique, ids = np.unique(bins, return_inverse=True)
    radii = unique / 2
    intensity = np.bincount(ids, weights=1 / (2 * radius)) / sum((t > 0).sum() for t in tracks)
    volume = (4 * np.pi / 3) * radii**3
    # Rescale if the estimated population would overfill the material.
    intensity /= max(1., float(intensity @ volume))
    sizes, diagnostics = [], []
    for r, density in zip(radii, intensity):
        admissible = np.prod([np.count_nonzero(np.abs(np.arange(n) - p) > r)
                              for n, p in zip(shape, offsets)])
        count = rng.poisson(density * admissible)
        sizes.extend([float(r)] * count)
        diagnostics.append((float(r), float(density * admissible), int(count)))
    return sorted(sizes, reverse=True), diagnostics


def sphere_at(centre, r, shape):
    low = np.maximum(0, np.ceil(centre - r).astype(int))
    high = np.minimum(shape, np.floor(centre + r).astype(int) + 1)
    box = tuple(slice(a, b) for a, b in zip(low, high))
    ball = sum((g - c)**2 for g, c in zip(np.ogrid[box], centre)) <= r*r
    return box, ball


def center_batches(shape, offsets, sizes, rng, net_seed=None):
    samples = None
    if net_seed is not None and sizes:
        power = (len(sizes) * RETRIES - 1).bit_length()
        samples = qmc.Sobol(d=3, scramble=True, seed=net_seed).random_base2(power)
    for i, r in enumerate(sizes, start=1):
        grid = [np.flatnonzero(np.abs(np.arange(n) - a) > r) for n, a in zip(shape, offsets)]
        if not all(g.size for g in grid):
            continue
        if samples is None:
            batch = np.column_stack([rng.choice(g, size=RETRIES) for g in grid])
        else:
            points = samples[(i - 1) * RETRIES:i * RETRIES]
            batch = np.column_stack([g[(points[:, a] * g.size).astype(np.intp)] for a, g in enumerate(grid)])
        yield i, r, batch


def plant(support, offsets, sizes, rng, *, targeted, center_score=None, net_seed=None,
          spread=False, all_centers=False, allowed_slots=None):
    labels = np.zeros(support.shape, dtype=np.int32)
    records = []
    p = np.asarray(offsets)
    if spread and sizes:
        reach = max(4., 4 * float(np.median(sizes)))
        separation = np.full(support.shape, reach**2, dtype=np.float32)
    for i, r, batch in center_batches(support.shape, p, sizes, rng, net_seed):
        if allowed_slots is not None and not allowed_slots[i]:
            continue
        if targeted or center_score is not None:
            if callable(center_score):
                priority = center_score(r, batch)
            elif center_score is not None:
                priority = center_score[tuple(batch.T)]
            else:
                priority = np.log1p(np.abs(batch - p) - r).sum(axis=1)
            blocks = np.arange(RETRIES).reshape(-1, RETRIES if all_centers else CHOICES)
            if spread:
                order = np.lexsort((-priority[blocks], -separation[tuple(batch.T)][blocks]), axis=1)
            else:
                order = np.argsort(-priority[blocks], axis=1, kind="stable")
            order = np.take_along_axis(blocks, order, axis=1)
            batch = batch[order.ravel()]
        for centre in batch:
            box, ball = sphere_at(centre, r, support.shape)
            region = ball & support[box]
            if not support[tuple(centre)] or region.sum() < .75 * ball.sum() or np.any(labels[box][region]):
                continue
            labels[box][region] = i
            if spread:
                lo = np.maximum(0, centre - int(reach))
                hi = np.minimum(support.shape, centre + int(reach) + 1)
                vicinity = tuple(slice(a, b) for a, b in zip(lo, hi))
                distance2 = sum((g - c)**2 for g, c in zip(np.ogrid[vicinity], centre))
                np.minimum(separation[vicinity], distance2, out=separation[vicinity])
            records.append({"proposal_id": i, "center_zyx": centre.tolist(),
                            "radius_voxels": r, "voxels": int(region.sum())})
            break
    return labels, records


def detection(predicted, true, mask):
    p, t = predicted[mask], true[mask]
    pair = (p > 0) & (t > 0)
    pred_sizes, true_sizes = np.bincount(p), np.bincount(t)
    pairs, overlap = np.unique(np.column_stack((p[pair], t[pair])), axis=0, return_counts=True)
    iou = overlap / (pred_sizes[pairs[:, 0]] + true_sizes[pairs[:, 1]] - overlap)
    found_pred, found_true = set(), set()
    for j in np.argsort(-iou):
        if iou[j] < .25:
            break
        g, h = map(int, pairs[j])
        if g not in found_pred and h not in found_true:
            found_pred.add(g)
            found_true.add(h)
    proposed, missed = int(np.count_nonzero(pred_sizes[1:])), int(np.count_nonzero(true_sizes[1:]))
    return {
        "proposed_grains": proposed, "reference_unseen_grains": missed,
        "matched_iou25": len(found_true),
        "precision_iou25": len(found_pred) / proposed if proposed else None,
        "recall_iou25": len(found_true) / missed if missed else None,
        "unseen_voxel_precision": float(pair.sum() / (p > 0).sum()) if proposed else None,
        "unseen_voxel_recall": float(pair.sum() / (t > 0).sum()) if missed else None,
    }


def measure(labels, truth, common, hidden, angles):
    return {
        "face_f1": face_edit_scores(labels, truth, common, hidden, {})["face_f1"],
        "hidden_deg": float(angles.mean()),
        "axis_c2_rmse_zyx": long_range_scores(labels, truth, common, hidden),
        "off_axis_c2_rmse": off_axis_errors(labels, truth, common, hidden),
    }


def proposals(tracks, offsets, support, bank, seed):
    """Candidate generation uses measured tracks and geometric support only."""
    rng = np.random.default_rng(seed)
    sizes, hist = population(tracks, support.shape, offsets, rng)
    # Both placement laws get the same proposed radii, orientations and raw candidate draws.
    spawn = int(rng.integers(0, 2**32 - 1))
    orientation = bank[rng.integers(0, len(bank), size=len(sizes) + 1)]
    return hist, orientation, {
        name: plant(support, offsets, sizes, np.random.default_rng(spawn), targeted=targeted)
        for name, targeted in (("uniform", False), ("clearance", True))
    }


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposed = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    base, _ = correct(base, assignment, exposed, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    segment, _ = segment_grains(base, support, threshold=5., min_voxels=16)
    bank = representatives(sections, tracks)
    bank = bank[np.any(bank != 0, axis=1)]
    eligible = support & ~exposed
    built = [proposals(tracks, offsets, eligible, bank, seed) for seed in SEEDS]
    observed = geometry_exposure(valid.shape, positions)
    hidden = ~(exposed | observed)
    common = valid & (truth > 0) & (segment > 0)
    use = hidden & common
    angles = cr.misorientation_angle(q[use], base[use])
    observed_ids = np.unique(truth[valid & observed])
    unseen = np.where(valid & (truth > 0) & ~np.isin(truth, observed_ids), truth, 0)
    output = {"positions": positions, "offsets": offsets, "registration": registration,
              "hidden_common": int(use.sum()), "baseline": measure(segment, truth, common, hidden, angles),
              "candidates": []}
    for seed, (hist, orientation, methods) in zip(SEEDS, built):
        entry = {"seed": seed, "population_by_radius": hist, "methods": {}}
        output["candidates"].append(entry)
        for name, (insert, records) in methods.items():
            replace = insert[use] > 0
            updated = angles.copy()
            if replace.any():
                updated[replace] = cr.misorientation_angle(q[use][replace], orientation[insert[use][replace]])
            labels = np.where(insert > 0, segment.max() + insert, segment)
            np.testing.assert_array_equal(labels[exposed], segment[exposed])
            entry["methods"][name] = {
                **measure(labels, truth, common, hidden, updated),
                **detection(insert, unseen, use), "inserted_hidden_voxels": int(replace.sum()),
                "proposals": records,
            }
    return output


def main():
    result = {"seeds": SEEDS, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, round(row["baseline"]["face_f1"], 4),
                  {k: (round(v["face_f1"], 4), v["matched_iou25"])
                   for k, v in row["candidates"][0]["methods"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
