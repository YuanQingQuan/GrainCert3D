"""Expand two-grain contact decisions with nearby observed grain identities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_contact_held_plane_gate import build, true_identity_map
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_pair_contact_planes import SPECIMENS
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_screened_partition import representatives
from grains import segment_grains


OUTPUT = Path("results/exp5/contact_third_candidate.json")
NEAREST_GAP_VOXELS = 1.
MIN_SUPPORT_RATIO = 1.25
SHORTLIST = 3


def measured_distances(tracks, offsets, xyz):
    """Exact nearest measured voxel of each track in each available section."""
    size = max(int(t.max()) for t in tracks) + 1
    distance = np.full((3, len(xyz), size), np.inf)
    areas = []
    for axis, plane in enumerate(tracks):
        for grain in np.unique(plane):
            if grain <= 0:
                continue
            points = np.argwhere(plane == grain)
            areas.append(len(points))
            points = np.insert(points, axis, offsets[axis], axis=1)
            if len(xyz):
                distance[axis, :, grain] = cKDTree(points).query(xyz)[0]
    scale = max(2., float(np.sqrt(np.median(areas) / np.pi)))
    return distance, scale


def third_options(distance, original, proposed, scale):
    n = len(original)
    # Each original pair is removed only from the shortlist, not from its evidence scores.
    rows = np.arange(n)
    minimum = distance.min(axis=0)
    affinity = np.exp(-.5 * (distance / scale)**2).sum(axis=0)
    ordered_distance = minimum.copy()
    ordered_affinity = affinity.copy()
    for ids in (original, proposed):
        ordered_distance[rows, ids] = np.inf
        ordered_affinity[rows, ids] = -1.
    ordered_affinity[:, 0] = -1.
    nearest_order = np.argsort(ordered_distance, axis=1, kind="stable")[:, :SHORTLIST]
    affinity_order = np.argsort(-ordered_affinity, axis=1, kind="stable")[:, :SHORTLIST]
    nearest_order[~np.isfinite(ordered_distance[rows[:, None], nearest_order])] = 0
    affinity_order[ordered_affinity[rows[:, None], affinity_order] <= 0.] = 0
    near, combined = nearest_order[:, 0], affinity_order[:, 0]
    best_pair_distance = np.minimum(minimum[rows, original], minimum[rows, proposed])
    best_pair_affinity = np.maximum(affinity[rows, original], affinity[rows, proposed])
    pick_near = (near > 0) & (minimum[rows, near] + NEAREST_GAP_VOXELS <= best_pair_distance)
    pick_combined = ((combined > 0) & (affinity[rows, combined] > 0) &
                     (affinity[rows, combined] >= MIN_SUPPORT_RATIO * best_pair_affinity))
    return (nearest_order, affinity_order,
            np.where(pick_near, near, proposed), np.where(pick_combined, combined, proposed))


def identity_scores(truth, identity, original, nominal, near, combined, shortlist_a, shortlist_b, scored):
    source, candidate = identity[original], identity[nominal]
    linked = scored & (source > 0) & (candidate > 0) & (source != candidate)
    missed = linked & (truth != source) & (truth != candidate)
    available = np.unique(identity[identity > 0])
    return {
        "mapped_original_pair": int(linked.sum()), "outside_pair": int(missed.sum()),
        "outside_pair_has_measured_track": int((missed & np.isin(truth, available)).sum()),
        "outside_pair_nearest_top1": int((missed & (identity[shortlist_a[:, 0]] == truth)).sum()),
        "outside_pair_nearest_top3": int((missed & np.any(identity[shortlist_a] == truth[:, None], axis=1)).sum()),
        "outside_pair_combined_top1": int((missed & (identity[shortlist_b[:, 0]] == truth)).sum()),
        "outside_pair_combined_top3": int((missed & np.any(identity[shortlist_b] == truth[:, None], axis=1)).sum()),
        "nominal_correct": int((linked & (candidate == truth)).sum()),
        "nearest_final_correct": int((linked & (identity[near] == truth)).sum()),
        "combined_final_correct": int((linked & (identity[combined] == truth)).sum()),
        "nearest_rescued": int((missed & (identity[near] == truth)).sum()),
        "combined_rescued": int((missed & (identity[combined] == truth)).sum()),
        "nearest_lost": int((linked & (candidate == truth) & (identity[near] != truth)).sum()),
        "combined_lost": int((linked & (candidate == truth) & (identity[combined] != truth)).sum()),
    }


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
    locked = exposure | np.any(base != local, axis=-1)
    bank = representatives(sections, tracks)
    target, _, _, conflicts = build(support, prior, locked, tracks, offsets)
    xyz = np.argwhere(target > 0)
    locations = tuple(xyz.T)
    original, nominal = prior[locations], target[locations]
    distances, scale = measured_distances(tracks, offsets, xyz)
    near_list, combined_list, near, combined = third_options(distances, original, nominal, scale)
    fields = {"local": local}
    for name, labels in (("nominal", nominal), ("nearest_third", near), ("combined_third", combined)):
        field = local.copy()
        field[locations] = bank[labels]
        fields[name] = field
    common = valid & (truth > 0)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    partitions = {}
    for name, field in fields.items():
        np.testing.assert_array_equal(field[locked], local[locked])
        existing = next((part for key, part in partitions.items() if np.array_equal(field, fields[key])), None)
        part = existing if existing is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        common &= part > 0
        partitions[name] = part
    mapping = true_identity_map(tracks, truth, positions)
    inside = hidden[locations] & common[locations]
    counts = identity_scores(truth[locations], mapping, original, nominal, near, combined, near_list, combined_list, inside)
    return {"positions": positions, "offsets": offsets, "registration": registration,
            "scale_voxels": scale, "original_offers": len(xyz), "proposal_conflicts": conflicts,
            "nearest_replaced": int((near != nominal).sum()), "combined_replaced": int((combined != nominal).sum()),
            "identity": counts, "common_hidden": int((hidden & common).sum()),
            "metrics": {name: score(field, partitions[name], q, truth, common, hidden) for name, field in fields.items()}}


def main():
    output = {"nearest_gap_voxels": NEAREST_GAP_VOXELS, "minimum_support_ratio": MIN_SUPPORT_RATIO,
              "independent_candidate_shortlist": SHORTLIST, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        output["windows"].append(entry)
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, row["identity"]["outside_pair"], row["identity"]["combined_rescued"],
                  {k: round(v["face_f1"], 4) for k, v in row["metrics"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
