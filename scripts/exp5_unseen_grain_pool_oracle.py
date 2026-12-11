"""Audit the fixed unseen-grain candidate pool with privileged reference labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_edit_oracle import face_edit_scores
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_section_reach import off_axis_errors
from exp5_unseen_grain_births import center_batches, detection, plant, population, sphere_at
from exp5_unseen_section_pseudo_holdout import COVERAGE_OUTPUT, EXTERNAL_COVERAGE_OUTPUT
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_grain_pool_oracle.json")
RECONSTRUCTION_OUTPUT = Path("results/exp5/unseen_grain_oracle_reconstruction.json")
VOXEL_BATCH = 160_000


def sphere_offsets(radius):
    extent = int(radius)
    grid = np.ogrid[tuple(slice(-extent, extent + 1) for _ in range(3))]
    return np.argwhere(sum(axis**2 for axis in grid) <= radius**2) - extent


def candidate_edges(grouped, support, use, unseen, reference_sizes):
    shape = np.asarray(support.shape)
    edges = []
    valid_attempts = 0
    for radius, blocks in grouped.items():
        attempts = np.concatenate(blocks).astype(np.int32, copy=False)
        slots, centers = attempts[:, 0], attempts[:, 1:]
        offsets = sphere_offsets(radius)
        step = max(1, VOXEL_BATCH // len(offsets))
        for start in range(0, len(slots), step):
            cur = centers[start:start + step]
            points = cur[:, None, :] + offsets
            inside = ((points >= 0) & (points < shape)).all(axis=2)
            locations = tuple(np.clip(points, 0, shape - 1).transpose(2, 0, 1))
            eligible = inside & support[locations]
            feasible = support[tuple(cur.T)] & (4 * eligible.sum(axis=1) >= 3 * inside.sum(axis=1))
            valid_attempts += int(feasible.sum())
            scored = eligible & use[locations] & feasible[:, None]
            scored_volume = scored.sum(axis=1)
            truth_ids = np.where(scored, unseen[locations], 0)
            i, j = np.nonzero(truth_ids)
            pairs, overlap = np.unique(np.column_stack((i, truth_ids[i, j])), axis=0, return_counts=True)
            proposal, grain = pairs.T
            union = scored_volume[proposal] + reference_sizes[grain] - overlap
            for k in np.flatnonzero(4 * overlap >= union):
                candidate = int(proposal[k])
                edges.append((overlap[k] / union[k], int(slots[start + candidate]),
                              int(grain[k]), radius, tuple(cur[candidate])))
    return edges, valid_attempts


def oracle(sizes, spawn, stratified, offsets, support, use, unseen, *, return_partition=False):
    grouped = defaultdict(list)
    attempts = 0
    for slot, radius, batch in center_batches(support.shape, offsets, sizes, np.random.default_rng(spawn),
                                               spawn if stratified else None):
        grouped[radius].append(np.column_stack((np.full(len(batch), slot), batch)))
        attempts += len(batch)
    reference_sizes = np.bincount(unseen[use])
    edges, valid_attempts = candidate_edges(grouped, support, use, unseen, reference_sizes)
    slot_ids = [e[1] for e in edges]
    truth_ids = [e[2] for e in edges]
    graph = csr_matrix((np.ones(len(edges), dtype=bool), (slot_ids, truth_ids)),
                       shape=(len(sizes) + 1, len(reference_sizes)))
    ceiling = int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))
    placed = np.zeros(support.shape, dtype=np.int32)
    matched = set()
    assigned = np.zeros(len(sizes) + 1, dtype=np.intp)
    # Greedy feasibility witness; the bipartite ceiling permits overlaps.
    for _, slot, grain, radius, center in sorted(edges, reverse=True):
        if assigned[slot] or grain in matched:
            continue
        box, ball = sphere_at(np.asarray(center), radius, support.shape)
        occupied = ball & support[box]
        if np.any(placed[box][occupied]):
            continue
        placed[box][occupied] = slot
        assigned[slot] = grain
        matched.add(grain)
    slots_in_score = placed[use]
    has_slot = slots_in_score > 0
    intersection = has_slot & (assigned[slots_in_score] == unseen[use])
    overlap_by_slot = np.bincount(slots_in_score[intersection], minlength=len(assigned))
    size_by_slot = np.bincount(slots_in_score[has_slot], minlength=len(assigned))
    selected = assigned > 0
    assert np.all(5 * overlap_by_slot[selected] >= size_by_slot[selected] + reference_sizes[assigned[selected]])
    assert ceiling >= int(selected.sum()) == len(matched)
    scores = {"candidate_attempts": attempts, "feasible_attempts_before_overlap": valid_attempts,
              "reference_grains": int(np.count_nonzero(reference_sizes[1:])),
              "grains_with_any_qualified_candidate": len(set(truth_ids)),
              "slot_matching_ceiling": ceiling, "collision_free_witness": len(matched),
              "qualified_slot_grain_edges": graph.nnz}
    return (scores, placed, assigned) if return_partition else scores


def reconstruction_metrics(segment, inserted, truth, common, hidden):
    result = np.where(inserted > 0, segment.max() + inserted, segment)
    np.testing.assert_array_equal(result[~hidden], segment[~hidden])
    return {"face_f1": face_edit_scores(result, truth, common, hidden, {})["face_f1"],
            "axis_c2_rmse_zyx": long_range_scores(result, truth, common, hidden),
            "off_axis_c2_rmse": off_axis_errors(result, truth, common, hidden),
            "inserted_hidden_voxels": int(np.count_nonzero(inserted[common & hidden]))}


def evaluate(q, valid, truth, row, *, reconstruct=False):
    positions = row["positions"]
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, _ = shared_lattice_offsets(sections, masks)
    assert list(offsets) == row["offsets"]
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposed = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    base, _ = correct(base, assignment, exposed, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    segment, _ = segment_grains(base, support, threshold=5., min_voxels=16)
    observed = geometry_exposure(valid.shape, positions)
    common = valid & (truth > 0) & (segment > 0)
    hidden = ~(exposed | observed)
    use = common & hidden
    assert int(use.sum()) == row["hidden_common"]
    unseen = np.where(valid & ~np.isin(truth, np.unique(truth[valid & observed])), truth, 0)
    eligible = support & ~exposed
    runs = []
    for placement in row["placements"]:
        seed = placement["seed"]
        rng = np.random.default_rng(seed)
        sizes, _ = population(tracks, support.shape, offsets, rng)
        spawn = int(rng.integers(0, 2**32 - 1))
        methods = {}
        for stratified, name in ((False, "clearance"), (True, "stratified_clearance")):
            if reconstruct and not stratified:
                continue
            result = oracle(sizes, spawn, stratified, offsets, eligible, use, unseen,
                            return_partition=reconstruct)
            scores = result[0] if reconstruct else result
            actual = placement["methods"][name]
            assert scores["reference_grains"] == actual["reference_unseen_grains"]
            assert actual["matched_iou25"] <= scores["slot_matching_ceiling"]
            methods[name] = {**scores, "blind_matches": actual["matched_iou25"]}
            if reconstruct:
                _, placed, assigned = result
                chosen_slots = assigned > 0
                same_slots, _ = plant(eligible, offsets, sizes, np.random.default_rng(spawn), targeted=True,
                                      net_seed=spawn, all_centers=True, allowed_slots=chosen_slots)
                map_reference = np.zeros(int(unseen.max()) + 1, dtype=np.intp)
                map_reference[assigned[chosen_slots]] = np.flatnonzero(chosen_slots)
                exact_shapes = np.where(use, map_reference[unseen], 0)
                # Keep measurements fixed even for the rare ambiguous registration.
                actual_spheres = np.where(hidden, placed, 0)
                same_slots = np.where(hidden, same_slots, 0)
                reconstructions = {
                    "same_slots_clearance": same_slots, "oracle_spheres": actual_spheres,
                    "oracle_exact_same_grains": exact_shapes,
                }
                methods[name]["reconstruction"] = {
                    label: {**reconstruction_metrics(segment, insertion, truth, common, hidden),
                            **detection(insertion, unseen, use)}
                    for label, insertion in reconstructions.items()
                }
        runs.append({"seed": seed, "methods": methods})
    output = {"positions": positions, "runs": runs}
    if reconstruct:
        output["baseline"] = reconstruction_metrics(segment, np.zeros_like(segment), truth, common, hidden)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruct", action="store_true", help="Replay the matched candidates and exact supports.")
    args = parser.parse_args()
    output = RECONSTRUCTION_OUTPUT if args.reconstruct else OUTPUT
    windows = {}
    for cohort, path in (("main", COVERAGE_OUTPUT), ("external", EXTERNAL_COVERAGE_OUTPUT)):
        for w in json.loads(path.read_text(encoding="utf-8"))["windows"]:
            windows[w["specimen"]] = cohort, w
    result = {"oracle_only": True, "windows": []}
    for name, origin, arrays in cases():
        if name not in windows:
            continue
        cohort, reference = windows[name]
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        assert hashes == reference["source_sha256"]
        rows = []
        result["windows"].append({"specimen": name, "cohort": cohort, "origin": origin,
                                  "source_sha256": hashes, "rows": rows})
        for row in reference["rows"]:
            current = evaluate(*arrays, row, reconstruct=args.reconstruct)
            rows.append(current)
            print(name, row["positions"], {k: sum(a["methods"][k]["slot_matching_ceiling"]
                                                   for a in current["runs"])
                                          for k in current["runs"][0]["methods"]}, flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
