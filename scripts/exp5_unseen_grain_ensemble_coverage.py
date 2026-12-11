"""Test whether multiple three-section candidates cover actual unseen instances."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches
from exp5_observed import nearest_planes
from exp5_rooted_partition import SPECIMENS
from exp5_screened_partition import representatives
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_unseen_grain_births import SEEDS as INITIAL_SEEDS, plant, population, proposals
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_grain_ensemble_coverage.json")
SEEDS = (*INITIAL_SEEDS, 379, 487, 613, 727, 859, 991)
PREFIXES = (1, 2, 4, 8)
ARMS = ("uniform", "clearance", "complementary")


def complementary(tracks, offsets, eligible, seed, history):
    state = np.random.default_rng(seed)
    sizes, _ = population(tracks, eligible.shape, offsets, state)
    spawn = int(state.integers(0, 2**32-1))
    cached = {}

    def score(radius, points):
        size = int(2 * np.floor(radius) + 1)
        if size not in cached:
            cached[size] = ndi.uniform_filter(history.astype(np.float32), size=size, mode="constant")
        clearance = np.log1p(np.abs(points - np.asarray(offsets)) - radius).sum(axis=1)
        return clearance - np.log(2.) * cached[size][tuple(points.T)]

    return plant(eligible, offsets, sizes, np.random.default_rng(spawn), targeted=True, center_score=score)


def truth_matches(pred, true):
    jointly = (pred > 0) & (true > 0)
    p, t = np.bincount(pred), np.bincount(true)
    pairs, hits = np.unique(np.column_stack((pred[jointly], true[jointly])), axis=0, return_counts=True)
    iou = hits / (p[pairs[:, 0]] + t[pairs[:, 1]] - hits)
    return pairs, iou


def calibration(frequency, true, depth, samples):
    event = true > 0
    counts = []
    for k in range(samples + 1):
        take = frequency == k
        counts.append({"draws_covering_voxel": k, "voxels": int(take.sum()),
                       "true_unseen_voxels": int((take & event).sum())})
    total = np.bincount(depth)
    positives = np.bincount(depth, weights=event, minlength=len(total))
    rates = np.divide(positives, total, out=np.zeros_like(positives), where=total > 0)
    union = frequency > 0
    majority = frequency > samples / 2
    p = frequency / samples
    return {
        "frequency_bins": counts,
        "union": int(union.sum()), "union_hit": int((union & event).sum()),
        "union_expected_depth_only": float(rates[depth[union]].sum()),
        "majority": int(majority.sum()), "majority_hit": int((majority & event).sum()),
        "majority_expected_depth_only": float(rates[depth[majority]].sum()),
        "brier": float(np.mean((p - event)**2)),
        "oracle_depth_brier": float(np.mean((rates[depth] - event)**2)),
    }


def prepare(q, valid, labels, positions):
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
    observed = geometry_exposure(valid.shape, positions)
    eligible = support & ~exposed
    use = valid & (labels > 0) & (segment > 0) & ~observed & ~exposed
    if not use.any():
        raise ValueError("No common hidden support")
    observed_ids = np.unique(labels[observed & valid])
    true = np.where(~np.isin(labels[use], observed_ids), labels[use], 0)
    bank = representatives(sections, tracks)
    bank = bank[np.any(bank != 0, axis=1)]
    return sections, masks, offsets, registration, tracks, base, eligible, use, true, bank


def evaluate(q, valid, labels, positions):
    _, _, offsets, registration, tracks, base, eligible, use, true, bank = prepare(
        q, valid, labels, positions)
    truth_ids = np.unique(true[true > 0])
    target_sizes = np.bincount(true)
    coords = np.argwhere(use)
    depth = np.abs(coords - np.asarray(offsets)).min(axis=1)
    q_test, q_base = q[use], base[use]
    frequency = {k: np.zeros(len(true), dtype=np.uint8) for k in ARMS}
    best = {k: np.zeros(len(target_sizes)) for k in ARMS}
    nearest_q = {k: {} for k in ARMS}
    history = np.zeros(valid.shape, dtype=np.uint8)
    snapshots = {k: [] for k in ARMS}
    candidates = {k: 0 for k in ARMS}
    for step, seed in enumerate(SEEDS, start=1):
        _, angles, arms = proposals(tracks, offsets, eligible, bank, seed)
        arms["complementary"] = complementary(tracks, offsets, eligible, seed, history)
        history += arms["complementary"][0] > 0
        for name, (field, records) in arms.items():
            assert not np.any((field > 0) & ~eligible)
            pred = field[use]
            frequency[name] += pred > 0
            candidates[name] += len(records)
            pairs, iou = truth_matches(pred, true)
            for j in np.argsort(-iou):
                a, b = map(int, pairs[j])
                if iou[j] <= best[name][b]:
                    continue
                best[name][b] = iou[j]
                if iou[j] >= .25:
                    overlap = (pred == a) & (true == b)
                    qa = q_test[overlap]
                    angle = cr.misorientation_angle(qa, np.broadcast_to(angles[a], qa.shape)).mean()
                    old = cr.misorientation_angle(qa, q_base[overlap]).mean()
                    nearest_q[name][b] = (float(angle), float(old))
            if step in PREFIXES:
                snap = calibration(frequency[name], true, depth, step)
                snap.update({"draws": step, "candidate_instances": candidates[name],
                             "covered_iou25": int((best[name] >= .25).sum()),
                             "covered_iou50": int((best[name] >= .5).sum())})
                snapshots[name].append(snap)
    metrics = {}
    for name in ARMS:
        paired = np.asarray(list(nearest_q[name].values()))
        metrics[name] = {"prefixes": snapshots[name],
                         "covered_instance_orientation_deg": float(paired[:, 0].mean()) if paired.size else None,
                         "same_overlap_baseline_orientation_deg": float(paired[:, 1].mean()) if paired.size else None,
                         "matched_orientation_worse_instances": int((paired[:, 0] > paired[:, 1]).sum())
                         if paired.size else 0}
    return {"positions": positions, "offsets": offsets, "registration": registration,
            "hidden_common_voxels": len(true), "true_unseen_voxels": int((true > 0).sum()),
            "true_unseen_instances": len(truth_ids), "methods": metrics}


def write(data):
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUTPUT)


def main():
    data = {"complete": False, "seeds": SEEDS, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        window = {"specimen": name, "origin": origin, "rows": [],
                  "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        data["windows"].append(window)
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            with threadpool_limits(limits=2):
                row = evaluate(*arrays, positions)
            window["rows"].append(row)
            write(data)
            print(name, positions, row["true_unseen_instances"],
                  [row["methods"][k]["prefixes"][-1]["covered_iou25"] for k in ARMS], flush=True)
    assert len(data["windows"]) == 5 and all(len(w["rows"]) == 3 for w in data["windows"])
    data["complete"] = True
    write(data)


if __name__ == "__main__":
    main()
