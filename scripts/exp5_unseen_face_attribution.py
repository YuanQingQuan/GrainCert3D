"""Measure localization beyond a matched crystal-boundary face-count null."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_screened_partition import paired_slices
from exp5_unseen_grain_births import OUTPUT as BIRTHS, sphere_at
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_face_attribution.json")
DEPTH_BIN = 4


def rebuild(records, support, base):
    labels = base.copy()
    largest = int(base.max())
    for grain in records:
        box, ball = sphere_at(np.array(grain["center_zyx"]), grain["radius_voxels"], support.shape)
        inside = ball & support[box]
        if int(inside.sum()) != grain["voxels"] or np.any(labels[box][inside] > largest):
            raise ValueError("Saved candidate did not reproduce its support")
        labels[box][inside] = largest + grain["proposal_id"]
    return labels


def count_sites(lab, common):
    incident = np.zeros_like(common)
    for axis in range(3):
        a, b = paired_slices(axis)
        boundary = common[a] & common[b] & (lab[a] != lab[b])
        incident[a] |= boundary
        incident[b] |= boundary
    return (np.minimum(distance_transform_edt(~incident), 3).astype(int)
            if incident.any() else np.full(common.shape, 3, dtype=int))


def null_moments(strata, truth, chosen):
    """Independent uniform sampling at fixed count within each eligible stratum."""
    total = np.bincount(strata).astype(float)
    true = np.bincount(strata, weights=truth, minlength=len(total))
    count = np.bincount(strata, weights=chosen, minlength=len(total))
    rate = np.divide(true, total, out=np.zeros_like(total), where=total > 0)
    correction = np.divide(total - count, total - 1, out=np.zeros_like(total), where=total > 1)
    return float(count @ rate), float(np.sum(count * rate * (1 - rate) * correction))


def attribute(base, candidate, truth, common, hidden, distance_bin, boundary_bin):
    old_faces = new_faces = true_faces = old_hits = retained_hits = 0
    added = removed = added_hits = removed_hits = 0
    expectation = {"depth_axis": [0., 0., 0.], "depth_axis_and_prior_boundary": [0., 0., 0.]}
    for axis in range(3):
        a, b = paired_slices(axis)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        baseline = (base[a] != base[b])[use]
        prediction = (candidate[a] != candidate[b])[use]
        reference = (truth[a] != truth[b])[use]
        depth = np.minimum(distance_bin[a], distance_bin[b])[use]
        closeness = np.minimum(boundary_bin[a], boundary_bin[b])[use]
        plus, minus = prediction & ~baseline, baseline & ~prediction
        old_faces += int(baseline.sum())
        new_faces += int(prediction.sum())
        true_faces += int(reference.sum())
        old_hits += int((reference & baseline).sum())
        retained_hits += int((reference & baseline & prediction).sum())
        added += int(plus.sum())
        removed += int(minus.sum())
        added_hits += int((plus & reference).sum())
        removed_hits += int((minus & reference).sum())
        for key, strata in (("depth_axis", depth), ("depth_axis_and_prior_boundary", 4 * depth + closeness)):
            null_add, var_add = null_moments(strata[~baseline], reference[~baseline], plus[~baseline])
            null_remove, var_remove = null_moments(strata[baseline], reference[baseline], minus[baseline])
            row = expectation[key]
            row[0] += null_add
            row[1] += null_remove
            row[2] += var_add + var_remove
    assert new_faces == old_faces + added - removed
    assert old_hits == retained_hits + removed_hits
    ratio = lambda n, d: n / d if d else None
    return {
        "baseline_faces": old_faces, "candidate_faces": new_faces, "reference_faces": true_faces,
        "added": added, "removed": removed, "added_true": added_hits, "removed_true": removed_hits,
        "baseline_face_f1": ratio(2 * old_hits, old_faces + true_faces),
        "observed_face_f1": ratio(2 * (retained_hits + added_hits), new_faces + true_faces),
        "baseline_precision": ratio(old_hits, old_faces), "added_precision": ratio(added_hits, added),
        "removed_precision": ratio(removed_hits, removed),
        "null": {
            key: {"expected_added_true": value[0], "expected_removed_true": value[1],
                  "expected_f1": ratio(2 * (old_hits + value[0] - value[1]), new_faces + true_faces),
                  "net_true_face_variance_under_null": value[2]}
            for key, value in expectation.items()
        },
    }


def evaluate(q, valid, truth, row):
    positions, offsets = row["positions"], row["offsets"]
    sections = [q.take(i, axis=a) for a, i in enumerate(positions)]
    masks = [valid.take(i, axis=a) for a, i in enumerate(positions)]
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    base, _ = correct(base, assignment, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    partition, _ = segment_grains(base, support, threshold=5., min_voxels=16)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    common = valid & (truth > 0) & (partition > 0)
    depth = distance_transform_edt(~exposure).astype(int) // DEPTH_BIN
    proximity = count_sites(partition, common)
    methods = []
    for entry in row["candidates"]:
        scores = {"seed": entry["seed"], "methods": {}}
        for name, candidate in entry["methods"].items():
            predicted = rebuild(candidate["proposals"], support & ~exposure, partition)
            result = attribute(partition, predicted, truth, common, hidden, depth, proximity)
            np.testing.assert_allclose(result["observed_face_f1"], candidate["face_f1"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(result["baseline_face_f1"], row["baseline"]["face_f1"], atol=1e-12, rtol=0)
            scores["methods"][name] = result
        methods.append(scores)
    return {"positions": positions, "candidates": methods}


def main():
    source = json.loads(BIRTHS.read_text(encoding="utf-8"))
    index = {w["specimen"]: w for w in source["windows"]}
    output = {"depth_bin_voxels": DEPTH_BIN, "windows": []}
    for name, origin, arrays in cases():
        if name not in index:
            continue
        previous = index[name]
        if list(origin) != previous["origin"] or previous["source_sha256"] != [
            hashlib.sha256(a.tobytes()).hexdigest() for a in arrays
        ]:
            raise ValueError("Birth records do not match the measured window")
        entry = {"specimen": name, "origin": origin, "rows": []}
        output["windows"].append(entry)
        for record in previous["rows"]:
            row = evaluate(*arrays, record)
            entry["rows"].append(row)
            metric = row["candidates"][0]["methods"]["clearance"]
            print(name, row["positions"], round(metric["observed_face_f1"], 4),
                  round(metric["null"]["depth_axis_and_prior_boundary"]["expected_f1"], 4), flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
