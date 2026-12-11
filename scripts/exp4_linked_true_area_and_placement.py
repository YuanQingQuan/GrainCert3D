"""Separate true area and true placement information in the 4× area adjustment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_linked_endpoint_area import disjoint_contact_cases, external_cases
from exp4_observed import cr, mx, rc, track_sections
from exp4_section_flow import sampled_c2
from linked_endpoint_area import area_budget, gap_costs, limit_area_drift
from linked_sections import linked_sections
from section_flow import orientations_from_sections


OUTPUT = Path("results/exp4/linked_true_area_and_placement.json")
MIN_PURITY = .8
DISTANCE_LIMIT = 2.
NAMES = ("matched_mixed", "true_area", "true_area_and_placement")


def match_endpoints(tracks, reference, valid, grains):
    mapping = np.zeros(len(grains), dtype=np.int64)
    for i, grain in enumerate(grains):
        IDs = reference[(tracks == grain) & valid & (reference > 0)]
        if not len(IDs):
            continue
        labels, count = np.unique(IDs, return_counts=True)
        winner = int(count.argmax())
        if count[winner] >= MIN_PURITY * len(IDs):
            mapping[i] = labels[winner]
    labels, count = np.unique(mapping[mapping > 0], return_counts=True)
    mapping[np.isin(mapping, labels[count > 1])] = 0
    return mapping


def place_with_reference(cost, start, desired, target, limit):
    points = np.arange(len(start))
    penalty = cost[desired, points] - cost[start, points]
    current = start.copy()
    count = np.bincount(start, minlength=len(target))
    options = np.flatnonzero((desired != start) & (penalty <= DISTANCE_LIMIT))
    edits = 0
    for j in options[np.argsort(penalty[options], kind="stable")]:
        if edits == limit:
            break
        a, b = start[j], desired[j]
        if count[a] > target[a] and count[b] < target[b]:
            current[j] = b
            count[a] -= 1
            count[b] += 1
            edits += 1
    return current


def compare_edits(tracks, keep, valid, truth, baseline):
    outputs = {name: baseline.copy() for name in NAMES}
    tally = {k: {"changed_voxels": 0, "correct_before": 0, "correct_after": 0,
                 "remaining_true_area_l1": 0} for k in NAMES}
    support_voxels = 0
    match_present = 0
    for i, lo, hi, fractions, support, grains, _, _, dense in gap_costs(tracks, keep):
        mapping = match_endpoints(tracks[i:i+2], truth[[lo, hi]], valid[[lo, hi]], grains)
        matched = np.flatnonzero(mapping > 0)
        if len(matched) < 2:
            continue
        match_present += len(matched)
        ids, index_in_matched = np.unique(mapping[matched], return_index=True)
        for j, t in enumerate(fractions):
            z = lo + j + 1
            real = truth[z][support]
            prior = np.searchsorted(grains, baseline[z][support])
            applied = valid[z][support] & np.isin(real, ids) & (mapping[prior] > 0)
            if not applied.any():
                continue
            locations = np.flatnonzero(support)[applied]
            target_grain = index_in_matched[np.searchsorted(ids, real[applied])]
            start = np.searchsorted(matched, prior[applied])
            costs = dense[matched, j][:, applied]
            np.testing.assert_array_equal(costs.argmin(axis=0), start)
            true_area = np.bincount(target_grain, minlength=len(matched))
            a, b = [np.bincount(np.searchsorted(grains, data.ravel()[locations][data.ravel()[locations] > 0]),
                                minlength=len(grains))[matched] for data in tracks[i:i+2]]
            estimated = area_budget(a, b, t, len(start), "mixed") if (a+b).any() else np.bincount(
                start, minlength=len(matched))
            fit = limit_area_drift(costs, true_area, max_distance_tradeoff=DISTANCE_LIMIT)
            control = limit_area_drift(costs, estimated, max_distance_tradeoff=DISTANCE_LIMIT)
            picked = place_with_reference(costs, start, target_grain, true_area, int((fit != start).sum()))
            support_voxels += len(start)
            for name, result in zip(NAMES, (control, fit, picked), strict=True):
                outputs[name][z].flat[locations] = grains[matched[result]]
                tally[name]["changed_voxels"] += int((result != start).sum())
                tally[name]["correct_before"] += int((start == target_grain).sum())
                tally[name]["correct_after"] += int((result == target_grain).sum())
                tally[name]["remaining_true_area_l1"] += int(
                    np.abs(np.bincount(result, minlength=len(matched)) - true_area).sum())
    return outputs, tally, {"privileged_scoring_voxels": support_voxels, "matched_track_gap_records": match_present}


def evaluate(q, valid, truth, axis):
    q, valid, truth = [np.moveaxis(array, axis, 0) for array in (q, valid, truth)]
    keep = rc.known_slices(len(valid), 4)
    observed = valid[keep]
    measured = q[keep].copy()
    measured[~observed] = (1, 0, 0, 0)
    tracks = track_sections(measured, observed)
    baseline = linked_sections(measured, tracks, keep, valid.shape)
    outputs, edits, details = compare_edits(tracks, keep, valid, truth, baseline)
    common = valid & (truth > 0) & (baseline > 0)
    hidden = np.ones_like(valid)
    hidden[keep] = False
    ref_c2 = sampled_c2(truth, common, hidden)
    metrics = {}
    for name, lab in {"baseline": baseline, **outputs}.items():
        predicted = orientations_from_sections(measured, tracks, keep, lab)
        np.testing.assert_array_equal(lab[keep], tracks)
        np.testing.assert_array_equal(predicted[keep], measured)
        use = common & hidden
        delta = sampled_c2(lab, common, hidden) - ref_c2
        metrics[name] = {
            "hidden_deg": float(cr.misorientation_angle(predicted[use], q[use]).mean()),
            "face_f1": mx.interface_face_scores(lab, truth, common, hidden)["exact_f1_micro"],
            "axis_c2_rmse_zyx": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
        }
    return {"slice_normal": "zyx"[axis], "common_hidden_voxels": int((common & hidden).sum()),
            "diagnostics": details, "edits": edits, "metrics": metrics}


def main():
    result = {"oracle_only": True, "distance_limit": DISTANCE_LIMIT, "minimum_endpoint_purity": MIN_PURITY,
              "windows": []}
    windows = [*(w for w in external_cases() if w[3] == "held_specimen"), *disjoint_contact_cases()]
    for name, origin, arrays, cohort in windows:
        rows = []
        result["windows"].append({"specimen": name, "origin": origin, "cohort": cohort, "rows": rows,
                                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        for axis in range(3):
            row = evaluate(*arrays, axis)
            rows.append(row)
            print(name, origin, row["slice_normal"], {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 6))
                                                      for k, v in row["metrics"].items()}, flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
