"""Audit whole-volume and shared-patch results for interface tangent correction."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from exp5_interface_tangents import OUTPUT
from exp5_scout_planes import cases


def crossing_availability(arrays, positions):
    _, mask, label = arrays
    adjacent, transitions = 0, 0
    for first, second in combinations(range(3), 2):
        third = 3 - first - second
        line = tuple(slice(None) if axis == third else pos for axis, pos in enumerate(positions))
        known = mask[line] & (label[line] > 0)
        good = known[:-1] & known[1:]
        adjacent += int(good.sum())
        transitions += int(np.count_nonzero(good & (label[line][:-1] != label[line][1:])))
    return adjacent, transitions


def summarize(rows):
    results = {}
    shared_hidden = sum(r["scored_hidden_voxels"] for r in rows)
    patch = sum(r["primary_patch_voxels"] for r in rows)
    for method in rows[0]["methods"]:
        samples = [r["methods"][method] for r in rows]
        baseline = [r["methods"]["baseline"] for r in rows]
        changed = sum(s["changed_voxels"] for s in samples)
        nearby = [s["primary_patch_face_f1"] for s in samples if s["primary_patch_face_f1"] is not None]
        results[method] = {
            "hidden_deg": mean(s["hidden_deg"] for s in samples),
            "face_f1": mean(s["face_f1"] for s in samples),
            "axis_c2_rmse": mean(mean(s["axis_c2_rmse"]) for s in samples),
            "off_axis_c2_rmse": mean(s["off_axis_c2_rmse"] for s in samples),
            "primary_patch_face_f1": mean(nearby) if nearby else None,
            "whole_face_gain_count": sum(s["face_f1"] > b["face_f1"] for s, b in zip(samples, baseline)),
            "whole_angle_face_gain_count": sum(s["face_f1"] > b["face_f1"] and s["hidden_deg"] < b["hidden_deg"]
                                               for s, b in zip(samples, baseline)),
            "local_face_gain_count": sum(s["primary_patch_face_f1"] > b["primary_patch_face_f1"]
                                        for s, b in zip(samples, baseline) if b["primary_patch_face_f1"] is not None),
            "changed_voxels": changed,
            "changed_fraction": changed / shared_hidden,
            "old_deg_changed": sum(s["changed_voxels"] * (s["old_deg_changed"] or 0) for s in samples) / changed
            if changed else None,
            "new_deg_changed": sum(s["changed_voxels"] * (s["new_deg_changed"] or 0) for s in samples) / changed
            if changed else None,
        }
    return {"runs": len(rows), "scored_hidden_voxels": shared_hidden, "primary_patch_voxels": patch,
            "primary_patch_fraction": patch / shared_hidden,
            "scorable_patch_runs": sum(r["primary_patch_voxels"] > 0 for r in rows),
            "crossings": sum(r["shared_crossings"] for r in rows),
            "fitted_patches": sum(r["accepted_patches"] for r in rows), "methods": results}


if __name__ == "__main__":
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    specimens = {s["specimen"]: s["rows"] for s in data["specimens"]}
    if len(specimens) != 8 or any(len(rows) != 6 for rows in specimens.values()):
        raise ValueError("Expected eight complete six-position replays")
    groups = {"all": [r for rows in specimens.values() for r in rows],
              "labdct": specimens["Al1050"] + specimens["Al6016-T4"], **specimens}
    result = {key: summarize(rows) for key, rows in groups.items()}
    for name, _, arrays in cases():
        available, boundary = np.sum([crossing_availability(arrays, row["positions"])
                                      for row in specimens[name]], axis=0)
        result[name]["indexed_reference_pairs_on_intersections"] = int(available)
        result[name]["reference_transitions_on_intersections"] = int(boundary)
    path = Path("results/exp5/interface_tangents_summary.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
