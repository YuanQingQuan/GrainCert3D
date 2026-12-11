"""Audit selection, feasible statistical improvement and hidden geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp5_intersection_reconstruction import OUTPUT, UNIT, score_upper


KEYS = ("full_band_rmse", "hidden_deg", "face_f1", "hidden_axis_c2_rmse", "hidden_off_axis_c2_rmse")


def improvement_radius(profiles, baseline, target, radius):
    """Largest fraction of the original radii still admitting a strict improvement."""
    def allowed(fraction):
        return any(score_upper(candidate, baseline, target, fraction * radius) < -1e-12
                   for candidate in profiles)

    if not allowed(0):
        return None
    if allowed(1):
        return 1.
    lower, upper = 0., 1.
    for _ in range(40):
        midpoint = (lower + upper) / 2
        if allowed(midpoint):
            lower = midpoint
        else:
            upper = midpoint
    return lower


def diagnose(row, radii):
    base = row["candidates"][UNIT]
    baseline = np.array(base["full_band_zyx"])
    actual = np.array(row["reference_band_zyx"])
    profiles = np.array([m["full_band_zyx"] for m in row["candidates"].values()])
    detail = {}
    for method, values in row["target_zyx"].items():
        estimate, radius = np.array(values), np.array(radii[method])
        lower, upper = np.clip(estimate - radius, 0, 1), np.clip(estimate + radius, 0, 1)
        detail[method] = {
            "true_target_in_box": bool(np.all((actual >= lower) & (actual <= upper))),
            "baseline_profile_in_box": bool(np.all((baseline >= lower) & (baseline <= upper))),
            "max_usable_radius_fraction": improvement_radius(profiles, baseline, estimate, radius),
        }
    better = [m for m in row["candidates"].values() if m["full_band_rmse"] < base["full_band_rmse"] - 1e-12]
    return {
        "targets": detail,
        "any_candidate_improves_band": bool(better),
        "any_candidate_improves_band_and_faces": any(m["face_f1"] > base["face_f1"] for m in better),
        "any_candidate_improves_band_faces_and_orientation": any(
            m["face_f1"] > base["face_f1"] and m["hidden_deg"] < base["hidden_deg"] for m in better),
    }


def aggregate(specimens):
    rows = [(row, diagnose(row, sample["radii_zyx"]))
            for sample in specimens for row in sample["rows"]]
    methods = {}
    for method in rows[0][0]["selected"]:
        choices, angle_face_wins, band_face_wins = 0, 0, 0
        scores = []
        for row, _ in rows:
            chosen = row["selected"][method]
            metric = row["candidates"][chosen]
            base = row["candidates"][UNIT]
            choices += chosen != UNIT
            angle_face_wins += metric["hidden_deg"] < base["hidden_deg"] and metric["face_f1"] > base["face_f1"]
            band_face_wins += metric["full_band_rmse"] < base["full_band_rmse"] and metric["face_f1"] > base["face_f1"]
            scores.append([float(np.mean(metric[key])) for key in KEYS])
        methods[method] = {**dict(zip(KEYS, np.mean(scores, axis=0).tolist())), "nonbaseline": choices,
                           "angle_face_wins": angle_face_wins, "band_face_wins": band_face_wins}
    diagnostics = [d for _, d in rows]
    def counts(key):
        return sum(d[key] for d in diagnostics)
    targets = {}
    for kind in diagnostics[0]["targets"]:
        flags = [d["targets"][kind] for d in diagnostics]
        radii = [f["max_usable_radius_fraction"] for f in flags if f["max_usable_radius_fraction"] is not None]
        targets[kind] = {"boxes_containing_truth": sum(f["true_target_in_box"] for f in flags),
                         "boxes_containing_baseline": sum(f["baseline_profile_in_box"] for f in flags),
                         "n_improvable_if_exact": len(radii),
                         "median_usable_radius_fraction": float(np.median(radii)) if radii else None}
    return {"runs": len(rows), "methods": methods, "target_diagnostics": targets,
            "any_candidate_improves_band": counts("any_candidate_improves_band"),
            "any_candidate_improves_band_and_faces": counts("any_candidate_improves_band_and_faces"),
            "any_candidate_improves_band_faces_and_orientation": counts("any_candidate_improves_band_faces_and_orientation"),
            "corrected_point_differs_from_plain_point": sum(
                r["selected"]["plane_mean_point"] != r["selected"]["intersection_point"] for r, _ in rows)}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, default=OUTPUT)
    args = cli.parse_args()
    result = json.loads(args.input.read_text(encoding="utf-8"))
    specimens = result["specimens"]
    if any(len(s["rows"]) != len(result["nominal_positions"]) for s in specimens):
        raise ValueError("A specimen still has incomplete positions")
    groups = {"all": specimens, **{s["specimen"]: [s] for s in specimens}}
    lab = [s for s in specimens if s["specimen"] in ("Al1050", "Al6016-T4")]
    if lab:
        groups["external_labdct"] = lab
    summary = {key: aggregate(group) for key, group in groups.items()}
    out = args.input.with_name(args.input.stem + "_summary.json")
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
