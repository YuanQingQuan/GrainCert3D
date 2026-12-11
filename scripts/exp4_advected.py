"""Compare lateral motion and chord support with the same observed grain tracks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from exp4_observed import (BOXES, TUTORIAL, SIZE, cr, load_reference, mx, score, track_orientations,
                           track_sections)
from advected import interpolate_tracks
from itertools import product


METHODS = {"fixed_sdf": (False, False), "transport": (True, False),
           "transport_chord": (True, True)}


def run_window(q_true, valid, truth, keep):
    q = q_true[keep].copy()
    q[~valid[keep]] = (1, 0, 0, 0)
    started = time.perf_counter()
    sections = track_sections(q, valid[keep])
    orientations = track_orientations(q, sections)
    tracking_seconds = time.perf_counter() - started
    boundary = mx.boundary_voxels(truth, valid)
    results = {}
    joint = valid.copy()
    joint[keep] = False
    predictions = {}
    claims = None
    for method, (move, chord) in METHODS.items():
        started = time.perf_counter()
        lab, claim = interpolate_tracks(sections, keep, valid.shape, transport=move, chords=chord)
        elapsed = time.perf_counter() - started
        predicted = orientations[lab]
        predicted[keep] = q
        metrics = score(predicted, lab, q_true, truth, valid, keep, boundary)
        metrics["label_interpolation_seconds"] = elapsed
        results[method] = metrics
        predictions[method] = predicted, lab
        joint &= lab > 0
        if claim is not None:
            claims = claim
    for method, (predicted, _) in predictions.items():
        errors = cr.misorientation_angle(predicted[joint], q_true[joint])
        results[method]["paired_hidden_deg"] = float(errors.mean())
    support = joint & (claims > 0)
    changed = support & (predictions["transport"][1] != predictions["transport_chord"][1])
    chord_check = {"joint_scoring_voxels": int(joint.sum()), "eligible_voxels": int(support.sum()),
                   "changed_voxels": int(changed.sum())}
    if support.any():
        angles = cr.misorientation_angle(orientations[claims[support]], q_true[support])
        chord_check["inconsistent_orientation_fraction_gt5deg"] = float((angles > 5).mean())
    if changed.any():
        for method in ("transport", "transport_chord"):
            angle = cr.misorientation_angle(predictions[method][0][changed], q_true[changed])
            chord_check[f"{method}_mean_deg_changed_voxels"] = float(angle.mean())
    return {"tracking_seconds": tracking_seconds, "metrics": results, "chord_check": chord_check}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True, choices=[*BOXES, TUTORIAL, "NIST_IN718"])
    parser.add_argument("--rates", default="4")
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as file:
            q, valid, truth = file["quat"], file["mask"], file["lab"]
        origin = (0, 0, 0)
    else:
        q, valid, truth = load_reference(args.material)
        origin = (0, 4, 4) if args.material == TUTORIAL else BOXES[args.material]
    path = Path(f"results/exp4/advected_{args.material}_{args.size}.json")
    report = {"material": args.material, "size": args.size, "runs": []}
    offsets = ((0, 0), (0, 8), (8, 0), (-4, -4), (8, 8))
    for rate in map(int, args.rates.split(",")):
        if args.material == "NIST_IN718" and args.size == valid.shape[0] and args.repeats > rate:
            parser.error("The full-volume slice lattice has fewer distinct phases than requested repeats")
        for repeat in range(args.repeats):
            if args.material == "NIST_IN718":
                width = min(valid.shape) - args.size
                # Non-overlapping subvolumes when size is at most half the parent.
                offset = (list(product((0, width), repeat=3))[repeat] if width else (0, 0, 0))
            else:
                y, x = offsets[repeat]
                offset = (0, y, x)
            start = tuple(i + j for i, j in zip(origin, offset))
            crop = tuple(slice(i, i + args.size) for i in start)
            if valid[crop].shape != (args.size,) * 3:
                raise ValueError(f"Requested crop is unavailable for {args.material}: {crop}")
            keep = np.unique(np.r_[0, np.arange(repeat % rate, args.size, rate), args.size - 1])
            result = run_window(q[crop], valid[crop], truth[crop], keep)
            report["runs"].append({"rate": rate, "origin_zyx": start,
                                   "measured_slices": keep.tolist(), **result})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(args.material, rate, repeat,
                  {m: round(v["paired_hidden_deg"], 4) for m, v in result["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
