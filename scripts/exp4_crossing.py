"""Test a frozen directional crossing penalty on observed-section reconstructions."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from exp4_observed import (BOXES, FERRITE, SIZE, TUTORIAL, cr, load_reference, mx, score,
                           track_orientations, track_sections)
from advected import interpolate_tracks


PENALTY = 1.0


def crossing_counts(labels, keep):
    """Observed-column count and crossings above the endpoint lower bound."""
    total = extra = columns = 0
    for start, stop in zip(keep[:-1], keep[1:]):
        valid = (labels[start] > 0) & (labels[stop] > 0)
        columns += int(valid.sum())
        actual = np.count_nonzero(labels[start:stop] != labels[start + 1:stop + 1], axis=0)
        total += int(actual[valid].sum())
        extra += int((actual[valid] - (labels[start][valid] != labels[stop][valid])).sum())
    return {"valid_endpoint_columns": columns, "total": total, "excess_over_endpoint_bound": extra}


def run_window(q, valid, ref, keep, spacing):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    tracks = track_sections(measured, valid[keep])
    table = track_orientations(measured, tracks)
    predictions = {}
    for name, motion, penalty in (("fixed_sdf", False, 0), ("transport", True, 0),
                                  ("transport_crossing", True, PENALTY)):
        started = time.perf_counter()
        lab, _ = interpolate_tracks(tracks, keep, valid.shape, transport=motion,
                                    chords=False, transition_penalty=penalty)
        predictions[name] = lab, time.perf_counter() - started
    joint = valid & (ref > 0)
    for lab, _ in predictions.values():
        joint &= lab > 0
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    bt = mx.boundary_voxels(ref, valid)
    paired = joint & hidden
    output = {}
    for name, (lab, elapsed) in predictions.items():
        pred = table[lab]
        pred[keep] = measured
        output[name] = score(pred, lab, q, ref, valid, keep, bt)
        output[name].update(
            paired_hidden_deg=float(cr.misorientation_angle(pred[paired], q[paired]).mean()),
            face_scores=mx.interface_face_scores(lab, ref, joint, hidden, spacing),
            crossings=crossing_counts(lab, keep), label_interpolation_seconds=elapsed)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*BOXES, TUTORIAL, FERRITE, "NIST_IN718"], required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 9), default=None)
    parser.add_argument("--rate", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--size", type=int, choices=(64, 128), default=SIZE)
    args = parser.parse_args()
    nist = args.material == "NIST_IN718"
    spacing = None
    if nist:
        with np.load("data/processed/NIST_IN718.npz") as file:
            q, valid, labels = file["quat"], file["mask"], file["lab"]
            spacing = file["spacing_um"].tolist()
        starts = list(product((0, SIZE), repeat=3)) if args.size == SIZE else [(0, 0, 0)]
    else:
        if args.size != SIZE:
            parser.error("128³ evaluation is only available for NIST_IN718")
        q, valid, labels = load_reference(args.material)
        if args.material == FERRITE:
            with np.load("data/processed/BeladiFerrite.npz") as file:
                spacing = file["spacing_um"].tolist()
        central = {TUTORIAL: (0, 4, 4), FERRITE: (2, 4, 4)}
        z, y, x = central[args.material] if args.material in central else BOXES[args.material]
        starts = [(z, y + a, x + b) for a, b in ((0, 0), (0, 8), (8, 0), (-4, -4), (8, 8))]
    repeats = args.repeats or len(starts)
    if repeats > len(starts):
        parser.error(f"Only {len(starts)} windows are defined")
    size_suffix = "" if args.size == SIZE else f"_{args.size}"
    out = Path(f"results/exp4/crossing_{args.material}_{args.rate}x{size_suffix}.json")
    report = {"material": args.material, "rate": args.rate, "crossing_penalty_vox": PENALTY,
              "size": args.size, "runs": []}
    for i, start in enumerate(starts[:repeats]):
        box = tuple(slice(p, p + args.size) for p in start)
        keep = np.unique(np.r_[0, np.arange(i % args.rate, args.size, args.rate), args.size - 1])
        metrics = run_window(q[box], valid[box], labels[box], keep, spacing)
        report["runs"].append({"origin_zyx": start, "measured_slices": keep.tolist(), "metrics": metrics})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, args.rate, i, {name: (round(row["paired_hidden_deg"], 3),
              round(row["face_scores"]["exact_f1_micro"], 4)) for name, row in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
