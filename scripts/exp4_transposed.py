"""Transposed-axis self-supervision for sparse-section reconstruction.

Axial leave-one-out validation has a 2r-to-r scale mismatch.  Instead, the
fully measured pixels inside every observed section provide same-spacing
validation: hide intermediate *lines* along x/y, reconstruct them from lines r
pixels apart with the same candidate geometries, and score label recovery
against the measured section.  These observed-section scores select the geometry
for each z gap.  Hidden z slices are never used by tracking or selection.

Orientation assignment is deliberately fixed to the symmetry-aware mean over
all observed sections of a track; only the geometry is selected.  This isolates
the spatial-assignment problem instead of adding another tuned orientation rule.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import crystal as cr
import crystal as cr
import metrics as mx
from exp4_observed import (BOXES, SIZE, TUTORIAL, FERRITE, load_reference,
                           score, reconstruct)
from exp4_selfsupervised import SHIFTS, geometry_candidates
from observed import track_sections, track_orientations

ORIGINS = {TUTORIAL: (0, 4, 4), FERRITE: (2, 4, 4), "NIST_IN718": (32, 32, 32)}
MISMATCH_MARGIN = 0.05
MISSING_PENALTY_DEG = 20.0


def section_scores(lab, quat, valid, table, rate):
    """Same-gap fake-line angular validation in one fully observed section."""
    scores = {(kind, shift): [0.0, 0]
              for kind, shift in [("fixed", s) for s in SHIFTS] + [("transport", 0.0)]}
    for axis in (0, 1):
        view = np.moveaxis(lab, axis, 0)
        qview = np.moveaxis(quat, axis, 0)
        vview = np.moveaxis(valid, axis, 0)
        n = len(view)
        keep = np.unique(np.r_[0, np.arange(0, n, rate), n - 1])
        for lo, hi in zip(keep[:-1], keep[1:]):
            if hi - lo < 2:
                continue
            left = view[lo][None, :]
            right = view[hi][None, :]
            true = view[lo + 1:hi][:, None, :]
            true_valid = vview[lo + 1:hi][:, None, :]
            true_quat = qview[lo + 1:hi][:, None, :]
            for (kind, shift), slab in geometry_candidates(left, right, hi - lo):
                pred = slab[1:-1]
                support = true_valid & (pred > 0)
                angles = cr.misorientation_angle(table[pred[support]], true_quat[support])
                missing = true_valid & (pred == 0)
                err = float(angles.sum()) + MISSING_PENALTY_DEG * int(missing.sum())
                count = int(support.sum() + missing.sum())
                scores[(kind, shift)][0] += err
                scores[(kind, shift)][1] += count
    return scores


def select_gaps(measured, valid, labels, table, rate):
    per_section = [section_scores(lab, quat, mask, table, rate)
                   for lab, quat, mask in zip(labels, measured, valid)]
    selected = []
    diagnostics = []
    for i in range(len(measured) - 1):
        combined = {}
        for key in per_section[i]:
            err = per_section[i][key][0] + per_section[i + 1][key][0]
            count = per_section[i][key][1] + per_section[i + 1][key][1]
            combined[key] = (err, count, err / count if count else 1.0)
        default = ("fixed", 0.0)
        best = min(combined, key=lambda k: combined[k][2])
        chosen = best if combined[default][2] - combined[best][2] > MISMATCH_MARGIN else default
        selected.append(chosen)
        diagnostics.append({"gap": i, "selected": chosen,
                            "default_validation_deg": combined[default][2],
                            "selected_validation_deg": combined[chosen][2],
                            "best_validation_deg": combined[best][2]})
    return selected, diagnostics


def reconstruct_transposed(measured, valid, keep, shape, rate):
    labels = track_sections(measured, valid)
    table = track_orientations(measured, labels)
    selected, diagnostics = select_gaps(measured, valid, labels, table, rate)
    out_lab = np.zeros(shape, dtype=np.int32)
    out_lab[keep] = labels
    out_q = np.zeros((*shape, 4))
    out_q[..., 0] = 1
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        candidates = dict(geometry_candidates(labels[i], labels[i + 1], hi - lo))
        slab = candidates[selected[i]]
        out_lab[lo:hi + 1] = slab
        out_q[lo + 1:hi] = table[slab[1:-1]]
    out_q[keep] = measured
    return out_q, out_lab, selected, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True,
                        choices=[*BOXES, TUTORIAL, FERRITE, "NIST_IN718"])
    parser.add_argument("--rate", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    q, valid, reference = load_reference(args.material)
    origin = ORIGINS.get(args.material, BOXES.get(args.material))
    path = Path(f"results/exp4/transposed_{args.material}_{args.rate}x.json")
    report = {"material": args.material, "rate": args.rate,
              "angular_margin_deg": MISMATCH_MARGIN, "missing_penalty_deg": MISSING_PENALTY_DEG,
              "protocol": "same-gap transposed-axis observed-line validation; no hidden truth in selection",
              "runs": []}
    offsets = ((0, 0), (0, 8), (8, 0), (-4, -4), (8, 8))
    for run in range(args.repeats):
        z, y, x = origin
        off = offsets[run]
        start = (z, y + off[0], x + off[1])
        box = tuple(slice(a, a + SIZE) for a in start)
        qt, mask, labt = q[box], valid[box], reference[box]
        keep = np.unique(np.r_[0, np.arange(run % args.rate, SIZE, args.rate), SIZE - 1])
        measured = qt[keep].copy()
        measured[~mask[keep]] = (1, 0, 0, 0)
        started = time.perf_counter()
        qr, lr, selected, diagnostics = reconstruct_transposed(
            measured, mask[keep], keep, mask.shape, args.rate)
        baseline = reconstruct(measured, mask[keep], keep, mask.shape)
        bt = mx.boundary_voxels(labt, mask)
        metrics = {"transposed": score(qr, lr, qt, labt, mask, keep, bt)}
        for name in ("nearest", "sdf", "surface"):
            metrics[name] = score(*baseline[name], qt, labt, mask, keep, bt)
        report["runs"].append({"origin_zyx": start, "keep": keep.tolist(),
                               "gap_selected": selected, "validation": diagnostics,
                               "seconds": time.perf_counter() - started, "metrics": metrics})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, run, selected,
              {k: round(v["hidden_deg"], 3) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()