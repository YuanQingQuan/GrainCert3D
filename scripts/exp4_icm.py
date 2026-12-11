"""Three-dimensional interface-coupled reconstruction with observed-line selection.

A surface-selected SDF slab initializes a discrete Potts optimization.  Hidden
voxels choose among their four best SDF labels, minimizing distance unary cost
plus lambda times the number of unlike 6-neighbours.  Lambda is selected per gap
only by same-spacing fake missing lines in the two observed endpoint sections.
The unmodified surface slab remains a candidate and wins unless observed-line
validation improves by more than 0.001 label mismatches per voxel.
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
import metrics as mx
from advected import signed_section_distance
from exp4_observed import (BOXES, SIZE, TUTORIAL, FERRITE, load_reference, score,
                           reconstruct, slab_candidates, slab_scores)
from exp4_transposed import ORIGINS
from observed import track_sections, track_orientations

LAMBDAS = (0.1, 0.25, 0.5, 1.0, 2.0)
TOP_K = 4
ITERATIONS = 8
MARGIN = 0.001


def unary_candidates(left, right, gap, top_k=TOP_K):
    labels = np.union1d(left, right)
    distances = [np.stack([signed_section_distance(section == label) for label in labels])
                 for section in (left, right)]
    k = min(top_k, len(labels))
    all_labels, all_cost = [], []
    for depth in range(1, gap):
        t = depth / gap
        cost = (1 - t) * distances[0] + t * distances[1]
        idx = np.argpartition(cost, k - 1, axis=0)[:k]
        all_labels.append(labels[idx])
        all_cost.append(np.take_along_axis(cost, idx, axis=0))
    # depth, y, x, k is convenient for neighbour operations.
    return (np.moveaxis(np.stack(all_labels), 1, -1),
            np.moveaxis(np.stack(all_cost), 1, -1))


def surface_initial(left, right, gap):
    candidates = list(slab_candidates(left, right, gap))
    values = np.asarray([slab_scores(c, left, right)[0] for c in candidates])
    return candidates[values.argmin()]


def icm_slab(left, right, gap, lam, initial=None, iterations=ITERATIONS):
    candidates, unary = unary_candidates(left, right, gap)
    current = surface_initial(left, right, gap) if initial is None else initial.copy()
    yy, xx = np.indices(left.shape)
    parity = (yy + xx)[None] + np.arange(1, gap)[:, None, None]
    for _ in range(iterations):
        for turn in (0, 1):
            cost = np.repeat(unary.copy(), 1, axis=3)
            cand = candidates
            # Axial neighbours include the fixed observed endpoints.
            cost += lam * (cand != current[:-2][..., None])
            cost += lam * (cand != current[2:][..., None])
            # In-plane array boundaries contribute no neighbour term.
            cost[:, 1:] += lam * (cand[:, 1:] != current[1:-1, :-1][..., None])
            cost[:, :-1] += lam * (cand[:, :-1] != current[1:-1, 1:][..., None])
            cost[:, :, 1:] += lam * (cand[:, :, 1:] != current[1:-1, :, :-1][..., None])
            cost[:, :, :-1] += lam * (cand[:, :, :-1] != current[1:-1, :, 1:][..., None])
            best = cost.argmin(axis=-1)
            proposal = np.take_along_axis(cand, best[..., None], axis=-1)[..., 0]
            update = parity % 2 == turn
            current[1:-1][update] = proposal[update]
    return current


def _score_slab(slab, true, valid):
    pred = slab[1:-1]
    support = valid
    err = ((pred != true) & support).sum() + ((pred > 0) & ~support).sum()
    count = support.sum() + ((pred > 0) & ~support).sum()
    return int(err), int(count)


def section_scores(lab, valid, rate):
    keys = (None, *LAMBDAS)
    scores = {key: [0, 0] for key in keys}
    for axis in (0, 1):
        view = np.moveaxis(lab, axis, 0)
        vview = np.moveaxis(valid, axis, 0)
        keep = np.unique(np.r_[0, np.arange(0, len(view), rate), len(view) - 1])
        for lo, hi in zip(keep[:-1], keep[1:]):
            if hi - lo < 2:
                continue
            left, right = view[lo][None], view[hi][None]
            true = view[lo + 1:hi][:, None]
            true_valid = vview[lo + 1:hi][:, None]
            initial = surface_initial(left, right, hi - lo)
            for key in keys:
                slab = initial if key is None else icm_slab(left, right, hi - lo, key, initial)
                err, count = _score_slab(slab, true, true_valid)
                scores[key][0] += err
                scores[key][1] += count
    return scores


def select_lambdas(labels, valid, rate):
    per_section = [section_scores(lab, mask, rate) for lab, mask in zip(labels, valid)]
    selected, diagnostics = [], []
    for i in range(len(labels) - 1):
        values = {}
        for key in (None, *LAMBDAS):
            err = per_section[i][key][0] + per_section[i + 1][key][0]
            count = per_section[i][key][1] + per_section[i + 1][key][1]
            values[key] = (err, count, err / count if count else 1)
        best = min(values, key=lambda key: values[key][2])
        chosen = best if values[None][2] - values[best][2] > MARGIN else None
        selected.append(chosen)
        diagnostics.append({"gap": i, "selected_lambda": chosen,
                            "surface_mismatch": values[None][2],
                            "selected_mismatch": values[chosen][2]})
    return selected, diagnostics


def reconstruct_icm(measured, valid, keep, shape, rate):
    labels = track_sections(measured, valid)
    table = track_orientations(measured, labels)
    selected, diagnostics = select_lambdas(labels, valid, rate)
    out_lab = np.zeros(shape, dtype=np.int32)
    out_lab[keep] = labels
    out_q = np.zeros((*shape, 4))
    out_q[..., 0] = 1
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        initial = surface_initial(labels[i], labels[i + 1], hi - lo)
        slab = initial if selected[i] is None else icm_slab(
            labels[i], labels[i + 1], hi - lo, selected[i], initial)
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
    path = Path(f"results/exp4/icm_{args.material}_{args.rate}x.json")
    report = {"material": args.material, "rate": args.rate, "lambdas": LAMBDAS,
              "iterations": ITERATIONS, "top_k": TOP_K, "margin": MARGIN,
              "protocol": "3D SDF-Potts ICM selected only by same-gap observed transposed lines",
              "runs": []}
    offsets = ((0, 0), (0, 8), (8, 0), (-4, -4), (8, 8))
    for run in range(args.repeats):
        z, y0, x0 = origin
        off = offsets[run]
        start = (z, y0 + off[0], x0 + off[1])
        box = tuple(slice(a, a + SIZE) for a in start)
        qt, mask, labt = q[box], valid[box], reference[box]
        keep = np.unique(np.r_[0, np.arange(run % args.rate, SIZE, args.rate), SIZE - 1])
        measured = qt[keep].copy()
        measured[~mask[keep]] = (1, 0, 0, 0)
        started = time.perf_counter()
        qr, lr, selected, diagnostics = reconstruct_icm(measured, mask[keep], keep, mask.shape, args.rate)
        baseline = reconstruct(measured, mask[keep], keep, mask.shape)
        bt = mx.boundary_voxels(labt, mask)
        metrics = {"icm": score(qr, lr, qt, labt, mask, keep, bt)}
        for name in ("nearest", "sdf", "surface"):
            metrics[name] = score(*baseline[name], qt, labt, mask, keep, bt)
        report["runs"].append({"origin_zyx": start, "keep": keep.tolist(),
                               "selected_lambdas": selected, "validation": diagnostics,
                               "seconds": time.perf_counter() - started, "metrics": metrics})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, run, selected,
              {k: round(v["hidden_deg"], 3) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()