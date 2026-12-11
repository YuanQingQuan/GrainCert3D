"""Self-supervised section reconstruction using only observed-slice validation.

The old slab selector minimizes an interface-area heuristic, which need not rank
orientation error correctly.  Here every candidate is ranked by hiding *other
observed* slices: for each interior observation, only its two neighbouring
observations are supplied to the same tracker/interpolator, and the candidate is
scored on the temporarily hidden observation.  The test slices never enter
tracking, model selection, or orientation estimation.

Candidates: five nonlinear signed-distance blends and centroid transport, each
with either a single mean orientation per track or depth-dependent symmetric
slerp between the two endpoint means.  One configuration is selected per window
and rate by summed validation error; a fixed 0.05 deg margin guards against
switching away from the default on negligible evidence.  The frozen protocol is
run unchanged on every material.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import crystal as cr
import metrics as mx
from advected import signed_section_distance
from exp4_observed import (BOXES, SIZE, TUTORIAL, FERRITE,
                           load_reference, score, reconstruct)
from observed import track_sections, track_orientations

SHIFTS = (0.0, -0.65, 0.65, -1.3, 1.3)
CONFIGS = [(kind, orient) for kind in ("fixed", "transport") for orient in ("global", "temporal")]
ORIGINS = {TUTORIAL: (0, 4, 4), FERRITE: (2, 4, 4), "NIST_IN718": (32, 32, 32)}
MARGIN_DEG = 0.05


def _means(q, lab, max_label):
    table = np.full((max_label + 1, 4), np.nan)
    for label in np.unique(lab):
        if label > 0:
            table[label] = cr.symmetric_mean(q[lab == label])
    return table


def _pad(table, size):
    if len(table) >= size:
        return table
    out = np.full((size, 4), np.nan)
    out[:len(table)] = table
    return out


def endpoint_tables(q0, q1, l0, l1):
    max_label = int(max(l0.max(), l1.max()))
    a, b = _means(q0, l0, max_label), _means(q1, l1, max_label)
    both = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    global_table = np.where(np.isfinite(a[:, :1]), a, b)
    # For linked tracks the global table is the slerp midpoint.  Unlinked tracks
    # simply retain their only observed endpoint orientation.
    global_table[both] = slerp_pair(a[both], b[both], 0.5)
    return a, b, global_table


def slerp_pair(a, b, t):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    variants = cr.quat_mul(b[:, None, :], cr.CUBIC_SYM_QUATS[None, :, :])
    dots = np.abs((variants * a[:, None, :]).sum(axis=-1))
    aligned = variants[np.arange(len(b)), dots.argmax(axis=1)]
    aligned[(aligned * a).sum(axis=1) < 0] *= -1
    dot = np.clip((aligned * a).sum(axis=1), -1, 1)
    theta = np.arccos(np.abs(dot))
    # The selected variant has nonnegative dot after symmetry alignment.
    theta = np.arccos(np.clip((aligned * a).sum(axis=1), -1, 1))
    out = np.empty_like(a)
    small = theta < 1e-7
    out[small] = a[small]
    st = np.sin(theta[~small])
    out[~small] = ((np.sin((1 - t) * theta[~small]) / st)[:, None] * a[~small] +
                   (np.sin(t * theta[~small]) / st)[:, None] * aligned[~small])
    out[~small] /= np.linalg.norm(out[~small], axis=1, keepdims=True)
    return out


def geometry_candidates(left, right, gap):
    labels = np.union1d(left, right)
    distances = [np.stack([signed_section_distance(section == label) for label in labels])
                 for section in (left, right)]
    for shift in SHIFTS:
        slab = [left]
        for depth in range(1, gap):
            t = depth / gap
            t = t / (t + (1 - t) * np.exp(-shift))
            slab.append(labels[((1 - t) * distances[0] + t * distances[1]).argmin(axis=0)])
        yield ("fixed", shift), np.stack([*slab, right])
    shifts = []
    for a, b in zip(left == labels[:, None, None], right == labels[:, None, None]):
        if a.any() and b.any():
            shifts.append(np.asarray(ndi.center_of_mass(b)) - ndi.center_of_mass(a))
        else:
            shifts.append(np.zeros(2))
    slab = [left]
    for depth in range(1, gap):
        t = depth / gap
        cost = np.empty((len(labels), *left.shape), dtype=np.float32)
        for j, label in enumerate(labels):
            aa = ndi.shift(distances[0][j], t * shifts[j], order=1, mode="nearest")
            bb = ndi.shift(distances[1][j], (t - 1) * shifts[j], order=1, mode="nearest")
            cost[j] = (1 - t) * aa + t * bb
        slab.append(labels[cost.argmin(axis=0)])
    yield ("transport", 0.0), np.stack([*slab, right])


def orient_slab(slab, tables, scheme):
    a, b, global_table = tables
    quat = np.zeros((*slab.shape, 4), dtype=np.float64)
    quat[..., 0] = 1
    for j, t in enumerate(np.linspace(0, 1, len(slab))):
        if scheme == "global":
            table = global_table
        else:
            table = global_table.copy()
            both = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
            if both.any():
                table[both] = slerp_pair(a[both], b[both], t)
        valid = slab[j] > 0
        quat[j][valid] = table[slab[j][valid]]
    return quat


def candidate_bank(q0, q1, valid0, valid1, all_measured=None, all_valid=None):
    if all_measured is None:
        measured = np.stack((q0, q1))
        valid = np.stack((valid0, valid1))
    else:
        measured, valid = all_measured, all_valid
    labels = track_sections(measured, valid)
    # With full training data, q0/q1 are the two sections bracketing the held-out
    # observation (adjacent in the reduced training sequence).
    k = int(np.argmin([np.mean(np.abs(q - q0)) for q in measured]))
    l0, l1 = labels[k], labels[k + 1]
    a, b, pair_global = endpoint_tables(q0, q1, l0, l1)
    global_table = track_orientations(measured, labels)
    a, b = _pad(a, len(global_table)), _pad(b, len(global_table))
    tables = (a, b, global_table)
    bank = {}
    for (kind, shift), slab in geometry_candidates(l0, l1, 2):
        for orient in ("global", "temporal"):
            quat = orient_slab(slab, tables, orient)
            bank[(kind, shift, orient)] = quat[1], slab[1]
    return bank


def validation(measured, valid):
    keys = [(k, s, o) for k, s in
            [("fixed", x) for x in SHIFTS] + [("transport", 0.0)]
            for o in ("global", "temporal")]
    errors = {key: {} for key in keys}
    for i in range(1, len(measured) - 1):
        train = np.array([j for j in range(len(measured)) if j != i])
        bank = candidate_bank(measured[i - 1], measured[i + 1], valid[i - 1], valid[i + 1],
                              measured[train], valid[train])
        for key, (quat, lab) in bank.items():
            support = valid[i] & (lab > 0)
            errors[key][i] = (float(cr.misorientation_angle(quat[support], measured[i][support]).mean())
                              if support.any() else 180.0)
    means = {key: float(np.mean(list(vals.values()))) for key, vals in errors.items()}
    # One orientation rule per window avoids selecting on only two local slices.
    orient = min(("global", "temporal"),
                 key=lambda o: min(v for k, v in means.items() if k[2] == o))
    gap_selected = []
    for gap in range(len(measured) - 1):
        nearby = [j for j in (gap, gap + 1) if 1 <= j < len(measured) - 1]
        local = {key: float(np.mean([errors[key][j] for j in nearby]))
                 for key in keys if key[2] == orient}
        default = ("fixed", 0.0, orient)
        best = min(local, key=local.get)
        gap_selected.append(best if local[default] - local[best] > MARGIN_DEG else default)
    return orient, gap_selected, means, errors


def reconstruct_selected(measured, valid, keep, shape, orient, gap_selected):
    labels = track_sections(measured, valid)
    global_table = track_orientations(measured, labels)
    out_lab = np.zeros(shape, dtype=np.int32)
    out_lab[keep] = labels
    out_q = np.zeros((*shape, 4))
    out_q[..., 0] = 1
    out_q[keep] = measured
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        kind, shift, _ = gap_selected[i]
        a, b, _ = endpoint_tables(measured[i], measured[i + 1], labels[i], labels[i + 1])
        tables = (_pad(a, len(global_table)), _pad(b, len(global_table)), global_table)
        candidates = dict(geometry_candidates(labels[i], labels[i + 1], hi - lo))
        slab = candidates[(kind, shift)]
        quat = orient_slab(slab, tables, orient)
        out_lab[lo:hi + 1] = slab
        out_q[lo + 1:hi] = quat[1:-1]
    return out_q, out_lab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True,
                        choices=[*BOXES, TUTORIAL, FERRITE, "NIST_IN718"])
    parser.add_argument("--rate", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    q, valid, reference = load_reference(args.material)
    origin = ORIGINS.get(args.material, BOXES.get(args.material))
    path = Path(f"results/exp4/selfsupervised_{args.material}_{args.rate}x.json")
    report = {"material": args.material, "rate": args.rate, "margin_deg": MARGIN_DEG,
              "protocol": "leave-one-observed-section-out; no hidden truth in selection", "runs": []}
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
        orient, gap_selected, val_mean, val_all = validation(measured, mask[keep])
        qr, lr = reconstruct_selected(measured, mask[keep], keep, mask.shape, orient, gap_selected)
        baseline = reconstruct(measured, mask[keep], keep, mask.shape)
        bt = mx.boundary_voxels(labt, mask)
        metrics = {"selfsupervised": score(qr, lr, qt, labt, mask, keep, bt)}
        for name in ("nearest", "sdf", "surface"):
            metrics[name] = score(*baseline[name], qt, labt, mask, keep, bt)
        report["runs"].append({"origin_zyx": start, "keep": keep.tolist(),
                               "orientation_rule": orient, "gap_selected": gap_selected,
                               "validation_mean_deg": {"|".join(map(str, k)): v for k, v in val_mean.items()},
                               "validation_per_section_deg": {"|".join(map(str, k)): v for k, v in val_all.items()},
                               "seconds": time.perf_counter() - started, "metrics": metrics})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, run, orient, gap_selected,
              {k: round(v["hidden_deg"], 3) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()