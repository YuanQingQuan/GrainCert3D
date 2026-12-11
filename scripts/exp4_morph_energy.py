"""Learn a morphological assignment energy from observed sections only.

The six fixed slab candidates impose one geometry on a whole gap.  This script
instead trains a conditional-logit ranker over per-voxel grain candidates.  Its
training examples are same-spacing fake missing lines along x/y inside measured
sections.  Distances, endpoint presence, area evolution and centroid transport
are learned jointly; no hidden z slice enters features, labels or fitting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import metrics as mx
from advected import signed_section_distance
from exp4_observed import (BOXES, SIZE, TUTORIAL, FERRITE, load_reference,
                           score, reconstruct)
from exp4_transposed import ORIGINS
from observed import track_sections, track_orientations

TOP_K = 4
MAX_TRAIN = 50000
REGULARIZATION = 0.01
FEATURE_NAMES = ["blend_distance", "left_distance", "right_distance",
                 "transport_centroid_distance", "log_interpolated_area",
                 "left_presence_weighted", "right_presence_weighted",
                 "present_at_both", "present_only_left", "present_only_right",
                 "area_change_by_depth", "transport_distance_by_depth"]


def candidate_features(left, right, gap, top_k=TOP_K):
    """Return hidden-depth candidate labels and per-candidate shape features."""
    labels = np.union1d(left, right)
    distances = []
    areas, centers, present = [], [], []
    for section in (left, right):
        masks = section == labels[:, None, None]
        distances.append(np.stack([signed_section_distance(m) for m in masks]))
        areas.append(masks.sum(axis=(1, 2)).astype(float))
        present.append(masks.any(axis=(1, 2)))
        section_centers = []
        for m in masks:
            section_centers.append(ndi.center_of_mass(m) if m.any() else (np.nan, np.nan))
        centers.append(np.asarray(section_centers))
    # Missing centroids are replaced by the other endpoint or the section center.
    fallback = np.asarray(left.shape) / 2
    for side in (0, 1):
        bad = ~np.isfinite(centers[side]).all(axis=1)
        other = centers[1 - side]
        centers[side][bad] = np.where(np.isfinite(other[bad]).all(axis=1, keepdims=True),
                                      other[bad], fallback)
    k = min(top_k, len(labels))
    out_labels, out_features = [], []
    yy, xx = np.indices(left.shape)
    for depth in range(1, gap):
        t = depth / gap
        da, db = distances[0], distances[1]
        blend = (1 - t) * da + t * db
        idx = np.argpartition(blend, k - 1, axis=0)[:k]
        unordered = np.take_along_axis(blend, idx, axis=0)
        order = np.argsort(unordered, axis=0)
        idx = np.take_along_axis(idx, order, axis=0)
        blend = np.take_along_axis(blend, idx, axis=0)
        da = np.take_along_axis(da, idx, axis=0)
        db = np.take_along_axis(db, idx, axis=0)
        pa, pb = present[0][idx], present[1][idx]
        aa, ab = areas[0][idx], areas[1][idx]
        ca, cb = centers[0][idx], centers[1][idx]
        center = (1 - t) * ca + t * cb
        centroid_distance = np.sqrt((center[..., 0] - yy) ** 2 +
                                    (center[..., 1] - xx) ** 2)
        log_area = (1 - t) * np.log1p(aa) + t * np.log1p(ab)
        area_change = (np.log1p(ab) - np.log1p(aa)) * (t - 0.5)
        features = np.stack((blend / 10, da / 10, db / 10,
                             centroid_distance / 10, log_area / 5,
                             pa * (1 - t), pb * t, pa & pb,
                             pa & ~pb, ~pa & pb, area_change / 5,
                             centroid_distance * (t - 0.5) / 10), axis=-1)
        out_labels.append(labels[idx])
        out_features.append(features.astype(np.float64))
    return np.stack(out_labels), np.stack(out_features)


def _training_examples(measured, valid, labels, rate, seed=20261128):
    rng = np.random.default_rng(seed)
    xs, ys, masks = [], [], []
    used, covered = 0, 0
    for section, mask, lab in zip(measured, valid, labels):
        for axis in (0, 1):
            view = np.moveaxis(lab, axis, 0)
            vview = np.moveaxis(mask, axis, 0)
            n = len(view)
            keep = np.unique(np.r_[0, np.arange(0, n, rate), n - 1])
            for lo, hi in zip(keep[:-1], keep[1:]):
                if hi - lo < 2:
                    continue
                cand, feat = candidate_features(view[lo][None], view[hi][None], hi - lo)
                cand = np.moveaxis(cand, 1, -1)
                feat = np.moveaxis(feat, 1, -2)
                true = view[lo + 1:hi][:, None, :]
                true_valid = vview[lo + 1:hi][:, None, :]
                # Candidate arrays: depth, one line, position, k.
                match = cand == true[..., None]
                has_true = match.any(axis=-1) & true_valid
                y = match.argmax(axis=-1)
                valid_rows = np.flatnonzero(has_true.ravel())
                used += int(true_valid.sum())
                covered += int(has_true.sum())
                if not len(valid_rows):
                    continue
                rows = feat.reshape(-1, feat.shape[-2], feat.shape[-1])[valid_rows]
                k = rows.shape[1]
                padded = np.zeros((len(rows), TOP_K, feat.shape[-1]))
                padded[:, :k] = rows
                row_mask = np.zeros((len(rows), TOP_K), dtype=bool)
                row_mask[:, :k] = True
                xs.append(padded)
                ys.append(y.ravel()[valid_rows])
                masks.append(row_mask)
    if not xs:
        raise RuntimeError("No observed transposed training examples")
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    m = np.concatenate(masks)
    if len(x) > MAX_TRAIN:
        take = rng.choice(len(x), MAX_TRAIN, replace=False)
        x, y, m = x[take], y[take], m[take]
    return x, y, m, {"eligible_observed_voxels": used,
                     "candidate_coverage": covered / used if used else None,
                     "training_examples_before_subsample": int(sum(map(len, xs)))}


def fit_conditional_logit(x, y, mask):
    mean = x[mask].mean(axis=0)
    scale = x[mask].std(axis=0)
    scale[scale < 1e-6] = 1
    z = (x - mean) / scale
    n = len(z)
    rows = np.arange(n)

    def objective(w):
        scores = np.einsum("nkf,f->nk", z, w)
        scores[~mask] = -np.inf
        normalizer = logsumexp(scores, axis=1)
        loss = np.mean(normalizer - scores[rows, y]) + 0.5 * REGULARIZATION * np.dot(w, w)
        prob = np.exp(scores - normalizer[:, None])
        prob[rows, y] -= 1
        prob[~mask] = 0
        grad = np.einsum("nk,nkf->f", prob, z) / n + REGULARIZATION * w
        return loss, grad

    result = minimize(objective, np.zeros(x.shape[-1]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-10})
    return result.x, mean, scale, {"success": bool(result.success),
                                  "message": str(result.message), "iterations": int(result.nit),
                                  "loss": float(result.fun)}


def reconstruct_energy(measured, valid, keep, shape, rate):
    labels = track_sections(measured, valid)
    table = track_orientations(measured, labels)
    x, y, m, diagnostics = _training_examples(measured, valid, labels, rate)
    weights, mean, scale, optimization = fit_conditional_logit(x, y, m)
    out_lab = np.zeros(shape, dtype=np.int32)
    out_lab[keep] = labels
    out_q = np.zeros((*shape, 4))
    out_q[..., 0] = 1
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        cand, feat = candidate_features(labels[i], labels[i + 1], hi - lo)
        cand = np.moveaxis(cand, 1, -1)
        feat = np.moveaxis(feat, 1, -2)
        scores = np.einsum("dhwkf,f->dhwk", (feat - mean) / scale, weights)
        best = scores.argmax(axis=-1)
        slab = np.take_along_axis(cand, best[..., None], axis=-1)[..., 0]
        out_lab[lo + 1:hi] = slab
        out_q[lo + 1:hi] = table[slab]
    out_q[keep] = measured
    return out_q, out_lab, weights, diagnostics, optimization


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True,
                        choices=[*BOXES, TUTORIAL, FERRITE, "NIST_IN718"])
    parser.add_argument("--rate", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    q, valid, reference = load_reference(args.material)
    origin = ORIGINS.get(args.material, BOXES.get(args.material))
    path = Path(f"results/exp4/morph_energy_{args.material}_{args.rate}x.json")
    report = {"material": args.material, "rate": args.rate, "top_k": TOP_K,
              "regularization": REGULARIZATION, "feature_names": FEATURE_NAMES,
              "protocol": "conditional-logit morphology trained only on same-gap transposed observed lines",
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
        qr, lr, weights, diagnostics, optimization = reconstruct_energy(
            measured, mask[keep], keep, mask.shape, args.rate)
        baseline = reconstruct(measured, mask[keep], keep, mask.shape)
        bt = mx.boundary_voxels(labt, mask)
        metrics = {"morph_energy": score(qr, lr, qt, labt, mask, keep, bt)}
        for name in ("nearest", "sdf", "surface"):
            metrics[name] = score(*baseline[name], qt, labt, mask, keep, bt)
        report["runs"].append({"origin_zyx": start, "keep": keep.tolist(),
                               "weights": dict(zip(FEATURE_NAMES, weights)),
                               "training": diagnostics, "optimization": optimization,
                               "seconds": time.perf_counter() - started, "metrics": metrics})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, run, diagnostics, optimization,
              {k: round(v["hidden_deg"], 3) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()