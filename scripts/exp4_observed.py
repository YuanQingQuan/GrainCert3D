"""Reconstruction with only measured slices available to every method."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr
import metrics as mx
from observed import track_orientations, track_sections
import recon as rc
from io_data import load_h5ebsd
from advected import signed_section_distance


BOXES = {"PureIron": (4, 52, 68), "E309L": (44, 4, 52)}
TUTORIAL = "SmallIN100"
FERRITE = "BeladiFerrite"
SIZE = 64
RAW_ORIGINS = {"PureIron": (0, 12, 22), "E309L": (0, 3, 7)}


def load_reference(material):
    """Use the raw indexed-point flag and MAD on individual measured slices."""
    if material in (TUTORIAL, FERRITE):
        filename = "SmallIN100_tutorial.npz" if material == TUTORIAL else "BeladiFerrite.npz"
        with np.load(Path("data/processed") / filename) as volume:
            return volume["quat"], volume["mask"], volume["lab"]
    with np.load(f"data/processed/{material}_full.npz") as volume:
        q = volume["quat"]
    with np.load(f"data/processed/{material}_full_seg.npz") as segmentation:
        labels = segmentation["lab"]
    raw = load_h5ebsd(f"data/raw/datasetA/{material}.h5ebsd")
    crop = tuple(slice(a, a + n) for a, n in zip(RAW_ORIGINS[material], labels.shape))
    mad = raw["mad"][crop]
    valid = raw["filled"][crop] & (raw["phase"][crop] == 2) & np.isfinite(mad) & (mad <= 2)
    return q, valid, labels


def slab_candidates(left, right, gap):
    labels = np.union1d(left, right)
    distance = []
    for section in (left, right):
        distance.append(np.stack([signed_section_distance(section == label) for label in labels]))
    for shift in (0.0, -0.65, 0.65, -1.3, 1.3):
        slab = [left]
        for depth in range(1, gap):
            t = depth / gap
            t = t / (t + (1 - t) * np.exp(-shift))
            slab.append(labels[((1 - t) * distance[0] + t * distance[1]).argmin(axis=0)])
        yield np.stack([*slab, right])


def slab_scores(slab, left, right):
    # Every endpoint mismatch requires at least one intervening label transition.
    steps = len(slab) - 1
    lower = left != right
    axial = np.count_nonzero(np.diff(slab, axis=0), axis=0)
    transverse = sum(np.count_nonzero(np.diff(slab, axis=axis)) for axis in (1, 2))
    endpoint_surface = sum(np.count_nonzero(np.diff(slab[[0, -1]], axis=axis))
                           for axis in (1, 2))
    surface = int(axial.sum()) + transverse - endpoint_surface
    excess = int((axial - lower).sum())
    # Trapezoid target for the unobserved in-plane interface count.
    target_residual = abs(transverse - endpoint_surface - (steps - 1) * endpoint_surface / 2)
    return surface, surface + excess + target_residual


def reconstruct(measured, valid, keep, shape):
    labels = track_sections(measured, valid)
    table = track_orientations(measured, labels)
    sparse = np.zeros(shape, dtype=np.int32)
    sparse[keep] = labels
    nearest, source = rc.nn_labels(sparse, keep)
    q_sparse = np.broadcast_to(table[0], (*shape, 4)).copy()
    q_sparse[keep] = measured
    nearest_mask = nearest > 0
    interpolated, _, _ = rc.slerp(q_sparse, sparse, nearest_mask, keep)
    outputs = {"nearest": (q_sparse[source], nearest), "slerp": (interpolated, nearest)}
    results = {method: sparse.copy() for method in ("sdf", "surface", "budget")}
    for z0, z1 in zip(keep[:-1], keep[1:]):
        if z1 - z0 < 2:
            continue
        candidates = list(slab_candidates(sparse[z0], sparse[z1], z1 - z0))
        scores = np.asarray([slab_scores(candidate, sparse[z0], sparse[z1])
                             for candidate in candidates])
        for method, i in zip(results, (0, scores[:, 0].argmin(), scores[:, 1].argmin())):
            results[method][z0 + 1:z1] = candidates[i][1:-1]
    for method, lab in results.items():
        quat = table[lab]
        quat[keep] = measured
        outputs[method] = quat, lab
    return outputs


def _mean(values):
    return float(values.mean()) if len(values) else None


def score(quat, lab, q_true, lab_true, mask, keep, bt):
    predicted = lab > 0
    common = mask & predicted
    hidden = np.ones(mask.shape, dtype=bool)
    hidden[keep] = False
    ang = cr.misorientation_angle(quat[common], q_true[common])
    errors = np.full(mask.shape, np.nan)
    errors[common] = ang
    br = mx.boundary_voxels(lab, predicted)
    structure = ndi.generate_binary_structure(3, 1)
    prec = _mean(ndi.binary_dilation(bt, structure)[br & hidden]) or 0
    rec = _mean(ndi.binary_dilation(br, structure)[bt & hidden]) or 0
    d = ndi.distance_transform_edt(~bt)
    return {
        "valid_coverage_hidden": _mean(predicted[mask & hidden]),
        "false_valid_rate_hidden": _mean(predicted[~mask & hidden]),
        "all_deg": _mean(ang),
        "hidden_deg": _mean(errors[common & hidden]),
        "known_deg": _mean(errors[common & ~hidden]),
        "hidden_boundary_deg": _mean(errors[common & hidden & bt]),
        "hidden_interior_deg": _mean(errors[common & hidden & ~bt]),
        "hidden_boundary_precision_1vox": prec,
        "hidden_boundary_recall_1vox": rec,
        "hidden_boundary_f1_1vox": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "hidden_boundary_distance_vox": _mean(d[br & hidden]),
        "sizes": mx.grain_scores(lab, lab_true, common),
        "c2_rmse": {axis: mx.c2_error(lab, lab_true, common, axis, 16) for axis in "xyz"},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*BOXES, TUTORIAL, FERRITE], required=True)
    parser.add_argument("--rates", default="2,4,8")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    q, valid, labels = load_reference(args.material)
    if args.material == FERRITE:
        start = (2, 4, 4)
    else:
        start = (0, 4, 4) if args.material == TUTORIAL else BOXES[args.material]
    path = Path(f"results/exp4/observed_{args.material}.json")
    report = {"material": args.material, "shape": [SIZE] * 3, "runs": []}
    for rate in map(int, args.rates.split(",")):
        for index in range(args.repeats):
            offset = ((0, 0), (0, 8), (8, 0), (-4, -4), (8, 8))[index]
            z, y, x = start
            origin = (z, y + offset[0], x + offset[1])
            box = tuple(slice(i, i + SIZE) for i in origin)
            q_true, mask, lab_true = q[box], valid[box], labels[box]
            keep = np.unique(np.r_[0, np.arange(index % rate, SIZE, rate), SIZE - 1])
            measured = q_true[keep].copy()
            measured[~mask[keep]] = (1, 0, 0, 0)
            started = time.perf_counter()
            models = reconstruct(measured, mask[keep], keep, mask.shape)
            elapsed = time.perf_counter() - started
            bt = mx.boundary_voxels(lab_true, mask)
            results = {method: score(q_rec, lab_rec, q_true, lab_true, mask, keep, bt)
                       for method, (q_rec, lab_rec) in models.items()}
            report["runs"].append({"rate": rate, "origin_zyx": origin, "keep": keep.tolist(),
                                   "reconstruction_seconds_all_methods": elapsed, "metrics": results})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print(args.material, rate, index,
                  {k: round(v["hidden_deg"], 3) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
