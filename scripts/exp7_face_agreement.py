"""Test whether agreement identifies strict grain interfaces at matched prediction count."""
from __future__ import annotations

import argparse
from itertools import islice
import json

import numpy as np

from exp4_external import sha256
from exp4_linked_sections import reconstruct
from exp4_observed import cr
from exp7_cap_selection import PRIMARY, ROOT, score_path
from exp7_endpoint_paths import cases
from exp7_ia_interior import verify_code


BASELINE = "linked_centroid"
VOTERS = ("linked_centroid", "bounded_flow", "centroid_local_q")


def counts(ref, pred):
    return {"predicted": int(pred.sum()), "true": int(ref.sum()), "exact": int((pred & ref).sum())}


def summarize(c):
    p, r, t = c["predicted"], c["true"], c["exact"]
    return {**c, "precision": t / p if p else None, "recall": t / r if r else None,
            "f1": 2 * t / (p + r) if p + r else None}


def rank_baseline(predicted, margins, depths, number):
    out = np.zeros_like(predicted)
    options = np.flatnonzero(predicted)
    order = np.lexsort((options, depths[options], -margins[options]))
    out[options[order[:number]]] = True
    return out


def match_by_direction_and_depth(predicted, agreed, margins, depths, directions):
    selected = np.zeros_like(predicted)
    for direction in np.unique(directions[predicted]):
        on_direction = directions == direction
        for depth in np.unique(depths[agreed & on_direction]):
            stratum = on_direction & (depths == depth)
            size = int(np.count_nonzero(agreed & stratum))
            selected |= rank_baseline(predicted & stratum, margins, depths, size)
    return selected


def evaluate(q, valid, ref, keep):
    obs = q[keep].copy()
    obs[~valid[keep]] = (1, 0, 0, 0)
    variants = reconstruct(obs, valid[keep], keep, valid.shape)
    common = valid & (ref > 0)
    hidden = np.ones_like(common)
    hidden[keep] = False
    for k in VOTERS:
        common &= variants[k][1] > 0
    distance = np.min(abs(np.arange(len(q))[:, None] - keep), axis=1)
    depth = np.broadcast_to(distance[:, None, None], common.shape)
    truth, predicted, votes, margin, offset, direction = [], [], [], [], [], []
    reference_q, _, _ = variants[BASELINE]
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        binary = np.stack([(variants[k][1][a][use] != variants[k][1][b][use]) for k in VOTERS])
        truth.append(ref[a][use] != ref[b][use])
        predicted.append(binary[0])
        votes.append(binary.sum(axis=0))
        candidates = use.copy()
        candidates[use] = binary[0]
        angle = np.zeros(binary.shape[1], dtype=np.float32)
        angle[binary[0]] = cr.misorientation_angle(reference_q[a][candidates], reference_q[b][candidates])
        margin.append(angle)
        offset.append(np.maximum(depth[a], depth[b])[use])
        direction.append(np.full(binary.shape[1], axis, dtype=np.int8))
    truth, predicted, votes, margin, offset, direction = (
        np.concatenate(group) for group in (truth, predicted, votes, margin, offset, direction)
    )
    metrics = {"entire_centroid_boundary_prediction": summarize(counts(truth, predicted))}
    for min_votes in (2, 3):
        # Subset the same centroid prediction; do not give consensus extra proposals.
        agreed = predicted & (votes >= min_votes)
        matched = rank_baseline(predicted, margin, offset, int(agreed.sum()))
        stratified = match_by_direction_and_depth(predicted, agreed, margin, offset, direction)
        metrics[f"at_least_{min_votes}_votes"] = summarize(counts(truth, agreed))
        metrics[f"angle_margin_at_{min_votes}_matched_count"] = summarize(counts(truth, matched))
        metrics[f"angle_margin_at_{min_votes}_matched_direction_depth"] = summarize(counts(truth, stratified))
    return {"compared_hidden_faces": int(len(truth)), "metrics": metrics}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--specimen", choices=PRIMARY, required=True)
    cli.add_argument("--window-index", type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    source = score_path(args.specimen)
    rows = json.loads(source.read_text(encoding="utf-8"))
    keep = verify_code()
    window = next(islice(cases(args.specimen, rows), args.window_index, None), None)
    if window is None:
        cli.error("the frozen specimen catalogue does not contain the selected window")
    origin, arrays = window
    result = {"specimen": args.specimen, "origin_zyx": origin, "window_source_sha256": sha256(source),
              **evaluate(*arrays, keep)}
    suffix = "_window2" if args.window_index else ""
    path = ROOT / f"face_agreement_{args.specimen}{suffix}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(args.specimen, result["metrics"], flush=True)


if __name__ == "__main__":
    main()
