"""Test which measured-section evidence localizes grains missing from all three cuts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp5_bounded_sections import section_tracks
from exp5_directional_transport import shared_lattice_offsets
from exp5_rooted_partition import SPECIMENS
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS


OUTPUT = Path("results/exp5/unseen_grain_localization.json")


def pair_order(scores, target):
    """Count correctly ordered positive-negative pairs, giving ties half credit."""
    _, inverse = np.unique(scores, return_inverse=True)
    totals = np.bincount(inverse)
    positive = np.bincount(inverse[target], minlength=len(totals))
    negative = totals - positive
    correct = float(positive @ (np.cumsum(negative) - .5 * negative))
    possible = int(positive.sum()) * int(negative.sum())
    return correct, possible


def rank_scores(volume, unseen, hidden, depth):
    x, y, d = volume[hidden], unseen[hidden], depth[hidden]
    correct, possible = pair_order(x, y)
    within_correct = within_possible = 0
    for level in np.unique(d):
        in_bin = d == level
        good, total = pair_order(x[in_bin], y[in_bin])
        within_correct += good
        within_possible += total
    # Precision in an exactly one-tenth review budget, with fractional tie weighting.
    budget = max(1, len(x) // 10)
    cutoff = np.partition(x, -budget)[-budget]
    strict = x > cutoff
    tied = x == cutoff
    fraction = (budget - int(strict.sum())) / tied.sum()
    selected_positive = float(y[strict].sum() + fraction * y[tied].sum())
    return {"auc": correct / possible if possible else None,
            "within_depth_auc": within_correct / within_possible if within_possible else None,
            "top_decile_precision": selected_positive / budget,
            "top_decile_recall": selected_positive / y.sum() if y.any() else None}


def evaluate(q, valid, truth, positions):
    sections = [q.take(i, axis=a) for a, i in enumerate(positions)]
    masks = [valid.take(i, axis=a) for a, i in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    shape = valid.shape
    distances = [np.abs(g - p) for g, p in zip(np.ogrid[tuple(slice(n) for n in shape)], offsets)]
    depth = np.minimum(np.minimum(distances[0], distances[1]), distances[2])
    seen = np.zeros(shape, dtype=bool)
    for a, i in enumerate(offsets):
        np.moveaxis(seen, a, 0)[i] |= masks[a]
    pair_separation = np.zeros(shape)
    pair_weight = pair_separation.copy()
    for a, b in ((0, 1), (0, 2), (1, 2)):
        first, second = np.expand_dims(tracks[a], a), np.expand_dims(tracks[b], b)
        usable = (first > 0) & (second > 0)
        weight = usable / (1 + distances[a] + distances[b])
        pair_separation += weight * (first != second)
        pair_weight += weight
    conflict = np.divide(pair_separation, pair_weight, out=np.zeros(shape), where=pair_weight > 0)
    available = np.broadcast_arrays(*[np.expand_dims(track > 0, a) for a, track in enumerate(tracks)])
    pair_supported = np.count_nonzero(np.stack(available), axis=0) >= 2
    measured = geometry_exposure(shape, positions)
    hidden = valid & (truth > 0) & ~measured & ~geometry_exposure(shape, offsets) & pair_supported
    seen_ids = np.unique(truth[valid & measured & (truth > 0)])
    unseen = ~np.isin(truth, seen_ids)
    room = np.log1p(distances[0]) + np.log1p(distances[1]) + np.log1p(distances[2])
    return {"positions": positions, "estimated": offsets, "registration": registration,
            "hidden_common": int(hidden.sum()), "unseen_fraction": float(unseen[hidden].mean()),
            "rankings": {name: rank_scores(x, unseen, hidden, depth) for name, x in (
                ("depth", depth), ("indexed_clearance", distance_transform_edt(~seen)),
                ("three_plane_clearance", room), ("projected_grain_disagreement", conflict))}}


def main():
    result = {"windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        window = {"name": name, "origin": origin, "rows": []}
        result["windows"].append(window)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            window["rows"].append(row)
            print(name, positions, round(row["unseen_fraction"], 4),
                  {k: round(v["auc"], 4) if v["auc"] is not None else None
                   for k, v in row["rankings"].items()}, flush=True)
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
