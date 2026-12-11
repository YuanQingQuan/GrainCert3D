"""Test face agreement across overlapping two-section reconstructions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from grains import segment_grains


OUTPUT = Path("results/exp5/two_section_face_agreement.json")


def estimate(sections, masks, offsets, omit=None, *, axis_scale=(1, 1, 1)):
    selected = [m if a != omit else np.zeros_like(m) for a, m in enumerate(masks)]
    tracks, _ = section_tracks(sections, selected, offsets)
    nearest = nearest_planes(sections, selected, offsets, axis_scale)
    base, support, prior = transported_planes(sections, selected, offsets, nearest, tracks,
                                              axis_scale, return_tracks=True)
    measurements = np.zeros(support.shape, bool)
    for a, p in enumerate(offsets):
        if a != omit:
            np.moveaxis(measurements, a, 0)[p] = True
    patches, _ = fit_patches(sections, tracks, offsets)
    q, _ = correct(base, prior, measurements, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    labels, _ = segment_grains(q, support, threshold=5., min_voxels=16)
    return q, labels


def stratum_ranking(feasible, target, key, primary, secondary):
    """Select the target count independently in each direction/depth/source stratum."""
    limits = np.bincount(key[target], minlength=int(key.max(initial=-1)) + 1)
    options = np.flatnonzero(feasible)
    if not len(options):
        assert not target.any()
        return np.zeros_like(feasible)
    order = np.lexsort((options, -secondary[options], -primary[options], key[options]))
    ranked = options[order]
    strata = key[ranked]
    start = np.r_[True, strata[1:] != strata[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(ranked)), 0))
    keep = np.arange(len(ranked)) - first < limits[strata]
    result = np.zeros_like(feasible)
    result[ranked[keep]] = True
    np.testing.assert_array_equal(np.bincount(key[result], minlength=len(limits)), limits)
    return result


def score(reference, prediction):
    real = int(reference.sum())
    pred = int(prediction.sum())
    hit = int((reference & prediction).sum())
    return {"truth": real, "predicted": pred, "hit": hit,
            "precision": hit / pred if pred else None, "recall": hit / real if real else None,
            "f1": 2 * hit / (real + pred) if real + pred else None}


def faces(q, labels, pairs, truth, common, hidden, distances, source):
    fields = []
    for a in range(3):
        left = [slice(None)] * 3
        right = left.copy()
        left[a], right[a] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        use = common[left] & common[right] & (hidden[left] | hidden[right])
        p = labels[left][use] != labels[right][use]
        r = truth[left][use] != truth[right][use]
        pair_face = np.stack([field[left][use] != field[right][use] for field in pairs], axis=1)
        votes = pair_face.sum(axis=1)
        x, y = source[left][use], source[right][use]
        single = x == y
        independent = pair_face[np.arange(len(x)), x] & single
        d = np.maximum(distances[left][use], distances[right][use])
        margin = np.zeros(len(x), dtype=np.float32)
        evaluate = use.copy()
        evaluate[use] = p | (votes > 0)
        margin[p | (votes > 0)] = cr.misorientation_angle(q[left][evaluate], q[right][evaluate])
        key = (a * (max(labels.shape) + 1) + d) * 2 + ~single
        fields.append((p, r, votes, independent, margin, key))
    return [np.concatenate(group) for group in zip(*fields)]


def evaluate(q, valid, reference, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, reg = shared_lattice_offsets(sections, masks)
    base, labels = estimate(sections, masks, offsets)
    pair_labels = [estimate(sections, masks, offsets, omit=a)[1] for a in range(3)]
    hidden = ~(geometry_exposure(valid.shape, positions) | geometry_exposure(valid.shape, offsets))
    common = valid & (reference > 0) & (labels > 0)
    for lab in pair_labels:
        common &= lab > 0
    depth = [np.abs(g - p) for g, p in zip(np.ogrid[tuple(slice(n) for n in valid.shape)], offsets)]
    nearest_depth = np.minimum(np.minimum(depth[0], depth[1]), depth[2])
    source = np.argmin(np.stack([np.where(np.expand_dims(mask, a), depth[a], np.inf)
                                 for a, mask in enumerate(masks)]), axis=0)
    baseline, truth, votes, independent, margins, key = faces(
        base, labels, pair_labels, reference, common, hidden, nearest_depth, source
    )
    confidence = {"at_least_two": baseline & (votes >= 2), "three": baseline & (votes == 3),
                  "omits_origin_plane": baseline & independent}
    result = {"baseline": score(truth, baseline)}
    for name, choice in confidence.items():
        match = stratum_ranking(baseline, choice, key, margins, votes * 0)
        result[name] = score(truth, choice)
        result[name + "_matched_angle"] = score(truth, match)
    union = baseline | (votes > 0)
    selection = stratum_ranking(union, baseline, key, votes, baseline.astype(np.int8))
    result["fixed_budget_vote_union"] = score(truth, selection)
    result["fixed_budget_vote_union_replaced"] = int((selection & ~baseline).sum())
    return {"positions": positions, "offsets": offsets, "registration": reg,
            "common_hidden_voxels": int((common & hidden).sum()),
            "compared_hidden_faces": len(truth), "metrics": result}


def main():
    result = {"windows": []}
    for name, origin, arrays in cases():
        window = {"specimen": name, "origin": origin, "rows": [],
                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(window)
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            window["rows"].append(row)
            print(name, positions, {k: v["hit"] for k, v in row["metrics"].items() if isinstance(v, dict)},
                  flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
