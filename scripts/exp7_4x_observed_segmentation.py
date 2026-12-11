"""Audit orientation-only 2D segmentations on real held-plane references."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp7_4x_beladi_observed_identity import best_remapping_count
from exp7_frozen_4x_grain_geometry import archives, components
from grains import axis_misorientation, merge_small_grains
from observed import _section_labels


OUTPUT = Path("results/exp4/frozen_4x_observed_segmentation.json")
NAMES = ("edge5", "edge3", "barrier5", "barrier5_min8", "edge5_min8", "size_gated3")


def barrier_labels(section, mask, fallback):
    """Separate uncontested orientation interiors, then assign boundary pixels."""
    y = axis_misorientation(section[None], mask[None], axis=1)[0] > 5.0
    x = axis_misorientation(section[None], mask[None], axis=2)[0] > 5.0
    boundary = ~mask
    boundary[:-1] |= y
    boundary[1:] |= y
    boundary[:, :-1] |= x
    boundary[:, 1:] |= x
    core = ~boundary
    if not core.any():
        return fallback.copy()
    components, n = ndi.label(core)
    nearest = ndi.distance_transform_edt(boundary, return_distances=False, return_indices=True)
    labels = components[tuple(nearest)]
    # Never import seeds across an unindexed hole or between disconnected mask islands.
    islands, _ = ndi.label(mask)
    import_from_other_island = islands != islands[tuple(nearest)]
    labels[import_from_other_island] = n + fallback[import_from_other_island]
    labels[~mask] = 0
    return labels


def segmentations(section, mask):
    edge = _section_labels(section, mask, 5.)
    tight = _section_labels(section, mask, 3.)
    barrier = barrier_labels(section, mask, edge)
    compact = merge_small_grains(barrier[None], mask[None], 8)[0]
    compact_edge = merge_small_grains(edge[None], mask[None], 8)[0]
    return dict(zip(NAMES, (edge, tight, barrier, compact, compact_edge, size_gated_split(edge, tight))))


def size_gated_split(parent, child):
    """Keep a lower-angle split only when it produces two substantial new domains."""
    sizes = np.bincount(child.ravel())
    result = parent.copy()
    offset = int(parent.max())
    for grain, box in enumerate(ndi.find_objects(parent), start=1):
        if box is None:
            continue
        inside = parent[box] == grain
        local = child[box]
        seeds = inside & (sizes[local] >= 8)
        if len(np.unique(local[seeds])) < 2:
            continue
        # Each predicted identity must still be a connected in-plane component.
        nearest = ndi.distance_transform_edt(~seeds, return_distances=False, return_indices=True)
        labels = local[tuple(nearest)]
        result[box][inside] = offset + labels[inside]
    return components(result, connectivity=1)


def score(labels, reference, use):
    a, ai = np.unique(labels[use], return_inverse=True)
    b, bi = np.unique(reference[use], return_inverse=True)
    n = int(use.sum())
    if not n:
        return dict.fromkeys(("voxels", "one_to_one_error", "merge_error", "split_error",
                              "true_faces", "predicted_faces", "matched_faces"), 0)
    counts = np.bincount(ai * len(b) + bi, minlength=len(a) * len(b)).reshape(len(a), len(b))
    face = np.zeros(3, dtype=int)
    for p, q, r, s, valid in ((labels[:-1], labels[1:], reference[:-1], reference[1:], use[:-1] & use[1:]),
                               (labels[:, :-1], labels[:, 1:], reference[:, :-1], reference[:, 1:], use[:, :-1] & use[:, 1:])):
        pred, target = (p != q) & valid, (r != s) & valid
        face += (target.sum(), pred.sum(), (pred & target).sum())
    return {"voxels": n,
            "one_to_one_error": n - best_remapping_count(labels[use], reference[use]),
            "merge_error": int(n - counts.max(axis=1).sum()),
            "split_error": int(n - counts.max(axis=0).sum()),
            **dict(zip(("true_faces", "predicted_faces", "matched_faces"), map(int, face)))}


def main():
    rows = []
    with threadpool_limits(limits=2):
        for specimen, _, record, (q, valid, reference), _ in archives():
            scores = []
            for z in record["keep"]:
                use = valid[z] & (reference[z] > 0)
                candidates = segmentations(q[z], valid[z])
                scores.append({name: score(lab, reference[z], use) for name, lab in candidates.items()})
            sums = {name: {key: sum(s[name][key] for s in scores) for key in scores[0][name]} for name in NAMES}
            rows.append({"specimen": specimen, "origin_zyx": record["origin_zyx"], "metrics": sums})
    assert len(rows) == 51
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
