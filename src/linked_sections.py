"""Interpolate linked grain shapes while bounding the evidence from a missing section."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from advected import signed_section_distance
from section_flow import cubic_features, reliable_flow


def finite_unmatched_distances(inside, gap):
    """Cap the observed distance and impute a finite distance on the absent side."""
    present = np.clip(signed_section_distance(inside), -gap, gap)
    return present, np.full_like(present, gap)


def linked_sections(measured, sections, keep, shape, *, local_transport=False):
    """Keep signed distances for linked tracks and cap only one-ended tracks."""
    labels = np.zeros(shape, dtype=sections.dtype)
    labels[keep] = sections
    grid = np.indices(shape[1:], dtype=np.float32)
    features = cubic_features(measured) if local_transport else None
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        left, right = sections[i:i + 2]
        hidden = labels[lo + 1:hi]
        costs = np.full(hidden.shape, np.inf)
        flows = (reliable_flow(features[i], features[i + 1], left > 0, right > 0, gap, grid)
                 if local_transport else None)
        fractions = np.arange(1, gap) / gap
        weights = [((1 - t) * (left > 0), t * (right > 0)) for t in fractions]
        supported = (left > 0) | (right > 0)
        positions = ([(grid - t * flows[0], grid - (1 - t) * flows[1]) for t in fractions]
                     if flows is not None else None)
        for grain in np.union1d(left[left > 0], right[right > 0]):
            a, b = left == grain, right == grain
            paired = a.any() and b.any()
            if paired:
                da, db = map(signed_section_distance, (a, b))
                shift = np.asarray(ndi.center_of_mass(b)) - ndi.center_of_mass(a)
            elif a.any():
                da, db = finite_unmatched_distances(a, gap)
            else:
                db, da = finite_unmatched_distances(b, gap)
            for j, t in enumerate(fractions):
                aa, bb = da, db
                if paired:
                    if flows is None:
                        aa = ndi.shift(da, t * shift, order=1, mode="nearest")
                        bb = ndi.shift(db, (t - 1) * shift, order=1, mode="nearest")
                    else:
                        aa = ndi.map_coordinates(da, positions[j][0], order=1, mode="nearest")
                        bb = ndi.map_coordinates(db, positions[j][1], order=1, mode="nearest")
                wa, wb = weights[j]
                cost = wa * aa + wb * bb
                choose = (cost < costs[j]) & supported
                hidden[j, choose] = grain
                costs[j, choose] = cost[choose]
    return labels
