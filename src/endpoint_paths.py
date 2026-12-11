"""One-crossing interpolation of opposed observed grain interiors."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from section_flow import cubic_features, reliable_flow


def depth_from_border(labels):
    """Distance to the edge of each positive component, including holes."""
    radius = np.zeros(labels.shape, dtype=np.float32)
    for grain, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        inside = labels[box] == grain
        distance = ndi.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
        radius[box][inside] = distance[inside]
    return radius


def choose_endpoints(left, right, left_depth, right_depth, t):
    """Cross once as (1-t) times the left margin falls below t times the right."""
    left_weight, right_weight = (1 - t) * left_depth, t * right_depth
    later = (right_weight > left_weight) | ((right_weight == left_weight) & (t > .5))
    take_right = (right > 0) & ((left == 0) | later)
    return np.where(take_right, right, left)


def endpoint_paths(measured, sections, keep, shape):
    """Return constant-speed, bounded-depth and unbounded two-end competitions."""
    names = ("advected_nearest", "endpoint_capped", "endpoint_full")
    output = {name: np.zeros(shape, dtype=sections.dtype) for name in names}
    for field in output.values():
        field[keep] = sections
    radius = [depth_from_border(lab) for lab in sections]
    grid = np.indices(shape[1:], dtype=np.float32)
    features = cubic_features(measured)
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        first, second = sections[i:i + 2]
        fa, fb = reliable_flow(features[i], features[i + 1], first > 0, second > 0, gap, grid)
        for z in range(lo + 1, hi):
            t = (z - lo) / gap
            ca, cb = grid - t * fa, grid - (1 - t) * fb
            a = ndi.map_coordinates(first, ca, order=0, mode="nearest")
            b = ndi.map_coordinates(second, cb, order=0, mode="nearest")
            da = ndi.map_coordinates(radius[i], ca, order=1, mode="nearest")
            db = ndi.map_coordinates(radius[i + 1], cb, order=1, mode="nearest")
            output[names[0]][z] = choose_endpoints(a, b, a > 0, b > 0, t)
            output[names[1]][z] = choose_endpoints(a, b, np.minimum(da, gap), np.minimum(db, gap), t)
            output[names[2]][z] = choose_endpoints(a, b, da, db, t)
    return output
