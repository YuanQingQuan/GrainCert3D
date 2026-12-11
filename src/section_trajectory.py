"""Transport measured grain boundaries using neighboring visible sections."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator

from advected import signed_section_distance


def limited_slope(first, second, left_gap, right_gap):
    """Weighted harmonic slope for two mutually consistent secants."""
    weights = 2 * right_gap + left_gap, right_gap + 2 * left_gap
    agree = ((first > 0) & (second > 0)) | ((first < 0) & (second < 0))
    slope = np.zeros_like(second)
    slope[agree] = ((weights[0] + weights[1]) /
                    (weights[0] / first[agree] + weights[1] / second[agree]))
    return slope


def interpolate_shape(left, right, before, after, gaps, t):
    """Interpolate signed fields in a common translated coordinate frame."""
    g_before, gap, g_after = gaps
    secant = (right - left) / gap
    a = secant if before is None else limited_slope((left - before) / g_before, secant, g_before, gap)
    b = secant if after is None else limited_slope(secant, (after - right) / g_after, gap, g_after)
    adjustment = gap * t * (1 - t) * ((1 - t) * (a - secant) - t * (b - secant))
    linear = (1 - t) * left + t * right
    return np.clip(linear + adjustment, np.minimum(left, right), np.maximum(left, right))


def trajectory_labels(sections, keep, shape):
    """Factor centroid curvature and post-alignment shape curvature."""
    modes = ("linear", "curved_path", "curved_shape", "curved_both")
    output = {key: np.zeros(shape, dtype=np.int32) for key in modes}
    for labels in output.values():
        labels[keep] = sections
    centers, distances = [], []
    for section in sections:
        center, distance = {}, {}
        for label in np.unique(section):
            inside = section == label
            distance[label] = signed_section_distance(inside)
            if label:
                center[label] = np.asarray(ndi.center_of_mass(inside))
        centers.append(center)
        distances.append(distance)
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        existing = np.union1d(sections[i], sections[i + 1])
        best = {mode: np.full((gap - 1, *shape[1:]), np.inf, dtype=np.float32) for mode in modes}
        for label in existing:
            linked = label in centers[i] and label in centers[i + 1]
            before = linked and i > 0 and label in centers[i - 1]
            after = linked and i + 2 < len(keep) and label in centers[i + 2]
            neighborhood = list(range(i - int(before), i + 2 + int(after)))
            empty = np.full(shape[1:], np.hypot(*shape[1:]), dtype=np.float32)
            left = distances[i].get(label, empty)
            right = distances[i + 1].get(label, empty)
            center_path = (PchipInterpolator(keep[neighborhood], [centers[k][label] for k in neighborhood], axis=0)
                           if before or after else None)
            for j in range(1, gap):
                t = j / gap
                if not linked:
                    linear = (1 - t) * left + t * right
                    costs = dict.fromkeys(modes, linear)
                else:
                    shift = centers[i + 1][label] - centers[i][label]
                    la = ndi.shift(left, t * shift, order=1, mode="nearest")
                    lb = ndi.shift(right, (t - 1) * shift, order=1, mode="nearest")
                    linear = (1 - t) * la + t * lb
                    costs = dict.fromkeys(modes, linear)
                    if center_path is not None:
                        path_center = center_path(lo + j)
                        linear_center = centers[i][label] + t * shift

                        def aligned(k, center):
                            return ndi.shift(distances[k][label], center - centers[k][label], order=1, mode="nearest")

                        ca, cb = aligned(i, path_center), aligned(i + 1, path_center)
                        costs["curved_path"] = (1 - t) * ca + t * cb
                        gaps = (lo - keep[i - 1] if before else 1, gap,
                                keep[i + 2] - hi if after else 1)
                        for key, a, b, ctr in (("curved_shape", la, lb, linear_center),
                                               ("curved_both", ca, cb, path_center)):
                            costs[key] = interpolate_shape(a, b, aligned(i - 1, ctr) if before else None,
                                                           aligned(i + 2, ctr) if after else None, gaps, t)
                for key, cost in costs.items():
                    eligible = cost < best[key][j - 1]
                    output[key][lo + j, eligible] = label
                    best[key][j - 1, eligible] = cost[eligible]
    return output
