"""Two-phase interpolation with an explicit unknown state and no orientation assumptions."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from phase_distance import clipped_distance, distance_interval
from section_flow import reliable_flow


def phase_partitions(exposed, keep, length):
    """Reconstruct alpha (1) and beta (2), retaining abstentions as zero."""
    shape = (length, *exposed.shape[1:])
    output = {name: np.zeros(shape, dtype=np.uint8) for name in
              ("nearest", "static_interval", "transported_negative", "transported_interval", "transported_certain")}
    for label in output.values():
        label[keep] = exposed
    grid = np.indices(shape[1:], dtype=np.float32)
    phase_signal = np.eye(3, dtype=np.float32)[exposed][..., 1:]
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = int(hi - lo)
        if gap < 2:
            continue
        planes = exposed[i:i + 2]
        beta = planes == 2
        valid = planes > 0
        lower, upper = map(np.stack, zip(*(distance_interval(b, ~v, gap) for b, v in zip(beta, valid))))
        negative = np.stack([clipped_distance(b, gap) for b in beta])
        flows = reliable_flow(phase_signal[i], phase_signal[i + 1], *valid, gap, grid)
        for z in range(lo + 1, hi):
            t = (z - lo) / gap
            weights = (1 - t, t)
            first, second = planes if t <= .5 else planes[::-1]
            nearest = np.where(first > 0, first, second)
            output["nearest"][z] = nearest
            static = (1 - t) * (lower[0] + upper[0]) + t * (lower[1] + upper[1])
            output["static_interval"][z] = np.where(valid.any(axis=0),
                                                    np.where(static < 0, 2, np.where(static > 0, 1, nearest)), 0)
            coords = (grid - t * flows[0], grid - (1 - t) * flows[1])
            nearest_warped = [ndi.map_coordinates(m, c, order=0, mode="nearest") for m, c in zip(planes, coords)]
            first, second = nearest_warped if t <= .5 else nearest_warped[::-1]
            nearest_warped = np.where(first > 0, first, second)
            support = nearest_warped > 0

            def blend(a):
                return sum(w * ndi.map_coordinates(d, c, order=1, mode="nearest")
                           for w, d, c in zip(weights, a, coords))

            for key, distance in (("transported_negative", blend(negative)),
                                  ("transported_interval", blend(lower + upper))):
                labels = np.where(distance < 0, 2, np.where(distance > 0, 1, nearest_warped))
                output[key][z] = np.where(support, labels, 0)
            output["transported_certain"][z] = np.where(
                support, np.where(blend(upper) < 0, 2, np.where(blend(lower) > 0, 1, 0)), 0)
    return output
