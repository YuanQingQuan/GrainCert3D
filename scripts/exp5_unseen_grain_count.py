"""Audit three-section capture histories and their unseen-population estimates."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from exp5_bounded_sections import section_tracks
from exp5_directional_transport import shared_lattice_offsets
from exp5_rooted_partition import SPECIMENS
from exp5_scout_planes import cases, SCOUT_FRACTIONS


OUTPUT = Path("results/exp5/unseen_grain_count.json")


def history(labels):
    seen = defaultdict(int)
    for plane in labels:
        for grain in np.unique(plane):
            if grain > 0:
                seen[int(grain)] += 1
    return np.bincount(list(seen.values()), minlength=4)[1:]


def estimates(counts):
    once, twice, thrice = counts
    observed = int(counts.sum())
    mean = float(counts @ (1, 2, 3) / observed)
    # E[K | K > 0] for three conditionally independent captures with common p.
    if mean > 1:
        if mean == 3:
            p = 1.
        else:
            p = brentq(lambda z: 3 / (3 - 3*z + z*z) - mean, 0., 1.)
        homogeneous = float(observed * (1 - p)**3 / (1 - (1 - p)**3))
    else:
        homogeneous = None
    incidence = (2 / 3) * once * max(once - 1, 0) / (2 * (twice + 1))
    # For the beta-binomial mixture, these complete-count ratios eliminate n0.
    beta_binomial = None
    if min(counts) > 0:
        second_ratio, third_ratio = twice / once, 3 * thrice / twice
        if third_ratio > second_ratio:
            beta = (1 + second_ratio) / (third_ratio - second_ratio)
            alpha = second_ratio * (beta + 1) - 1
            if alpha > 0:
                beta_binomial = float(once * (beta + 2) / (3 * alpha))
    return {"capture_counts": counts.tolist(), "equal_capture_unseen": homogeneous,
            "incidence_unseen": float(incidence), "beta_binomial_unseen": beta_binomial}


def main():
    result = {}
    for name, _, (q, valid, truth) in cases():
        if name not in SPECIMENS:
            continue
        result[name] = []
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(valid.shape))
            sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
            masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
            offsets, _ = shared_lattice_offsets(sections, masks)
            tracks, _ = section_tracks(sections, masks, offsets)
            ids = [np.where(m, truth.take(p, axis=a), 0)
                   for a, (p, m) in enumerate(zip(positions, masks))]
            exact = history(ids)
            missing = len(np.unique(truth[valid & (truth > 0)])) - exact.sum()
            result[name].append({"positions": positions, "true_unseen": int(missing),
                                 "from_section_tracks": estimates(history(tracks)),
                                 "with_true_cross_plane_ids": estimates(exact)})
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
