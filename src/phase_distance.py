"""Bounds on intergrain distances with a separately observed competing phase."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from section_flow import cubic_features, reliable_flow


def clipped_distance(inside, cap):
    """Use the lattice metric, assigning the cap to distance from an empty set."""
    if not inside.any():
        return np.full(inside.shape, cap, dtype=np.float32)
    if inside.all():
        return np.full(inside.shape, -cap, dtype=np.float32)
    signed = ndi.distance_transform_edt(~inside) - ndi.distance_transform_edt(inside)
    return np.clip(signed, -cap, cap).astype(np.float32)


def distance_interval(inside, unknown, cap):
    """Exact signed-distance extrema for inside ⊆ grain ⊆ inside ∪ unknown."""
    return clipped_distance(inside | unknown, cap), clipped_distance(inside, cap)


def minimax_regret_choice(lower, upper):
    """Minimize worst excess relative to a distinct candidate on a product interval."""
    if len(lower) == 1:
        return np.zeros(lower.shape[1:], dtype=np.intp)
    best = np.argmin(lower, axis=0)
    two_smallest = np.partition(lower, 1, axis=0)[:2]
    competitors = np.broadcast_to(two_smallest[0], lower.shape).copy()
    np.put_along_axis(competitors, best[None], two_smallest[1:2], axis=0)
    return np.argmin(np.maximum(upper - competitors, 0), axis=0)


def phase_codomain(phase, seed):
    """Keep beta measurements fixed while testing alternatives for the alpha geometry."""
    beta = phase == 2
    shuffled = phase.copy()
    rng = np.random.default_rng(seed)
    for layer in shuffled:
        mask = layer < 2
        layer[mask] = rng.permutation(layer[mask])
    return {"phase": phase == 0, "unknown": ~beta,
            "negative": np.zeros_like(beta), "shuffled": shuffled == 0}


def phase_distance_labels(measured, observed, phase, keep, shape, *, rank_seed=190239):
    """Use coherent transported endpoint costs on the same observed beta support."""
    if not np.array_equal(observed > 0, phase == 2):
        raise ValueError("Positive grain tracks must coincide with observed beta")
    controls = phase_codomain(phase, rank_seed)
    output = {f"midpoint_{name}": np.zeros(shape, dtype=observed.dtype) for name in controls}
    for name in ("regret_phase", "regret_unknown", "asymmetric_phase", "asymmetric_unknown"):
        output[name] = np.zeros(shape, dtype=observed.dtype)
    for labels in output.values():
        labels[keep] = observed
    grid = np.indices(shape[1:], dtype=np.float32)
    features = [cubic_features(section) for section in measured]
    beta = phase == 2
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = int(hi - lo)
        if gap < 2:
            continue
        visible = beta[i:i + 2]
        flow = reliable_flow(features[i], features[i + 1], *visible, gap, grid)
        sections = observed[i:i + 2]
        grains = np.union1d(sections[0][visible[0]], sections[1][visible[1]])
        if not len(grains):
            continue
        views = []
        for t in np.arange(1, gap) / gap:
            coords = (grid - t * flow[0], grid - (1 - t) * flow[1])
            va, vb = (ndi.map_coordinates(m, c, order=0, mode="nearest") for m, c in zip(visible, coords))
            views.append((coords, ((1 - t) * va, t * vb)))
        support = np.stack([(wa > 0) | (wb > 0) for _, (wa, wb) in views])
        for name, unknown in controls.items():
            lower = np.empty((len(grains), gap - 1, *shape[1:]), dtype=np.float32)
            upper = np.empty_like(lower)
            # Use confirmed competitors for the inside depth and observed grain
            # pixels for the outside distance.
            asymmetric = np.empty_like(lower) if name in ("phase", "unknown") else None
            for k, grain in enumerate(grains):
                parts = sections == grain
                paired = bool(parts[0].any() and parts[1].any())
                bounds = [distance_interval(part, unseen, gap) if part.any()
                          else (np.full(part.shape, gap, dtype=np.float32),) * 2
                          for part, unseen in zip(parts, unknown[i:i + 2])]
                fields = ([np.where(part, low, high) if paired else high
                           for part, (low, high) in zip(parts, bounds)] if asymmetric is not None else None)
                for j, (coords, weights) in enumerate(views):
                    a, b = (sum(w * ndi.map_coordinates(bound[e], c, order=1, mode="nearest")
                                for w, bound, c in zip(weights, bounds, coords)) for e in range(2))
                    lower[k, j], upper[k, j] = a, b
                    if fields is not None:
                        asymmetric[k, j] = sum(w * ndi.map_coordinates(field, c, order=1, mode="nearest")
                                              for w, field, c in zip(weights, fields, coords))
            output[f"midpoint_{name}"][lo + 1:hi] = np.where(support, grains[np.argmin(lower + upper, axis=0)], 0)
            if asymmetric is not None:
                output[f"regret_{name}"][lo + 1:hi] = np.where(
                    support, grains[minimax_regret_choice(lower, upper)], 0)
                output[f"asymmetric_{name}"][lo + 1:hi] = np.where(
                    support, grains[np.argmin(asymmetric, axis=0)], 0)
    return output
