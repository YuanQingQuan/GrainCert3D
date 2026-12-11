"""Project orthogonal observations with a grain-dependent geometric reach."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from finite_window import chord_histogram


def section_reach(labels):
    """Equivalent radius and the local normal half-chord of a circular silhouette."""
    area = np.bincount(labels.ravel())
    radius = np.sqrt(area / np.pi)
    radius[0] = 0
    depth = np.zeros(labels.shape, dtype=float)
    for grain, box in enumerate(find_objects(labels), start=1):
        if box is None:
            continue
        component = labels[box] == grain
        interior = distance_transform_edt(np.pad(component, 1))[1:-1, 1:-1] - .5
        cell_depth = np.clip(interior[component], 0., radius[grain])
        chord = np.sqrt(cell_depth * (2 * radius[grain] - cell_depth))
        depth[box][component] = chord
    return radius[labels], depth


def directional_chord_scales(labels):
    """Estimate anisotropy from section-local runs in each of the three directions."""
    means = []
    for axis in range(3):
        sites, starts = 0, 0
        for normal, section in enumerate(labels):
            if normal == axis:
                continue
            line = np.moveaxis(section, axis - (axis > normal), 0)
            sites += int(np.count_nonzero(line))
            starts += int(np.count_nonzero(line[0]))
            starts += int(np.count_nonzero((line[1:] > 0) & (line[1:] != line[:-1])))
        means.append(sites / starts if starts else 1.)
    means = np.asarray(means)
    return means / np.sqrt(np.prod(means) / means)


def axial_survival(labels, shape):
    """Probability an oriented run survives a lag from a sampled occupied pixel."""
    curves = []
    for axis, length in enumerate(shape):
        histogram = np.zeros(length + 1, dtype=int)
        for normal, section in enumerate(labels):
            if normal == axis:
                continue
            lines = np.moveaxis(section, axis - (axis > normal), 0)
            histogram += chord_histogram(lines)
        run_lengths = np.arange(length + 1)
        weight = int(histogram @ run_lengths)
        curves.append(np.maximum(run_lengths[None, :] - run_lengths[:-1, None], 0) @ histogram / max(1, weight))
    return curves


def survival_projection(sections, masks, offsets, nearest, curves):
    """Assign the eligible projected observation with maximal lineal survival."""
    baseline, valid = nearest
    shape = valid.shape
    best = np.full(shape, -1.)
    best_depth = np.full(shape, np.inf)
    output = baseline.copy()
    observed = np.zeros(shape, dtype=bool)
    for axis, grid in enumerate(np.ogrid[tuple(slice(n) for n in shape)]):
        depth = np.abs(grid - offsets[axis])
        support = curves[axis][depth]
        available = np.expand_dims(masks[axis], axis)
        observed |= available & (depth == 0)
        choose = available & ((support > best) | ((support == best) & (depth < best_depth)))
        output[choose] = np.broadcast_to(np.expand_dims(sections[axis], axis), baseline.shape)[choose]
        best[choose] = np.broadcast_to(support, shape)[choose]
        best_depth[choose] = np.broadcast_to(depth, shape)[choose]
    output[observed] = baseline[observed]
    return output, valid


def relative_chord_scales(labels):
    """Cancel plane-specific scale via within-plane ratios and check rank agreement."""
    pairs = ((0, 1), (1, 2), (2, 0))
    differences = []
    matrix = np.zeros((3, 3))
    for index, (a, b) in enumerate(pairs):
        normal = 3 - a - b
        section = labels[normal]
        directions = []
        for axis in (a, b):
            lines = np.moveaxis(section, axis - (axis > normal), 0)
            starts = np.count_nonzero(lines[0]) + np.count_nonzero((lines[1:] > 0) & (lines[1:] != lines[:-1]))
            directions.append(starts)
        if min(directions) == 0:
            return np.ones(3), False, 0.
        differences.append(np.log(directions[1] / directions[0]))
        matrix[index, [a, b]] = (1., -1.)
    log_scales = np.linalg.lstsq(matrix, differences, rcond=None)[0]
    winners = []
    for omitted in range(3):
        keep = np.arange(3) != omitted
        solution = np.linalg.lstsq(matrix[keep], np.asarray(differences)[keep], rcond=None)[0]
        winners.append(int(np.argmax(solution)))
    scale = np.exp(1.5 * log_scales)
    return scale, len(set(winners)) == 1, float(sum(differences))


def reach_projection(sections, masks, offsets, nearest, reach, *, require_support=False):
    """Minimize projected depth divided by reach and preserve clamped pixels."""
    baseline, valid = nearest
    shape = valid.shape
    best = np.full(shape, np.inf)
    best_depth = np.full(shape, np.inf)
    output = baseline.copy()
    closest = np.full(shape, np.inf)
    closest_supported = np.zeros(shape, dtype=bool)
    for axis, grid in enumerate(np.ogrid[tuple(slice(n) for n in shape)]):
        depth = np.abs(grid - offsets[axis])
        score = depth / (.5 + np.expand_dims(reach[axis], axis))
        available = np.expand_dims(masks[axis], axis)
        if require_support:
            closer = available & (depth < closest)
            closest[closer] = np.broadcast_to(depth, shape)[closer]
            closest_supported[closer] = np.broadcast_to(score <= 1., shape)[closer]
        choose = available & ((score < best) | ((score == best) & (depth < best_depth)))
        output[choose] = np.broadcast_to(np.expand_dims(sections[axis], axis), baseline.shape)[choose]
        best[choose] = np.broadcast_to(score, shape)[choose]
        best_depth[choose] = np.broadcast_to(depth, shape)[choose]
    # The baseline defines the tie order at observed intersections.
    observed = best_depth == 0
    restore = observed | closest_supported | (best > 1.) if require_support else observed
    output[restore] = baseline[restore]
    return output, valid
