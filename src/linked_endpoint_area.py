"""Bound the signed-distance tradeoff under a per-grain area prior."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from advected import signed_section_distance
from linked_sections import finite_unmatched_distances


PLANAR_STEPS = np.vstack((np.eye(2, dtype=int), -np.eye(2, dtype=int)))
PLANAR_SUPPORT = ndi.generate_binary_structure(2, 1)
MIN_COMMON_AREA_FRACTION = .8
MAX_CURVATURE_FRACTION = .25
MAX_SHAPE_SHIFT = 1.


def area_profile(first, second, fraction, mode, *, curvature=None, gap=0):
    linear = (1 - fraction) * first + fraction * second
    radius = ((1 - fraction) * np.sqrt(first) + fraction * np.sqrt(second))**2
    if mode == "linear":
        target = linear
    elif mode == "radius":
        target = radius
    elif mode == "mixed":
        target = np.where((first > 0) & (second > 0), linear, radius)
    else:
        raise ValueError(f"Unknown area prior: {mode}")
    if curvature is not None:
        adjustment = -.5 * curvature * gap**2 * fraction * (1 - fraction)
        limit = MAX_CURVATURE_FRACTION * np.minimum(first, second)
        target += np.clip(adjustment, -limit, limit)
    return target


def area_budget(first, second, fraction, pixels, mode, *, curvature=None, gap=0):
    target = area_profile(first, second, fraction, mode, curvature=curvature, gap=gap)
    scaled = target * (pixels / target.sum())
    integer = np.floor(scaled).astype(np.int64)
    extra = pixels - int(integer.sum())
    order = np.argsort(integer - scaled, kind="stable")
    integer[order[:extra]] += 1
    return integer


def endpoint_curvature(sections, keep, gap_index, grains, area_a, area_b):
    """Two adjacent divided differences, evaluated on a common measured footprint."""
    if gap_index < 1 or gap_index + 2 >= len(keep):
        return np.zeros(len(grains))
    planes = sections[gap_index - 1:gap_index + 3]
    shared = (planes > 0).all(axis=0)
    counts = np.stack([np.bincount(plane[shared], minlength=int(grains[-1]) + 1)[grains]
                       for plane in planes])
    intervals = np.diff(keep[gap_index - 1:gap_index + 3])
    slopes = np.diff(counts, axis=0) / intervals[:, None]
    left = 2 * (slopes[1] - slopes[0]) / (intervals[0] + intervals[1])
    right = 2 * (slopes[2] - slopes[1]) / (intervals[1] + intervals[2])
    stable = ((counts > 0).all(axis=0) & (np.sign(left) == np.sign(right))
              & (counts[1] >= MIN_COMMON_AREA_FRACTION * area_a)
              & (counts[2] >= MIN_COMMON_AREA_FRACTION * area_b))
    return np.where(stable, np.sign(left) * np.minimum(np.abs(left), np.abs(right)), 0.)


def limit_area_drift(cost, target, *, max_distance_tradeoff=2., ranking=None, change_budget=None):
    """Reduce area error while allowing an explicit bound on each geometry tradeoff."""
    current = np.argmin(cost, axis=0)
    if len(target) <= 1:
        return current
    points = np.arange(len(current))
    count = np.bincount(current, minlength=len(target))
    moves = 0
    for _ in range(3):
        needs = np.flatnonzero(count < target)
        if not len(needs):
            break
        source = current.copy()
        if ranking is None:
            destination = needs[np.argmin(cost[needs], axis=0)]
        else:
            allowed = cost[needs] - cost[source, points] <= max_distance_tradeoff
            preferred = np.where(allowed, ranking[needs], np.inf)
            destination = needs[np.argmin(preferred, axis=0)]
        penalty = cost[destination, points] - cost[source, points]
        eligible = np.flatnonzero((count[source] > target[source]) & (penalty <= max_distance_tradeoff))
        sort_key = penalty if ranking is None else ranking[destination, points] - ranking[source, points]
        for i in eligible[np.argsort(sort_key[eligible], kind="stable")]:
            if change_budget is not None and moves >= change_budget:
                return current
            a, b = source[i], destination[i]
            if count[a] > target[a] and count[b] < target[b]:
                current[i] = b
                count[a] -= 1
                count[b] += 1
                moves += 1
    return current


def measured_contacts(left, right, grains):
    contacts = np.zeros((len(grains), len(grains)), dtype=bool)
    for plane in (left, right):
        for a, b in ((plane[:-1], plane[1:]), (plane[:, :-1], plane[:, 1:])):
            use = (a > 0) & (b > 0) & (a != b)
            i = np.searchsorted(grains, a[use])
            j = np.searchsorted(grains, b[use])
            contacts[i, j] = contacts[j, i] = True
    return contacts


def locally_removable(field, y, x, value):
    patch = field[y - 1:y + 2, x - 1:x + 2] == value
    ends = patch[1 + PLANAR_STEPS[:, 0], 1 + PLANAR_STEPS[:, 1]]
    n = int(ends.sum())
    if n <= 1:
        return n == 1
    patch[1, 1] = False
    connected, _ = ndi.label(patch, PLANAR_SUPPORT)
    ids = connected[1 + PLANAR_STEPS[ends, 0], 1 + PLANAR_STEPS[ends, 1]]
    return np.all(ids == ids[0])


def limit_area_along_contacts(cost, target, supported, contacts, *, max_distance_tradeoff=2.):
    start = np.argmin(cost, axis=0)
    count = np.bincount(start, minlength=len(target))
    field = np.full(tuple(n + 2 for n in supported.shape), -1, dtype=np.int32)
    points = np.argwhere(supported) + 1
    y, x = points.T
    field[y, x] = start
    j = np.arange(len(points))
    for _ in range(3):
        source = field[y, x]
        if not np.any(count > target):
            break
        neighbors = field[y[:, None] + PLANAR_STEPS[:, 0], x[:, None] + PLANAR_STEPS[:, 1]]
        candidates = np.maximum(neighbors, 0)
        can_move = ((neighbors >= 0) & contacts[source[:, None], candidates]
                    & (count[candidates] < target[candidates]))
        penalty = cost[candidates, j[:, None]] - cost[source, j][:, None]
        penalty[~can_move] = np.inf
        best = np.argmin(penalty, axis=1)
        loss = penalty[j, best]
        destination = candidates[j, best]
        eligible = np.flatnonzero((count[source] > target[source]) & (loss <= max_distance_tradeoff))
        for i in eligible[np.argsort(loss[eligible], kind="stable")]:
            a, b = source[i], destination[i]
            py, px = points[i]
            if count[a] <= target[a] or count[b] >= target[b]:
                continue
            current_neighbors = field[py + PLANAR_STEPS[:, 0], px + PLANAR_STEPS[:, 1]]
            if b not in current_neighbors or not locally_removable(field, py, px, a):
                continue
            field[py, px] = b
            count[a] -= 1
            count[b] += 1
    return field[y, x]


def shape_adjustment(fields, known, intervals, fraction):
    before, left, right, after = fields
    g0, width, g2 = intervals
    inside = (right - left) / width
    k0 = 2 * (inside - (left - before) / g0) / (g0 + width)
    k1 = 2 * ((after - right) / g2 - inside) / (width + g2)
    stable = known & (np.sign(k0) == np.sign(k1)) & (np.abs(left) <= width) & (np.abs(right) <= width)
    curvature = np.sign(k0) * np.minimum(np.abs(k0), np.abs(k1))
    correction = -.5 * curvature * width**2 * fraction * (1 - fraction)
    return np.where(stable, np.clip(correction, -MAX_SHAPE_SHIFT, MAX_SHAPE_SHIFT), 0.)


def gap_costs(sections, keep, *, rank_shape=False):
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        left, right = sections[i:i + 2]
        supported = (left > 0) | (right > 0)
        grains = np.union1d(left[left > 0], right[right > 0])
        if not len(grains):
            continue
        fractions = np.arange(1, gap) / gap
        weights = [((1 - t) * (left > 0), t * (right > 0)) for t in fractions]
        area_a = np.empty(len(grains))
        area_b = np.empty(len(grains))
        dense = np.empty((len(grains), len(fractions), int(supported.sum())))
        rank = np.empty_like(dense) if rank_shape else None
        flank_geometry = rank_shape and 0 < i < len(keep) - 2
        for k, grain in enumerate(grains):
            a, b = left == grain, right == grain
            area_a[k], area_b[k] = a.sum(), b.sum()
            paired = a.any() and b.any()
            if paired:
                da, db = map(signed_section_distance, (a, b))
                center_a = np.asarray(ndi.center_of_mass(a))
                shift = np.asarray(ndi.center_of_mass(b)) - center_a
            elif a.any():
                da, db = finite_unmatched_distances(a, gap)
            else:
                db, da = finite_unmatched_distances(b, gap)
            use_flanks = False
            if flank_geometry and paired:
                outer = [sections[i - 1] == grain, sections[i + 2] == grain]
                use_flanks = all(m.any() for m in outer)
                if use_flanks:
                    flank_fields = [signed_section_distance(m) for m in outer]
                    flank_centers = [np.asarray(ndi.center_of_mass(m)) for m in outer]
            for j, t in enumerate(fractions):
                aa, bb = da, db
                if paired:
                    aa = ndi.shift(da, t * shift, order=1, mode="nearest")
                    bb = ndi.shift(db, (t - 1) * shift, order=1, mode="nearest")
                wa, wb = weights[j]
                dense[k, j] = (wa * aa + wb * bb)[supported]
                if rank_shape:
                    rank[k, j] = dense[k, j]
                    if use_flanks:
                        at = center_a + t * shift
                        a0, b1 = [ndi.shift(f, at - c, order=1, mode="nearest")
                                  for f, c in zip(flank_fields, flank_centers)]
                        moves = (at - flank_centers[0], t * shift, (t - 1) * shift, at - flank_centers[1])
                        visible = np.logical_and.reduce([
                            ndi.shift(section > 0, delta, order=0, mode="constant", cval=0)
                            for section, delta in zip(sections[i-1:i+3], moves)
                        ])
                        correction = shape_adjustment((a0, aa, bb, b1), visible, np.diff(keep[i-1:i+3]), t)
                        rank[k, j] += (correction * (wa + wb))[supported]
        record = (i, lo, hi, fractions, supported, grains, area_a, area_b, dense)
        yield (*record, rank) if rank_shape else record


def reconstruct_area(sections, keep, shape, mode, diagnostics):
    labels = np.zeros(shape, dtype=sections.dtype)
    labels[keep] = sections
    guarded = mode == "mixed_contact"
    shape_rank = mode == "shape_rank"
    for record in gap_costs(sections, keep, rank_shape=shape_rank):
        i, lo, hi, fractions, supported, grains, area_a, area_b, dense = record[:9]
        if guarded:
            contacts = measured_contacts(sections[i], sections[i + 1], grains)
        curvature = endpoint_curvature(sections, keep, i, grains, area_a, area_b) if mode == "curved" or shape_rank else None
        for j, t in enumerate(fractions):
            target = area_budget(area_a, area_b, t, dense.shape[-1],
                                 "mixed" if guarded or curvature is not None else mode,
                                 curvature=curvature, gap=hi - lo)
            if guarded:
                best = limit_area_along_contacts(dense[:, j], target, supported, contacts)
            else:
                best = limit_area_drift(dense[:, j], target)
            before = np.argmin(dense[:, j], axis=0)
            if shape_rank:
                budget = int((before != best).sum())
                best = limit_area_drift(dense[:, j], target, ranking=record[9][:, j], change_budget=budget)
            labels[lo + j + 1, supported] = grains[best]
            row = {
                "pre_l1": int(np.abs(np.bincount(before, minlength=len(grains)) - target).sum()),
                "post_l1": int(np.abs(np.bincount(best, minlength=len(grains)) - target).sum()),
                "changes": int((before != best).sum()),
            }
            if curvature is not None:
                row["curvature_eligible_tracks"] = int(np.count_nonzero(curvature))
            if shape_rank:
                row["base_move_budget"] = budget
            diagnostics.append(row)
    return labels


