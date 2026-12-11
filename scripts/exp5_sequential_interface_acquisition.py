"""Choose three orthogonal sections sequentially using only measured traces."""
from __future__ import annotations

import hashlib
from itertools import chain
import json
from pathlib import Path

import numpy as np

from exp4_observed import mx
from exp5_anchor_acquisition import reconstruction, select_positions
from exp5_interface_edit_oracle import SPECIMENS
from exp5_interface_tangents import FIT_RADIUS, PATCH_RADIUS, interface_samples, new_windows, score
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from observed import _section_labels


OUTPUT = Path("results/exp5/sequential_interface_acquisition.json")
COVERAGE_LIMIT = 1.05


def distance_survival(length, stops):
    grid = np.arange(length)
    distance = np.abs(grid[:, None] - grid)
    return np.stack([(distance > k).mean(axis=0) for k in stops])


def depth_cost(shape, z):
    """Expected squared distance to the nearest of the three planes."""
    k = np.arange(max(shape))
    a, b, c = (distance_survival(n, k) for n in shape)
    return (b * ((2*k + 1) * a[:, z])[:, None]).T @ c


def conditioned_regions(labels, cut_axis):
    """Map possible anchors to their support, weighted by trace transversality."""
    traces = interface_samples(labels, 0, 0)
    lines = np.moveaxis(labels, cut_axis, 0)
    zero = np.zeros_like(labels, dtype=float)
    coverage = [zero.copy() for _ in lines]
    for index, line in enumerate(lines):
        left, right = line[1:-2], line[2:-1]
        crossing = ((left > 0) & (right > 0) & (left != right)
                    & (line[:-3] == left) & (line[3:] == right))
        for site in np.flatnonzero(crossing) + 1:
            centre = np.zeros(2)
            centre[cut_axis], centre[1 - cut_axis] = index, site + .5
            pair = tuple(sorted(line[site:site+2]))
            points = traces[pair][:, 1:] - centre
            local = points[np.sum(points**2, axis=1) <= FIT_RADIUS**2]
            if len(local) < 3:
                continue
            _, vectors = np.linalg.eigh(local.T @ local)
            transverse = vectors[cut_axis, -1]**2
            lower = np.maximum(0, np.ceil(centre - PATCH_RADIUS).astype(int))
            upper = np.minimum(labels.shape, np.floor(centre + PATCH_RADIUS).astype(int) + 1)
            box = tuple(slice(a, b) for a, b in zip(lower, upper))
            disk = sum((g - c)**2 for g, c in zip(np.ogrid[box], centre)) <= PATCH_RADIUS**2
            target = coverage[index][box]
            np.maximum(target, np.where(disk & (labels[box] > 0), transverse, 0), out=target)
    return np.stack(coverage)


def choose_y(scout, shape, z):
    ny, nx = scout.shape
    centre_y, centre_x = ny // 2, nx // 2
    cost = depth_cost(shape, z)
    y_positions = range(ny // 4, ny - ny // 4)
    x_positions = range(nx // 4, nx - nx // 4)
    cap = COVERAGE_LIMIT * cost[centre_y, centre_x]
    feasible = {y: [x for x in x_positions if cost[y, x] <= cap] for y in y_positions}
    coverage = conditioned_regions(scout, 0)
    normalizer = max(1, np.count_nonzero(scout))
    yield_by_y = coverage.sum(axis=(1, 2)) / normalizer
    y = min((y for y in feasible if feasible[y]), key=lambda y: (-yield_by_y[y], abs(y - centre_y), y))
    return y, feasible[y], coverage[y], float(yield_by_y[y]), cost


def choose_x(scout, second, initial_region, feasible):
    # On the measured x-normal traces, score only new footprint on the first section.
    new_from_scout = np.maximum(conditioned_regions(scout, 1) - initial_region, 0)
    scout_gain = new_from_scout.sum(axis=(1, 2)) / max(1, np.count_nonzero(scout))
    second_gain = conditioned_regions(second, 1).sum(axis=(1, 2)) / max(1, np.count_nonzero(second))
    centre = scout.shape[1] // 2
    x = min(feasible, key=lambda x: (-scout_gain[x] - second_gain[x], abs(x - centre), x))
    return x, float(scout_gain[x]), float(second_gain[x])


def evaluate(q, valid, truth, z):
    scout = _section_labels(q[z], valid[z], 5.)
    prior, _ = select_positions(scout, z)
    y, feasible, first, utility_y, cost = choose_y(scout, valid.shape, z)
    second = _section_labels(q[:, y, :], valid[:, y, :], 5.)
    x, utility_x_first, utility_x_second = choose_x(scout, second, first, feasible)
    choices = {"center": prior["center"], "one_scout": prior["anchor"], "sequential": (z, y, x)}
    common = valid & (truth > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    fitted, results = {}, {}
    for name, p in choices.items():
        sections = [q.take(index, axis=a) for a, index in enumerate(p)]
        masks = [valid.take(index, axis=a) for a, index in enumerate(p)]
        methods, inferred, registration, crossings, patches, footprint = reconstruction(sections, masks)
        exposure = geometry_exposure(valid.shape, p)
        hidden &= ~(exposure | geometry_exposure(valid.shape, inferred))
        for _, partition in methods.values():
            common &= partition > 0
        fitted[name] = methods, footprint
        results[name] = {
            "positions": p, "inferred": inferred, "registration": registration,
            "attempted_voxels": int(exposure.sum()), "valid_voxels": int((exposure & valid).sum()),
            "crossings": crossings, "patches": patches, "mean_squared_distance": float(cost[p[1:]]),
        }
    if len({result["attempted_voxels"] for result in results.values()}) != 1:
        raise AssertionError("All arms must have equal observation budget")
    patch_union = np.logical_or.reduce([foot for _, foot in fitted.values()]) & hidden & common
    for name, (methods, footprint) in fitted.items():
        results[name]["hidden_patch_voxels"] = int((footprint & common & hidden).sum())
        results[name]["metrics"] = {}
        for method in ("baseline", "combined"):
            field, labels = methods[method]
            results[name]["metrics"][method] = {
                **score(field, labels, q, truth, common, hidden),
                "patch_union_face_f1": mx.interface_face_scores(labels, truth, common, patch_union)["exact_f1_micro"]
                if patch_union.any() else None,
            }
    return {"scout_position": z, "choices": results, "hidden_common": int((hidden & common).sum()),
            "sequential_utility": [utility_y, utility_x_first, utility_x_second],
            "admissible_x_count": len(feasible)}


def main():
    groups = chain((("disjoint", case) for case in new_windows()),
                   (("main", case) for case in cases() if case[0] in SPECIMENS))
    output = {"distance_cost_limit_relative_to_center": COVERAGE_LIMIT,
              "scout_fractions": SCOUT_FRACTIONS, "windows": []}
    for group, (name, origin, arrays) in groups:
        entry = {"specimen": name, "window": group, "origin": origin,
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "rows": []}
        output["windows"].append(entry)
        for numerator, denominator in SCOUT_FRACTIONS:
            row = evaluate(*arrays, arrays[1].shape[0] * numerator // denominator)
            entry["rows"].append(row)
            print(name, group, row["scout_position"],
                  {k: (v["patches"], round(v["metrics"]["combined"]["face_f1"], 4))
                   for k, v in row["choices"].items()}, flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
