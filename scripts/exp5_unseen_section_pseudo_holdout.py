"""Localize unseen grains using pseudo-holdouts made from the measured sections."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from scipy.signal import fftconvolve
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches
from exp5_observed import nearest_planes
from exp5_rooted_partition import SPECIMENS
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_screened_partition import representatives
from exp5_unseen_grain_births import SEEDS, center_batches, detection, measure, plant, population
from exp5_unseen_grain_localization import rank_scores
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_section_pseudo_holdout.json")
REGION_OUTPUT = Path("results/exp5/unseen_grain_region_evidence.json")
COVERAGE_OUTPUT = Path("results/exp5/unseen_grain_stratified_coverage.json")
EXTERNAL_COVERAGE_OUTPUT = Path("results/exp5/unseen_grain_stratified_coverage_external.json")
INSTANCE_OUTPUT = Path("results/exp5/unseen_grain_instance_selection.json")
PAIRS = ((0, 1), (0, 2), (1, 2))


def footprint(plane):
    areas = np.bincount(plane.ravel())
    areas[0] = 0
    radius = np.sqrt(areas[plane] / np.pi)
    inner = np.zeros(plane.shape)
    for grain, box in enumerate(find_objects(plane), start=1):
        if box is None:
            continue
        mask = plane[box] == grain
        edt = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        inner[box][mask] = edt[mask]
    return radius, inner


def feature_stack(shape, offsets, local_tracks, axes):
    depths, attributes = [], []
    for axis in axes:
        grid = [1] * 3
        grid[axis] = shape[axis]
        depth = np.abs(np.arange(shape[axis]).reshape(grid) - offsets[axis])
        radius, inner = (np.expand_dims(x, axis) for x in footprint(local_tracks[axis]))
        depths.append(np.broadcast_to(np.log1p(depth), shape))
        attributes.append(np.broadcast_arrays(
            np.log1p(depth / (1 + radius)), np.log1p(depth / (1 + inner)),
            np.log1p(radius), inner > 0,
        ))
    swap = depths[0] > depths[1]
    near = [np.where(swap, b, a) for a, b in zip([depths[0], *attributes[0]], [depths[1], *attributes[1]])]
    far = [np.where(swap, a, b) for a, b in zip([depths[0], *attributes[0]], [depths[1], *attributes[1]])]
    return np.stack((near[0], far[0], *near[1:], *far[1:]), axis=-1, dtype=np.float32)


def fit_scores(tracks, local_tracks, shape, offsets, eligible):
    features, classes, design = [], [], []
    for a, b in PAIRS:
        held = 3 - a - b
        measured = tracks[held]
        other_ids = np.union1d(tracks[a], tracks[b])
        cut = feature_stack(shape, offsets, local_tracks, (a, b))
        train = np.take(cut, offsets[held], axis=held)
        use = (measured > 0) & (train[..., 0] > 0)
        features.append(train[use])
        classes.append(~np.isin(measured[use], other_ids))
        design.append({"held_axis": held, "samples": int(use.sum()), "positive": int(classes[-1].sum())})
    train = np.concatenate(features)
    target = np.concatenate(classes)
    volumes = {name: np.zeros(shape, np.float32) for name in ("pseudo_geometry", "pseudo_footprints")}
    columns = {"pseudo_geometry": slice(0, 2), "pseudo_footprints": slice(None)}
    models = {}
    if np.unique(target).size == 2:
        for name, cols in columns.items():
            model = HistGradientBoostingClassifier(max_iter=36, max_leaf_nodes=7,
                                                   min_samples_leaf=96, early_stopping=False)
            models[name] = model.fit(train[:, cols], target)
    for axes in PAIRS:
        predictors = feature_stack(shape, offsets, local_tracks, axes)[eligible]
        for name, model in models.items():
            volumes[name][eligible] += model.predict_proba(predictors[:, columns[name]])[:, 1] / len(PAIRS)
    return volumes, design, bool(models)


def disk_matches(plane, missing, centers, radius):
    """Classify center/radius proposals against whole held-plane grain footprints."""
    extent = int(radius)
    y, x = np.ogrid[-extent:extent + 1, -extent:extent + 1]
    points = centers[:, None, :] + np.argwhere(y*y + x*x <= radius**2) - extent
    shape = np.asarray(plane.shape)
    inside = ((points >= 0) & (points < shape)).all(axis=2)
    labels = np.where(inside, plane[tuple(np.clip(points, 0, shape - 1).transpose(2, 0, 1))], 0)
    area = np.count_nonzero(labels, axis=1)
    a, b = np.nonzero(missing[labels])
    pairs, count = np.unique(np.column_stack((a, labels[a, b])), axis=0, return_counts=True)
    sample, grain = pairs.T
    positive = 5 * count >= area[sample] + np.bincount(plane.ravel())[grain]
    target = np.zeros(len(centers), bool)
    target[sample[positive]] = True
    return target


def size_features(features, radius):
    return np.column_stack((features, np.full(len(features), np.log1p(radius), dtype=np.float32)))


def fit_instance_selector(tracks, local_tracks, shape, offsets):
    samples, targets, volumes = [], [], []
    radii = (1., 2., 4., 8.)
    for a, b in PAIRS:
        held = 3 - a - b
        plane = tracks[held]
        missing = ~np.isin(np.arange(plane.max() + 1), np.union1d(tracks[a], tracks[b]))
        missing[0] = False
        features = feature_stack(shape, offsets, local_tracks, (a, b))
        projected = np.take(features, offsets[held], axis=held)
        volumes.append(features)
        for radius in radii:
            covered = (plane > 0) & (projected[..., 0] > np.float32(np.log1p(radius)))
            centers = np.argwhere(covered)
            samples.append(size_features(projected[covered], radius))
            targets.append(disk_matches(plane, missing, centers, radius))
    inputs, target = np.concatenate(samples), np.concatenate(targets)
    model = None
    if np.unique(target).size == 2:
        model = HistGradientBoostingClassifier(max_iter=36, max_leaf_nodes=7,
                                               min_samples_leaf=96, early_stopping=False)
        model.fit(inputs, target)
    return model, volumes, [len(target), int(target.sum())]


def candidate_ranker(model, features, sizes, spawn, offsets, shape):
    grouped = {}
    for _, radius, batch in center_batches(shape, offsets, sizes, np.random.default_rng(spawn), spawn):
        grouped.setdefault(radius, []).append(np.ravel_multi_index(batch.T, shape))
    scored = {}
    for radius, blocks in grouped.items():
        flats = np.unique(np.concatenate(blocks))
        loc = np.unravel_index(flats, shape)
        values = np.zeros(len(flats))
        if model is not None:
            for volume in features:
                values += model.predict_proba(size_features(volume[loc], radius))[:, 1] / len(features)
        scored[radius] = flats, values

    def select(radius, batch):
        flats, values = scored[radius]
        ids = np.ravel_multi_index(batch.T, shape)
        return values[np.searchsorted(flats, ids)]

    return select


def region_scorer(volume, eligible):
    signal = np.where(eligible, volume, 0).astype(np.float32)
    support = eligible.astype(np.float32)
    cache = {}

    def averages(kernel):
        total = fftconvolve(signal, kernel, mode="same")
        count = np.rint(fftconvolve(support, kernel, mode="same"))
        return np.divide(total, count, out=np.zeros_like(total), where=count > 0), count

    def scores(radius, xyz, *, contrast):
        if radius not in cache:
            outer = max(radius + 1, radius * np.cbrt(2))
            extent = int(np.ceil(outer))
            grid = np.ogrid[tuple(slice(-extent, extent + 1) for _ in range(3))]
            d2 = sum(axis**2 for axis in grid)
            inner, _ = averages((d2 <= radius**2).astype(np.float32))
            shell, shell_count = averages(((d2 > radius**2) & (d2 <= outer**2)).astype(np.float32))
            difference = np.where(shell_count > 0, inner - shell, 0)
            cache[radius] = inner, difference
        values = cache[radius][int(contrast)]
        return np.round(values[tuple(xyz.T)], decimals=5)

    return scores


def center_hits(records, unseen, hidden):
    centers = np.asarray([entry["center_zyx"] for entry in records], dtype=np.intp).reshape(-1, 3)
    locations = tuple(centers.T)
    centers_in_scoring = hidden[locations]
    ids = unseen[locations][centers_in_scoring]
    return {"scored_centers": len(ids), "centers_in_unseen": int(np.count_nonzero(ids)),
            "unseen_grains_hit_by_centers": int(np.unique(ids[ids > 0]).size)}


def evaluate(q, valid, truth, positions, *, regions=False, coverage=False, instances=False):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, local_tracks = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposed = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    base, _ = correct(base, assignment, exposed, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    segment, _ = segment_grains(base, support, threshold=5., min_voxels=16)
    bank = representatives(sections, tracks)
    bank = bank[np.any(bank != 0, axis=1)]
    eligible = support & ~exposed
    volumes, design, fitted = ({}, [], False) if coverage or instances else fit_scores(
        tracks, local_tracks, valid.shape, offsets, eligible
    )
    distances = [np.abs(axis - pos) for axis, pos in zip(np.ogrid[tuple(slice(n) for n in valid.shape)], offsets)]
    depth = np.minimum(np.minimum(*distances[:2]), distances[2])
    clearance = sum(np.log1p(d) for d in distances)
    observed = geometry_exposure(valid.shape, positions)
    hidden = ~(exposed | observed)
    common = valid & (truth > 0) & (segment > 0)
    use = common & hidden
    angles = cr.misorientation_angle(q[use], base[use])
    seen_ids = np.unique(truth[valid & observed])
    unseen = np.where(valid & ~np.isin(truth, seen_ids), truth, 0)
    rankings = {name: rank_scores(volume, unseen > 0, use, depth)
                for name, volume in {"clearance": clearance, **volumes}.items()}
    results = {
        "positions": positions, "offsets": offsets, "registration": registration,
        "pseudo_holdouts": design, "fit_available": fitted, "rankings": rankings,
        "hidden_common": int(use.sum()), "unseen_hidden": int(np.count_nonzero(unseen[use])),
        "baseline": measure(segment, truth, common, hidden, angles), "placements": [],
    }
    priorities = {"clearance": None, **volumes}
    if regions:
        score_regions = region_scorer(volumes["pseudo_footprints"], eligible)
        priorities = {
            "clearance": None, "pseudo_footprints": volumes["pseudo_footprints"],
            "interior_average": lambda radius, xyz: score_regions(radius, xyz, contrast=False),
            "interior_shell": lambda radius, xyz: score_regions(radius, xyz, contrast=True),
        }
    elif coverage:
        priorities = {name: None for name in ("clearance", "stratified_clearance", "stratified_spread")}
    elif instances:
        model, features, counts = fit_instance_selector(tracks, local_tracks, valid.shape, offsets)
        results["instance_training"] = {"candidate_disks": counts[0], "positive": counts[1]}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        sizes, _ = population(tracks, support.shape, offsets, rng)
        spawn = int(rng.integers(0, 2**32 - 1))
        orientation = bank[rng.integers(0, len(bank), size=len(sizes) + 1)]
        if instances:
            priorities = {"stratified_clearance": None, "full_slot_clearance": None,
                          "full_slot_instance": candidate_ranker(model, features, sizes, spawn,
                                                                 offsets, valid.shape)}
        methods = {}
        for name, center_score in priorities.items():
            net_seed = spawn if instances or (coverage and name != "clearance") else None
            insert, records = plant(eligible, offsets, sizes, np.random.default_rng(spawn),
                                    targeted=coverage or instances or name == "clearance", center_score=center_score,
                                    net_seed=net_seed, spread=name == "stratified_spread",
                                    all_centers=name.startswith("full_slot"))
            replaced = insert[use] > 0
            updated = angles.copy()
            if replaced.any():
                updated[replaced] = cr.misorientation_angle(q[use][replaced], orientation[insert[use][replaced]])
            labels = np.where(insert > 0, segment.max() + insert, segment)
            np.testing.assert_array_equal(labels[exposed], segment[exposed])
            methods[name] = {
                **measure(labels, truth, common, hidden, updated),
                **detection(insert, unseen, use),
                "inserted_hidden_voxels": int(replaced.sum()),
            }
            if regions or coverage or instances:
                methods[name].update(center_hits(records, unseen, use))
            else:
                methods[name]["proposals"] = records
        results["placements"].append({"seed": seed, "methods": methods})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--regions", action="store_true", help="Compare whole-grain support scores.")
    modes.add_argument("--coverage", action="store_true", help="Compare stratified placement and center repulsion.")
    modes.add_argument("--coverage-external", action="store_true", help="Replay coverage on the additional specimens.")
    modes.add_argument("--instances", action="store_true", help="Rank fixed balls by held-plane instance match.")
    options = parser.parse_args()
    coverage = options.coverage or options.coverage_external
    output = OUTPUT
    if options.regions:
        output = REGION_OUTPUT
    elif options.coverage:
        output = COVERAGE_OUTPUT
    elif options.coverage_external:
        output = EXTERNAL_COVERAGE_OUTPUT
    elif options.instances:
        output = INSTANCE_OUTPUT
    result = {"seeds": SEEDS, "windows": []}
    if options.regions:
        result["region_scores"] = True
    if coverage:
        result["stratified_coverage"] = True
    for name, origin, arrays in cases():
        if not options.instances and (name in SPECIMENS) == options.coverage_external:
            continue
        window = {"specimen": name, "origin": origin, "rows": [],
                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(window)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            with threadpool_limits(limits=2):
                row = evaluate(*arrays, positions, regions=options.regions, coverage=coverage,
                               instances=options.instances)
            window["rows"].append(row)
            print(name, positions,
                  {k: sum(p["methods"][k]["matched_iou25"] for p in row["placements"])
                   for k in row["placements"][0]["methods"]}, flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
