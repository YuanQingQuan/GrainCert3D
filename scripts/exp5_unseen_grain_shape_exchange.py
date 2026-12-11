"""Move unseen-grain boundaries while preserving candidate centers and volume."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_screened_partition import representatives
from exp5_unseen_grain_births import SEEDS, detection, measure, plant, population
from exp5_unseen_section_pseudo_holdout import INSTANCE_OUTPUT
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_grain_shape_exchange.json")
ELLIPSOID_OUTPUT = Path("results/exp5/unseen_grain_section_ellipsoids.json")
CONNECTIVITY = ndimage.generate_binary_structure(3, 1)
MOVEMENT = 2
MOMENT_WEIGHT = .5
MAX_SWAPS = 8
AXIS_RATIO_CAP = 4.
MIN_SECTION_PIXELS = 16


def section_precision(local_tracks):
    """Estimate an ensemble ellipsoid precision from scale-free planar sections."""
    contrasts, ratios = [], []
    correlation = np.eye(3)
    diagnostics = []
    for axis, plane in enumerate(local_tracks):
        i, j = [a for a in range(3) if a != axis]
        samples = []
        censored = 0
        for grain, box in enumerate(ndimage.find_objects(plane), start=1):
            if box is None:
                continue
            coordinates = np.argwhere(plane[box] == grain)
            if len(coordinates) < MIN_SECTION_PIXELS:
                continue
            centered = coordinates - coordinates.mean(axis=0)
            covariance = centered.T @ centered / len(centered) + np.eye(2) / 12
            matrix = np.linalg.inv(covariance)
            samples.append((np.log(matrix[0, 0] / matrix[1, 1]),
                            matrix[0, 1] / np.sqrt(matrix[0, 0] * matrix[1, 1])))
            censored += int(any(s.start == 0 or s.stop == n for s, n in zip(box, plane.shape)))
        diagnostics.append({"plane_normal": axis, "footprints": len(samples), "touching_window_edge": censored})
        if samples:
            ratio, cross = np.median(samples, axis=0)
            contrast = np.zeros(3)
            contrast[i], contrast[j] = 1., -1.
            contrasts.append(contrast)
            ratios.append(ratio)
            correlation[i, j] = correlation[j, i] = cross
    if len(contrasts) < 2:
        return np.eye(3), diagnostics
    log_diagonal, *_ = np.linalg.lstsq(contrasts, ratios, rcond=None)
    root = np.exp(.5 * log_diagonal)
    matrix = correlation * root[:, None] * root[None, :]
    eigen, axes = np.linalg.eigh(matrix)
    eigen = np.maximum(eigen, eigen[-1] / AXIS_RATIO_CAP**2)
    eigen /= np.exp(np.mean(np.log(eigen)))
    return (axes * eigen) @ axes.T, diagnostics


def remesh(initial, eligible, records, precision):
    labels = initial.copy()
    max_stretch = 1 / np.sqrt(np.linalg.eigvalsh(precision)[0])
    changed = rejected = 0
    for record in records:
        grain = record["proposal_id"]
        radius = record["radius_voxels"]
        center = np.asarray(record["center_zyx"])
        extent = int(np.ceil(max(2., max_stretch) * radius)) + 1
        low = np.maximum(0, center - extent)
        high = np.minimum(initial.shape, center + extent + 1)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        local = labels[box]
        own = local == grain
        count = int(own.sum())
        if count == 0 or not own[tuple(center - low)]:
            continue
        available = eligible[box] & ((local == 0) | own)
        coordinates = np.argwhere(available)
        shifted = coordinates - (center - low)
        distances = np.einsum("ni,ij,nj->n", shifted, precision, shifted)
        radial = np.square(shifted).sum(axis=1)
        order = np.lexsort((radial, np.round(distances, 10)))[:count]
        chosen = np.zeros(local.shape, dtype=bool)
        chosen[tuple(coordinates[order].T)] = True
        if ndimage.label(chosen, structure=CONNECTIVITY)[1] != 1:
            rejected += 1
            continue
        changed += int(not np.array_equal(own, chosen))
        local[own] = 0
        local[chosen] = grain
    np.testing.assert_array_equal(np.bincount(labels.ravel()), np.bincount(initial.ravel()))
    np.testing.assert_array_equal(labels[~eligible], initial[~eligible])
    return labels, {"changed_grains": changed, "rejected_disconnected": rejected}


def neighbors(native, combined, grain):
    """Counts needed for exact single-voxel changes to distinct-label face area."""
    same = np.zeros(native.shape, np.int8)
    retained = np.zeros(native.shape, np.int8)
    degree = np.zeros(native.shape, np.int8)
    for axis in range(3):
        first = [slice(None)] * 3
        second = first.copy()
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        for a, b in ((tuple(first), tuple(second)), (tuple(second), tuple(first))):
            valid = (native[a] > 0) & (native[b] > 0)
            same[a] += valid & (combined[b] == grain)
            retained[a] += valid & (combined[b] == native[a])
            degree[a] += valid
    return same, retained, degree


def deform(initial, segment, eligible, records, *, inherited=False):
    labels = initial.copy()
    combined = np.where(labels > 0, segment.max() + labels, segment)
    grain_offset = int(segment.max())
    swaps = 0
    changed_grains = 0
    skipped_disconnected = 0
    for record in records:
        i = record["proposal_id"]
        r = record["radius_voxels"]
        point = np.array(record["center_zyx"])
        extent = int(np.ceil(r)) + MOVEMENT + 1
        start = np.maximum(0, point - extent)
        end = np.minimum(segment.shape, point + extent + 1)
        box = tuple(slice(a, b) for a, b in zip(start, end))
        local, prior, field = labels[box], segment[box], combined[box]
        own = local == i
        count = int(own.sum())
        center = tuple(point - start)
        if count == 0 or not own[center]:
            continue
        if ndimage.label(own, structure=CONNECTIVITY)[1] != 1:
            skipped_disconnected += 1
            continue
        distance2 = sum((d - p)**2 for d, p in zip(np.ogrid[box], point))
        potential = MOMENT_WEIGHT * distance2 / max(1., r*r)
        available = eligible[box] & (prior > 0) & (distance2 <= (r + MOVEMENT)**2)
        changed = False
        for _ in range(min(MAX_SWAPS, max(1, count // 5))):
            same, retain, degree = neighbors(prior, field, grain_offset + i)
            if inherited:
                add_cost = retain - same + potential
            else:
                add_cost = degree - 2 * same + potential
            add = ndimage.binary_dilation(own, structure=CONNECTIVITY) & available & (local == 0)
            remove = own & available & (same < degree)
            remove[center] = False
            a = np.argwhere(add)
            b = np.argwhere(remove)
            if not len(a) or not len(b):
                break
            ac, bc = add_cost[tuple(a.T)], add_cost[tuple(b.T)]
            order = np.argsort(-bc, kind="stable")
            chosen = None
            for j in order:
                good = (ac < bc[j] - 1e-7) & (np.abs(a - b[j]).sum(axis=1) > 1)
                if not good.any():
                    continue
                p = tuple(b[j])
                own[p] = False
                # Nonadjacent addition remains attached after removal.
                if ndimage.label(own, structure=CONNECTIVITY)[1] == 1:
                    k = np.argmin(np.where(good, ac, np.inf))
                    chosen = p, tuple(a[k])
                    break
                own[p] = True
            if chosen is None:
                break
            p, q = chosen
            own[q] = True
            local[p], local[q] = 0, i
            field[p], field[q] = prior[p], grain_offset + i
            swaps += 1
            changed = True
        changed_grains += int(changed)
    size = int(initial.max()) + 1
    np.testing.assert_array_equal(np.bincount(labels.ravel(), minlength=size),
                                  np.bincount(initial.ravel(), minlength=size))
    np.testing.assert_array_equal(labels[~eligible], initial[~eligible])
    return labels, {"swaps": swaps, "changed_grains": changed_grains,
                    "skipped_initially_disconnected": skipped_disconnected}


def evaluate(q, valid, truth, positions, *, ellipsoids=False):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, _ = shared_lattice_offsets(sections, masks)
    tracks, local_tracks = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposed = geometry_exposure(valid.shape, offsets)
    observed = geometry_exposure(valid.shape, positions)
    hidden = ~(exposed | observed)
    patches, _ = fit_patches(sections, tracks, offsets)
    base, _ = correct(base, prior, exposed, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    segment, _ = segment_grains(base, support, threshold=5., min_voxels=16)
    bank = representatives(sections, tracks)
    bank = bank[np.any(bank != 0, axis=1)]
    common = valid & (truth > 0) & (segment > 0)
    use = hidden & common
    angles = cr.misorientation_angle(q[use], base[use])
    unseen = np.where(valid & ~np.isin(truth, np.unique(truth[valid & observed])), truth, 0)
    rows = []
    if ellipsoids:
        precision, shape_diagnostics = section_precision(local_tracks)
    for seed_index, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        sizes, _ = population(tracks, support.shape, offsets, rng)
        spawn = int(rng.integers(0, 2**32 - 1))
        orientation = bank[rng.integers(0, len(bank), size=len(sizes) + 1)]
        insert, records = plant(support & ~exposed, offsets, sizes, np.random.default_rng(spawn),
                                net_seed=spawn, targeted=True, all_centers=True)
        insert = np.where(hidden, insert, 0)
        methods = {"spheres": (insert, {})}
        if ellipsoids:
            permutation = np.roll(np.arange(3), seed_index + 1)
            methods["section_ellipsoids"] = remesh(insert, hidden & support, records, precision)
            methods["permuted_ellipsoids"] = remesh(insert, hidden & support, records,
                                                     precision[np.ix_(permutation, permutation)])
        else:
            methods["compact_exchange"] = deform(insert, segment, hidden & support, records)
            methods["inherited_exchange"] = deform(insert, segment, hidden & support, records, inherited=True)
        outcomes = {}
        for name, (labels, diagnostics) in methods.items():
            proposed = labels[use] > 0
            angle = angles.copy()
            if proposed.any():
                angle[proposed] = cr.misorientation_angle(q[use][proposed], orientation[labels[use][proposed]])
            reconstructed = np.where(labels > 0, segment.max() + labels, segment)
            outcomes[name] = {**measure(reconstructed, truth, common, hidden, angle),
                              **detection(labels, unseen, use), **diagnostics,
                              "inserted_hidden_voxels": int(proposed.sum())}
        rows.append({"seed": seed, "methods": outcomes})
    result = {"positions": positions, "offsets": offsets, "hidden_common": int(use.sum()),
              "baseline": measure(segment, truth, common, hidden, angles), "runs": rows}
    if ellipsoids:
        result["section_precision"] = precision.tolist()
        result["section_diagnostics"] = shape_diagnostics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ellipsoids", action="store_true", help="Use pooled section ellipsoids and the axis null.")
    options = parser.parse_args()
    destination = ELLIPSOID_OUTPUT if options.ellipsoids else OUTPUT
    original = {w["specimen"]: w for w in json.loads(INSTANCE_OUTPUT.read_text(encoding="utf-8"))["windows"]}
    output = {"windows": []}
    if options.ellipsoids:
        output.update(axis_ratio_cap=AXIS_RATIO_CAP, minimum_section_pixels=MIN_SECTION_PIXELS)
    else:
        output.update(movement_voxels=MOVEMENT, moment_weight=MOMENT_WEIGHT, maximum_swaps=MAX_SWAPS)
    for name, origin, arrays in cases():
        if name not in original:
            continue
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        assert hashes == original[name]["source_sha256"]
        window = {"specimen": name, "origin": origin, "source_sha256": hashes, "rows": []}
        output["windows"].append(window)
        for old in original[name]["rows"]:
            row = evaluate(*arrays, old["positions"], ellipsoids=options.ellipsoids)
            assert list(row["offsets"]) == old["offsets"] and row["hidden_common"] == old["hidden_common"]
            assert row["baseline"] == old["baseline"]
            for run, previous in zip(row["runs"], old["placements"], strict=True):
                assert run["seed"] == previous["seed"]
                archived = previous["methods"]["full_slot_clearance"]
                assert all(archived[k] == v for k, v in run["methods"]["spheres"].items())
            window["rows"].append(row)
            print(name, row["positions"],
                  {k: sum(p["methods"][k]["matched_iou25"] for p in row["runs"])
                   for k in row["runs"][0]["methods"]}, flush=True)
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(destination)


if __name__ == "__main__":
    main()
