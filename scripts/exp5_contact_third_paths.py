"""Test whether paths from measured grain tracks resolve third-grain contact decisions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_contact_held_plane_gate import build, true_identity_map
from exp5_contact_third_candidate import (
    OUTPUT as BASELINE, NEAREST_GAP_VOXELS, measured_distances, third_options,
)
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_rooted_partition import (
    PRIOR_CROSSING_EXTRA, TRACE_CROSSING_EXTRA, graph_edges, symmetric_graph,
)
from exp5_scout_planes import cases, geometry_exposure
from exp5_screened_partition import conductances, representatives
from grains import segment_grains


OUTPUT = Path("results/exp5/contact_third_paths.json")
REACH = 24.


def path_costs(support, prior, patches, tracks, offsets, xyz, candidates, direct):
    """Find shortest paths of at most REACH for each target and candidate track."""
    left, right, crossing, trace = graph_edges(support, prior, conductances(support, prior, patches))
    graphs = (
        symmetric_graph(support.size, left, right, np.ones(len(left))),
        symmetric_graph(support.size, left, right, 1 + PRIOR_CROSSING_EXTRA * crossing
                        + TRACE_CROSSING_EXTRA * trace),
    )
    targets = np.ravel_multi_index(xyz.T, support.shape)
    result = [np.full(candidates.shape, np.inf) for _ in graphs]
    for grain in np.unique(candidates):
        if grain <= 0:
            continue
        rows, cols = np.nonzero((candidates == grain) & (direct <= REACH))
        if not len(rows):
            continue
        points = np.concatenate([np.insert(np.argwhere(plane == grain), axis, offsets[axis], axis=1)
                                 for axis, plane in enumerate(tracks)])
        points = points[support[tuple(points.T)]]
        roots = np.unique(np.ravel_multi_index(points.T, support.shape)).astype(np.int32)
        if not len(roots):
            continue
        for graph, costs in zip(graphs, result):
            distances = dijkstra(graph, directed=True, indices=roots, min_only=True, limit=REACH)
            costs[rows, cols] = distances[targets[rows]]
    return result


def rank(candidates, distances):
    third = distances[:, 2:]
    order = np.argsort(third, axis=1, kind="stable")
    available = np.isfinite(np.take_along_axis(third, order, axis=1))
    shortlist = np.where(available, np.take_along_axis(candidates[:, 2:], order, axis=1), 0)
    best_distance = np.take_along_axis(third, order[:, :1], axis=1)[:, 0]
    choose = (shortlist[:, 0] > 0) & (best_distance + NEAREST_GAP_VOXELS <= distances[:, :2].min(axis=1))
    return shortlist, np.where(choose, shortlist[:, 0], candidates[:, 1])


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, _ = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    local, _ = correct(base, prior, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    locked = exposure | np.any(base != local, axis=-1)
    offers, _, _, _ = build(support, prior, locked, tracks, offsets)
    xyz = np.argwhere(offers > 0)
    locations = tuple(xyz.T)
    original, nominal = prior[locations], offers[locations]
    distances, scale = measured_distances(tracks, offsets, xyz)
    nearest_extra, _, _, _ = third_options(distances, original, nominal, scale)
    candidates = np.column_stack((original, nominal, nearest_extra))
    direct = np.take_along_axis(distances.min(axis=0), candidates, axis=1)
    uniform, weighted = path_costs(support, prior, patches, tracks, offsets, xyz, candidates, direct)
    np.testing.assert_array_less(np.where(np.isfinite(uniform), direct - 1e-8, 0),
                                np.where(np.isfinite(uniform), uniform, 1))
    np.testing.assert_array_equal(np.isfinite(weighted) & ~np.isfinite(uniform), False)
    finite = np.isfinite(weighted)
    np.testing.assert_array_less(uniform[finite] - 1e-8, weighted[finite])
    direct[direct > REACH] = np.inf
    ranks = {name: rank(candidates, cost) for name, cost in
             (("direct", direct), ("uniform", uniform), ("weighted", weighted))}
    preds = {"nominal": nominal, **{k: v[1] for k, v in ranks.items()}}
    bank = representatives(sections, tracks)
    common = valid & (truth > 0)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    parts = {}
    for name, predicted in preds.items():
        field = local.copy()
        field[locations] = bank[predicted]
        np.testing.assert_array_equal(field[locked], local[locked])
        match = next((parts[k][1] for k in parts if np.array_equal(preds[k], predicted)), None)
        part = match if match is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        parts[name] = (field, part)
        common &= part > 0
    identity = true_identity_map(tracks, truth, positions)
    reference = truth[locations]
    linked = ((hidden & common)[locations] & (identity[original] > 0) & (identity[nominal] > 0)
              & (identity[original] != identity[nominal]))
    nominal_right = identity[nominal] == reference
    outside = linked & (identity[original] != reference) & ~nominal_right
    ranked = {}
    for name, (shortlist, predicted) in ranks.items():
        right = identity[predicted] == reference
        ranked[name] = {
            "top1": int((outside & (identity[shortlist[:, 0]] == reference)).sum()),
            "top3": int((outside & (identity[shortlist] == reference[:, None]).any(axis=1)).sum()),
            "covered": int((shortlist[:, 0] > 0).sum()),
            "changed": int((predicted != nominal).sum()),
            "rescued": int((outside & right).sum()),
            "lost": int((linked & nominal_right & ~right).sum()),
            "correct": int((linked & right).sum()),
        }
    return {
        "positions": positions, "offsets": offsets, "offers": len(xyz),
        "mapped_pair": int(linked.sum()), "outside_pair": int(outside.sum()),
        "nominal_correct": int((linked & nominal_right).sum()),
        "common_hidden": int((common & hidden).sum()), "ranked": ranked,
        "metrics": {k: score(field, part, q, truth, common, hidden) for k, (field, part) in parts.items()},
    }


def main():
    baseline = {w["specimen"]: w for w in json.loads(BASELINE.read_text(encoding="utf-8"))["windows"]}
    output = {"reach": REACH, "gap": NEAREST_GAP_VOXELS, "prior_crossing_extra": PRIOR_CROSSING_EXTRA,
              "trace_crossing_extra": TRACE_CROSSING_EXTRA, "windows": []}
    for name, origin, arrays in cases():
        if name not in baseline:
            continue
        hashes = [hashlib.sha256(array.tobytes()).hexdigest() for array in arrays]
        assert hashes == baseline[name]["source_sha256"]
        window = {"specimen": name, "origin": origin, "source_sha256": hashes, "rows": []}
        output["windows"].append(window)
        for old in baseline[name]["rows"]:
            row = evaluate(*arrays, old["positions"])
            assert row["offers"] == old["original_offers"]
            assert list(row["offsets"]) == old["offsets"]
            assert row["common_hidden"] == old["common_hidden"]
            assert row["nominal_correct"] == old["identity"]["nominal_correct"]
            assert row["metrics"]["nominal"] == old["metrics"]["nominal"]
            window["rows"].append(row)
            print(name, row["positions"], row["ranked"], flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
