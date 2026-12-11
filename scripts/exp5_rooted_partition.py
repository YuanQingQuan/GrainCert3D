"""Compare rooted geodesic partitions and surgical repair on three measured sections."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import correct, fit_patches, PATCH_RADIUS, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import conductances, CONDUCTANCE_CUT, paired_slices
from grains import segment_grains


OUTPUT = Path("results/exp5/rooted_partition.json")
SPECIMENS = {"E309L", "NIST_IN718", "BeladiFerrite", "Al1050", "Al6016-T4"}
PRIOR_CROSSING_EXTRA = 2.
TRACE_CROSSING_EXTRA = 4.


def graph_edges(support, labels, barriers):
    coordinates = np.arange(support.size, dtype=np.int32).reshape(support.shape)
    left, right, label_crossing, trace_crossing = [], [], [], []
    for a in range(3):
        i, j = paired_slices(a)
        use = support[i] & support[j]
        left.append(coordinates[i][use])
        right.append(coordinates[j][use])
        label_crossing.append(labels[i][use] != labels[j][use])
        trace_crossing.append(barriers[a][use] == CONDUCTANCE_CUT)
    return tuple(np.concatenate(arrays) for arrays in (left, right, label_crossing, trace_crossing))


def symmetric_graph(n, a, b, cost):
    return csr_matrix((np.tile(cost, 2), (np.r_[a, b], np.r_[b, a])), shape=(n, n))


def topology(support, seeds, lab, left, right):
    """Count assignments lacking a path of the same grain to a measured voxel."""
    flat = lab.ravel()
    intra = flat[left] == flat[right]
    graph = symmetric_graph(flat.size, left[intra], right[intra], np.ones(int(intra.sum()), dtype=np.int8))
    _, components = connected_components(graph, directed=False)
    flat_support = support.ravel()
    rooted_components = np.unique(components[seeds.ravel()])
    rooted = np.isin(components, rooted_components) & flat_support
    count = np.unique(components[flat_support]).size
    return rooted.reshape(support.shape), {
        "components": int(count), "rooted_components": int(rooted_components.size),
        "unrooted_voxels": int((flat_support & ~rooted).sum()),
    }


def forest(base, assignment, support, source_mask, edges, cost):
    left, right = edges
    graph = symmetric_graph(support.size, left, right, cost)
    seeds = np.flatnonzero(source_mask)
    distance, predecessor, origin = dijkstra(graph, indices=seeds, min_only=True, return_predecessors=True)
    covered = np.isfinite(distance)
    active = np.flatnonzero(covered & (predecessor >= 0))
    if not (np.all(distance[predecessor[active]] < distance[active])
            and np.array_equal(origin[active], origin[predecessor[active]])):
        raise AssertionError("Propagation did not produce a consistent rooted forest")
    labels = assignment.copy().ravel()
    labels[covered] = labels[origin[covered]]
    change = covered & (labels != assignment.ravel())
    prediction = base.copy().reshape(-1, 4)
    prediction[change] = base.reshape(-1, 4)[origin[change]]
    return prediction.reshape(base.shape), labels.reshape(assignment.shape)


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    locked = np.zeros_like(exposure)
    for axis, offset in enumerate(offsets):
        np.moveaxis(locked, axis, 0)[offset] |= masks[axis]
    patches, _ = fit_patches(sections, tracks, offsets)
    tangent, _ = correct(base, assignment, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    barriers = conductances(support, assignment, patches)
    left, right, prior, trace = graph_edges(support, assignment, barriers)
    rooted, baseline_topology = topology(support, locked, assignment, left, right)
    methods = {"transport": base, "local_tangent": tangent}
    topology_rows = {"transport": baseline_topology}
    runtime = {}
    for name, seeds, cost in (
        ("uniform_rooted", locked, np.ones(len(left))),
        ("prior_rooted", locked, 1 + PRIOR_CROSSING_EXTRA * prior),
        ("trace_rooted", locked, 1 + PRIOR_CROSSING_EXTRA * prior + TRACE_CROSSING_EXTRA * trace),
        ("repair_orphans", rooted, 1 + PRIOR_CROSSING_EXTRA * prior + TRACE_CROSSING_EXTRA * trace),
    ):
        start = perf_counter()
        field, labels = forest(base, assignment, support, seeds, (left, right), cost)
        runtime[name] = perf_counter() - start
        methods[name] = field
        _, topology_rows[name] = topology(support, locked, labels, left, right)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    common = valid & (truth > 0)
    labels = {}
    for name, field in methods.items():
        np.testing.assert_array_equal(field[locked], nearest[0][locked])
        part, _ = segment_grains(field, support, threshold=5., min_voxels=16)
        labels[name] = part
        common &= part > 0
    result = {}
    for name, field in methods.items():
        pred = labels[name]
        physical_support = support & (pred > 0)
        on_partition = physical_support.ravel()[left] & physical_support.ravel()[right]
        _, resegmented_topology = topology(physical_support, locked & physical_support, pred,
                                           left[on_partition], right[on_partition])
        result[name] = {
            **score(field, pred, q, truth, common, hidden),
            "changed_hidden_voxels": int((hidden & common & np.any(field != base, axis=-1)).sum()),
            "resegmented_topology": resegmented_topology,
        }
    return {"positions": positions, "offsets": offsets, "registration": registration, "patches": len(patches),
            "hidden_common_voxels": int((common & hidden).sum()), "tracked_topology": topology_rows,
            "seconds": runtime, "methods": result}


def main():
    output = {"prior_crossing_extra": PRIOR_CROSSING_EXTRA, "trace_crossing_extra": TRACE_CROSSING_EXTRA,
              "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        output["windows"].append(entry)
        for numerator, denominator in SCOUT_FRACTIONS:
            positions = tuple(n * numerator // denominator if a == 0 else n // 2
                              for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, row["tracked_topology"]["transport"]["unrooted_voxels"],
                  {k: round(v["face_f1"], 4) for k, v in row["methods"].items()}, flush=True)
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
