"""Test whether surgical connectivity repair restores 4× grain identities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra
from threadpoolctl import threadpool_limits

from exp4_section_flow import sampled_c2
from exp5_rooted_partition import symmetric_graph
from exp7_frozen_4x_grain_geometry import (
    archives, components, contact_pairs, cr, mx, reconstruct, score_geometry, shapes,
)
from section_flow import orientations_from_sections


OUTPUT = Path("results/exp4/frozen_4x_rooted_repair.json")
METHODS = ("uniform_repair", "bounded_guided_repair")


def neighbor_edges(shape, support):
    indices = np.arange(support.size, dtype=np.int32).reshape(shape)
    left, right = [], []
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        paired = support[a] & support[b]
        left.append(indices[a][paired])
        right.append(indices[b][paired])
    return np.concatenate(left), np.concatenate(right)


def roots(labels, measured):
    connected = components(labels, connectivity=1)
    rooted_ids = np.unique(connected[measured & (labels > 0)])
    attached = np.isin(connected, rooted_ids)
    return attached, int(connected.max() - len(rooted_ids))


def repair(labels, bounded, keep):
    # Freeze every rooted voxel. Only an unobserved, unrooted voxel can change.
    measured = np.zeros(labels.shape, dtype=bool)
    measured[keep] = True
    rooted, before = roots(labels, measured)
    open_mask = (labels > 0) & ~rooted
    output = {}
    if not open_mask.any():
        return {name: labels.copy() for name in METHODS}, {"before": before, "open_voxels": 0}
    left, right = neighbor_edges(labels.shape, labels > 0)
    moving = open_mask.ravel()
    active = moving[left] | moving[right]
    left, right = left[active], right[active]
    seeds = np.unique(np.r_[left[~moving[left]], right[~moving[right]]])
    if not len(seeds):
        return {name: labels.copy() for name in METHODS}, {"before": before, "open_voxels": int(moving.sum())}
    flat = labels.ravel()
    guide = bounded.ravel()
    for name, cost in (
        (METHODS[0], np.ones(len(left), dtype=np.float64)),
        (METHODS[1], 1.0 + (guide[left] != guide[right]) + (flat[left] != flat[right])),
    ):
        graph = symmetric_graph(flat.size, left, right, cost)
        distance, previous, origin = dijkstra(graph, indices=seeds, min_only=True,
                                              return_predecessors=True)
        reachable = moving & np.isfinite(distance)
        assert (distance[previous[reachable]] < distance[reachable]).all()
        assert np.array_equal(origin[previous[reachable]], origin[reachable])
        candidate = labels.copy().ravel()
        candidate[reachable] = flat[origin[reachable]]
        candidate = candidate.reshape(labels.shape)
        attached, _ = roots(candidate, measured)
        assert attached.ravel()[reachable].all()
        assert np.array_equal(candidate[~open_mask], labels[~open_mask])
        output[name] = candidate
    return output, {"before": before, "open_voxels": int(open_mask.sum())}


def evaluate(q, valid, reference, keep, spacing, recorded):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    arms = reconstruct(measured, valid[keep], keep, valid.shape)
    common = valid & (reference > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    for _, labels, _ in arms.values():
        common &= labels > 0
    use = common & hidden
    assert int(use.sum()) == recorded["paired_hidden_voxels"]

    _, base, _ = arms["linked_centroid"]
    _, guide, _ = arms["bounded_flow"]
    repaired, audit = repair(base, guide, keep)
    arms = {name: arms[name][:2] for name in ("bounded_flow", "linked_centroid")}
    for name, labels in repaired.items():
        fields = base[keep]
        assert np.array_equal(labels[keep], fields)
        change = labels != base
        assert not change[keep].any()
        assert np.array_equal(labels > 0, base > 0)
        field = arms["linked_centroid"][0]
        if change.any():
            field = field.copy()
            update = orientations_from_sections(measured, fields, keep, labels)
            field[change] = update[change]
        arms[name] = (field, labels)

    truth = components(np.where(common, reference, 0), connectivity=1)
    target_edges = contact_pairs(truth, hidden)
    target_shapes = shapes(truth, hidden, spacing)
    reference_c2 = sampled_c2(reference, common, hidden)
    result = {}
    for name, (field, labels) in arms.items():
        assert np.array_equal(field[keep], measured)
        f1 = mx.interface_face_scores(labels, reference, common, hidden)["exact_f1_micro"]
        angle = float(cr.misorientation_angle(field[use], q[use]).mean())
        if name in recorded["metrics"]:
            assert f1 == recorded["metrics"][name]["face_f1"]
            assert np.isclose(angle, recorded["metrics"][name]["hidden_deg"], rtol=0, atol=1e-6)
        distances = sampled_c2(labels, common, hidden) - reference_c2
        changed = labels != base
        _, unrooted = roots(labels, ~hidden)
        result[name] = {"face_f1": f1, "hidden_deg": angle,
                        "c2_rmse_zyx": np.sqrt(np.mean(distances**2, axis=1)).tolist(),
                        "unrooted_components": unrooted,
                        "changed_voxels": int(changed.sum()),
                        "changed_scored_voxels": int((changed & use).sum()),
                        **score_geometry(labels, truth, common, hidden, spacing, target_edges, target_shapes)}
    return result, audit


def main():
    rows = []
    for specimen, path, record, arrays, spacing in archives():
        with threadpool_limits(limits=2):
            scores, audit = evaluate(*arrays, np.asarray(record["keep"]), spacing, record)
        rows.append({"specimen": specimen, "archive": path.name,
                     "origin_zyx": record["origin_zyx"],
                     "input_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
                     "candidate_mask": audit, "metrics": scores})
        temporary = OUTPUT.with_suffix(".tmp")
        temporary.write_text(json.dumps({"complete": False, "rows": rows}, indent=2, allow_nan=False),
                             encoding="utf-8")
        temporary.replace(OUTPUT)
        print(specimen, record["origin_zyx"], audit, flush=True)
    assert len(rows) == 51
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps({"complete": True, "rows": rows}, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
