"""Fuse two-section evidence on connected components with fixed measured anchors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_edit_oracle import face_edit_scores
from exp5_rooted_partition import symmetric_graph
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_section_reach import off_axis_errors
from exp5_two_section_face_agreement import estimate
from exp5_two_section_partition_fusion import edge_slices


OUTPUT = Path("results/exp5/two_section_component_fusion.json")
MIN_CONTACT = 4


def graph(baseline, pairs):
    index = np.arange(baseline.size, dtype=np.int32).reshape(baseline.shape)
    left, right, support_count, vote_count = [], [], [], []
    for axis in range(3):
        a, b = edge_slices(axis)
        valid = (baseline[a] > 0) & (baseline[b] > 0)
        left.append(index[a][valid])
        right.append(index[b][valid])
        ends = [(pair[a][valid], pair[b][valid]) for pair in pairs]
        known = [(x > 0) & (y > 0) for x, y in ends]
        support_count.append(np.count_nonzero(known, axis=0))
        vote_count.append(np.count_nonzero([k & (x != y) for k, (x, y) in zip(known, ends)], axis=0))
    return tuple(np.concatenate(group) for group in (left, right, support_count, vote_count))


def atomize(flat, left, right, forbidden, locked):
    within = flat[left] == flat[right]

    def components(cut):
        use = within & ~cut
        adjacency = symmetric_graph(len(flat), left[use], right[use], np.ones(int(use.sum()), np.int8))
        return connected_components(adjacency, directed=False)[1]

    locked_points = np.flatnonzero(locked & (flat > 0))
    atoms = components(forbidden)
    memberships = np.unique(np.column_stack((flat[locked_points], atoms[locked_points])), axis=0)
    blocked_ids = np.flatnonzero(np.bincount(memberships[:, 0], minlength=flat.max() + 1) > 1)
    if len(blocked_ids):
        forbidden = forbidden & ~(within & np.isin(flat[left], blocked_ids))
        atoms = components(forbidden)
    memberships = np.unique(np.column_stack((flat[locked_points], atoms[locked_points])), axis=0)
    assert len(memberships) == len(np.unique(memberships[:, 0]))
    root_id = np.zeros(int(atoms.max()) + 1, dtype=np.int32)
    root_id[memberships[:, 1]] = memberships[:, 0]
    return atoms, root_id, forbidden, len(blocked_ids)


def materialize(atoms, roots, anchors, flat):
    final = np.where(anchors[roots] > 0, anchors[roots], int(flat.max()) + roots + 1)
    return np.where(flat > 0, final[atoms], 0)


def merge_atoms(atoms, anchors, left, right, support, votes, forbidden):
    a, b = atoms[left], atoms[right]
    between = a != b
    compact = np.column_stack((np.minimum(a[between], b[between]), np.maximum(a[between], b[between])))
    contacts, inverse, count = np.unique(compact, axis=0, return_inverse=True, return_counts=True)
    accept_faces = (support == 3) & (votes == 0)
    accepted_count = np.bincount(inverse[accept_faces[between]], minlength=len(count))
    constrained = np.bincount(inverse[forbidden[between]], minlength=len(count)) > 0
    possible = (accepted_count == count) & (count >= MIN_CONTACT)
    order = np.flatnonzero(possible)
    order = order[np.argsort(-count[order], kind="stable")]
    parent = np.arange(len(anchors))
    anchors = anchors.copy()
    excludes = {}
    for i, j in contacts[constrained]:
        excludes.setdefault(int(i), set()).add(int(j))
        excludes.setdefault(int(j), set()).add(int(i))

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return int(k)

    merges = anchor_rejections = constraint_rejections = 0
    for i, j in contacts[order]:
        i, j = find(i), find(j)
        if i == j:
            continue
        if anchors[i] and anchors[j] and anchors[i] != anchors[j]:
            anchor_rejections += 1
            continue
        if any(find(k) == j for k in excludes.get(i, ())):
            constraint_rejections += 1
            continue
        if len(excludes.get(i, ())) < len(excludes.get(j, ())):
            i, j = j, i
        parent[j] = i
        anchors[i] = max(anchors[i], anchors[j])
        if j in excludes:
            excludes.setdefault(i, set()).update(excludes.pop(j))
        merges += 1
    return np.array([find(k) for k in range(len(parent))]), anchors, {
        "proposed_component_contacts": len(order), "accepted_component_merges": merges,
        "measured_anchor_conflicts": anchor_rejections, "unanimous_separator_conflicts": constraint_rejections,
    }


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    _, base = estimate(sections, masks, offsets)
    pairs = [estimate(sections, masks, offsets, omit=a)[1] for a in range(3)]
    lock = geometry_exposure(valid.shape, offsets)
    left, right, support, votes = graph(base, pairs)
    original = base.ravel()
    within = original[left] == original[right]
    baseline_graph = symmetric_graph(base.size, left[within], right[within], np.ones(int(within.sum()), np.int8))
    _, parts = connected_components(baseline_graph, directed=False)
    flat = np.where(original > 0, parts + 1, 0)
    connected = flat.reshape(base.shape)
    atoms, anchors, forbidden, restored = atomize(flat, left, right, (support == 3) & (votes == 3), lock.ravel())
    parents, merged_anchors, merge_diagnostics = merge_atoms(atoms, anchors, left, right, support, votes, forbidden)
    labels = {
        "baseline": base,
        "connected_baseline": connected,
        "split_only": materialize(atoms, np.arange(len(anchors)), anchors, flat).reshape(base.shape),
        "component_fusion": materialize(atoms, parents, merged_anchors, flat).reshape(base.shape),
    }
    common = valid & (truth > 0) & (base > 0)
    hidden = ~(lock | geometry_exposure(valid.shape, positions))
    metrics = {}
    for name, field in labels.items():
        if name != "baseline":
            np.testing.assert_array_equal(field[lock], connected[lock])
        prediction = field.ravel()
        boundary = prediction[left] != prediction[right]
        metrics[name] = {
            "face_f1": face_edit_scores(field, truth, common, hidden, {})["face_f1"],
            "axis_c2_rmse_zyx": long_range_scores(field, truth, common, hidden),
            "off_axis_c2_rmse": off_axis_errors(field, truth, common, hidden),
            "partition_grains": int(np.unique(field[field > 0]).size),
            "changed_faces": int(np.count_nonzero(boundary != (flat[left] != flat[right]))),
        }
    return {"positions": positions, "offsets": offsets, "registration": registration,
            "common_hidden_voxels": int((common & hidden).sum()), "restored_measured_grains": restored,
            "preexisting_disconnected_labels": int(np.unique(flat[flat > 0]).size - np.unique(original[original > 0]).size),
            **merge_diagnostics, "metrics": metrics}


def main():
    result = {"minimum_contact_faces": MIN_CONTACT, "windows": []}
    for name, origin, arrays in cases():
        rows = []
        result["windows"].append({"specimen": name, "origin": origin, "rows": rows,
                                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        for m, n in SCOUT_FRACTIONS:
            positions = tuple(k*m//n if a == 0 else k//2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            rows.append(row)
            print(name, positions, row["accepted_component_merges"],
                  {k: round(v["face_f1"], 6) for k, v in row["metrics"].items()}, flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
