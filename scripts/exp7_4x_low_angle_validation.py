"""Retain candidate 3–5 degree interfaces only if a step predicts held ribbon samples."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from exp4_external import load_input
from exp7_4x_observed_segmentation import score
from exp7_4x_tight_segmentation import evaluate
from exp7_4x_tight_segmentation_external import SPECIMENS
from exp7_frozen_4x_grain_geometry import archives, cube
from observed import _section_labels
from section_flow import cubic_features


OUTPUT = Path("results/exp4/frozen_4x_low_angle_validation.json")
MIN_PER_HALF = 4
MIN_RELATIVE_GAIN = .20


def ribbon_support(parent, child, *, collect_ribbons=True):
    """Collect candidate boundaries and non-void ribbons with two pixels on either side."""
    all_edges, ribbons = {}, {}
    for axis, size in enumerate(child.shape):
        left, right = [slice(None)] * 2, [slice(None)] * 2
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        a, b = child[left], child[right]
        eligible = (a > 0) & (b > 0) & (a != b) & (parent[left] == parent[right])
        for pos in np.argwhere(eligible):
            point = tuple(pos)
            labels = (int(a[point]), int(b[point]))
            key = tuple(sorted(labels))
            end = pos.copy()
            end[axis] += 1
            all_edges.setdefault(key, []).append((point, tuple(end)))
            if not collect_ribbons or pos[axis] == 0 or pos[axis] + 2 >= size:
                continue
            indices = np.repeat(pos[None], 4, axis=0)
            indices[:, axis] += np.arange(-1, 3)
            if tuple(child[tuple(indices.T)]) != (labels[0], labels[0], labels[1], labels[1]):
                continue
            ribbons.setdefault(key, []).append(indices if labels == key else indices[::-1])
    return all_edges, ribbons


def step_gain(ribbons, features):
    """Compare an affine drift and an affine drift plus a discontinuity on disjoint pixels."""
    if len(ribbons) < 2 * MIN_PER_HALF:
        return None
    points = np.asarray(ribbons)
    centers = points[:, 1:3].mean(axis=1)
    axis = int(np.argmax(np.ptp(centers, axis=0)))
    blocks = np.argsort(centers[:, axis], kind="stable")
    left, right = np.split(blocks, [len(blocks) // 2])
    if centers[left[-1], axis] == centers[right[0], axis]:
        return None
    gains = []
    for train_indices, test_indices in ((left, right), (right, left)):
        test = points[test_indices]
        train = points[train_indices]
        test_ids = np.ravel_multi_index(test.reshape(-1, 2).T, features.shape[:2])
        train_ids = np.ravel_multi_index(train.reshape(-1, 2).T, features.shape[:2])
        disjoint = ~np.isin(train_ids, test_ids).reshape(-1, 4).any(axis=1)
        train = train[disjoint]
        if len(train) < MIN_PER_HALF:
            return None

        origin = train.mean(axis=(0, 1))
        def design(coords):
            xy = coords.reshape(-1, 2)
            side = np.tile((0., 0., 1., 1.), len(coords))
            return np.column_stack((np.ones(len(xy)), xy - origin, side)), features[tuple(xy.T)]

        a, q_train = design(train)
        b, q_test = design(test)
        smooth, _, smooth_rank, _ = np.linalg.lstsq(a[:, :3], q_train, rcond=None)
        step, _, step_rank, _ = np.linalg.lstsq(a, q_train, rcond=None)
        if smooth_rank < 3 or step_rank < 4:
            return None
        old = np.sum((q_test - b[:, :3] @ smooth)**2)
        new = np.sum((q_test - b @ step)**2)
        if old <= 1e-12:
            return None
        gains.append(float((old - new) / old))
    return min(gains)


def merge_rejected(child, rejected):
    a, b = np.asarray(list(rejected), dtype=int).reshape(-1, 2).T
    n = int(child.max()) + 1
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False)[1][child]


def inspected(section, valid):
    parent = _section_labels(section, valid, 5.)
    child = _section_labels(section, valid, 3.)
    edges, ribbons = ribbon_support(parent, child)
    if not edges:
        return parent, parent, child, []
    features = cubic_features(section).astype(np.float64)
    reviews, rejected = [], []
    for pair, boundary in edges.items():
        gain = step_gain(ribbons.get(pair, []), features)
        keep = gain is not None and gain >= MIN_RELATIVE_GAIN
        if not keep:
            rejected.append(pair)
        reviews.append((pair, boundary, gain, keep))
    selected = merge_rejected(child, rejected)
    assert np.array_equal(selected > 0, valid)
    return selected, parent, child, reviews


def rule(section, valid):
    return inspected(section, valid)[0]


def original_rule(section, valid):
    return _section_labels(section, valid, 5.)


def observe(q, valid, ref, keep):
    counters = dict.fromkeys(("pairs", "eligible_pairs", "accepted_pairs", "proposed_edges",
                              "proposed_truth_edges", "scored_edges", "scored_truth_edges",
                              "accepted_edges", "accepted_truth_edges", "retained_edges",
                              "retained_truth_edges"), 0)
    metrics = {name: {} for name in ("baseline", "tight", "validated")}
    for z in keep:
        chosen, parent, child, reviewed = inspected(q[z], valid[z])
        use = valid[z] & (ref[z] > 0)
        for name, labels in (("baseline", parent), ("tight", child), ("validated", chosen)):
            for key, value in score(labels, ref[z], use).items():
                metrics[name][key] = metrics[name].get(key, 0) + value
        for _, edges, gain, accepted in reviewed:
            counters["pairs"] += 1
            counters["eligible_pairs"] += int(gain is not None)
            counters["accepted_pairs"] += int(accepted)
            for a, b in edges:
                if not (use[a] and use[b]):
                    continue
                actual = int(ref[z][a] != ref[z][b])
                counters["proposed_edges"] += 1
                counters["proposed_truth_edges"] += actual
                if gain is not None:
                    counters["scored_edges"] += 1
                    counters["scored_truth_edges"] += actual
                if accepted:
                    counters["accepted_edges"] += 1
                    counters["accepted_truth_edges"] += actual
                if chosen[a] != chosen[b]:
                    counters["retained_edges"] += 1
                    counters["retained_truth_edges"] += actual
    return metrics, counters


def external_cases():
    for material, (source, audit) in SPECIMENS.items():
        q, mask, lab, _, digest = load_input(Path("data/processed") / source, Path("_audit") / audit)
        file = Path(f"results/exp4/linked_sections_{material}_4x.json")
        archive = json.loads(file.read_text(encoding="utf-8"))
        if "input_sha256" in archive:
            assert archive["input_sha256"] == digest
        for row in archive["windows"]:
            record = {**row, "keep": archive["keep"]}
            yield material, file, record, cube((q, mask, lab), row["origin_zyx"], 64), (1., 1., 1.)


def save(rows, complete):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(OUTPUT)


def main():
    rows = []
    for name, archive, old, arrays, spacing in chain(archives(), external_cases()):
        keep = np.asarray(old["keep"])
        with threadpool_limits(limits=2):
            observed, audit = observe(*arrays, keep)
            chosen = rule if audit["accepted_pairs"] else original_rule
            hidden, count = evaluate(*arrays, keep, spacing, old, section_rule=chosen)
        assert count == old["paired_hidden_voxels"]
        hidden["validated_step"] = hidden.pop("tight_segmentation")
        rows.append({"specimen": name, "archive": archive.name, "origin_zyx": old["origin_zyx"],
                     "paired_hidden_voxels": count, "observed": observed, "boundary_audit": audit,
                     "hidden": hidden})
        save(rows, complete=False)
        print(name, old["origin_zyx"], audit["accepted_pairs"], audit["pairs"], flush=True)
    assert len(rows) == 60
    save(rows, complete=True)


if __name__ == "__main__":
    main()
