"""Test if full native data contains a genuine 3° path around proposed 4× cuts."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from exp7_4x_low_angle_validation import external_cases, ribbon_support
from exp7_frozen_4x_grain_geometry import archives
from grains import axis_misorientation
from observed import _section_labels


OUTPUT = Path("results/exp4/frozen_4x_low_angle_native_path.json")


def graphs(q, valid):
    ids = np.arange(valid.size, dtype=np.int32).reshape(valid.shape)
    joins = {limit: ([], []) for limit in (2., 3., 4.)}
    for axis in range(3):
        a, b = [slice(None)]*3, [slice(None)]*3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        active = valid[a] & valid[b]
        angles = axis_misorientation(q, valid, axis)
        for limit, (left, right) in joins.items():
            use = active & (angles <= limit)
            left.append(ids[a][use])
            right.append(ids[b][use])
    result = {}
    for limit, (left, right) in joins.items():
        a, b = np.concatenate(left), np.concatenate(right)
        graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(ids.size, ids.size))
        result[limit] = connected_components(graph, directed=False)[1].reshape(valid.shape)
    return result


def evaluate(q, valid, ref, keep):
    total = {"proposed": 0, "reference": 0}
    for a in (2, 3, 4):
        total[f"connected_{a}"] = total[f"connected_reference_{a}"] = 0
    boundaries = []
    for z in keep:
        loose = _section_labels(q[z], valid[z], 5.)
        tight = _section_labels(q[z], valid[z], 3.)
        groups, _ = ribbon_support(loose, tight, collect_ribbons=False)
        for edges in groups.values():
            for a, b in edges:
                aa, bb = (int(z), *a), (int(z), *b)
                if (ref[aa] > 0) and (ref[bb] > 0):
                    boundaries.append((aa, bb))
    if not boundaries:
        return total
    native = graphs(q, valid)
    for a, b in boundaries:
        actual = int(ref[a] != ref[b])
        total["proposed"] += 1
        total["reference"] += actual
        for limit, labels in native.items():
            linked = int(labels[a] == labels[b])
            key = int(limit)
            total[f"connected_{key}"] += linked
            total[f"connected_reference_{key}"] += actual * linked
    return total


def main():
    rows = []
    for name, path, old, raw, _ in chain(archives(), external_cases()):
        with threadpool_limits(limits=2):
            counts = evaluate(*raw, old["keep"])
        rows.append({"specimen": name, "archive": path.name, "origin_zyx": old["origin_zyx"], **counts})
    assert len(rows) == 60
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
