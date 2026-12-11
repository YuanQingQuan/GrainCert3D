"""Look for independent evidence of a low-angle cut in adjacent measured planes."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from exp7_4x_low_angle_validation import external_cases, ribbon_support
from exp7_frozen_4x_grain_geometry import archives, cr
from observed import _section_labels, track_orientations


OUTPUT = Path("results/exp4/frozen_4x_low_angle_adjacent_witness.json")
MAX_DISTANCE = 3.
MAX_SIDE_MISMATCH = 2.


def candidates(section, indexed):
    loose = _section_labels(section, indexed, 5.)
    tight = _section_labels(section, indexed, 3.)
    edges, _ = ribbon_support(loose, tight, collect_ribbons=False)
    quats = track_orientations(section, tight)
    return [(boundary, np.asarray(boundary).mean(axis=1), quats[list(pair)])
            for pair, boundary in edges.items()]


def has_witness(candidate, others):
    _, xy, q = candidate
    for _, positions, other_q in others:
        if cdist(xy, positions, "sqeuclidean").min() > MAX_DISTANCE**2:
            continue
        direct = cr.misorientation_angle(q, other_q).max()
        if direct <= MAX_SIDE_MISMATCH or cr.misorientation_angle(q, other_q[::-1]).max() <= MAX_SIDE_MISMATCH:
            return True
    return False


def evaluate(q, valid, ref, keep):
    measured_candidates = [candidates(q[z], valid[z]) for z in keep]
    totals = dict.fromkeys(("pairs", "witnessed_pairs", "edges", "true_edges",
                            "witnessed_edges", "witnessed_true_edges"), 0)
    for i, (z, current) in enumerate(zip(keep, measured_candidates)):
        others = (measured_candidates[i-1] if i else []) + (
            measured_candidates[i+1] if i+1 < len(keep) else [])
        target = ref[z]
        for item in current:
            witness = has_witness(item, others)
            totals["pairs"] += 1
            totals["witnessed_pairs"] += int(witness)
            for a, b in item[0]:
                if not (target[a] > 0 and target[b] > 0):
                    continue
                true = int(target[a] != target[b])
                totals["edges"] += 1
                totals["true_edges"] += true
                if witness:
                    totals["witnessed_edges"] += 1
                    totals["witnessed_true_edges"] += true
    return totals


def main():
    rows = []
    for name, path, record, raw, _ in chain(archives(), external_cases()):
        with threadpool_limits(limits=2):
            counts = evaluate(*raw, record["keep"])
        rows.append({"specimen": name, "archive": path.name, "origin_zyx": record["origin_zyx"], **counts})
    assert len(rows) == 60
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
