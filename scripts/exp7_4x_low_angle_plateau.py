"""Identify repeatable within-grain orientation plateaus on measured slices only."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp7_4x_low_angle_validation import external_cases, merge_rejected, ribbon_support
from exp7_4x_tight_segmentation import evaluate
from exp7_frozen_4x_grain_geometry import archives, cr
from observed import _section_labels, track_orientations


OUTPUT = Path("results/exp4/frozen_4x_low_angle_plateau.json")
MAX_DEVIATION = .10
MIN_PIXELS = 2


def inspect(section, valid):
    parent = _section_labels(section, valid, 5.)
    child = _section_labels(section, valid, 3.)
    edges, _ = ribbon_support(parent, child, collect_ribbons=False)
    if not edges:
        return parent, edges, set()
    means = track_orientations(section, child)
    sizes = np.bincount(child[valid], minlength=len(means))
    deviation = np.zeros(len(means))
    angles = cr.misorientation_angle(section[valid], means[child[valid]])
    np.maximum.at(deviation, child[valid], angles)
    stable = (sizes >= MIN_PIXELS) & (deviation <= MAX_DEVIATION)
    accepted = {pair for pair in edges if stable[list(pair)].all()}
    if not accepted:
        return parent, edges, accepted
    lab = merge_rejected(child, edges.keys() - accepted)
    assert np.array_equal(lab > 0, valid)
    return lab, edges, accepted


def rule(section, valid):
    return inspect(section, valid)[0]


def audit(q, valid, ref, keep):
    counts = dict.fromkeys(("pairs", "accepted_pairs", "edges", "true_edges",
                            "retained_edges", "retained_true_edges"), 0)
    for z in keep:
        chosen, edges, accepted = inspect(q[z], valid[z])
        counts["pairs"] += len(edges)
        counts["accepted_pairs"] += len(accepted)
        target = ref[z]
        for faces in edges.values():
            for a, b in faces:
                if target[a] <= 0 or target[b] <= 0:
                    continue
                truth = int(target[a] != target[b])
                counts["edges"] += 1
                counts["true_edges"] += truth
                if chosen[a] != chosen[b]:
                    counts["retained_edges"] += 1
                    counts["retained_true_edges"] += truth
    return counts


def write(rows, complete):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(OUTPUT)


def main():
    previous_files = ("frozen_4x_tight_segmentation.json", "frozen_4x_tight_segmentation_external.json")
    archive = {}
    for name in previous_files:
        data = json.loads((OUTPUT.parent / name).read_text(encoding="utf-8"))
        assert data["complete"]
        archive.update({(r["specimen"], tuple(r["origin_zyx"])): r for r in data["rows"]})
    rows = []
    for specimen, path, old, raw, spacing in chain(archives(), external_cases()):
        keep = np.asarray(old["keep"])
        with threadpool_limits(limits=2):
            counts = audit(*raw, keep)
            previous = archive[specimen, tuple(old["origin_zyx"])]
            if counts["accepted_pairs"]:
                arms, scored = evaluate(*raw, keep, spacing, old, section_rule=rule)
                assert scored == previous["paired_hidden_voxels"]
                baseline, selected = arms["baseline"], arms["tight_segmentation"]
                assert baseline == previous["metrics"]["baseline"]
            else:
                baseline = selected = previous["metrics"]["baseline"]
        rows.append({"specimen": specimen, "archive": path.name, "origin_zyx": old["origin_zyx"],
                     "boundary_audit": counts, "hidden": {"baseline": baseline, "plateau": selected}})
        write(rows, complete=False)
        print(specimen, old["origin_zyx"], counts["accepted_pairs"], counts["pairs"], flush=True)
    assert len(rows) == 60
    write(rows, complete=True)


if __name__ == "__main__":
    main()
