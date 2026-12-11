"""Check whether independent measured slices provide a low-angle path around a cut."""
from __future__ import annotations

import json
from itertools import chain
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp7_4x_low_angle_validation import external_cases, merge_rejected, ribbon_support
from exp7_4x_tight_segmentation import evaluate
from exp7_frozen_4x_grain_geometry import archives, cr
from observed import _section_labels


OUTPUT = Path("results/exp4/frozen_4x_low_angle_bypass.json")
MIN_BRIDGE_PIXELS = 2
MIN_SMALLER_FRACTION = .25


def links(a, b, first_q, second_q, *, threshold):
    """Links supported by close measured pixel orientations at the same lateral coordinates."""
    overlap = (a > 0) & (b > 0)
    if not overlap.any():
        return {}, {}
    a_on, b_on = a[overlap], b[overlap]
    admissible = cr.misorientation_angle(first_q[overlap], second_q[overlap]) <= threshold
    pairs, counts = np.unique(np.column_stack((a_on[admissible], b_on[admissible])),
                              axis=0, return_counts=True)
    aa, bb = np.bincount(a.ravel()), np.bincount(b.ravel())
    minimum = np.minimum(aa[pairs[:, 0]], bb[pairs[:, 1]])
    keep = (counts >= MIN_BRIDGE_PIXELS) & (counts >= MIN_SMALLER_FRACTION * minimum)
    forward, reverse = {}, {}
    for i, j in pairs[keep]:
        forward.setdefault(int(i), set()).add(int(j))
        reverse.setdefault(int(j), set()).add(int(i))
    return forward, reverse


def connection(left, right, pair):
    a, b = pair
    return bool((left.get(a, set()) & left.get(b, set())) or
                (right.get(a, set()) & right.get(b, set())))


def select(measured, valid):
    sections = []
    for q, mask in zip(measured, valid):
        loose = _section_labels(q, mask, 5.)
        tight = _section_labels(q, mask, 3.)
        edges, _ = ribbon_support(loose, tight, collect_ribbons=False)
        sections.append((loose, tight, edges))
    candidate = [s[1] for s in sections]
    link_results = {}
    for limit in (3., 5.):
        link_results[limit] = [links(a, b, p, q, threshold=limit)
                               for a, b, p, q in zip(candidate[:-1], candidate[1:],
                                                    measured[:-1], measured[1:])]
    reports, selected = [], []
    for i, (loose, tight, edges) in enumerate(sections):
        direct = {}
        for limit, layer_links in link_results.items():
            before = layer_links[i-1][1] if i else {}
            after = layer_links[i][0] if i+1 < len(sections) else {}
            direct[limit] = {pair for pair in edges if connection(before, after, pair)}
        assert direct[3.] <= direct[5.]
        result = merge_rejected(tight, direct[3.]) if direct[3.] else tight
        assert np.array_equal(result > 0, valid[i])
        selected.append(result)
        reports.append((loose, tight, edges, direct, result))
    return np.asarray(selected), reports


def audit(reports, ref, keep):
    counts = dict.fromkeys(("pairs", "edges", "reference_edges", "bypass3_pairs", "bypass5_pairs",
                            "bypass3_edges", "bypass3_reference_edges", "bypass5_edges",
                            "bypass5_reference_edges", "removed_edges", "removed_reference_edges"), 0)
    for z, (_, _, edges, witnessed, result) in zip(keep, reports):
        target = ref[z]
        counts["pairs"] += len(edges)
        for key, boundaries in edges.items():
            for limit in (3, 5):
                counts[f"bypass{limit}_pairs"] += int(key in witnessed[float(limit)])
            for a, b in boundaries:
                if target[a] <= 0 or target[b] <= 0:
                    continue
                actual = int(target[a] != target[b])
                counts["edges"] += 1
                counts["reference_edges"] += actual
                for limit in (3, 5):
                    if key in witnessed[float(limit)]:
                        counts[f"bypass{limit}_edges"] += 1
                        counts[f"bypass{limit}_reference_edges"] += actual
                if result[a] == result[b]:
                    counts["removed_edges"] += 1
                    counts["removed_reference_edges"] += actual
    return counts


def save(rows, complete):
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(OUTPUT)


def main():
    known = {}
    for name in ("frozen_4x_tight_segmentation.json", "frozen_4x_tight_segmentation_external.json"):
        old = json.loads((OUTPUT.parent / name).read_text(encoding="utf-8"))
        assert old["complete"]
        known.update({(r["specimen"], tuple(r["origin_zyx"])): r for r in old["rows"]})
    rows = []
    for name, archive, old, raw, spacing in chain(archives(), external_cases()):
        keep = np.asarray(old["keep"])
        q, valid, ref = raw
        with threadpool_limits(limits=2):
            selected, reports = select(q[keep], valid[keep])
            counts = audit(reports, ref, keep)
            original = known[name, tuple(old["origin_zyx"])]
            baseline = original["metrics"]["baseline"]
            tight = original["metrics"]["tight_segmentation"]
            if counts["bypass3_pairs"] == 0:
                chosen = tight
            else:
                arms, n = evaluate(*raw, keep, spacing, old,
                                   section_stack_rule=lambda _q, _mask: selected)
                assert n == original["paired_hidden_voxels"] and baseline == arms["baseline"]
                chosen = arms["tight_segmentation"]
        rows.append({"specimen": name, "archive": archive.name, "origin_zyx": old["origin_zyx"],
                     "paired_hidden_voxels": original["paired_hidden_voxels"], "audit": counts,
                     "hidden": {"baseline": baseline, "tight": tight, "bypass": chosen}})
        print(name, old["origin_zyx"], counts["bypass3_pairs"], counts["pairs"], flush=True)
        save(rows, complete=False)
    assert len(rows) == 60
    save(rows, complete=True)


if __name__ == "__main__":
    main()
