"""Replay a tighter measured-plane segmentation with fixed 5° track linking and 4× extension."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from exp4_linked_sections import reconstruct
from exp4_section_flow import sampled_c2
from exp7_frozen_4x_grain_geometry import archives, components, contact_pairs, cr, mx, score_geometry, shapes
from linked_sections import linked_sections
from observed import _section_labels, track_orientations, track_sections
from section_flow import orientations_from_sections


OUTPUT = Path("results/exp4/frozen_4x_tight_segmentation.json")


def link_sections(measured, local):
    """Apply the frozen reciprocal maximum-overlap association to supplied 2D partitions."""
    labels = np.empty_like(local)
    means = [np.array([1., 0., 0., 0.])]
    for i, (q, lab) in enumerate(zip(measured, local)):
        labels[i] = np.where(lab > 0, lab + len(means) - 1, 0)
        means.extend(track_orientations(q, lab)[1:])
    means = np.asarray(means)
    edges = []
    for a, b in zip(labels[:-1], labels[1:]):
        overlap = (a > 0) & (b > 0)
        pairs, counts = np.unique(np.column_stack((a[overlap], b[overlap])), axis=0, return_counts=True)
        if not len(pairs):
            continue
        use = cr.misorientation_angle(means[pairs[:, 0]], means[pairs[:, 1]]) <= 5.
        best_a, best_b = {}, {}
        for (i, j), count in zip(pairs[use], counts[use]):
            if i not in best_a or count > best_a[i][1]:
                best_a[i] = (j, count)
            if j not in best_b or count > best_b[j][1]:
                best_b[j] = (i, count)
        edges.extend((i, j) for i, (j, _) in best_a.items() if best_b[j][0] == i)
    a, b = np.asarray(edges, dtype=int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(means), len(means)))
    return connected_components(graph, directed=False)[1][labels]


def evaluate(q, valid, ref, keep, spacing, archived, *, section_rule=None, section_stack_rule=None):
    mask = valid[keep]
    measured = q[keep].copy()
    measured[~mask] = (1, 0, 0, 0)
    frozen = track_sections(measured, mask)
    original_sections = np.stack([_section_labels(plane, use, 5.) for plane, use in zip(measured, mask)])
    assert np.array_equal(link_sections(measured, original_sections), frozen)
    if section_stack_rule is not None:
        if section_rule is not None:
            raise ValueError("Provide only one section segmentation rule")
        tighter = section_stack_rule(measured, mask)
    elif section_rule is None:
        tighter = np.stack([_section_labels(plane, use, 3.) for plane, use in zip(measured, mask)])
    else:
        tighter = np.stack([section_rule(plane, use) for plane, use in zip(measured, mask)])
    arms = {}
    valid_reference = valid & (ref > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    for name, observed in (("baseline", frozen), ("tight_segmentation", link_sections(measured, tighter))):
        if name != "baseline" and np.array_equal(observed, frozen):
            arms[name] = arms["baseline"]
            continue
        lab = linked_sections(measured, observed, keep, valid.shape)
        pred = orientations_from_sections(measured, observed, keep, lab)
        assert np.array_equal(pred[keep], measured)
        arms[name] = (pred, lab)

    baseline = arms["baseline"][1]
    original_support = valid_reference & (baseline > 0)
    if int((original_support & hidden).sum()) != archived["paired_hidden_voxels"]:
        for _, lab, _ in reconstruct(measured, mask, keep, valid.shape).values():
            original_support &= lab > 0
    assert int((original_support & hidden).sum()) == archived["paired_hidden_voxels"]
    original_f1 = mx.interface_face_scores(baseline, ref, original_support, hidden)["exact_f1_micro"]
    assert original_f1 == archived["metrics"]["linked_centroid"]["face_f1"]
    common = original_support & (arms["tight_segmentation"][1] > 0)
    use = common & hidden
    target = components(np.where(common, ref, 0), connectivity=1)
    target_edges, target_shapes = contact_pairs(target, hidden), shapes(target, hidden, spacing)
    c2 = sampled_c2(ref, common, hidden)
    result = {}
    for name, (pred, lab) in arms.items():
        f1 = mx.interface_face_scores(lab, ref, common, hidden)["exact_f1_micro"]
        error = float(cr.misorientation_angle(pred[use], q[use]).mean())
        stats = np.sqrt(np.mean((sampled_c2(lab, common, hidden) - c2)**2, axis=1))
        result[name] = {"face_f1": f1, "hidden_deg": error, "hidden_c2_rmse_zyx": stats.tolist(),
                        **score_geometry(lab, target, common, hidden, spacing, target_edges, target_shapes)}
    previous = archived["metrics"]["linked_centroid"]
    original_use = original_support & hidden
    original_deg = cr.misorientation_angle(arms["baseline"][0][original_use], q[original_use]).mean()
    assert np.isclose(original_deg, previous["hidden_deg"], atol=1e-6, rtol=0.)
    return result, int(use.sum())


def save(rows, complete):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(OUTPUT)


def main():
    rows = []
    for material, path, record, arrays, spacing in archives():
        with threadpool_limits(limits=2):
            metrics, scored = evaluate(*arrays, np.asarray(record["keep"]), spacing, record)
        rows.append({"specimen": material, "archive": path.name,
                     "origin_zyx": record["origin_zyx"], "paired_hidden_voxels": scored,
                     "archived_hidden_voxels": record["paired_hidden_voxels"], "metrics": metrics})
        save(rows, complete=False)
        print(material, record["origin_zyx"], *(round(x["face_f1"], 6) for x in metrics.values()), flush=True)
    assert len(rows) == 51
    save(rows, complete=True)


if __name__ == "__main__":
    main()
