"""Measure how much 4× ferrite reconstruction can gain from better observed IDs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from exp7_beladi_axis_replay import AUDIT, DATA, OUTPUT as ARCHIVE
from exp7_frozen_4x_grain_geometry import components, contact_pairs, cr, cube, mx, score_geometry, shapes
from linked_sections import linked_sections
from observed import track_sections
from section_flow import orientations_from_sections
from exp4_section_flow import sampled_c2


OUTPUT = Path("results/exp4/frozen_4x_beladi_identity_intervention.json")


def anchor_local_segments(observed, reference):
    """Keep each observed 2D partition, link reference IDs by maximal overlap."""
    result = np.zeros_like(observed)
    next_id = int(reference.max()) + 1
    for z, (source, truth) in enumerate(zip(observed, reference)):
        on = source > 0
        local, i = np.unique(source[on], return_inverse=True)
        ref, j = np.unique(truth[on], return_inverse=True)
        if not len(local):
            continue
        counts = np.bincount(i * len(ref) + j, minlength=len(local) * len(ref))
        counts = counts.reshape(len(local), len(ref))
        good = ref > 0
        mapping = np.arange(next_id, next_id + len(local), dtype=result.dtype)
        next_id += len(local)
        a, b = linear_sum_assignment(counts[:, good], maximize=True)
        positive = counts[:, good][a, b] > 0
        mapping[a[positive]] = ref[good][b[positive]]
        assert len(np.unique(mapping)) == len(local)
        result[z][on] = mapping[i]
    return result


def evaluate(q, valid, ref, keep, spacing, archived):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    observed = track_sections(measured, valid[keep])
    visible_reference = np.where(valid[keep], ref[keep], 0)
    # Intervention only changes grain IDs on actual measurement planes, with identical q.
    observations = {"frozen": observed,
                    "reference_association": anchor_local_segments(observed, visible_reference),
                    "reference_observed_ids": visible_reference}
    arms = {}
    common = valid & (ref > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    for name, labels in observations.items():
        full = linked_sections(measured, labels, keep, valid.shape)
        field = orientations_from_sections(measured, labels, keep, full)
        assert np.array_equal(field[keep], measured)
        common &= full > 0
        arms[name] = (field, full)
    use = common & hidden
    assert int(use.sum()) == archived["paired_hidden_voxels"]
    truth = components(np.where(common, ref, 0), connectivity=1)
    truth_edges = contact_pairs(truth, hidden)
    truth_shapes = shapes(truth, hidden, spacing)
    target_c2 = sampled_c2(ref, common, hidden)
    result = {}
    for name, (field, lab) in arms.items():
        angle = float(cr.misorientation_angle(field[use], q[use]).mean())
        f1 = mx.interface_face_scores(lab, ref, common, hidden)["exact_f1_micro"]
        delta = sampled_c2(lab, common, hidden) - target_c2
        result[name] = {"face_f1": f1, "hidden_deg": angle,
                        "c2_rmse_zyx": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
                        **score_geometry(lab, truth, common, hidden, spacing, truth_edges, truth_shapes)}
    assert result["frozen"]["face_f1"] == archived["metrics"]["linked_centroid"]["face_f1"]
    return result


def save(rows, complete):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(OUTPUT)


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))["rows"]
    with np.load(DATA) as data:
        arrays = tuple(data[key] for key in ("quat", "mask", "lab"))
    rows = []
    for row in archive:
        if row["slice_normal"] != "z" or row["native_stride"] != 4:
            continue
        origin = row["origin_zyx"]
        with threadpool_limits(limits=2):
            scores = evaluate(*cube(arrays, origin, 64), np.asarray(row["keep"]), audit["spacing_um_zyx"], row)
        rows.append({"origin_zyx": origin, "metrics": scores})
        save(rows, complete=False)
        print(origin, [(k, m["face_f1"]) for k, m in scores.items()], flush=True)
    assert len(rows) == 12
    save(rows, complete=True)


if __name__ == "__main__":
    main()
