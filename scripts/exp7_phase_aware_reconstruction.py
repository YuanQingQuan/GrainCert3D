"""Compare detected phase boundaries with missing-pixel controls at fixed 4x input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp4_external import sha256
from exp4_linked_sections import reconstruct, sampled_c2
from exp4_observed import cr, mx, track_sections
from exp7_ia_interior import verify_code
from exp7_zircaloy_visible_survey import MIN_PHASE_FRACTION, STARTS
from phase_distance import phase_distance_labels
from section_flow import orientations_from_sections


def evaluate(q, valid, reference, phase, keep):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    tracks = track_sections(measured, valid[keep])
    baselines = reconstruct(measured, valid[keep], keep, valid.shape)
    candidates = phase_distance_labels(measured, tracks, phase, keep, valid.shape)
    common = valid & (reference > 0)
    hidden = np.ones_like(valid)
    hidden[keep] = False
    for lab in (*candidates.values(), *(row[1] for row in baselines.values())):
        np.testing.assert_array_equal(lab[keep], tracks)
        common &= lab > 0
    use = common & hidden
    target = sampled_c2(reference, common, hidden)
    metrics = {}

    def score(pred, labels):
        np.testing.assert_array_equal(pred[keep], measured)
        angle = cr.misorientation_angle(pred[use], q[use])
        faces = mx.interface_face_scores(labels, reference, common, hidden)
        delta = sampled_c2(labels, common, hidden) - target
        return {"hidden_deg": float(angle.mean()), "face_f1": faces["exact_f1_micro"],
                "faces_by_axis": faces["axes"], "hidden_c2_rmse_zyx": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
                "reference_beta_coverage": float((labels[valid & hidden] > 0).mean())}

    for name, (pred, lab, _) in baselines.items():
        metrics[name] = score(pred, lab)
    del baselines
    for name, lab in candidates.items():
        metrics[name] = score(orientations_from_sections(measured, tracks, keep, lab), lab)
    return {"shared_hidden_beta_voxels": int(use.sum()), "metrics": metrics}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--start", type=int, choices=STARTS, required=True)
    start = cli.parse_args().start
    keep = verify_code()
    audit_path = Path(f"_audit/zircaloy_registered_visible_phase_{start}.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    np.testing.assert_array_equal(audit["keep"], keep)
    results = []
    destination = Path(f"results/exp4/phase_aware_Zircaloy_{start}_4x.json")
    for row in audit["windows"]:
        phase_path, measured_path = Path(row["phase_volume"]), Path(row["orientation_volume"])
        if sha256(phase_path) != row["phase_volume_sha256"] or sha256(measured_path) != row["orientation_volume_sha256"]:
            raise ValueError("Phase or orientation data digest changed")
        with np.load(phase_path, allow_pickle=False) as data:
            phase = data["phase"]
        with np.load(measured_path, allow_pickle=False) as data:
            q, m, labels = (data[k] for k in ("quat", "mask", "lab"))
        fraction = float(m.mean())
        scores = evaluate(q, m, labels, phase, keep)
        result = {"origin_yx": row["origin_yx"], "registered_beta_fraction": fraction,
                  "passes_frozen_80_percent_gate": fraction >= MIN_PHASE_FRACTION, **scores}
        results.append(result)
        print(start, row["origin_yx"], {name: (round(v["hidden_deg"], 4), round(v["face_f1"], 4))
                                       for name, v in scores["metrics"].items()}, flush=True)
        destination.write_text(json.dumps({"start_layer": start, "phase_audit_sha256": sha256(audit_path),
                                           "keep": keep.tolist(), "windows": results}, indent=2, allow_nan=False),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
