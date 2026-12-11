"""Score true alpha/beta phase predictions on measured hidden midpoint sections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp4_external import sha256
from exp4_observed import cr, track_sections
from exp7_ia_interior import verify_code
from exp7_zircaloy_visible_survey import MIN_PHASE_FRACTION, STARTS
from phase_partition import phase_partitions
from section_flow import reconstruct_bounded


def f1(predicted, measured):
    truth_positives, predicted_positives = measured.sum(), predicted.sum()
    total = truth_positives + predicted_positives
    return float(2 * np.count_nonzero(predicted & measured) / total) if total else None


def phase_scores(predicted, reference):
    use = reference > 0
    out = {"known_reference_pixels": int(use.sum()), "observed_phase_coverage": float((predicted[use] > 0).mean()),
           "known_phase_accuracy": float((predicted[use] == reference[use]).mean())}
    for label, name in ((1, "alpha"), (2, "beta")):
        out[f"{name}_f1"] = f1((predicted == label) & use, reference == label)
    edges = np.zeros(3, dtype=np.int64)
    tolerances = np.array([1., 2., 3.])
    near_counts = np.zeros((2, len(tolerances)), dtype=np.int64)
    for axis in (1, 2):
        a, b = np.moveaxis(predicted, axis, 0), np.moveaxis(reference, axis, 0)
        valid = (b[1:] > 0) & (b[:-1] > 0)
        target = valid & (b[1:] != b[:-1])
        proposal = valid & (a[1:] > 0) & (a[:-1] > 0) & (a[1:] != a[:-1])
        edges += [proposal.sum(), target.sum(), (proposal & target).sum()]
        # Search within each plane and preserve the normal of the face.
        for found, expected in zip(np.moveaxis(proposal, axis, 0), np.moveaxis(target, axis, 0)):
            if found.any() and expected.any():
                for i, (source, dest) in enumerate(((found, expected), (expected, found))):
                    dist = distance_transform_edt(~dest)[source]
                    near_counts[i] += (dist[:, None] <= tolerances).sum(axis=0)
    out["in_plane_phase_edge_counts_pred_ref_match"] = edges.tolist()
    out["in_plane_phase_edge_f1"] = float(2 * edges[2] / (edges[0] + edges[1])) if edges[:2].sum() else None
    rates = near_counts / np.maximum(edges[:2, None], 1)
    total = rates.sum(axis=0)
    out["in_plane_phase_edge_tolerant_f1_at_1_2_3_pixels"] = np.divide(
        2 * rates[0] * rates[1], total, out=np.zeros_like(total), where=total > 0).tolist()
    return out


def read_volume(row, key):
    path = Path(row[f"{key}_volume"])
    if sha256(path) != row[f"{key}_volume_sha256"]:
        raise ValueError(f"Archive digest changed: {path}")
    return np.load(path, allow_pickle=False)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--start", type=int, choices=STARTS, required=True)
    start = cli.parse_args().start
    keep = verify_code()
    exposed_path = Path(f"_audit/zircaloy_registered_visible_phase_{start}.json")
    hidden_path = Path(f"_audit/zircaloy_registered_hidden_midpoint_phase_{start}.json")
    exposed = json.loads(exposed_path.read_text(encoding="utf-8"))
    centers = json.loads(hidden_path.read_text(encoding="utf-8"))
    np.testing.assert_array_equal(exposed["keep"], keep)
    holdout = np.asarray(centers["keep"])
    np.testing.assert_array_equal(holdout, keep[:-1][np.diff(keep) == 4] + 2)
    if np.intersect1d(holdout, keep).size:
        raise ValueError("Phase truth is exposed")
    results = []
    for source, hold in zip(exposed["windows"], centers["windows"], strict=True):
        np.testing.assert_array_equal(source["origin_yx"], hold["origin_yx"])
        with read_volume(source, "phase") as volume:
            observed = volume["phase"]
        with read_volume(source, "orientation") as volume:
            q, beta, grains = (volume[key] for key in ("quat", "mask", "lab"))
        predicted = phase_partitions(observed, keep, len(q))
        # True midpoint phase is referenced only after the predictions are frozen.
        with read_volume(hold, "phase") as volume:
            truth = volume["phase"]
        metrics = {name: phase_scores(labels[holdout], truth) for name, labels in predicted.items()}
        measured = q[keep]
        tracks = track_sections(measured, observed == 2)
        q_beta, labels = reconstruct_bounded(measured, tracks, keep, beta.shape, move=True)
        original = np.where(labels[holdout] > 0, 2, 0)
        filtered = np.where(predicted["transported_certain"][holdout] == 1, 1, original)
        truth_beta = (truth == 2) & (grains[holdout] > 0)
        inferred = truth_beta & (original == 2)
        angle = np.full(inferred.shape, np.inf)
        angle[inferred] = cr.misorientation_angle(q_beta[holdout][inferred], q[holdout][inferred])
        gate_effect = {}
        for name, candidate in (("bounded_beta_only", original), ("exclude_certain_alpha", filtered)):
            out = phase_scores(candidate, truth)
            out["beta_indexed_voxels_assigned_beta_fraction"] = float((candidate[truth_beta] == 2).mean())
            out["beta_recovered_within_5_deg_fraction"] = float(((angle[truth_beta] <= 5.) & (candidate[truth_beta] == 2)).mean())
            out["alpha_voxels_claimed_beta_fraction"] = float((candidate[truth == 1] == 2).mean())
            gate_effect[name] = out
        row = {"origin_yx": source["origin_yx"], "passes_frozen_80_percent_gate": bool(beta.mean() >= MIN_PHASE_FRACTION),
               "phase_predictions": metrics, "beta_reconstruction_gate_effect": gate_effect}
        results.append(row)
        print(start, row["origin_yx"],
              {k: (round(v["known_phase_accuracy"], 4), round(v["in_plane_phase_edge_f1"], 4))
               for k, v in metrics.items()}, flush=True)
    output = {"visible_input_sha256": sha256(exposed_path), "reference_phase_sha256": sha256(hidden_path),
              "midpoint_layers": holdout.tolist(), "windows": results}
    Path(f"results/exp4/phase_partition_Zircaloy_{start}_midpoint.json").write_text(
        json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
