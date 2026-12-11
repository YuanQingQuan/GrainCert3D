"""Audit and replay 4× on the independent mixed-phase Ti64 EBSD cube."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np

from exp4_external import sha256
from exp4_observed import cr, mx, rc, track_sections
from exp7_az80_phase_validation import static_phase_cost
from exp7_native_indexing_repair import strict_face_f1_with_abstentions
from exp7_phase_volume_swap import budgeted_swaps, phase_transport_costs, predict
from exp7_zircaloy_visible_survey import MIN_PHASE_FRACTION


DATA = Path("data/processed/Ti64BisQue_center64.npz")
AUDIT = Path("_audit/ti64_bisque_center64.json")
OUTPUT = Path("results/exp4/ti64_bisque_beta_4x.json")


def phase_only(phase, support, indexed, keep, hidden, nearest):
    static = static_phase_cost(support[keep], keep, support.shape, 1 / .6)
    low, high, _, _ = phase_transport_costs(phase[keep], keep, support.shape, axial_in_plane_ratio=1 / .6)
    transport = (low + high) / 2
    eligible = nearest | (static < 0) | (transport < 0)
    predictions = {"nearest": nearest}
    for key, cost in (("static", static), ("transported", transport)):
        allocation, _ = budgeted_swaps(nearest, eligible, cost, cost, keep)
        predictions[key + "_matched_nearest_count"] = allocation
    target = indexed & hidden
    metrics = {}
    for name, pred in predictions.items():
        found = (pred & support & target).sum()
        count = int((pred & target).sum())
        total = int((support & target).sum())
        faces = mx.interface_face_scores(pred.astype(np.uint8), support.astype(np.uint8), indexed, hidden)
        metrics[name] = {"predicted_beta_count": count, "occupancy_f1": float(2 * found / (count + total))
                         if count + total else None, "phase_face_f1": faces["exact_f1_micro"]}
    return metrics


def evaluate(q, indexed, phase, label):
    keep = rc.known_slices(len(q), 4)
    phase = np.where(indexed, phase, 0)
    support = indexed & (phase == 2)
    reference = np.where(support, label, 0)
    visible = support[keep]
    row = {"keep": keep.tolist(), "visible_beta_fraction": float(visible.mean()),
           "passes_frozen_high_beta_gate": bool(visible.mean() >= MIN_PHASE_FRACTION),
           "exposed_beta_count": int(visible.sum()), "exposed_beta_ids": len(np.unique(reference[keep][visible]))}
    if not visible.any():
        return row
    measured = q[keep].copy()
    measured[~visible] = (1, 0, 0, 0)
    src = np.abs(np.arange(len(q))[:, None] - keep).argmin(axis=1)
    observed_label = track_sections(measured, visible)
    models = {"nearest": (measured[src], observed_label[src]),
              **predict(q, support, phase[keep], keep, axial_in_plane_ratio=1 / .6)}

    hidden = np.ones_like(support)
    hidden[keep] = False
    target = indexed & hidden
    target_beta = target & support
    common = target_beta.copy()
    for _, field in models.values():
        common &= field > 0
    true_beta_boundaries = []
    for axis in range(3):
        grains, valid_beta, missing = (np.moveaxis(a, axis, 0) for a in (reference, support, hidden))
        true_beta_boundaries.append(int(np.count_nonzero(
            valid_beta[1:] & valid_beta[:-1] & (missing[1:] | missing[:-1]) & (grains[1:] != grains[:-1]))))
    metrics = {}
    for name, (pred, field) in models.items():
        pred_beta = field > 0
        hits = int((pred_beta & target_beta).sum())
        predictions = int((pred_beta & target).sum())
        total = int(target_beta.sum())
        denominator = total + predictions
        face = mx.interface_face_scores(pred_beta.astype(np.uint8), support.astype(np.uint8), indexed, hidden)
        metrics[name] = {
            "predicted_indexed_beta": predictions, "true_beta_hits": hits,
            "hidden_beta_occupancy_f1": 2 * hits / denominator if denominator else None,
            "hidden_alpha_beta_face_f1": face["exact_f1_micro"],
            "hidden_beta_grain_face_f1_with_abstentions": strict_face_f1_with_abstentions(
                field, reference, support, hidden),
            "common_hidden_beta_deg": float(cr.misorientation_angle(pred[common], q[common]).mean())
            if common.any() else None,
        }
    row.update(hidden_indexed_beta=int(target_beta.sum()), hidden_indexed_alpha=int((target & (phase == 1)).sum()),
               common_hidden_beta=int(common.sum()), hidden_beta_reference_faces_zyx=true_beta_boundaries, metrics=metrics,
               phase_only_metrics=phase_only(phase, support, indexed, keep, hidden, support[keep][src]))
    return row


def main():
    manifest = json.loads(AUDIT.read_text(encoding="utf-8"))
    digest = sha256(DATA)
    if digest != manifest["processed_sha256"]:
        raise ValueError("Unexpected file for the independent beta-phase replay")
    with np.load(DATA) as source:
        arrays = tuple(source[k] for k in ("quat", "mask", "phase", "lab"))
    fields = {"source_audit_sha256": sha256(AUDIT), "source_sha256": digest,
              "interpretation": "Fixed native cube and nonoverlapping subcubes; low-beta rows are exploratory.",
              "rows": []}
    windows = [(64, (0, 0, 0)), *((32, origin) for origin in product((0, 32), repeat=3))]
    for side, origin in windows:
        tile = tuple(slice(v, v + side) for v in origin)
        row = {"side": side, "relative_origin_zyx": origin, **evaluate(*(a[tile] for a in arrays))}
        fields["rows"].append(row)
        print(side, origin, row["exposed_beta_count"], row.get("hidden_indexed_beta"), flush=True)
        OUTPUT.write_text(json.dumps(fields, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
