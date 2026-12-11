"""Test an observed-section holdout gate for whole-volume trace propagation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import score
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import paired_slices, reconstruct
from grains import segment_grains
from observed import _section_labels


OUTPUT = Path("results/exp5/screened_section_gate.json")
SPECIMENS = {"Al1050", "Al6016-T4", "BeladiFerrite", "NIST_IN718", "E309L"}
EXTERNAL = {"NIST_IN718", "E309L"}
BASE = "local_tangent"
VARIANTS = (("screened_trace", False, True), ("screened_prior_trace", True, True))


def holdout(mask, intersections):
    chosen = np.zeros_like(mask)
    for frac in (1, 3):
        box = tuple(slice(n * frac // 4 - n // 8, n * frac // 4 + n // 8) for n in mask.shape)
        chosen[box] = True
    grid = np.ogrid[tuple(slice(n) for n in mask.shape)]
    for i, position in enumerate(intersections):
        chosen &= np.abs(grid[i] - position) > 2
    return chosen & mask


def section_metrics(pred, ref, common, hidden):
    tp = fp = fn = 0
    errors = []
    for axis in range(2):
        a, b = paired_slices(axis, dimensions=2)
        valid = (common[a] & common[b]) & (hidden[a] | hidden[b])
        est = (pred[a] != pred[b]) & valid
        truth = (ref[a] != ref[b]) & valid
        tp += int((est & truth).sum())
        fp += int((est & ~truth).sum())
        fn += int((~est & truth).sum())
        u, v, mask, patch = (np.moveaxis(q, axis, 0) for q in (pred, ref, common, hidden))
        for lag in range(13, 25):
            pairs = mask[:-lag] & mask[lag:] & (patch[:-lag] | patch[lag:])
            if pairs.any():
                delta = (u[:-lag] == u[lag:])[pairs].mean() - (v[:-lag] == v[lag:])[pairs].mean()
                errors.append(float(delta**2))
    total = 2 * tp + fp + fn
    return {
        "face_f1": 2 * tp / total if total else None,
        "c2_rmse": float(np.sqrt(np.mean(errors))) if errors else None,
        "reference_faces": tp + fn, "long_lag_terms": len(errors),
    }


def validation(sections, masks, offsets, device):
    withheld = [holdout(mask, tuple(k for b, k in enumerate(offsets) if a != b))
                for a, mask in enumerate(masks)]
    visible = [v & ~w for v, w in zip(masks, withheld)]
    fields, support, _ = reconstruct(sections, visible, offsets, device, VARIANTS, complete_plane_holes=True)
    metrics = {name: [] for name in fields}
    for a, position in enumerate(offsets):
        available = masks[a] & support.take(position, axis=a)
        ref = _section_labels(sections[a], available, 5.)
        for name, pred in fields.items():
            lab = _section_labels(pred.take(position, axis=a), available, 5.)
            metrics[name].append(section_metrics(lab, ref, available, withheld[a]))
    selection = BASE
    eligible = {}
    for name, _, _ in VARIANTS:
        pairs = [(a, b) for a, b in zip(metrics[name], metrics[BASE])
                 if all(row[k] is not None for row in (a, b) for k in ("face_f1", "c2_rmse"))
                 and a["reference_faces"] > 0]
        if len(pairs) < 2:
            continue
        gains = [a["face_f1"] - b["face_f1"] for a, b in pairs]
        mean_c2_delta = np.mean([a["c2_rmse"] - b["c2_rmse"] for a, b in pairs])
        if sum(g > 0 for g in gains) >= 2 and np.mean(gains) > 0 and mean_c2_delta <= 0:
            eligible[name] = float(np.mean(gains))
    if eligible:
        selection = max(eligible, key=eligible.get)
    return selection, metrics, [int((w & support.take(p, axis=a)).sum()) for a, (w, p)
                                in enumerate(zip(withheld, offsets))]


def evaluate(q, valid, truth, positions, device):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    selected, visible_metrics, withheld = validation(sections, masks, offsets, device)
    fields, support, diagnostics = reconstruct(sections, masks, offsets, device, VARIANTS)
    hidden = ~(geometry_exposure(valid.shape, positions) | geometry_exposure(valid.shape, offsets))
    common = valid & (truth > 0)
    partitions = {}
    for name, field in fields.items():
        part, _ = segment_grains(field, support, threshold=5., min_voxels=16)
        partitions[name] = part
        common &= part > 0
    return {
        "positions": positions, "offsets": offsets, "registration": registration,
        "withheld_scored_voxels_zyx": withheld, "visible_validation": visible_metrics,
        "gate": selected, "hidden_common_voxels": int((common & hidden).sum()),
        "full_solver": diagnostics,
        "hidden_metrics": {name: score(field, partitions[name], q, truth, common, hidden)
                           for name, field in fields.items()},
    }


@torch.inference_mode()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    result = {"gate_requires_two_plane_f1_gains": True,
              "gate_requires_nonpositive_average_c2_delta": True, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "external_to_whole_volume_development": name in EXTERNAL,
                 "origin": origin, "rows": [], "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions, device)
            entry["rows"].append(row)
            print(name, positions, row["gate"],
                  {k: round(v["face_f1"], 4) for k, v in row["hidden_metrics"].items()}, flush=True)
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
