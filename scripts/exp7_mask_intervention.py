"""Transfer real visible mask shapes to separate real specimens without changing hidden truth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from exp4_external import sha256
from exp4_linked_sections import reconstruct, sampled_c2
from exp4_observed import cr, mx
from exp7_cap_selection import ROOT, observed_statistics, score_path
from exp7_endpoint_paths import cases
from exp7_ia_interior import verify_code


RECIPIENTS = ("PureIron", "NIST_IN718", "AA6014_IA_interior")
METHODS = ("centroid_local_q", "linked_centroid", "bounded_flow", "linked_flow")


def donor_masks(keep):
    report = json.loads(score_path("Zircaloy4Nb_beta").read_text(encoding="utf-8"))
    out = {}
    for row in report["windows"]:
        y, x = row["origin_yx"]
        path = Path(f"data/processed/Zircaloy4Nb_beta_visible_189_{y}_{x}.npz")
        if sha256(path) != row["volume_sha256"]:
            raise ValueError("Donor archive checksum changed")
        with np.load(path, allow_pickle=False) as data:
            out[f"BCC_{y}_{x}"] = data["mask"][keep]
    return out


def evaluate(q, valid, ref, keep, donors):
    with TemporaryDirectory(prefix="ebsd_mask_intervention_") as folder:
        return evaluate_spooled(q, valid, ref, keep, donors, Path(folder))


def evaluate_spooled(q, valid, ref, keep, donors, folder):
    masks = {"original": valid[keep]}
    masks.update({name: valid[keep] & donor for name, donor in donors.items()})
    eligible = valid & (ref > 0)
    hidden = np.ones_like(valid)
    hidden[keep] = False
    common = eligible.copy()
    outcomes = {}
    for condition, visible in masks.items():
        measured = q[keep].copy()
        measured[~visible] = (1, 0, 0, 0)
        predicted = reconstruct(measured, visible, keep, valid.shape)
        outcomes[condition] = observed_statistics(measured, visible)
        for method in METHODS:
            prediction, labels, _ = predicted.pop(method)
            common &= labels > 0
            np.save(folder / f"{condition}_{method}_q.npy", prediction, allow_pickle=False)
            np.save(folder / f"{condition}_{method}_labels.npy", labels, allow_pickle=False)
        del predicted, prediction, labels
    use = common & hidden
    score_support = eligible & hidden
    baseline = sampled_c2(ref, common, hidden)
    result = {}
    for condition, optics in outcomes.items():
        metrics = {}
        for method in METHODS:
            prediction = np.load(folder / f"{condition}_{method}_q.npy", mmap_mode="r", allow_pickle=False)
            labels = np.load(folder / f"{condition}_{method}_labels.npy", mmap_mode="r", allow_pickle=False)
            angle = cr.misorientation_angle(prediction[use], q[use])
            faces = mx.interface_face_scores(labels, ref, common, hidden)
            delta = sampled_c2(labels, common, hidden) - baseline
            metrics[method] = {"hidden_deg": float(angle.mean()), "strict_face_f1": faces["exact_f1_micro"],
                               "hidden_c2_rmse": float(np.sqrt(np.mean(delta**2, axis=1)).mean()),
                               "hidden_coverage": float((labels[score_support] > 0).mean())}
            del prediction, labels
        chosen = "bounded_flow" if optics["mask_face_share"] >= .5 else "linked_centroid"
        result[condition] = {"observed_geometry": optics, "fixed_mask_majority_choice": chosen, "metrics": metrics}
    return {"common_hidden_voxels": int(use.sum()), "available_hidden_voxels": int(score_support.sum()),
            "conditions": result}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--recipient", choices=RECIPIENTS, required=True)
    args = cli.parse_args()
    recipient = args.recipient
    keep = verify_code()
    source = score_path(recipient)
    report = json.loads(source.read_text(encoding="utf-8"))
    origin, arrays = next(cases(recipient, report))
    row = evaluate(*arrays, keep, donor_masks(keep))
    row.update({"recipient": recipient, "origin_zyx": origin, "source_sha256": sha256(source),
                "synthetic_observation_dropout_only": True, "keep": keep.tolist()})
    path = ROOT / f"mask_intervention_{recipient}.json"
    path.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    for key, item in row["conditions"].items():
        print(recipient, key, item["fixed_mask_majority_choice"],
              {name: (round(values["hidden_deg"], 4), round(values["strict_face_f1"], 4))
               for name, values in item["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
