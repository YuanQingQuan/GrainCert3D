"""Validate a visible-only choice of distance clipping across whole EBSD specimens."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_external import load_input, sha256
from exp4_hybrid_indep import MATERIALS, load_volume
from exp4_observed import cr, track_sections
from exp7_ia_interior import verify_code
from linked_sections import linked_sections
from observed import _section_labels
from section_flow import orientations_from_sections, reconstruct_bounded


ROOT = Path("results/exp4")
SPECIMENS = (*MATERIALS, "AA6014_IA_interior", "Zircaloy4Nb_beta", "AA6014_NoIA")
PRIMARY = SPECIMENS[:-1]
CHOICES = ("bounded_flow", "linked_flow")
BCC = ("PureIron", "BeladiFerrite", "Zircaloy4Nb_beta")


def score_path(specimen):
    suffix = "_visible_survey_189" if specimen == "Zircaloy4Nb_beta" else ""
    return ROOT / f"linked_sections_{specimen}{suffix}_4x.json"


def output_path(specimen):
    return ROOT / f"cap_selection_observed_{specimen}.json"


def observations(specimen, report):
    if specimen == "Zircaloy4Nb_beta":
        for row in report["windows"]:
            y, x = row["origin_yx"]
            path = Path(f"data/processed/Zircaloy4Nb_beta_visible_189_{y}_{x}.npz")
            if sha256(path) != row["volume_sha256"]:
                raise ValueError(f"Unexpected external BCC input: {path}")
            with np.load(path, allow_pickle=False) as fields:
                yield [0, y, x], fields["quat"], fields["mask"]
        return
    if specimen == "AA6014_IA_interior":
        q, valid, _, _, digest = load_input(Path("data/processed/AA6014_IA_interior.npz"),
                                           Path("_audit/aa6014_ia_interior.json"))
        if digest != report["input_sha256"]:
            raise ValueError("FCC volume and frozen score hashes disagree")
    elif specimen == "AA6014_NoIA":
        q, valid, _, _, _ = load_input(Path("data/processed/AA6014_NoIA_remote.npz"),
                                      Path("_audit/aa6014_noia_external.json"))
    else:
        q, valid, _ = load_volume(specimen)
    for row in report["windows"]:
        origin = row["origin_zyx"]
        tile = tuple(slice(o, o + 64) for o in origin)
        yield origin, q[tile], valid[tile]


def face_counts(predicted, reference, support):
    """Return predicted, measured and matched in-plane face counts."""
    counts = np.zeros(3, dtype=np.int64)
    for axis in range(2):
        p, r, mask = (np.moveaxis(a, axis, 0) for a in (predicted, reference, support))
        available = mask[:-1] & mask[1:]
        pred_faces = available & (p[:-1] != p[1:])
        ref_faces = available & (r[:-1] != r[1:])
        counts += (pred_faces.sum(), ref_faces.sum(), (pred_faces & ref_faces).sum())
    return counts


def f1(counts):
    pred, ref, matched = counts
    return float(2 * matched / (pred + ref)) if pred + ref else 0.


def rank_choices(first, second):
    return CHOICES[1] if second > first else CHOICES[0]


def preview(measured, valid, physical_keep, *, compression):
    """Predict alternating exposed planes after retracking from retained planes only."""
    keep = np.asarray(physical_keep)
    regular = np.flatnonzero(keep == 4 * np.arange(len(keep)))
    depth = keep // compression
    totals = {name: np.zeros(3, dtype=np.int64) for name in CHOICES}
    angles = dict.fromkeys(CHOICES, 0.)
    scored = 0
    detail = []
    target_labels = {idx: _section_labels(measured[idx], valid[idx], 5.) for idx in regular[1:-1]}
    for parity in (0, 1):
        chosen = regular[parity::2]
        holdout = regular[1 - parity::2]
        holdout = holdout[(holdout > chosen[0]) & (holdout < chosen[-1])]
        obs, mask = measured[chosen], valid[chosen]
        proposed_depth = depth[chosen] - depth[chosen[0]]
        shape = (int(proposed_depth[-1]) + 1, *mask.shape[1:])
        tracks = track_sections(obs, mask)
        q_cap, clipped = reconstruct_bounded(obs, tracks, proposed_depth, shape, move=True)
        linked = linked_sections(obs, tracks, proposed_depth, shape, local_transport=True)
        q_linked = orientations_from_sections(obs, tracks, proposed_depth, linked)
        for idx in holdout:
            at = int(depth[idx] - depth[chosen[0]])
            common = valid[idx] & (clipped[at] > 0) & (linked[at] > 0)
            scored += int(common.sum())
            rows = {}
            for name, lab, q in zip(CHOICES, (clipped, linked), (q_cap, q_linked)):
                counts = face_counts(lab[at], target_labels[idx], common)
                totals[name] += counts
                angles[name] += float(cr.misorientation_angle(q[at][common], measured[idx][common]).sum())
                rows[name] = counts.tolist()
            detail.append({"observed_plane": int(keep[idx]), "paired_voxels": int(common.sum()), "face_counts": rows})
    scores = {name: {"face_f1": f1(totals[name]), "face_counts": totals[name].tolist(),
                     "mean_deg": angles[name] / scored if scored else None} for name in CHOICES}
    return {"choice": rank_choices(*(scores[name]["face_f1"] for name in CHOICES)),
            "scores": scores, "visible_validation_voxels": scored, "planes": detail}


def observed_statistics(measured, valid):
    indexed_faces = masked_faces = 0
    for q, mask in zip(measured, valid):
        labels = _section_labels(q, mask, 5.)
        for axis in range(2):
            m, l = (np.moveaxis(a, axis, 0) for a in (mask, labels))
            indexed_faces += int(np.count_nonzero(m[:-1] & m[1:] & (l[:-1] != l[1:])))
            masked_faces += int(np.count_nonzero(m[:-1] != m[1:]))
    total = indexed_faces + masked_faces
    return {"index_fraction": float(valid.mean()), "phase_or_index_boundary_faces": masked_faces,
            "measured_internal_faces": indexed_faces,
            "mask_face_share": masked_faces / total if total else 0.}


def reconstruct_from_mask_regime(measured, valid, keep, shape):
    """Apply the fixed mask-majority rule without reconstructing unused candidates."""
    share = observed_statistics(measured, valid)["mask_face_share"]
    tracked = track_sections(measured, valid)
    if share >= .5:
        q, lab = reconstruct_bounded(measured, tracked, keep, shape, move=True)
        return "bounded_flow", q, lab
    lab = linked_sections(measured, tracked, keep, shape)
    return "linked_centroid", orientations_from_sections(measured, tracked, keep, lab), lab


def verify_sampler():
    """Confirm the executable route matches the sealed candidate on one cube per specimen."""
    from exp4_linked_sections import reconstruct

    keep = verify_code()
    for specimen in PRIMARY:
        report = json.loads(score_path(specimen).read_text(encoding="utf-8"))
        origin, q, valid = next(observations(specimen, report))
        measured, mask = q[keep].copy(), valid[keep].copy()
        measured[~mask] = (1, 0, 0, 0)
        selected, pred, labels = reconstruct_from_mask_regime(measured, mask, keep, valid.shape)
        expected = reconstruct(measured, mask, keep, valid.shape)[selected]
        np.testing.assert_array_equal(pred, expected[0])
        np.testing.assert_array_equal(labels, expected[1])
        print(specimen, origin, selected, "exact candidate equality", flush=True)


def compute(specimen):
    keep = verify_code()
    path = score_path(specimen)
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if "keep" in frozen:
        np.testing.assert_array_equal(frozen["keep"], keep)
    output = {"specimen": specimen, "frozen_scores_sha256": sha256(path), "windows": []}
    for origin, q, mask in observations(specimen, frozen):
        measured, valid = q[keep].copy(), mask[keep].copy()
        measured[~valid] = (1, 0, 0, 0)
        native = preview(measured, valid, keep, compression=1)
        rescaled = preview(measured, valid, keep, compression=2)
        features = observed_statistics(measured, valid)
        agreement = CHOICES[1] if native["choice"] == rescaled["choice"] == CHOICES[1] else CHOICES[0]
        output["windows"].append({"origin_zyx": origin,
                                  "observable_input_sha256": hashlib.sha256(measured.tobytes() + valid.tobytes()).hexdigest(),
                                  **features, "preview_native": native, "preview_rescaled": rescaled,
                                  "agreement_choice": agreement})
        print(specimen, origin, round(features["mask_face_share"], 3), native["choice"], rescaled["choice"], flush=True)
        output_path(specimen).write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


def threshold_model(train, feature, increasing):
    values = sorted({row[feature] for rows in train.values() for row in rows})
    candidates = [-1., *[(a + b) / 2 for a, b in zip(values[:-1], values[1:])], 2.]

    def method(row, threshold):
        return CHOICES[1] if (row[feature] > threshold) == increasing else CHOICES[0]

    def train_score(threshold):
        return np.mean([np.mean([row["sealed_scores"][method(row, threshold)]["face_f1"] for row in rows])
                        for rows in train.values()])

    return max(candidates, key=train_score), method


def mean_metrics(rows, method):
    scores = [row["sealed_scores"][row["methods"].get(method, method)] for row in rows]
    return {"face_f1": float(np.mean([score["face_f1"] for score in scores])),
            "hidden_deg": float(np.mean([score["hidden_deg"] for score in scores])),
            "hidden_c2_rmse": float(np.mean([score["hidden_c2_rmse_zyx"] for score in scores])),
            "coverage": float(np.mean([score["coverage"] for score in scores]))}


def summarize():
    by_specimen = {}
    for specimen in SPECIMENS:
        path = score_path(specimen)
        stored = json.loads(output_path(specimen).read_text(encoding="utf-8"))
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if stored["frozen_scores_sha256"] != sha256(path) or len(stored["windows"]) != len(frozen["windows"]):
            raise ValueError(f"Frozen score mismatch or incomplete observed replay: {specimen}")
        for row, reference in zip(stored["windows"], frozen["windows"]):
            origin = [0, *reference["origin_yx"]] if specimen == "Zircaloy4Nb_beta" else reference["origin_zyx"]
            if origin != row["origin_zyx"]:
                raise ValueError(f"Window ordering mismatch at {specimen} {origin}")
            row["sealed_scores"] = reference["metrics"]
            row["methods"] = {"preview_native": row["preview_native"]["choice"],
                              "preview_rescaled": row["preview_rescaled"]["choice"],
                              "preview_agreement": row["agreement_choice"],
                              "fixed_mask_majority_flow": CHOICES[0] if row["mask_face_share"] >= .5 else CHOICES[1],
                              "fixed_mask_majority_centroid": CHOICES[0] if row["mask_face_share"] >= .5
                              else "linked_centroid",
                              "heldout_oracle_f1": rank_choices(*(reference["metrics"][name]["face_f1"]
                                                                  for name in CHOICES)),
                              "heldout_oracle_four_f1": max((*CHOICES, "linked_centroid", "centroid_local_q"),
                                                           key=lambda name: reference["metrics"][name]["face_f1"])}
        by_specimen[specimen] = stored["windows"]

    trained = (("index_fraction", True), ("mask_face_share", False))
    methods = (*CHOICES, "linked_centroid", "centroid_local_q", "preview_native", "preview_rescaled", "preview_agreement",
               "fixed_mask_majority_flow", "fixed_mask_majority_centroid", "heldout_oracle_f1",
               "heldout_oracle_four_f1", *(x[0] for x in trained), *(x[0] + "_cross_structure" for x in trained))
    results = {}
    for specimen, rows in by_specimen.items():
        train = {name: by_specimen[name] for name in PRIMARY if name != specimen}
        opposite_structure = {name: by_specimen[name] for name in PRIMARY if (name in BCC) != (specimen in BCC)}
        cutoffs = {}
        for feature, increasing in trained:
            anchor, rule = threshold_model(train, feature, increasing)
            cross_anchor, cross_rule = threshold_model(opposite_structure, feature, increasing)
            cutoffs[feature] = anchor
            cutoffs[feature + "_cross_structure"] = cross_anchor
            for row in rows:
                row["methods"][feature] = rule(row, anchor)
                row["methods"][feature + "_cross_structure"] = cross_rule(row, cross_anchor)
        results[specimen] = {"training_specimens": list(train), "thresholds": cutoffs,
                             "cross_structure_training_specimens": list(opposite_structure),
                             "metrics": {name: mean_metrics(rows, name) for name in methods}, "windows": rows}

    macro = {method: {metric: float(np.mean([results[specimen]["metrics"][method][metric] for specimen in PRIMARY]))
                      for metric in results[PRIMARY[0]]["metrics"][method]} for method in methods}
    rng = np.random.default_rng(49186)
    boot = rng.integers(len(PRIMARY), size=(10_000, len(PRIMARY)))
    uncertainty = {}
    for method in ("fixed_mask_majority_flow", "fixed_mask_majority_centroid", "preview_native", "preview_rescaled"):
        uncertainty[method] = {}
        for baseline in ("bounded_flow", "linked_centroid", "centroid_local_q"):
            metrics = {}
            for metric in ("face_f1", "hidden_deg", "hidden_c2_rmse"):
                delta = np.array([results[s]["metrics"][method][metric] - results[s]["metrics"][baseline][metric]
                                  for s in PRIMARY])
                metrics[metric] = {"mean_delta": float(delta.mean()), "specimen_deltas": delta.tolist(),
                                   "descriptive_specimen_bootstrap_interval": np.quantile(delta[boot].mean(axis=1),
                                                                                         [.025, .975]).tolist()}
            uncertainty[method][baseline] = metrics
    report = {"primary_specimens": PRIMARY, "auxiliary": "AA6014_NoIA uses adjacent-layer registration",
              "equal_specimen_metrics": macro, "paired_specimen_deltas": uncertainty, "specimens": results}
    (ROOT / "cap_selection_leave_specimen_out.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                               encoding="utf-8")
    print(json.dumps(macro, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--specimen", choices=SPECIMENS)
    mode.add_argument("--summarize", action="store_true")
    mode.add_argument("--verify-sampler", action="store_true")
    args = cli.parse_args()
    if args.summarize:
        summarize()
    elif args.verify_sampler:
        verify_sampler()
    else:
        compute(args.specimen)


if __name__ == "__main__":
    main()
