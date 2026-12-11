"""Evaluate observed-only indexing repair on native sparse EBSD sections."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_external import load_input, sha256
from exp4_observed import cr, mx, track_sections
from exp4_section_flow import sampled_c2
from exp5_indexing_repair import COMPATIBLE_DEG, NEIGHBORS, repair_section
from exp7_cap_selection import PRIMARY, ROOT, score_path
from exp7_endpoint_paths import cases
from exp7_ia_interior import verify_code
from exp7_zircaloy_phase_partition import read_volume
from linked_sections import linked_sections
from phase_partition import phase_partitions
from section_flow import orientations_from_sections, reconstruct_bounded


ZIRCONIUM = "Zircaloy4Nb_beta"


def bracketed_additions(q, available, proposed, filled):
    """Use interpolating anchors only where both adjacent measured layers support filling."""
    approved = np.zeros_like(available)
    for i in range(1, len(q) - 1):
        check = proposed[i] & available[i - 1] & available[i + 1]
        approved[i, check] = ((cr.misorientation_angle(filled[i, check], q[i - 1, check]) <= COMPATIBLE_DEG) &
                              (cr.misorientation_angle(filled[i, check], q[i + 1, check]) <= COMPATIBLE_DEG))
    return approved


def prepared_variants(q, available, eligible):
    per_plane = [repair_section(plane, indexed) for plane, indexed in zip(q, available)]
    smooth = np.stack([v["smooth"][0] for v in per_plane])
    filled = np.stack([v["fill"][0] for v in per_plane])
    proposed = np.stack([v["fill"][1] for v in per_plane]) & ~available
    allowed = proposed & eligible
    bracketed = bracketed_additions(q, available, allowed, filled)
    return {"raw": (q, available), "smooth": (smooth, available), "fill": (filled, available | allowed),
            "smooth_fill": (np.where(allowed[..., None], filled, smooth), available | allowed),
            "bracketed_fill": (filled, available | bracketed)}, int((proposed & ~eligible).sum())


def frozen_track_fill(tracks, proposed):
    """Extend an existing grain only when all original local labels agree."""
    _, height, width = tracks.shape
    padded = np.pad(tracks, ((0, 0), (1, 1), (1, 1)))
    assigned = np.zeros(tracks.shape, dtype=tracks.dtype)
    possible = proposed.copy()
    for dy, dx in NEIGHBORS:
        neighbor = padded[:, 1+dy:1+dy+height, 1+dx:1+dx+width]
        possible &= (assigned == 0) | (neighbor == 0) | (neighbor == assigned)
        take = possible & (assigned == 0) & (neighbor > 0)
        assigned[take] = neighbor[take]
    output = tracks.copy()
    output[possible] = assigned[possible]
    return output


def audit_hidden_phase(models, holdout, truth):
    measured_beta, measured_alpha = truth == 2, truth == 1
    support = measured_alpha | measured_beta
    output = {}
    for name, (_, labels) in models.items():
        predicted = labels[holdout] > 0
        base_name = "bounded_raw" if name.startswith("bounded_") else "raw"
        added = predicted & (models[base_name][1][holdout] == 0)
        recovered = int((predicted & measured_beta).sum())
        denominator = int((predicted & support).sum() + measured_beta.sum())
        output[name] = {"measured_alpha": int(measured_alpha.sum()), "measured_beta": int(measured_beta.sum()),
                        "wrongly_claimed_alpha": int((predicted & measured_alpha).sum()),
                        "recovered_beta": recovered, "beta_prediction_f1": 2 * recovered / denominator if denominator else None,
                        "added_claims_by_phase": [int((added & (truth == i)).sum()) for i in range(3)]}
    return output


def strict_face_f1_with_abstentions(field, reference, supported_truth, hidden):
    counts = np.zeros(3, dtype=np.int64)
    for axis in range(field.ndim):
        prediction, measured, support, unobserved = (np.moveaxis(v, axis, 0)
                                                     for v in (field, reference, supported_truth, hidden))
        eligible = support[1:] & support[:-1] & (unobserved[1:] | unobserved[:-1])
        found = eligible & (prediction[1:] > 0) & (prediction[:-1] > 0) & (prediction[1:] != prediction[:-1])
        actual = eligible & (measured[1:] != measured[:-1])
        counts += (found.sum(), actual.sum(), (found & actual).sum())
    predicted, actual, matched = map(int, counts)
    return 2 * matched / (predicted + actual) if predicted + actual else None


def evaluate(q, mask, reference, keep, phase=None, hidden_phase=None, *, freeze_tracks=False, gate_new_beta=False):
    available = mask[keep]
    observed = q[keep].copy()
    observed[~available] = (1., 0., 0., 0.)
    eligible = np.ones_like(available) if phase is None else phase == 0
    variants, rejected = prepared_variants(observed, available, eligible)
    tracks_by_name = {}
    if freeze_tracks:
        raw_tracks = track_sections(observed, available)
        measured, fill_support = variants["fill"]
        anchored = frozen_track_fill(raw_tracks, fill_support & ~available)
        tracks_by_name = {"raw": raw_tracks, "frozen_tracks": anchored}
        variants = {"raw": variants["raw"], "frozen_tracks": (measured, anchored > 0)}
    models = {}
    common = mask & (reference > 0)
    hidden = np.ones_like(mask)
    hidden[keep] = False
    for name, (measured, support) in variants.items():
        equivalent = {"fill": "raw", "bracketed_fill": "raw", "smooth_fill": "smooth"}.get(name)
        if equivalent and np.array_equal(support, available):
            models[name] = models[equivalent]
            if phase is not None:
                models[f"bounded_{name}"] = models[f"bounded_{equivalent}"]
            continue
        measured = measured.copy()
        measured[~support] = (1., 0., 0., 0.)
        tracks = tracks_by_name[name] if freeze_tracks else track_sections(measured, support)
        field = linked_sections(measured, tracks, keep, mask.shape)
        pred = orientations_from_sections(measured, tracks, keep, field)
        models[name] = (pred, field)
        if phase is not None:
            models[f"bounded_{name}"] = reconstruct_bounded(measured, tracks, keep, mask.shape, move=True)
    if gate_new_beta:
        certain = phase_partitions(phase, keep, len(q))["transported_certain"]
        for prefix in ("", "bounded_"):
            raw = models[f"{prefix}raw"][1]
            pred, candidate = models[f"{prefix}frozen_tracks"]
            added = (candidate > 0) & (raw == 0)
            for name, exclude in (("exclude_alpha", certain == 1), ("require_beta", certain != 2)):
                models[f"{prefix}frozen_tracks_{name}"] = pred, np.where(added & exclude, 0, candidate)
    if hidden_phase is not None:
        holdout, truth = hidden_phase()
        return {"phase_midpoints": audit_hidden_phase(models, holdout, truth),
                "midpoint_layers": holdout.tolist(), "excluded_native_proposals_by_phase": rejected}
    for pred, field in models.values():
        pred[keep] = observed
        # Added evidence may influence the hidden prediction. Measured status remains unchanged at output.
        visible_labels = field[keep]
        visible_labels[~available] = 0
        field[keep] = visible_labels
        common &= field > 0
    use = common & hidden
    target = sampled_c2(reference, common, hidden)
    metrics = {}
    for name, (pred, field) in models.items():
        angle = cr.misorientation_angle(pred[use], q[use])
        faces = mx.interface_face_scores(field, reference, common, hidden)
        c2_error = sampled_c2(field, common, hidden) - target
        metrics[name] = {"hidden_deg": float(angle.mean()), "face_f1": faces["exact_f1_micro"],
                         "axial_c2_rmse_by_axis": np.sqrt(np.mean(c2_error ** 2, axis=1)).tolist(),
                         "coverage": float((field[mask & hidden] > 0).mean())}
        if gate_new_beta:
            metrics[name]["face_f1_with_abstentions"] = strict_face_f1_with_abstentions(field, reference, mask & (reference > 0), hidden)
    return {"shared_hidden_voxels": int(use.sum()), "visible_index_fraction": float(available.mean()),
            "added_visible_evidence": {name: int((support & ~available).sum()) for name, (_, support) in variants.items()},
            "excluded_native_proposals_by_phase": rejected, "metrics": metrics}


def specimen_cases(specimen, catalog):
    if specimen == "AA6014_NoIA":
        *arrays, _, _ = load_input(Path("data/processed/AA6014_NoIA_remote.npz"),
                                    Path("_audit/aa6014_noia_external.json"))
        for row in json.loads(catalog.read_text(encoding="utf-8"))["windows"]:
            origin = row["origin_zyx"]
            tile = tuple(slice(i, i + 64) for i in origin)
            yield origin, [a[tile] for a in arrays], None
        return
    if specimen != ZIRCONIUM:
        for origin, data in cases(specimen, json.loads(catalog.read_text(encoding="utf-8"))):
            yield origin, data, None
        return
    source = json.loads(catalog.read_text(encoding="utf-8"))
    start = source["start_layer"]
    phase_catalog = Path(f"_audit/zircaloy_registered_visible_phase_{start}.json")
    phase_rows = {tuple(row["origin_yx"]): row for row in json.loads(phase_catalog.read_text(encoding="utf-8"))["windows"]}
    for row in (*source["windows"], *source["skipped"]):
        y, x = row["origin_yx"]
        volume = Path(f"data/processed/Zircaloy4Nb_beta_visible_{start}_{y}_{x}.npz")
        if not volume.exists():
            continue
        if sha256(volume) != row["volume_sha256"]:
            raise ValueError(f"Source fingerprint differs: {volume}")
        with np.load(volume, allow_pickle=False) as data:
            arrays = [data[k] for k in ("quat", "mask", "lab")]
        with read_volume(phase_rows[y, x], "phase") as data:
            np.testing.assert_array_equal(data["keep"], verify_code())
            phase = data["phase"]
        yield [start, y, x], arrays, phase


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--specimen", choices=(*PRIMARY, "AA6014_NoIA", "Zircaloy4Nb_beta_depth301"), required=True)
    cli.add_argument("--phase-audit", action="store_true", help="Score against separately indexed hidden phase slices")
    cli.add_argument("--freeze-tracks", action="store_true", help="Allow repairs only within original tracked grain IDs")
    cli.add_argument("--gate-new-beta", action="store_true", help="Screen new beta claims using only visible phase labels")
    cli.add_argument("--resume", action="store_true", help="Continue after verifying the saved inputs")
    args = cli.parse_args()
    specimen = ZIRCONIUM if args.specimen.endswith("_depth301") else args.specimen
    catalog = (ROOT / "linked_sections_Zircaloy4Nb_beta_visible_survey_301_4x.json"
               if args.specimen.endswith("_depth301") else score_path(specimen))
    keep = verify_code()
    if args.phase_audit and specimen != ZIRCONIUM:
        cli.error("This experiment only has hidden phase truth for the zirconium specimen")
    if args.gate_new_beta and (specimen != ZIRCONIUM or not args.freeze_tracks):
        cli.error("The beta gate requires a zirconium phase map and --freeze-tracks")
    prefix = "native_indexing_phase_audit" if args.phase_audit else "native_indexing_repair"
    suffix = ("_frozen_tracks" if args.freeze_tracks else "") + ("_gated" if args.gate_new_beta else "")
    output = ROOT / f"{prefix}_{args.specimen}{suffix}.json"
    result = {"specimen": args.specimen, "catalog_sha256": sha256(catalog), "keep": keep.tolist(), "rows": []}
    if args.resume and output.exists():
        saved = json.loads(output.read_text(encoding="utf-8"))
        if any(saved[key] != result[key] for key in ("specimen", "catalog_sha256", "keep")):
            raise ValueError("The saved run uses a different input catalog or kept layers")
        result = saved
    for index, (origin, arrays, phase) in enumerate(specimen_cases(specimen, catalog)):
        provenance = {"origin_zyx": origin, "inputs_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]}
        if phase is not None:
            provenance["visible_phase_sha256"] = hashlib.sha256(phase.tobytes()).hexdigest()
        read_hidden = None
        if args.phase_audit:
            reference_catalog = Path(f"_audit/zircaloy_registered_hidden_midpoint_phase_{origin[0]}.json")
            reference_manifest = json.loads(reference_catalog.read_text(encoding="utf-8"))
            hidden_keep = np.asarray(reference_manifest["keep"])
            assert not np.intersect1d(hidden_keep, keep).size
            reference = next(w for w in reference_manifest["windows"] if w["origin_yx"] == origin[1:])
            provenance["hidden_phase_archive_sha256"] = reference["phase_volume_sha256"]

            def read_hidden():
                with read_volume(reference, "phase") as data:
                    return hidden_keep, data["phase"]

        if index < len(result["rows"]):
            row = result["rows"][index]
            if any(row.get(key) != value for key, value in provenance.items()):
                raise ValueError("A previously scored source volume was changed")
            continue
        row = evaluate(*arrays, keep, phase, read_hidden,
                       freeze_tracks=args.freeze_tracks, gate_new_beta=args.gate_new_beta)
        result["rows"].append({**provenance, **row})
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(output)
        print(args.specimen, origin, row["phase_midpoints"] if args.phase_audit else row["added_visible_evidence"], flush=True)


if __name__ == "__main__":
    main()
