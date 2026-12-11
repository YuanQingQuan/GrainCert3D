"""Check whether endpoint grain area priors improve 4× reconstruction."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr, mx, rc, track_sections
from exp4_hybrid_indep import load_volume, window_grid
from exp4_section_flow import sampled_c2
from exp5_scout_planes import cases
from exp7_al1050_labdct import al6016_data, centered_tiles, cube
from linked_endpoint_area import area_profile, endpoint_curvature, reconstruct_area
from linked_sections import linked_sections
from section_flow import orientations_from_sections, reconstruct_bounded


OUTPUT = Path("results/exp4/linked_endpoint_area.json")
AUDIT = Path("results/exp4/linked_endpoint_area_identity_audit.json")
EXTERNAL = Path("results/exp4/linked_endpoint_area_mixed_external.json")
CONTACT = Path("results/exp4/linked_endpoint_area_contact_replay.json")
CONTACT_DISJOINT = Path("results/exp4/linked_endpoint_area_contact_disjoint.json")
CURVED = Path("results/exp4/linked_endpoint_area_curvature_replay.json")
SHAPE_RANK = Path("results/exp4/linked_endpoint_area_shape_rank.json")
VISIBLE_FLOOR = .8


def evaluate(q, valid, truth, axis, *, modes=(("linear_area", "linear"), ("radius_area", "radius"))):
    q, valid, truth = [np.moveaxis(array, axis, 0) for array in (q, valid, truth)]
    keep = rc.known_slices(len(valid), 4)
    observed = valid[keep]
    measured = q[keep].copy()
    measured[~observed] = (1, 0, 0, 0)
    tracks = track_sections(measured, observed)
    measured_yet = np.zeros(valid.shape, bool)
    measured_yet[keep] = True
    nearest = np.abs(np.arange(len(valid))[:, None] - keep).argmin(axis=1)
    qb, lb = reconstruct_bounded(measured, tracks, keep, valid.shape, move=True)
    methods = {"nearest": (measured[nearest], tracks[nearest]), "bounded_flow": (qb, lb)}
    labels = linked_sections(measured, tracks, keep, valid.shape)
    methods["linked_centroid"] = orientations_from_sections(measured, tracks, keep, labels), labels
    area_diagnostics = {}
    for name, mode in modes:
        edits = []
        labels = reconstruct_area(tracks, keep, valid.shape, mode, edits)
        methods[name] = orientations_from_sections(measured, tracks, keep, labels), labels
        if edits:
            area_diagnostics[name] = {k: sum(j[k] for j in edits) for k in edits[0]}
            assert area_diagnostics[name]["post_l1"] <= area_diagnostics[name]["pre_l1"]
    common = valid & (truth > 0)
    for field, lab in methods.values():
        np.testing.assert_array_equal(field[keep], measured)
        np.testing.assert_array_equal(lab[keep], tracks)
        common &= lab > 0
    hidden = ~measured_yet
    use = common & hidden
    ref_c2 = sampled_c2(truth, common, hidden)
    outcome = {}
    for name, (field, lab) in methods.items():
        delta = sampled_c2(lab, common, hidden) - ref_c2
        angle = cr.misorientation_angle(field[use], q[use])
        outcome[name] = {
            "hidden_deg": float(angle.mean()),
            "face_f1": mx.interface_face_scores(lab, truth, common, hidden)["exact_f1_micro"],
            "axis_c2_rmse_zyx": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
            "common_hidden_voxels": int(use.sum()),
        }
    return {"slice_normal": "zyx"[axis], "observed_indices": keep.tolist(), "coverage": float(observed.mean()),
            "area_tracking_diagnostics": area_diagnostics, "metrics": outcome}


def audit_profiles(valid, truth, axis):
    valid = np.moveaxis(valid, axis, 0)
    truth = np.moveaxis(truth, axis, 0)
    keep = rc.known_slices(len(valid), 4)
    sums = {k: {"instances": 0, "absolute_linear": 0., "absolute_radius": 0., "target_area": 0}
            for k in ("two_endpoints", "one_endpoint")}
    for lo, hi in zip(keep[:-1], keep[1:]):
        for z in range(lo + 1, hi):
            support = valid[lo] & valid[z] & valid[hi]
            left, hidden, right = truth[[lo, z, hi]][:, support]
            ids = np.union1d(left[left > 0], right[right > 0])
            if not ids.size:
                continue
            n = int(max(ids[-1], hidden.max(initial=0))) + 1
            a, real, b = [np.bincount(field, minlength=n)[ids] for field in (left, hidden, right)]
            t = (z - lo) / (hi - lo)
            linear = (1 - t) * a + t * b
            radius = ((1 - t) * np.sqrt(a) + t * np.sqrt(b))**2
            shared = (a > 0) & (b > 0)
            for case, flags in (("two_endpoints", shared), ("one_endpoint", ~shared)):
                row = sums[case]
                row["instances"] += int(flags.sum())
                row["target_area"] += int(real[flags].sum())
                row["absolute_linear"] += float(np.abs(real[flags] - linear[flags]).sum())
                row["absolute_radius"] += float(np.abs(real[flags] - radius[flags]).sum())
    return {"slice_normal": "zyx"[axis], "area_prior_identity_audit": sums}


def curvature_audit(valid, truth, axis):
    labels = np.moveaxis(np.where(valid, truth, 0), axis, 0)
    keep = rc.known_slices(len(labels), 4)
    sections = labels[keep]
    tally = {"linked_instances": 0, "eligible_instances": 0, "base_abs_error": 0.,
             "curved_abs_error": 0., "base_abs_error_on_eligible": 0., "curved_abs_error_on_eligible": 0.}
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        a, b = sections[i:i+2]
        ids = np.intersect1d(a[a > 0], b[b > 0])
        if not len(ids):
            continue
        left, right = [np.bincount(q.ravel(), minlength=int(ids[-1])+1)[ids] for q in (a,b)]
        curvature = endpoint_curvature(sections, keep, i, ids, left, right)
        selected = curvature != 0
        for z in range(lo+1, hi):
            t = (z-lo) / (hi-lo)
            truth_area = np.bincount(labels[z].ravel(), minlength=int(ids[-1])+1)[ids]
            base = np.abs(area_profile(left, right, t, "mixed") - truth_area)
            altered = np.abs(area_profile(left, right, t, "mixed", curvature=curvature, gap=hi-lo) - truth_area)
            tally["linked_instances"] += len(ids)
            tally["eligible_instances"] += int(selected.sum())
            tally["base_abs_error"] += float(base.sum())
            tally["curved_abs_error"] += float(altered.sum())
            tally["base_abs_error_on_eligible"] += float(base[selected].sum())
            tally["curved_abs_error_on_eligible"] += float(altered[selected].sum())
    return tally


def eligible_window(arrays, origin, side):
    keep = rc.known_slices(side, 4)
    tile = cube(arrays, origin, side)
    valid = tile[1]
    return tile if min(float(np.moveaxis(valid, axis, 0)[keep].mean())
                       for axis in range(3)) >= VISIBLE_FLOOR else None


def external_cases():
    for name in ("PureIron", "SmallIN100"):
        arrays = load_volume(name)
        count = 0
        for origin in window_grid(arrays[1].shape):
            tile = eligible_window(arrays, origin, 64)
            if tile is not None:
                yield name, origin, tile, "held_specimen"
                count += 1
                if count == 2:
                    break
    arrays, _ = al6016_data()
    shape = arrays[1].shape
    length = min(64, *shape)
    earlier = tuple((n - length) // 2 for n in shape)
    count = 0
    for origin in centered_tiles(shape, 32):
        if not any(x + 32 <= y or y + length <= x for x, y in zip(origin, earlier)):
            continue
        tile = eligible_window(arrays, origin, 32)
        if tile is not None:
            yield "Al6016-T4", origin, tile, "held_region"
            count += 1
            if count == 2:
                break


def disjoint_contact_cases():
    used = [Path("results/exp4/linked_endpoint_area.json"), EXTERNAL]
    exclusion = {}
    for artifact in used:
        windows = json.loads(artifact.read_text(encoding="utf-8"))["windows"]
        for window in windows:
            side = window["rows"][0]["observed_indices"][-1] + 1
            exclusion.setdefault(window["specimen"], []).append((window["origin"], side))
    for name in ("Al6016-T4", "BeladiFerrite"):
        arrays = al6016_data()[0] if name == "Al6016-T4" else load_volume(name)
        count = 0
        for origin in centered_tiles(arrays[1].shape, 32):
            overlaps = any(all(x + 32 > y and y + old_side > x for x, y in zip(origin, old))
                           for old, old_side in exclusion[name])
            if overlaps:
                continue
            tile = eligible_window(arrays, origin, 32)
            if tile is not None:
                yield name, origin, tile, "contact_disjoint_region"
                count += 1
                if count == 2:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--identity-audit", action="store_true", help="Use real hidden identities to audit the area priors.")
    mode.add_argument("--mixed-external", action="store_true", help="Apply the mixed rule in held specimens and regions.")
    mode.add_argument("--contact-replay", action="store_true", help="Compare contact-guarded and unguarded area updates.")
    mode.add_argument("--contact-disjoint", action="store_true", help="Verify the contact rule in disjoint measured windows.")
    mode.add_argument("--curvature-replay", action="store_true", help="Compare mixed area with visible curvature correction.")
    mode.add_argument("--shape-rank", action="store_true", help="Use local contour curvature to rank the same area moves.")
    options = parser.parse_args()
    contact = options.contact_replay or options.contact_disjoint
    external = options.mixed_external or contact
    output = OUTPUT
    if options.shape_rank:
        output = SHAPE_RANK
    elif options.curvature_replay:
        output = CURVED
    elif options.contact_disjoint:
        output = CONTACT_DISJOINT
    elif options.contact_replay:
        output = CONTACT
    elif options.mixed_external:
        output = EXTERNAL
    elif options.identity_audit:
        output = AUDIT
    result = {"native_stride": 4, "windows": []}
    if options.curvature_replay or options.shape_rank:
        windows = [*(w for w in external_cases() if w[3] == "held_specimen"), *disjoint_contact_cases()]
    elif options.contact_disjoint:
        windows = disjoint_contact_cases()
    else:
        windows = external_cases() if external else ((*case, "area_development") for case in cases())
    for name, origin, arrays, cohort in windows:
        rows = []
        result["windows"].append({"specimen": name, "origin": origin, "rows": rows, "cohort": cohort,
                                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        for axis in range(3):
            if options.shape_rank:
                row = evaluate(*arrays, axis, modes=(("curved_area", "curved"), ("shape_rank", "shape_rank")))
            elif options.curvature_replay:
                row = evaluate(*arrays, axis, modes=(("mixed_area", "mixed"), ("curved_area", "curved")))
                row["curvature_identity_audit"] = curvature_audit(*arrays[1:], axis)
            elif external:
                modes = (("mixed_area", "mixed"),)
                if contact:
                    modes += (("mixed_contact", "mixed_contact"),)
                row = evaluate(*arrays, axis, modes=modes)
                row.update(audit_profiles(*arrays[1:], axis))
            else:
                row = audit_profiles(*arrays[1:], axis) if options.identity_audit else evaluate(*arrays, axis)
            rows.append(row)
            if options.identity_audit:
                print(name, row["slice_normal"], row["area_prior_identity_audit"], flush=True)
            else:
                print(name, row["slice_normal"], {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 6))
                                                  for k, v in row["metrics"].items()}, flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
