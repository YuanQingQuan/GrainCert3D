"""Factor paired distance clipping and transported observation masks in 4x EBSD."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from exp4_external import load_input, sha256
from exp4_linked_sections import reconstruct, sampled_c2
from exp7_ia_interior import verify_code
from exp4_observed import cr, mx, track_sections
from advected import signed_section_distance
from linked_sections import finite_unmatched_distances
from section_flow import cubic_features, orientations_from_sections, reliable_flow


def diagnostic_labels(q, observed, keep, shape, *, cap_pairs, warp_support, local_flow,
                      cap_near_unknown=False, ignore_unknown_as_competitor=False):
    result = np.zeros(shape, dtype=observed.dtype)
    result[keep] = observed
    grid = np.indices(shape[1:], dtype=np.float32)
    features = cubic_features(q) if local_flow else None
    for index, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        left, right = observed[index:index + 2]
        flow = (reliable_flow(features[index], features[index + 1], left > 0, right > 0, gap, grid)
                if local_flow else None)
        visible = left > 0, right > 0
        if cap_near_unknown:
            well_observed = tuple(ndi.distance_transform_edt(v) > gap if (~v).any() else v for v in visible)
        depth_data = []
        for t in np.arange(1, gap) / gap:
            coordinates = (grid - t * flow[0], grid - (1 - t) * flow[1]) if flow is not None else None
            valid = tuple(ndi.map_coordinates(v, pos, order=0, mode="nearest")
                          for v, pos in zip(visible, coordinates)) if warp_support else visible
            clipping = cap_pairs
            if cap_near_unknown:
                trusted = [ndi.map_coordinates(w, pos, order=0, mode="nearest")
                           for w, pos in zip(well_observed, coordinates)]
                clipping = ~(trusted[0] & trusted[1])
            depth_data.append((t, coordinates, (1 - t) * valid[0], t * valid[1], clipping))
        target = result[lo + 1:hi]
        best = np.full(target.shape, np.inf)
        for grain in np.union1d(left[visible[0]], right[visible[1]]):
            a, b = left == grain, right == grain
            paired = a.any() and b.any()
            shift = None
            if paired:
                da, db = map(signed_section_distance, (a, b))
                if ignore_unknown_as_competitor:
                    for distance, inside, indexed in zip((da, db), (a, b), visible):
                        competitor = indexed & ~inside
                        if competitor.any():
                            distance[inside] = -ndi.distance_transform_edt(~competitor)[inside]
                        else:
                            distance[inside] = -gap
                if cap_pairs or cap_near_unknown:
                    capped_distances = np.clip(da, -gap, gap), np.clip(db, -gap, gap)
                if flow is None:
                    shift = np.asarray(ndi.center_of_mass(b)) - ndi.center_of_mass(a)
            elif a.any():
                da, db = finite_unmatched_distances(a, gap)
            else:
                db, da = finite_unmatched_distances(b, gap)
            for j, (t, coordinates, wa, wb, clipping) in enumerate(depth_data):
                aa, bb = capped_distances if paired and cap_pairs else (da, db)
                if coordinates is not None and (paired or warp_support):
                    aa, bb = (ndi.map_coordinates(d, pos, order=1, mode="nearest")
                              for d, pos in zip((aa, bb), coordinates))
                    if paired and cap_near_unknown:
                        aa, bb = (np.where(clipping, ndi.map_coordinates(d, pos, order=1, mode="nearest"), orig)
                                  for d, pos, orig in zip(capped_distances, coordinates, (aa, bb)))
                elif shift is not None:
                    aa = ndi.shift(aa, t * shift, order=1, mode="nearest")
                    bb = ndi.shift(bb, (t - 1) * shift, order=1, mode="nearest")
                cost = wa * aa + wb * bb
                win = (cost < best[j]) & ((wa > 0) | (wb > 0))
                target[j, win] = grain
                best[j, win] = cost[win]
    return result


def face_groups(labels, true, common, hidden, near_hole):
    groups = np.zeros((2, 3), dtype=np.int64)
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        eligible = common[a] & common[b] & (hidden[a] | hidden[b])
        rec, ref = labels[a] != labels[b], true[a] != true[b]
        near = near_hole[a] | near_hole[b]
        for group, domain in enumerate((near, ~near)):
            use = domain & eligible
            groups[group] += [np.count_nonzero(use & rec), np.count_nonzero(use & ref),
                              np.count_nonzero(use & rec & ref)]
    return groups.tolist()


def evaluate(q, valid, labels, keep):
    candidates = reconstruct(q[keep], valid[keep], keep, valid.shape)
    observed = track_sections(q[keep], valid[keep])
    for name, cap, warp, flow in (("linked_centroid_replay", False, False, False),
                                  ("linked_flow_replay", False, False, True),
                                  ("cap_linked_centroid", True, False, False),
                                  ("cap_linked_flow", True, False, True),
                                  ("warp_all_flow", False, True, True),
                                  ("cap_and_warp_flow", True, True, True),
                                  ("local_cap_flow", False, True, True),
                                  ("observed_competitor_flow", True, True, True)):
        lab = diagnostic_labels(q[keep], observed, keep, valid.shape, cap_pairs=cap,
                                warp_support=warp, local_flow=flow, cap_near_unknown=name == "local_cap_flow",
                                ignore_unknown_as_competitor=name == "observed_competitor_flow")
        if name.endswith("_replay"):
            np.testing.assert_array_equal(lab, candidates[name.removesuffix("_replay")][1])
        else:
            candidates[name] = orientations_from_sections(q[keep], observed, keep, lab), lab, 0.
    common = valid & (labels > 0)
    hidden = np.ones_like(valid)
    hidden[keep] = False
    for _, lab, _ in candidates.values():
        common &= lab > 0
    use = common & hidden
    near = ndi.distance_transform_edt(valid) <= 2
    measured_c2 = sampled_c2(labels, common, hidden)
    results = {}
    for name, (prediction, lab, _) in candidates.items():
        angle = cr.misorientation_angle(prediction[use], q[use])
        c2 = sampled_c2(lab, common, hidden) - measured_c2
        results[name] = {"deg": float(angle.mean()),
                         "strict_face_f1": mx.interface_face_scores(lab, labels, common, hidden)["exact_f1_micro"],
                         "c2_rmse_zyx": np.sqrt(np.mean(c2**2, axis=1)).tolist(),
                         "near_hole_then_interior_faces_predicted_true_matched": face_groups(lab, labels, common, hidden, near),
                         "scored_coverage": float((lab[valid & hidden] > 0).mean())}
    return {"common_hidden_voxels": int(use.sum()), "metrics": results}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--specimen", choices=("Zircaloy189", "Zircaloy301", "AA6014IA"), default="Zircaloy189")
    cli.add_argument("--include-ineligible", action="store_true", help="Separate exploratory results below the frozen gate")
    args = cli.parse_args()
    specimen = args.specimen
    keep = verify_code()
    if specimen == "AA6014IA":
        q, m, lab, _, _ = load_input(Path("data/processed/AA6014_IA_interior.npz"),
                                      Path("_audit/aa6014_ia_interior.json"))
        arrays = [(str(x), (q[:, :, x:x + 64], m[:, :, x:x + 64], lab[:, :, x:x + 64])) for x in (0, 128, 256)]
    else:
        start = specimen.removeprefix("Zircaloy")
        report = json.loads(Path(f"results/exp4/linked_sections_Zircaloy4Nb_beta_visible_survey_{start}_4x.json").read_text())
        arrays = []
        selected = report["windows"] + (report["skipped"] if args.include_ineligible else [])
        for row in selected:
            y, x = row["origin_yx"]
            path = Path(f"data/processed/Zircaloy4Nb_beta_visible_{start}_{y}_{x}.npz")
            if sha256(path) != row["volume_sha256"]:
                raise ValueError(f"Independent volume checksum mismatch: {path}")
            with np.load(path) as data:
                arrays.append(((y, x), tuple(data[k] for k in ("quat", "mask", "lab"))))
    suffix = "_include_ineligible" if args.include_ineligible else ""
    output = Path(f"results/exp4/bcc_cap_diagnostic_{specimen}{suffix}.json")
    results = []
    for origin, data in arrays:
        row = {"origin": origin, **evaluate(*data, keep)}
        results.append(row)
        print(origin, {k: (round(v["deg"], 4), round(v["strict_face_f1"], 4))
                       for k, v in row["metrics"].items()}, flush=True)
    output.write_text(json.dumps({"specimen": specimen, "keep": keep.tolist(), "windows": results,
                                  "has_exploratory_below_gate": args.include_ineligible},
                                 indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
