"""Compare data-only local transport with fixed, centroid and nearest baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from exp4_hybrid_indep import MATERIALS, load_volume, window_grid
from exp4_observed import SIZE, cr, mx, rc, track_orientations, track_sections
from advected import interpolate_tracks
from section_flow import orientations_from_sections, reconstruct_bounded, reconstruct_flow


def predict(measured, valid, keep, shape, *, bounded=False, ablate_cap=False):
    started = perf_counter()
    labels = track_sections(measured, valid)
    grains = track_orientations(measured, labels)
    tracking = perf_counter() - started
    source = np.abs(np.arange(shape[0])[:, None] - keep).argmin(axis=1)
    outputs = {"nearest": (measured[source], labels[source], 0.)}
    if ablate_cap:
        for method, clip in (("bounded", True), ("unbounded", False)):
            started = perf_counter()
            q, lab = reconstruct_bounded(measured, labels, keep, shape, clip_distance=clip)
            outputs[method] = q, lab, perf_counter() - started
        return outputs, tracking
    for method, move in (("fixed_sdf", False), ("centroid", True)):
        started = perf_counter()
        lab, _ = interpolate_tracks(labels, keep, shape, transport=move, chords=False)
        q = grains[lab]
        q[keep] = measured
        outputs[method] = q, lab, perf_counter() - started
        if bounded and move:
            started = perf_counter()
            q = orientations_from_sections(measured, labels, keep, lab)
            outputs["centroid_local_q"] = q, lab, perf_counter() - started
    if bounded:
        for method, move in (("bounded", False), ("bounded_flow", True)):
            started = perf_counter()
            q, lab = reconstruct_bounded(measured, labels, keep, shape, move=move)
            outputs[method] = q, lab, perf_counter() - started
        return outputs, tracking
    for method, move, blend in (("static_blend", False, True), ("local_flow", True, False),
                                 ("local_flow_blend", True, True)):
        started = perf_counter()
        q, lab = reconstruct_flow(measured, labels, keep, shape, move=move, blend=blend)
        outputs[method] = q, lab, perf_counter() - started
    return outputs, tracking


def sampled_c2(labels, common, hidden):
    """Same-grain fractions for pairs with at least one hidden endpoint."""
    profiles = []
    for axis in range(3):
        lab, mask, unobserved = (np.moveaxis(a, axis, 0) for a in (labels, common, hidden))
        profile = []
        for lag in range(1, 17):
            paired = mask[:-lag] & mask[lag:] & (unobserved[:-lag] | unobserved[lag:])
            profile.append(np.mean((lab[:-lag] == lab[lag:])[paired]))
        profiles.append(profile)
    return np.asarray(profiles)


def evaluate(q, valid, reference, keep, *, bounded=False, ablate_cap=False, spatial=False):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    candidates, tracking = predict(measured, valid[keep], keep, valid.shape,
                                   bounded=bounded, ablate_cap=ablate_cap)
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    common = valid & (reference > 0)
    for qr, lr, _ in candidates.values():
        np.testing.assert_array_equal(qr[keep], measured)
        common &= lr > 0
    score = common & hidden
    c2_reference = sampled_c2(reference, common, hidden) if spatial else None
    output = {}
    for name, (q_rec, lab, elapsed) in candidates.items():
        angles = cr.misorientation_angle(q_rec[score], q[score])
        output[name] = {"hidden_deg": float(angles.mean()),
                        "fraction_gt15deg": float(np.mean(angles > 15)),
                        "exact_face_f1": mx.interface_face_scores(lab, reference, common, hidden)["exact_f1_micro"],
                        "indexed_coverage": float(np.mean((lab > 0)[hidden & valid])),
                        "seconds_recon": elapsed}
        if spatial:
            delta = sampled_c2(lab, common, hidden) - c2_reference
            output[name]["hidden_pair_c2_rmse_by_axis"] = np.sqrt(np.mean(delta ** 2, axis=1)).tolist()
            output[name]["hidden_pair_boundary_density_bias_by_axis"] = (-delta[:, 0]).tolist()
    return {"paired_hidden_voxels": int(score.sum()), "tracking_seconds": tracking, "metrics": output}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=MATERIALS, required=True)
    parser.add_argument("--limit", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--bounded", action="store_true")
    modes.add_argument("--ablate-cap", action="store_true")
    parser.add_argument("--axis", choices="zyx", default="z")
    parser.add_argument("--spatial", action="store_true", help="also score hidden-pair C2 and boundary density")
    args = parser.parse_args()
    q, valid, truth = load_volume(args.material)
    keep = rc.known_slices(SIZE, 4)
    windows, skipped = [], []
    prefix = "cap_ablation" if args.ablate_cap else ("bounded_sections" if args.bounded else "section_flow")
    suffix = f"_first{args.limit}" if args.limit is not None else ""
    if args.spatial:
        suffix += "_spatial"
    axis_suffix = f"_{args.axis}" if args.axis != "z" else ""
    out = Path(f"results/exp4/{prefix}_{args.material}_4x{axis_suffix}{suffix}.json")
    axis = "zyx".index(args.axis)
    reported_axes = args.axis + "".join(a for a in "zyx" if a != args.axis)
    out.parent.mkdir(parents=True, exist_ok=True)
    for origin in window_grid(valid.shape):
        box = tuple(slice(i, i + SIZE) for i in origin)
        if valid[box].mean() < .8:
            skipped.append(origin)
            continue
        sections = [np.moveaxis(array[box], axis, 0) for array in (q, valid, truth)]
        result = evaluate(*sections, keep, bounded=args.bounded, ablate_cap=args.ablate_cap,
                          spatial=args.spatial)
        windows.append({"origin_zyx": origin, **result})
        out.write_text(json.dumps({"material": args.material, "axis": args.axis, "keep": keep.tolist(),
                                  "reported_axis_order": reported_axes,
                                  "windows": windows, "skipped": skipped},
                                  indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, origin,
              {k: round(v["hidden_deg"], 3) for k, v in result["metrics"].items()}, flush=True)
        if len(windows) == args.limit:
            break


if __name__ == "__main__":
    main()
