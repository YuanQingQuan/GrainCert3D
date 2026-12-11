"""Measure the current single-ended-cap reconstruction on native NIST volumes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np

from exp4_observed import cr, rc, track_sections
from exp8_observed import NIST_CASES, peak_working_set
from exp8_sampling_coupling import coupling
from advected import interpolate_tracks
from linked_sections import linked_sections
from section_flow import orientations_from_sections


CASES = {**NIST_CASES, "nist_128_native_4x": ((0, 0, 0), (128, 128, 128), 1, 4)}
LAGS_NATIVE = (4, 8, 12, 16, 24, 32)


def strict_faces(pred, reference, common, hidden):
    matched = possible = 0
    for axis in range(3):
        p, t, m, h = (np.moveaxis(a, axis, 0) for a in (pred, reference, common, hidden))
        valid = m[:-1] & m[1:] & (h[:-1] | h[1:])
        boundary = (p[:-1] != p[1:]) & valid
        target = (t[:-1] != t[1:]) & valid
        matched += np.count_nonzero(boundary & target)
        possible += np.count_nonzero(boundary) + np.count_nonzero(target)
    return float(2 * matched / possible) if possible else None


def matched_c2(pred, reference, common, hidden, step):
    scores = []
    for axis in range(3):
        p, t, m, h = (np.moveaxis(a, axis, 0) for a in (pred, reference, common, hidden))
        outcomes = []
        for native in LAGS_NATIVE:
            lag = native // step
            if lag >= len(p):
                outcomes.append(None)
                continue
            use = m[:-lag] & m[lag:] & (h[:-lag] | h[lag:])
            if not use.any():
                outcomes.append(None)
                continue
            a = (p[:-lag] == p[lag:])[use].mean()
            b = (t[:-lag] == t[lag:])[use].mean()
            outcomes.append(float(a - b))
        scores.append(outcomes)
    return scores


def run_case(name, method):
    origin, extent, step, stride = CASES[name]
    cut = tuple(slice(o, o + n, step) for o, n in zip(origin, extent))
    t0 = perf_counter()
    with np.load("data/processed/NIST_IN718.npz") as archive:
        q, mask, reference = (archive[k][cut].copy() for k in ("quat", "mask", "lab"))
        spacing = archive["spacing_um"].tolist()
    load_seconds = perf_counter() - t0
    keep = rc.known_slices(mask.shape[0], stride)
    measured = q[keep].copy()
    measured[~mask[keep]] = (1, 0, 0, 0)
    t0 = perf_counter()
    tracks = track_sections(measured, mask[keep])
    tracking_seconds = perf_counter() - t0
    t0 = perf_counter()
    if method == "nearest":
        index = np.abs(np.arange(mask.shape[0])[:, None] - keep).argmin(axis=1)
        pred, labels = measured[index], tracks[index]
    elif method == "centroid_local_q":
        labels, _ = interpolate_tracks(tracks, keep, mask.shape, transport=True, chords=False)
        pred = orientations_from_sections(measured, tracks, keep, labels)
    else:
        labels = linked_sections(measured, tracks, keep, mask.shape)
        pred = orientations_from_sections(measured, tracks, keep, labels)
    reconstruction_seconds = perf_counter() - t0
    peak = peak_working_set()
    np.testing.assert_array_equal(pred[keep], measured)
    hidden = np.ones(mask.shape, bool)
    hidden[keep] = False
    # The nearest and the linked algorithms can fill different points in a mask hole.
    # Full indexed support is asserted on these NIST crops before comparing methods.
    common = mask & (reference > 0)
    use = common & hidden
    if not np.all(labels[use] > 0):
        raise ValueError("A method has incomplete hidden coverage on the reference support")
    t0 = perf_counter()
    angle = cr.misorientation_angle(pred[use], q[use])
    diffs = matched_c2(labels, reference, common, hidden, step)
    face = strict_faces(labels, reference, common, hidden)
    scoring_seconds = perf_counter() - t0
    report = {"case": name, "method": method, "shape_zyx": list(mask.shape),
              "native_origin_zyx": origin, "native_extent_zyx": extent, "native_grid_step": step,
              "native_spacing_um_zyx": spacing, "sampled_spacing_um_zyx": [step * x for x in spacing],
              "observed_native_z": (origin[0] + step * keep).tolist(), "hidden_count": int(use.sum()),
              "load_seconds": load_seconds, "tracking_seconds": tracking_seconds,
              "reconstruction_seconds": reconstruction_seconds, "scoring_seconds": scoring_seconds,
              "process_peak_bytes_after_reconstruction": peak,
              "process_peak_bytes_after_scoring": peak_working_set(),
              "gpu_allocated_by_algorithm_bytes": 0,
              "hidden_mean_angle_deg": float(angle.mean()), "hidden_fraction_above15": float((angle > 15).mean()),
              "strict_face_f1": face, "hidden_c2_delta_zyx": diffs}
    if name.endswith("_same_view"):
        grid = (slice(None, None, 4 // step),) * 3
        hide = (np.arange(0, 128, 4) % 8 != 0)
        hide[-1] = False  # Native layer 124 is an extra observed endpoint on the coarsest grid.
        shared_hidden = np.broadcast_to(hide[:, None, None], common[grid].shape)
        same = common[grid] & shared_hidden
        angle_shared = cr.misorientation_angle(pred[grid][same], q[grid][same])
        report["common_native_grid"] = {
            "grid_step_native": 4, "hidden_count": int(same.sum()),
            "hidden_mean_angle_deg": float(angle_shared.mean()),
            "strict_face_f1": strict_faces(labels[grid], reference[grid], common[grid], shared_hidden),
            "hidden_c2_delta_zyx": matched_c2(labels[grid], reference[grid], common[grid], shared_hidden, 4),
        }
    if method == "nearest":
        report["reference_coupling_only"] = coupling(reference, mask, stride)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--method", choices=("nearest", "centroid_local_q", "linked_centroid"))
    parser.add_argument("--attach-common-grid", action="store_true")
    args = parser.parse_args()
    if args.method:
        print(json.dumps(run_case(args.case, args.method), allow_nan=False))
        return
    path = Path(f"results/exp8/linked_resources_{args.case}.json")
    if args.attach_common_grid:
        if not args.case.endswith("_same_view"):
            parser.error("The common grid is defined for the fixed-field-of-view cases")
        report = json.loads(path.read_text(encoding="utf-8"))
    else:
        report = {"backend": "CPU", "trainable_parameters": 0, "host_cpu": platform.processor(),
                  "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                  "native_c2_lags": LAGS_NATIVE, "methods": {}}
    for method in ("nearest", "centroid_local_q", "linked_centroid"):
        if args.attach_common_grid and "common_native_grid" in report["methods"][method]:
            continue
        output = subprocess.check_output([sys.executable, __file__, "--case", args.case, "--method", method],
                                         text=True)
        replay = json.loads(output)
        if args.attach_common_grid:
            earlier = report["methods"][method]
            for key in ("hidden_mean_angle_deg", "strict_face_f1", "hidden_c2_delta_zyx"):
                if earlier[key] != replay[key]:
                    raise RuntimeError(f"Unexpected score change when replaying {args.case} {method}")
            earlier["common_native_grid"] = replay["common_native_grid"]
        else:
            report["methods"][method] = replay
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        partial.replace(path)
        print(args.case, method, report["methods"][method]["hidden_mean_angle_deg"], flush=True)


if __name__ == "__main__":
    main()
