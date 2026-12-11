"""Time the observation-only method at controlled voxel and window sizes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil

from exp4_observed import load_reference, reconstruct, score
from exp4_advected import run_window
import metrics as mx
import recon as rc


CASES = {
    "32_same_view": ((4, 52, 62), (64, 64, 64), 2, 2),
    "32_native": ((4, 52, 62), (32, 32, 32), 1, 4),
    "64_native": ((4, 52, 62), (64, 64, 64), 1, 4),
    "64x128x128_native": ((4, 52, 62), (64, 128, 128), 1, 4),
    "128_padded_compute_only": ((4, 52, 62), (64, 128, 128), 1, 4),
}
NIST_CASES = {
    # Identical parent view and nominal sample-plane spacing of 8 native voxels.
    "nist_32_same_view": ((0, 0, 0), (128, 128, 128), 4, 2),
    "nist_64_same_view": ((0, 0, 0), (128, 128, 128), 2, 4),
    "nist_128_same_view": ((0, 0, 0), (128, 128, 128), 1, 8),
    # Same voxel spacing and sampling rate, with nested central fields of view.
    "nist_32_native": ((48, 48, 48), (32, 32, 32), 1, 8),
    "nist_64_native": ((32, 32, 32), (64, 64, 64), 1, 8),
}


def peak_working_set():
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is None:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return peak


def run_case(name):
    origin, view, step, rate = CASES[name]
    box = tuple(slice(i, i + n, step) for i, n in zip(origin, view))
    q, mask, labels = load_reference("PureIron")
    q_true, valid, lab_true = q[box].copy(), mask[box].copy(), labels[box].copy()
    compute_only = name == "128_padded_compute_only"
    if compute_only:
        padding = ((0, 128 - valid.shape[0]), (0, 0), (0, 0))
        q_true = np.pad(q_true, (*padding, (0, 0)))
        valid = np.pad(valid, padding)
    keep = rc.known_slices(valid.shape[0], rate)
    measured = q_true[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    t0 = time.perf_counter()
    outputs = reconstruct(measured, valid[keep], keep, valid.shape)
    seconds = time.perf_counter() - t0
    peak = peak_working_set()
    metrics = {}
    if not compute_only:
        boundary = mx.boundary_voxels(lab_true, valid)
        metrics = {method: score(*outputs[method], q_true, lab_true, valid, keep, boundary)
                   for method in ("sdf", "surface", "budget")}
    return {"shape_zyx": list(valid.shape), "native_fov_voxels": view,
            "native_sampling_step": step, "observed_slice_stride": rate,
            "seconds_all_methods": seconds, "peak_process_working_set_bytes": peak,
            "gpu_allocated_by_algorithm_bytes": 0, "compute_only_invalid_padding": compute_only,
            "metrics": metrics}


def run_nist_case(name):
    origin, view, step, rate = NIST_CASES[name]
    box = tuple(slice(i, i + n, step) for i, n in zip(origin, view))
    with np.load("data/processed/NIST_IN718.npz") as data:
        q, mask, lab = data["quat"][box], data["mask"][box], data["lab"][box]
        spacing = data["spacing_um"].tolist()
    keep = rc.known_slices(mask.shape[0], rate)
    result = run_window(q, mask, lab, keep)
    seconds = result["tracking_seconds"] + sum(m["label_interpolation_seconds"]
                                                for m in result["metrics"].values())
    return {"shape_zyx": list(mask.shape), "native_fov_voxels": view, "native_spacing_um_zyx": spacing,
            "native_sampling_step": step, "observed_slice_stride": rate,
            "observed_native_plane_indices": (origin[0] + step * keep).tolist(),
            "tracking_and_label_interpolation_seconds": seconds,
            "peak_working_set_including_scoring_bytes": peak_working_set(),
            "gpu_allocated_by_algorithm_bytes": 0, "metrics": result["metrics"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=[*CASES, *NIST_CASES])
    parser.add_argument("--nist", action="store_true")
    args = parser.parse_args()
    if args.case:
        runner = run_nist_case if args.case in NIST_CASES else run_case
        print(json.dumps(runner(args.case), allow_nan=False))
        return
    path = Path("results/exp8/nist_scale.json" if args.nist else "results/exp8/observed_scale.json")
    report = {"material": "NIST_IN718" if args.nist else "PureIron", "backend": "CPU",
              "trainable_parameters": 0, "cases": {}}
    for name in NIST_CASES if args.nist else CASES:
        output = subprocess.check_output([sys.executable, __file__, "--case", name], text=True)
        report["cases"][name] = json.loads(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(name, flush=True)


if __name__ == "__main__":
    main()
