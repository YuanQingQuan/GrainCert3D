"""Benchmark exact directional pair sums and lag curves on one CUDA device."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from directional_pair_moments import directional_budgets


SOURCE = Path("data/processed/NIST_IN718.npz")
OUTPUT = Path("results/exp8/cuda_directional_compatibility.json")
SIZES = (32, 64, 128)


def grouped_budget(labels, valid, axis, id_base):
    """Independently count same-grain pairs and squared axial distance."""
    aligned = labels.movedim(axis, 0)
    length = len(aligned)
    table = aligned.reshape(length, -1)
    support = valid.movedim(axis, 0).reshape(table.shape)
    z, transverse = torch.nonzero(support & (table > 0), as_tuple=True)
    if not z.numel():
        return torch.zeros(2, dtype=torch.int64, device=labels.device)
    keys = ((transverse * id_base + table[z, transverse]) * length + z).sort().values
    group, heights = torch.div(keys, length, rounding_mode="floor"), keys.remainder(length)
    boundaries = torch.nonzero(group[1:] != group[:-1], as_tuple=True)[0] + 1
    edges = torch.cat((boundaries.new_zeros(1), boundaries, boundaries.new_full((1,), keys.numel())))
    count = edges.diff()
    sums = torch.cat((heights.new_zeros(1), torch.cumsum(heights, dim=0)))
    squares = torch.cat((heights.new_zeros(1), torch.cumsum(heights.square(), dim=0)))
    sums, squares = sums[edges].diff(), squares[edges].diff()
    return torch.stack(((count * (count - 1) // 2).sum(), (count * squares - sums.square()).sum()))


def lag_curve(labels, valid, axis):
    """Use direct pairs and preserve the denominator for every positive lag."""
    field = labels.movedim(axis, 0)
    mask = valid.movedim(axis, 0) & (field > 0)
    totals, counts = [], []
    for lag in range(1, len(field)):
        allowed = mask[:-lag] & mask[lag:]
        totals.append(allowed.sum())
        counts.append((allowed & (field[:-lag] == field[lag:])).sum())
    return torch.stack([torch.stack(totals), torch.stack(counts)])


def numpy_curve(labels, valid, axis):
    field = np.moveaxis(labels, axis, 0)
    mask = np.moveaxis(valid, axis, 0) & (field > 0)
    counts = []
    for lag in range(1, len(field)):
        allowed = mask[:-lag] & mask[lag:]
        counts.append((np.count_nonzero(allowed), np.count_nonzero(allowed & (field[:-lag] == field[lag:]))))
    return np.asarray(counts, dtype=np.int64).T


def timed(call, *, sync=None, repeats=3):
    times = []
    for _ in range(repeats):
        if sync:
            sync()
        start = perf_counter()
        output = call()
        if sync:
            sync()
        times.append(perf_counter() - start)
    return output, median(times)


def evaluate(field, mask):
    field = np.ascontiguousarray(field, dtype=np.int32)
    mask = np.ascontiguousarray(mask, dtype=bool)
    id_base = int(field.max()) + 1
    cpu_budget, cpu_budget_s = timed(lambda: np.asarray([directional_budgets(field, mask, a) for a in range(3)]))
    cpu_curve, cpu_curve_s = timed(lambda: [numpy_curve(field, mask, a) for a in range(3)])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    host_start = perf_counter()
    gpu_field = torch.as_tensor(field, device="cuda")
    gpu_mask = torch.as_tensor(mask, device="cuda")
    torch.cuda.synchronize()
    upload_s = perf_counter() - host_start
    gpu_budget, gpu_budget_s = timed(lambda: torch.stack([grouped_budget(gpu_field, gpu_mask, a, id_base)
                                                        for a in range(3)]), sync=torch.cuda.synchronize)
    gpu_curve, gpu_curve_s = timed(lambda: [lag_curve(gpu_field, gpu_mask, a) for a in range(3)],
                                   sync=torch.cuda.synchronize)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    host_start = perf_counter()
    budget = gpu_budget.cpu().numpy()
    curves = [profile.cpu().numpy() for profile in gpu_curve]
    download_s = perf_counter() - host_start
    np.testing.assert_array_equal(budget, cpu_budget)
    for axis, (profile, expected) in enumerate(zip(curves, cpu_curve)):
        np.testing.assert_array_equal(profile, expected)
        lag = np.arange(1, field.shape[axis], dtype=np.int64)
        count = profile[1]
        np.testing.assert_array_equal(budget[axis], [count.sum(), count @ lag**2])
    return {"shape_zyx": field.shape, "valid_voxels": int(mask.sum()),
            "counts_and_squared_distance_zyx": budget.tolist(),
            "axes": [{"valid_pairs_by_lag": view[0].tolist(), "same_grain_pairs_by_lag": view[1].tolist()}
                     for view in curves],
            "cpu_median_seconds": {"grouped_budget": cpu_budget_s, "lag_curve": cpu_curve_s},
            "gpu_median_seconds": {"grouped_budget": gpu_budget_s, "lag_curve": gpu_curve_s},
            "gpu_transfer_seconds": {"host_to_device": upload_s, "device_to_host": download_s},
            "gpu_peak_allocated_bytes": allocated, "gpu_peak_reserved_bytes": reserved}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This measurement requires one CUDA GPU")
    with np.load(SOURCE) as data:
        field, mask = data["lab"], data["mask"]
        spacing = data["spacing_um"].tolist()
    # Initialize CUDA before measuring transfer and kernel times.
    torch.ones(1, device="cuda").sum().cpu()
    result = {"device": torch.cuda.get_device_name(), "total_device_bytes": torch.cuda.get_device_properties(0).total_memory,
              "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
              "source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "native_spacing_um_zyx": spacing, "warm_measurement_repeats": 3, "rows": []}
    for scale in ("native_extent", "fixed_view"):
        for side in SIZES:
            stride = 128 // side if scale == "fixed_view" else 1
            tile = (slice(0, side * stride, stride),) * 3
            row = {"scale": scale, "stride": stride, **evaluate(field[tile], mask[tile])}
            result["rows"].append(row)
            print(scale, side, row["gpu_median_seconds"], row["gpu_peak_allocated_bytes"], flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
