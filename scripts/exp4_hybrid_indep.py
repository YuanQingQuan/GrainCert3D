"""Run the frozen hybrid protocol on non-overlapping 64^3 windows.

The original five-window protocol shifted the same 64^3 box by at most eight
voxels, so consecutive runs shared 77-100% of their voxels.  This driver tiles
each accessible experimental volume with disjoint 64^3 windows and applies the
same frozen selector.  Hidden slices are used only by the final scorer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import metrics as mx
from exp4_hybrid import reconstruct_hybrid, SELECTION_MARGIN_DEG
from exp4_observed import SIZE, RAW_ORIGINS, score, reconstruct
from io_data import load_h5ebsd

MATERIALS = ("PureIron", "E309L", "BeladiFerrite", "NIST_IN718", "SmallIN100")


def load_volume(material):
    if material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as volume:
            return volume["quat"], volume["mask"], volume["lab"]
    if material == "BeladiFerrite":
        with np.load("data/processed/BeladiFerrite_full.npz") as volume:
            return volume["quat"], volume["mask"], volume["lab"]
    if material == "SmallIN100":
        with np.load("data/processed/SmallIN100_tutorial.npz") as volume:
            return volume["quat"], volume["mask"], volume["lab"]
    with np.load(f"data/processed/{material}_full.npz") as volume:
        q = volume["quat"]
    with np.load(f"data/processed/{material}_full_seg.npz") as segmentation:
        labels = segmentation["lab"]
    raw = load_h5ebsd(f"data/raw/datasetA/{material}.h5ebsd")
    crop = tuple(slice(a, a + n) for a, n in zip(RAW_ORIGINS[material], labels.shape))
    mad = raw["mad"][crop]
    valid = raw["filled"][crop] & (raw["phase"][crop] == 2) & np.isfinite(mad) & (mad <= 2)
    return q, valid, labels


def axis_positions(n, size=SIZE):
    return list(range(0, n - size + 1, size))


def window_grid(shape):
    positions = [axis_positions(n) for n in shape]
    if any(not p for p in positions):
        raise ValueError(f"Volume {shape} cannot hold a disjoint {SIZE}^3 window")
    return [(z, y, x) for z in positions[0] for y in positions[1] for x in positions[2]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True, choices=MATERIALS)
    parser.add_argument("--rate", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N windows")
    parser.add_argument("--start", type=int, default=0, help="Resume at this window index")
    parser.add_argument("--min-index", type=float, default=0.80,
                        help="Skip windows whose indexed fraction is below this value")
    args = parser.parse_args()
    q, valid, reference = load_volume(args.material)
    spatial = q.shape[:3]
    windows = window_grid(spatial)
    path = Path(f"results/exp4/hybrid_{args.material}_{args.rate}x_indep.json")
    report = {"material": args.material, "rate": args.rate,
              "selection_margin_deg": SELECTION_MARGIN_DEG,
              "protocol": ("frozen hybrid selector; disjoint 64^3 windows; "
                           "fixed 4x section phase; hidden slices scored only"),
              "min_indexed_fraction": args.min_index,
              "volume_shape": list(q.shape[:3]), "skipped": [], "windows": []}
    if args.start:
        if not path.exists():
            raise FileNotFoundError("Cannot resume without an existing result file")
        report = json.loads(path.read_text(encoding="utf-8"))
        if len(report["windows"]) != args.start:
            raise ValueError("Resume index does not match completed windows")
    keep = np.unique(np.r_[0, np.arange(0, SIZE, args.rate), SIZE - 1])
    end = len(windows) if args.limit is None else min(len(windows), args.start + args.limit)
    for index in range(args.start, end):
        origin = windows[index]
        box = tuple(slice(a, a + SIZE) for a in origin)
        qt, mask, labt = q[box], valid[box], reference[box]
        if float(mask.mean()) < args.min_index:
            report["skipped"].append({"index": index, "origin_zyx": origin,
                                      "indexed_fraction": float(mask.mean()),
                                      "reason": "below min_indexed_fraction"})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            print("SKIP", args.material, index, origin, round(float(mask.mean()), 3), flush=True)
            continue
        measured = qt[keep].copy()
        measured[~mask[keep]] = (1, 0, 0, 0)
        started = time.perf_counter()
        qr, lr, selected, diagnostics = reconstruct_hybrid(
            measured, mask[keep], keep, mask.shape, args.rate)
        baseline = reconstruct(measured, mask[keep], keep, mask.shape)
        bt = mx.boundary_voxels(labt, mask)
        metrics = {"hybrid": score(qr, lr, qt, labt, mask, keep, bt)}
        for name in ("nearest", "sdf", "surface"):
            metrics[name] = score(*baseline[name], qt, labt, mask, keep, bt)
        grains = int(len(np.unique(labt[mask])) - (1 if 0 in labt[mask] else 0))
        report["windows"].append({
            "index": index, "origin_zyx": origin, "keep": keep.tolist(),
            "indexed_fraction": float(mask.mean()), "grains": grains,
            "seconds": time.perf_counter() - started, "selected": selected,
            "validation": diagnostics, "metrics": metrics,
        })
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("WINDOW", args.material, index, origin, round(float(mask.mean()), 3), grains,
              {k: round(v["hidden_deg"], 3) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
