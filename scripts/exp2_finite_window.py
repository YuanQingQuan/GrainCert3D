"""Audit finite-window correlation bounds on real EBSD labels and their targets."""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finite_window import correlation_envelope
from exp4_observed import FERRITE, load_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-tutorial", action="store_true")
    parser.add_argument("--include-nist", action="store_true")
    parser.add_argument("--include-ferrite", action="store_true")
    args = parser.parse_args()
    materials = {}
    names = ["PureIron", "E309L"]
    if args.include_tutorial:
        names.append("SmallIN100")
    if args.include_nist:
        names.append("NIST_IN718")
    if args.include_ferrite:
        names.append(FERRITE)
    for name in names:
        if name == "NIST_IN718":
            with np.load("data/processed/NIST_IN718.npz") as data:
                mask, labels = data["mask"], data["lab"]
        else:
            _, mask, labels = load_reference(name)
        directions = {}
        for axis, direction in enumerate("zyx"):
            rows = correlation_envelope(labels, mask, axis, 64)
            for row in rows:
                n = row["pairs"]
                measured = row["same_grain_count"] / n
                low = row["lower_count"] / n
                high = row["upper_count"] / n
                # Intervene only on long-range target probabilities. At lag one
                # the local transition matrix is held fixed by construction.
                lag = row["lag_vox"]
                weight = min((lag - 1) / 15, 1)
                targets = {}
                for size in (0.02, 0.10, 0.40):
                    for sign in (1, -1):
                        target = float(np.clip(measured + sign * size * weight, 0, 1))
                        targets[f"{sign * size:+.2f}"] = {
                            "target": target, "violation": max(0.0, low - target, target - high)}
                row.update(c2=measured, lower=low, upper=high, controlled_targets=targets)
            directions[direction] = rows
            print(name, direction, "lags", len(rows),
                  "mean interval width", round(np.mean([r["upper"] - r["lower"] for r in rows]), 4))
        dataset = {"SmallIN100": "DREAM.3D SmallIN100 teaching data",
                   "NIST_IN718": "NIST AM Bench 2022 10.18434/mds2-2767",
                   FERRITE: "CMU grain boundary data archive, 10.1016/j.actamat.2012.11.017"
                   }.get(name, "Mendeley 5vg72jgbcs v2")
        materials[name] = {"dataset": dataset, "source": "real_EBSD",
                           "shape_zyx": list(labels.shape), "directions": directions}
    path = Path("results/exp2/finite_window.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(materials, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
