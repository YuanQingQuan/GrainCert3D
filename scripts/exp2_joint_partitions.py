"""Measure four-point compatibility and compare it with pair and triangle checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp4_observed import BOXES, FERRITE, TUTORIAL, load_reference
from partition_constraints import PAIRS, four_point_marginals, target_ray_limit, triangle_ray_limit


RAYS = {"far_agreement_down": [0, 0, 0, -1, -1, -1],
        "far_agreement_up": [0, 0, 0, 1, 1, 1],
        "far_z_tilt": [0, 0, 0, 1, 1, -1]}


def evaluate(labels, valid):
    rows = []
    for lag in (1, 2, 4, 8, 12, 16, 24, 32):
        count, anchors = four_point_marginals(labels, valid, (lag,) * 3)
        marginals = count / anchors
        rays = {}
        for name, ray in RAYS.items():
            d = np.asarray(ray)
            exact = target_ray_limit(marginals, d)
            triangle = triangle_ray_limit(marginals, d)
            if exact > triangle + 1e-8:
                raise AssertionError("A four-point partition violates a triangle bound")
            rays[name] = {"four_point_limit": exact, "triangle_limit": triangle,
                          "additional_exclusion_width": max(0, triangle - exact)}
        rows.append({"arm_vox": lag, "common_anchors": anchors,
                     "same_grain_counts": count.tolist(), "rays": rays})
    return rows


def draw_limits(materials):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), sharex=True, sharey=True, layout="constrained")
    titles = {"PureIron": "Pure iron", "E309L": "E309L", "SmallIN100": "SmallIN100",
              "NIST_IN718": "NIST IN718"}
    for axis, (material, rows) in zip(axes.flat, materials.items()):
        x = [r["arm_vox"] for r in rows]
        y = [r["rays"]["far_agreement_down"]["four_point_limit"] for r in rows]
        triangle = [r["rays"]["far_agreement_down"]["triangle_limit"] for r in rows]
        axis.plot(x, triangle, "--", lw=1.5, marker="x", color="#b85125", label="Three-point checks")
        axis.plot(x, y, "-", lw=1.7, marker="o", ms=3, color="#146a7c", label="Four-point limit")
        axis.fill_between(x, y, triangle, color="#dc8e4f", alpha=0.23)
        axis.set_title(titles[material], loc="left")
        axis.grid(axis="y", linewidth=.5, color=".9")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.supxlabel("Stencil arm length (voxels)")
    fig.supylabel("Maximum shared probability decrease")
    fig.suptitle("Joint limits on reducing agreement between arm endpoints")
    path = Path("results/figs/fig_joint_partition_limits.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-ferrite", action="store_true")
    args = parser.parse_args()
    path = Path("results/exp2/joint_partitions.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"pair_order": PAIRS, "offset_order": ["origin", "+z", "+y", "+x"],
              "rays": RAYS, "materials": {}}
    materials = [*BOXES, TUTORIAL, "NIST_IN718"]
    if args.include_ferrite:
        materials.append(FERRITE)
    for name in materials:
        if name == "NIST_IN718":
            with np.load("data/processed/NIST_IN718.npz") as data:
                labels, valid = data["lab"], data["mask"]
        else:
            _, valid, labels = load_reference(name)
        rows = evaluate(labels, valid)
        report["materials"][name] = rows
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(name, len(rows), max(y["additional_exclusion_width"] for x in rows for y in x["rays"].values()),
              flush=True)
    uniform = np.full(6, .5)
    d = np.array(RAYS["far_agreement_down"])
    report["synthetic_equal_pairs"] = {"initial": list(uniform),
                                        "four_point_limit": target_ray_limit(uniform, d),
                                        "triangle_limit": triangle_ray_limit(uniform, d)}
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    draw_limits({k: v for k, v in report["materials"].items() if k != FERRITE})


if __name__ == "__main__":
    main()
