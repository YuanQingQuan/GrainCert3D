"""Construct exact same-chord directional witnesses by splitting grain connectivity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from skimage.measure import label as components

from exp4_observed import BOXES, SIZE, TUTORIAL, load_reference
from finite_window import chord_histogram
from stats import c2_directional


def split_into_tiles(field, axis, width):
    """Split by transverse tile and then 6-connectivity, preserving every axial run."""
    view = np.moveaxis(field, axis, 0)
    _, y, x = np.ogrid[tuple(slice(n) for n in view.shape)]
    tiles = (y // width) * ((view.shape[2] + width - 1) // width) + x // width
    codes = np.where(view > 0, view.astype(np.int64) * (int(tiles.max()) + 1) + tiles, 0)
    return np.moveaxis(components(codes, background=0, connectivity=1), 0, axis)


def evaluate_direction(field, axis, name, widths=(1, 4, 8, 16, 32, 64)):
    mask = field > 0
    base = c2_directional(field, mask, name, rmax=32)
    chords = chord_histogram(np.moveaxis(field, axis, 0))
    n = np.arange(len(chords))
    lineal = np.asarray([np.dot(chords, np.maximum(n - k, 0)) for k in base["r"]]) / base["npairs"]
    previous = lineal
    trials = []
    for width in widths:
        witness = split_into_tiles(field, axis, width)
        witness_hist = chord_histogram(np.moveaxis(witness, axis, 0))
        if not np.array_equal(witness_hist, chords):
            raise AssertionError(f"Directional chord statistics changed at tile width {width}")
        profile = c2_directional(witness, mask, name, rmax=32)["c2"]
        if np.any(profile < previous - 1e-12) or np.any(profile > base["c2"] + 1e-12):
            raise AssertionError(f"Directional refinement is not nested at tile width {width}")
        sizes = np.bincount(witness[mask])[1:]
        trials.append({"transverse_tile_width_vox": width, "c2": profile.tolist(),
                       "n_connected_objects": int(len(sizes)),
                       "median_equivalent_diameter_vox": float(np.median((6 * sizes / np.pi) ** (1 / 3)))})
        previous = profile
    if not np.array_equal(np.asarray(trials[0]["c2"]), lineal):
        raise AssertionError("One-line tiles should exactly attain the lineal lower bound")
    return {"r_vox": base["r"].tolist(), "lineal_attained": lineal.tolist(),
            "experimental_c2": base["c2"].tolist(), "chord_hist_counts": chords.tolist(),
            "witnesses": trials}


def plot_witnesses(results):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.9), sharex=True, sharey=True,
                             layout="constrained")
    names = {"PureIron": "Pure iron", "E309L": "E309L", "SmallIN100": "SmallIN100",
             "NIST_IN718": "NIST IN718"}
    for ax, (name, record) in zip(axes.flat, results.items()):
        direction = record["directions"]["z"]
        r = direction["r_vox"]
        ax.plot(r, direction["experimental_c2"], color="#243744", lw=2.1, label="Measured EBSD")
        for index, color in [(2, "#3d8f8b"), (1, "#0072b2"), (0, "#d55e00")]:
            sample = direction["witnesses"][index]
            width = sample["transverse_tile_width_vox"]
            ax.plot(r, sample["c2"], lw=1.5, ls=["--", "-.", ":"][index], color=color,
                    label=f"Synthetic partition, tile width {width} vox")
        ax.set_title(names[name], loc="left")
        ax.grid(axis="y", color="0.90", lw=.65)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="upper right", fontsize=7, frameon=False)
    fig.supxlabel("Axial z lag (voxels)")
    fig.supylabel("Same-grain probability")
    fig.suptitle("Same-grain correlation at fixed axial chord lengths")
    path = Path("results/figs/fig_chord_witness_z.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    out = Path("results/exp3/chord_witnesses.json")
    results = {}
    for name in [*BOXES, TUTORIAL, "NIST_IN718"]:
        if name == "NIST_IN718":
            with np.load("data/processed/NIST_IN718.npz") as data:
                mask, lab = data["mask"], data["lab"]
            origin = (32, 32, 32)
        else:
            _, mask, lab = load_reference(name)
            origin = (0, 4, 4) if name == TUTORIAL else BOXES[name]
        box = tuple(slice(i, i + SIZE) for i in origin)
        field = np.where(mask[box], lab[box], 0)
        results[name] = {"input_type": "real_EBSD", "witness_type": "synthetic_label_partition",
                         "origin_zyx": origin, "shape": list(field.shape),
                         "experimental_grain_ids": int(len(np.unique(field[field > 0]))),
                         "directions": {axis: evaluate_direction(field, i, axis)
                                        for i, axis in enumerate("zyx")}}
        out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        print(name, "three directional lower bounds attained for fixed chord histograms", flush=True)
    plot_witnesses(results)


if __name__ == "__main__":
    main()
