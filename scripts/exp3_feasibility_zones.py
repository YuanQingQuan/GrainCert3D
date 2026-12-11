"""Compare transferable finite-window bounds with discrete chord-only witnesses."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_observed import BOXES, SIZE, TUTORIAL, FERRITE, load_reference
from finite_window import correlation_envelope
from stats import c2_directional

MAXLAG = 16
WIDTHS = (1, 2, 4, 8, 16, 32, 64)
ORIGINS = {TUTORIAL: (0, 4, 4), FERRITE: (2, 4, 4), "NIST_IN718": (32, 32, 32)}


def split_into_tiles(field, axis, width):
    """Split by transverse tile then SAME-VALUE 6-connectivity.

    Replicates skimage.measure.label(connectivity=1), which connects neighbours
    only when they carry the same code (scipy.ndimage.label would merge any
    adjacent nonzero and destroy the grain separation).  Codes never merge
    different original labels, so every axial run is preserved.
    """
    view = np.moveaxis(field, axis, 0)
    _, y, x = np.ogrid[tuple(slice(n) for n in view.shape)]
    tiles = (y // width) * ((view.shape[2] + width - 1) // width) + x // width
    codes = np.where(view > 0, view.astype(np.int64) * (int(tiles.max()) + 1) + tiles, 0)
    ids = np.arange(codes.size, dtype=np.int64).reshape(codes.shape)
    edges = []
    for ax in range(3):
        lo = [slice(None)] * 3
        hi = lo.copy()
        lo[ax] = slice(None, -1)
        hi[ax] = slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        same = (codes[lo] > 0) & (codes[lo] == codes[hi])
        edges.append(np.stack((ids[lo][same], ids[hi][same])))
    left, right = np.concatenate(edges, axis=1)
    graph = coo_matrix((np.ones(left.size), (left, right)), shape=(codes.size, codes.size))
    _, comp = connected_components(graph, directed=False)
    comp = comp.reshape(codes.shape)
    lab = np.zeros(codes.shape, dtype=np.int32)
    pos = codes > 0
    lab[pos] = np.unique(comp[pos], return_inverse=True)[1] + 1
    return np.moveaxis(lab, 0, axis)


def load_window(name):
    if name == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as data:
            mask, lab = data["mask"], data["lab"]
    else:
        _, mask, lab = load_reference(name)
    origin = ORIGINS.get(name, BOXES.get(name))
    box = tuple(slice(i, i + SIZE) for i in origin)
    return np.where(mask[box], lab[box], 0)


def axis_zones(field, axis, name):
    mask = field > 0
    rows = correlation_envelope(field, mask, axis, MAXLAG)
    base = c2_directional(field, mask, name, rmax=MAXLAG)
    witness = np.stack([c2_directional(split_into_tiles(field, axis, w), mask, name, rmax=MAXLAG)["c2"]
                        for w in WIDTHS])
    real_arr = base["c2"]
    if np.any(witness.max(axis=0) > real_arr + 1e-6):
        raise AssertionError("a chord-preserving witness cannot exceed the measured C2")
    out = []
    for i, row in enumerate(rows):
        p = row["pairs"]
        # Positional caliper and detailed path cuts depend on the reference assignment.
        low_count = max(row["lineal_count"], row["aggregate_lower_count"])
        high_count = row["caliper_morphology_upper_count"]
        lo, up = low_count / p, high_count / p
        real = row["same_grain_count"] / p
        span = up - lo
        fill = (real - lo) / span if span > 0 else 0.0
        head = (up - real) / span if span > 0 else 0.0
        counts = np.rint(witness[:, i] * p).astype(int)
        out.append({"lag": row["lag_vox"], "pairs": p, "lower": lo, "upper": up, "real": real,
                    "lower_count": low_count, "upper_count": high_count,
                    "measured_count": row["same_grain_count"], "chord_witness_counts": counts.tolist(),
                    "reference_assignment_lower": row["lower_count"] / p,
                    "reference_assignment_upper": row["upper_count"] / p,
                    "fill_fraction": float(fill), "headroom_fraction": float(head)})
    return out


def classify(zones, deltas=(-0.10, -0.05, 0.0, 0.05, 0.10, 0.20)):
    counts = {"excluded": 0, "measured_witness": 0, "unresolved": 0}
    chord_count = 0
    for z in zones:
        for d in deltas:
            t = round(z["measured_count"] + d * z["pairs"])
            chord_count += int(t in z["chord_witness_counts"] or t == z["measured_count"])
            if not z["lower_count"] <= t <= z["upper_count"]:
                counts["excluded"] += 1
            elif t == z["measured_count"]:
                counts["measured_witness"] += 1
            else:
                counts["unresolved"] += 1
    return counts, chord_count


def main():
    results = {}
    for name in [*BOXES, TUTORIAL, FERRITE, "NIST_IN718"]:
        field = load_window(name)
        dirs = {}
        for axis, dname in enumerate("zyx"):
            zones = axis_zones(field, axis, dname)
            fills = [z["fill_fraction"] for z in zones]
            heads = [z["headroom_fraction"] for z in zones]
            status, chord_count = classify(zones)
            dirs[dname] = {"zones": zones, "mean_fill": float(np.mean(fills)),
                           "mean_headroom": float(np.mean(heads)),
                           "fixed_statistics_target_classification": status,
                           "targets_attained_with_only_chords_fixed": chord_count}
        results[name] = {"input_type": "real_EBSD", "witness_type": "synthetic_label_partition",
                         "witness_tile_widths": WIDTHS,
                         "directions": dirs}
        print(name, {a: round(dirs[a]["mean_fill"], 3) for a in "zyx"}, flush=True)
    out = Path("results/exp3/feasibility_zones.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    plot(results)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = list(results)
    short = ["纯铁", "E309L", "SmallIN100", "Beladi铁素体", "NIST IN718"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.25
    for j, (a, c) in enumerate([("z", "#4C72B0"), ("y", "#DD8452"), ("x", "#55A868")]):
        vals = [results[n]["directions"][a]["mean_fill"] for n in names]
        ax.bar(x + (j - 1) * w, vals, w, label=f"{a} 轴", color=c)
    ax.set_ylabel("实测 C2 在理论带内的位置（填充比）")
    ax.set_title("固定局部统计时的轴向必要界")
    ax.set_xticks(x, short, rotation=15)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    p = Path("results/figs/fig_feasibility_zones.png")
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()
