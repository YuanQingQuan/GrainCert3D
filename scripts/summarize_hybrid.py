"""Summarize the frozen five-material self-supervised reconstruction runs."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ["PureIron", "E309L", "SmallIN100", "BeladiFerrite", "NIST_IN718"]
METHODS = ["hybrid", "surface", "sdf", "nearest"]
summary = {"rate": 4, "window": [64, 64, 64],
           "development_material": "PureIron",
           "independent_materials": ["E309L", "SmallIN100", "BeladiFerrite", "NIST_IN718"],
           "boundary_metric": "observed.py tolerant voxel-boundary F1 with one-voxel 3D dilation; not strict oriented-face F1 from exp4_advected/crossing",
           "truth_use": "hidden slices and published labels only for final scoring",
           "materials": {}, "macro": {}}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
x = np.arange(len(MATERIALS))
width = 0.19
colors = {"hybrid": "#d95f02", "surface": "#1b9e77", "sdf": "#7570b3", "nearest": "#666666"}
for j, method in enumerate(METHODS):
    means = []
    for i, material in enumerate(MATERIALS):
        path = ROOT / f"results/exp4/hybrid_{material}_4x.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data["runs"]) != 5:
            raise RuntimeError(f"{material}: expected 5 completed runs, found {len(data['runs'])}")
        if material not in summary["materials"]:
            summary["materials"][material] = {"metrics": {}, "selected": {}, "seconds_mean": float(np.mean([r["seconds"] for r in data["runs"]]))}
        values = np.asarray([r["metrics"][method]["hidden_deg"] for r in data["runs"]])
        f1 = np.asarray([r["metrics"][method]["hidden_boundary_f1_1vox"] for r in data["runs"]])
        interior = np.asarray([r["metrics"][method]["hidden_interior_deg"] for r in data["runs"]])
        boundary = np.asarray([r["metrics"][method]["hidden_boundary_deg"] for r in data["runs"]])
        summary["materials"][material]["metrics"][method] = {
            "hidden_deg_mean": float(values.mean()), "hidden_deg_std": float(values.std(ddof=1)),
            "hidden_boundary_f1_mean": float(f1.mean()),
            "hidden_interior_deg_mean": float(interior.mean()),
            "hidden_boundary_deg_mean": float(boundary.mean()),
            "per_window_deg": values.tolist()}
        means.append(values.mean())
        if method == "hybrid":
            selected = Counter(name for r in data["runs"] for name in r["selected"])
            summary["materials"][material]["selected"] = dict(selected)
    axes[0].bar(x + (j - 1.5) * width, means, width, label=method, color=colors[method])
    summary["macro"][method] = float(np.mean(means))

for material, record in summary["materials"].items():
    h = np.asarray(record["metrics"]["hybrid"]["per_window_deg"])
    s = np.asarray(record["metrics"]["surface"]["per_window_deg"])
    record["paired"] = {"delta_deg": (h - s).tolist(),
                        "mean_delta_deg": float((h - s).mean()),
                        "relative_delta_percent": float(100 * ((h / s).mean() - 1)),
                        "hybrid_wins": int((h < s).sum()), "surface_wins": int((s < h).sum()),
                        "ties": int((h == s).sum())}
for i, material in enumerate(MATERIALS):
    record = summary["materials"][material]
    delta = np.asarray(record["paired"]["delta_deg"])
    axes[1].scatter(np.full(len(delta), i) + np.linspace(-0.12, 0.12, len(delta)), delta,
                    color=colors["hybrid"], s=32, alpha=0.8)
    axes[1].scatter(i, delta.mean(), marker="D", s=70, color="black", zorder=4)
axes[0].set_xticks(x, MATERIALS, rotation=18)
axes[0].set_ylabel("Hidden-section misorientation (deg)")
axes[0].set_title("Frozen 4x protocol, five windows per material")
axes[0].legend(frameon=False, ncol=2)
axes[0].grid(axis="y", alpha=0.2)
axes[1].axhline(0, color="black", lw=1)
axes[1].set_xticks(x, MATERIALS, rotation=18)
axes[1].set_ylabel("Hybrid minus surface (deg)")
axes[1].set_title("Paired development / independent validation; lower is better")
axes[1].grid(axis="y", alpha=0.2)
fig.tight_layout()
(ROOT / "results/figs").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "results/figs/fig_hybrid_reconstruction.png", dpi=180)
(ROOT / "results/exp4/hybrid_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({m: summary["materials"][m]["paired"] for m in MATERIALS}, indent=2))
