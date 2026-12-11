"""Generate main-text figures for the ShellCert/spacing-law paper (results/figs/).

Fig 2: spacing law -- predicted vs true angular error, dev LOSO + frozen test.
Fig 3: certificate coverage vs efficiency per specimen (frozen blind test).
Fig 4: unified Beladi benchmark (nearest / bounded_flow / Q-RBSA + certificate).
Fig 5: synthetic exactness -- planar floor vs curvature scaling.
Fig 6: adaptive sectioning result (when expB3 finishes).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/figs")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "figure.dpi": 200})


def fig2_spacing_law():
    dev = json.loads(Path("results/expA/spacing_law_dev.json").read_text())
    test = json.loads(Path("results/expA/spacing_law_test.json").read_text())
    freeze = json.loads(Path("_audit/spacing_law_freeze.json").read_text())
    c = freeze["c_frozen"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax = axes[0]
    rows = dev["rows"]
    colors = {"PureIron": "tab:blue", "E309L": "tab:orange", "NIST_IN718": "tab:green"}
    for m, col in colors.items():
        sub = [r for r in rows if r["material"] == m]
        ax.scatter([r["pz"] * r["contrast"] for r in sub], [r["y_angle"] for r in sub],
                   s=14, alpha=0.75, label=m, color=col)
    xs = np.linspace(0, max(r["pz"] * r["contrast"] for r in rows) * 1.05, 10)
    ax.plot(xs, c * xs, "k--", lw=1.2, label=f"law: $c$={c:.3f}")
    ax.set_xlabel(r"$P_z(\Delta)\cdot E[\Delta\theta_{GB}]$  (2D-only observables)")
    ax.set_ylabel("hidden mean angular error (deg)")
    ax.set_title("a  dev specimens (fit + LOSO $R^2$=0.75)")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    for name, r in test.items():
        if not isinstance(r, dict) or "mae_law" not in r:
            continue
        yt = [w["angle_true"] for w in r["rows"]]
        pl = [w.get("pred_law_refit", w["pred_law"]) for w in r.get("rows_refitted", r["rows"])]
        yt = [w["angle_true"] for w in r.get("rows_refitted", r["rows"])]
        ax.scatter(pl, yt, s=16, label=name, alpha=0.8)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("law prediction (deg)")
    ax.set_ylabel("true error (deg)")
    ax.set_title("b  frozen law, blind test specimens")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "nature_fig2_spacing_law.png")
    fig.savefig(OUT / "nature_fig2_spacing_law.pdf")
    plt.close(fig)


def fig3_certificate():
    d = json.loads(Path("results/expB/shell_test_blind.json").read_text())
    comp = json.loads(Path("results/expB/cert_construction_comparison.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ax = axes[0]
    names, cov, sing, auroc = [], [], [], []
    for n, r in d.items():
        p = r.get("pooled", {})
        if "coverage" in p:
            names.append(n.replace("_", "\n", 1) if len(n) > 12 else n)
            cov.append(p["coverage"])
            sing.append(p["singleton_frac"])
            auroc.append(p["auroc"])
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, cov, 0.4, label="coverage")
    ax.bar(xs + 0.2, sing, 0.4, label="singleton fraction")
    ax.axhline(0.87, color="r", ls="--", lw=1, label="gate 0.87")
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=6, rotation=30)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("a  frozen certificate, blind specimens")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    for spec, s in comp.items():
        ax.scatter(s["split_singleton"], s["split_coverage"], marker="o", label=spec, s=30)
        ax.scatter(s["crc_singleton"], s["crc_coverage"], marker="s", color=plt.gca().lines[-1].get_color() if ax.lines else None)
    ax.plot([0.5, 1], [0.5, 1], "k:", lw=0.8)
    ax.set_xlabel("singleton fraction (efficiency)")
    ax.set_ylabel("coverage")
    ax.set_title("b  split-conformal (o) vs CRC (square)")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "nature_fig3_certificate.png")
    fig.savefig(OUT / "nature_fig3_certificate.pdf")
    plt.close(fig)


def fig4_benchmark():
    d = json.loads(Path("results/expC/unified_beladi_benchmark.json").read_text())
    pr = d["point_reconstruction"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    methods = ["nearest", "bounded_flow", "qrbsa_1"]
    labels = ["nearest\nsection", "bounded\nflow", "Q-RBSA\n(transfer)"]
    ang = [pr[m]["mean_angle_deg"] for m in methods]
    f1 = [pr[m]["p_strict_f1"] for m in methods]
    axes[0].bar(labels, ang, color=["#888", "#2a7", "#c44"])
    axes[0].set_ylabel("mean angular error (deg)")
    axes[0].set_title("a  orientation accuracy")
    axes[1].bar(labels, f1, color=["#888", "#2a7", "#c44"])
    axes[1].set_ylabel("strict boundary F1")
    axes[1].set_title("b  boundary geometry")
    for ax in axes:
        ax.tick_params(labelsize=8)
    fig.suptitle("Beladi ferrite, 12 disjoint windows, 4x, common hidden support", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "nature_fig4_benchmark.png")
    fig.savefig(OUT / "nature_fig4_benchmark.pdf")
    plt.close(fig)


def fig5_synthetic():
    d = json.loads(Path("results/expA/synthetic_exactness.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    names = list(d["plane_exactness"].keys())
    vals = [d["plane_exactness"][n]["mean_wrong_frac"] * 100 for n in names]
    ax.bar(names, vals, color="#2a7")
    ax.set_ylabel("wrong fraction (%)")
    ax.set_title("a  planar interfaces: quantisation floor")
    ax.tick_params(labelsize=8)
    ax = axes[1]
    for key, curve in d["sphere_curvature_scaling"].items():
        xs = [c["delta"] for c in curve]
        ys = [c["wrong_frac"] * 100 for c in curve]
        ax.plot(xs, ys, "o-", label=f"R={key[1:]} vox")
    ax.set_xlabel("section spacing $\\Delta$ (vox)")
    ax.set_ylabel("wrong fraction (%)")
    ax.set_title("b  curved interfaces: superlinear growth")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "nature_fig5_synthetic.png")
    fig.savefig(OUT / "nature_fig5_synthetic.pdf")
    plt.close(fig)


def fig6_adaptive():
    p = Path("results/expB/adaptive_sectioning.json")
    if not p.exists():
        return
    d = json.loads(p.read_text())
    rows = [(v["uniform_angle"], v["adaptive_angle"], k) for k, v in d.items()
            if "uniform_angle" in v and np.isfinite(v.get("uniform_angle", np.nan))]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for u, a, k in rows:
        spec = k.split("_w")[0]
        ax.scatter(u, a, s=22, label=spec if spec not in [t.get_label() for t in ax.collections] else None)
    lim = max(max(r[0] for r in rows), max(r[1] for r in rows)) * 1.1
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlabel("uniform slicing error (deg)")
    ax.set_ylabel("adaptive slicing error (deg)")
    ax.set_title(f"adaptive vs uniform, budget K=9")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "nature_fig6_adaptive.png")
    fig.savefig(OUT / "nature_fig6_adaptive.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig2_spacing_law()
    fig3_certificate()
    fig4_benchmark()
    fig5_synthetic()
    fig6_adaptive()
    print("figures written to", OUT)
