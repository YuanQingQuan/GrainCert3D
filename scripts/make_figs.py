"""Figures for the report. All values are read back from results/*.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr  # noqa: E402
import metrics as mx  # noqa: E402
import recon as rc  # noqa: E402

OUT = Path("results/figs")
OUT.mkdir(parents=True, exist_ok=True)
BOXES = {"PureIron": (4, 52, 68), "E309L": (44, 4, 52)}
SIZE = 64


def load_box(name):
    seg = np.load(f"data/processed/{name}_full_seg.npz")
    dat = np.load(f"data/processed/{name}_full.npz")
    z0, y0, x0 = BOXES[name]
    sl = (slice(z0, z0 + SIZE), slice(y0, y0 + SIZE), slice(x0, x0 + SIZE))
    lab = seg["lab"][sl].astype(np.int32)
    quat = dat["quat"][sl]
    mask = lab >= 0
    return quat, np.where(mask, lab, 0), mask


def ipf_rgb(lab, quat):
    """Approximate IPF colour: crystal direction of the sample z axis."""
    m = cr.quat_to_matrix(quat)
    c = np.einsum("...ij,i->...j", m, np.array([0, 0, 1.0]))
    rgb = np.abs(c)
    rgb /= np.maximum(rgb.max(axis=-1, keepdims=True), 1e-6)
    bnd = mx.boundary_voxels(lab)
    rgb[bnd] = 0.15
    return rgb


def fig_compat():
    d = json.load(open("results/exp2/certificate_results.json", encoding="utf-8"))["real"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels, vals, ups = [], [], []
    for mat in d:
        for u in ("x", "y", "z"):
            r = d[mat]["directions"][u]
            labels.append(f"{mat.split('_')[0]}\n{u}")
            vals.append(r["l_eff_over_sv_inv"])
            ups.append(r["cluster_capacity"] if "cluster_capacity" in r else np.nan)
    x = np.arange(len(labels))
    ax.bar(x, vals, color="#4c78a8", width=0.6, label=r"$\Lambda=S_V L_{\rm eff}$")
    ax.axhline(0.5, color="crimson", ls="--", lw=1, label=r"lower bound $1/2$")
    ax.scatter(x, ups, color="darkorange", marker="^", zorder=3,
               label=r"upper bound $S_V D_{\max}$")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"$\Lambda$")
    ax.legend(fontsize=8, ncol=3)
    ax.set_title("Measured dimensionless boundary budget of real volumes")
    fig.tight_layout()
    fig.savefig(OUT / "fig_compat_band.png", dpi=200)
    plt.close(fig)


def fig_feasible():
    d = json.load(open("results/exp3/extrapolation_grid.json", encoding="utf-8"))
    rows = d["rows"]
    for r in rows:
        if "sx_target" not in r:
            r["sx_target"] = r["sv"]
        if "realisable" not in r:
            r["realisable"] = r["status"] in ("realised", "fov_infeasible_but_reachable")
    svs = sorted({r["sx_target"] for r in rows})
    fig, axes = plt.subplots(1, len(svs), figsize=(4.2 * len(svs), 3.4), sharey=True)
    colors = {"realised": "#4c78a8", "not_realised": "#d62728"}
    for ax, sv in zip(np.atleast_1d(axes), svs):
        sub = [r for r in rows if r["sx_target"] == sv]
        ws = sorted({r["w"] for r in sub})
        lcs = sorted({r["lc"] for r in sub})
        M = np.zeros((len(ws), len(lcs)))
        for r in sub:
            M[ws.index(r["w"]), lcs.index(r["lc"])] = 1 if r["realisable"] else 0
        ax.imshow(M, origin="lower", cmap=matplotlib.colors.ListedColormap(["#f2d0d0", "#4c78a8"]),
                  aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(lcs)))
        ax.set_xticklabels(lcs)
        ax.set_yticks(range(len(ws)))
        ax.set_yticklabels([f"{w:.2f}" for w in ws])
        ax.set_xlabel(r"cluster size $L_c$ (voxels)")
        ax.set_title(fr"$S_x={sv:.3f}$ vox$^{{-1}}$")
        for i in range(len(ws)):
            for j in range(len(lcs)):
                ax.text(j, i, "OK" if M[i, j] else "no", ha="center", va="center", fontsize=7)
    axes[0].set_ylabel(r"cluster fraction $w$")
    fig.suptitle("Realisability in a 96$^3$ box (blue = reached within 5%)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_feasible_map.png", dpi=200)
    plt.close(fig)


def fig_recon_slices():
    name = "PureIron"
    quat, lab, mask = load_box(name)
    keep = rc.known_slices(quat.shape[0], 4)
    hidden = int(np.setdiff1d(np.arange(quat.shape[0]), keep)[len(keep) // 2])
    nn_lab, nn_src = rc.nn_labels(lab, keep)
    lab_sdf = rc.morph_labels_sdf(lab, keep)
    q_sdf = rc.orient_by_grain(quat, lab, lab_sdf, keep)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    axes[0].imshow(ipf_rgb(lab[hidden], quat[hidden]))
    axes[0].set_title("truth (hidden slice)")
    axes[1].imshow(ipf_rgb(nn_lab[hidden], quat[nn_src[hidden]]))
    axes[1].set_title("nearest slice")
    axes[2].imshow(ipf_rgb(lab_sdf[hidden], q_sdf[hidden]))
    axes[2].set_title("SDF morph + grain orientation")
    err = cr.misorientation_angle(q_sdf[hidden], quat[hidden])
    im = axes[3].imshow(err, cmap="magma", vmin=0, vmax=30)
    axes[3].set_title("SDF morph: error (deg)")
    plt.colorbar(im, ax=axes[3], fraction=0.046)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{name}, 4x down-sampling (27% slices kept)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_recon_slices.png", dpi=200)
    plt.close(fig)


def fig_error_curve():
    methods = ["nn", "slerp", "morph", "morph_sdf"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, ylabel in zip(axes, ["orientation", "boundary_iou"],
                                  ["mean misorientation (deg)", "boundary IoU"]):
        for name, style in zip(("PureIron", "E309L"), ("-o", "--s")):
            d = json.load(open(f"results/exp4/recon_{name}.json", encoding="utf-8"))
            ks = sorted(float(k.strip("x")) for k in d if k.endswith("x") and k[0].isdigit())
            for meth, c in zip(methods, ["0.5", "#4c78a8", "#f58518", "#54a24b"]):
                ys = []
                for k in ks:
                    r = d[f"{int(k)}x"][meth]
                    ys.append(r["orientation"]["mean_deg"] if metric == "orientation"
                              else r["boundary_iou"])
                ax.plot([100 / k for k in ks], ys, style, color=c, label=f"{name} {meth}")
        ax.set_xlabel("slices kept (%)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_recon_error.png", dpi=200)
    plt.close(fig)


def fig_scale():
    d = json.load(open("results/exp8/scale_resources.json", encoding="utf-8"))
    keys = ["32", "64", "128x128x64"]
    vox = [np.prod(d[k]["shape"][:3]) / 1e6 for k in keys]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].loglog(vox, [d[k]["seconds"] for k in keys], "o-", color="#4c78a8")
    for k, v, vx in zip(keys, [d[k]["seconds"] for k in keys], vox):
        ax[0].annotate(k, (vx, v), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax[0].set_xlabel("voxels (10$^6$)")
    ax[0].set_ylabel("wall time (s)")
    ax[0].set_title("runtime (CPU, single process)")
    ax[1].bar(range(len(keys)), [d[k]["rss_mb"] for k in keys], color="#54a24b")
    ax[1].set_xticks(range(len(keys)))
    ax[1].set_xticklabels(keys)
    ax[1].set_ylabel("peak RSS (MB)")
    ax[1].set_title("memory")
    fig.tight_layout()
    fig.savefig(OUT / "fig_scale.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_compat()
    fig_feasible()
    fig_recon_slices()
    fig_error_curve()
    fig_scale()
    print("figures written to", OUT)
