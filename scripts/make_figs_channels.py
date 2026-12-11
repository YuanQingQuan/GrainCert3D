"""Figure: the shape / placement / orientation three-channel decomposition."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MATS = ["PureIron", "E309L", "SmallIN100", "BeladiFerrite", "NIST_IN718"]
SHORT = ["纯铁", "E309L", "SmallIN100", "Beladi铁素体", "NIST IN718"]

swaps = json.loads(Path("results/exp3/equal_volume_swaps.json").read_text(encoding="utf-8"))
place = json.loads(Path("results/exp3/placement_invariance.json").read_text(encoding="utf-8"))
cov = json.loads(Path("results/exp2/shape_covariogram.json").read_text(encoding="utf-8"))
pmap = {r["material"]: r for r in place["materials"]}


def width(rng):
    return rng[1] - rng[0]


ungated, bingated, placew, geomw, symdiff, pairs = [], [], [], [], [], []
for m in MATS:
    s = swaps[m]
    ungated.append(max(width(s["ranges"][ax]["unrestricted"]) for ax in "zyx"))
    bingated.append(max(width(s["ranges"][ax]["also_same_angle_bins"]) for ax in "zyx"))
    p = pmap[m]
    placew.append(max(p["texture_width_lag8"][ax] for ax in "012"))
    geomw.append(max(p["geometric_band_lag8"][ax][1] - p["geometric_band_lag8"][ax][0] for ax in "012"))
    symdiff.append(cov[m]["sum_of_grain_symmetric_differences"])
    pairs.append(p["exchangeable_pairs"])

x = np.arange(len(MATS))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

ax = axes[0]
w = 0.26
ax.bar(x - w, ungated, w, label="等体积交换（无门控）", color="#4C72B0")
ax.bar(x, bingated, w, label="等体积交换（保接触角分箱）", color="#DD8452")
ax.bar(x + w, placew, w, label="等形状位置交换", color="#55A868")
ax.set_ylabel("织构 C2(8) 可动带宽（三轴最大）")
ax.set_title("织构通道：接触网络把自由度压缩约两个数量级")
ax.set_xticks(x, SHORT, rotation=15)
ax.legend(fontsize=8)
for i, v in enumerate(placew):
    if v > 0:
        ax.annotate(f"{v:.1e}", (x[i] + w, v), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=7)

ax = axes[1]
ax.bar(x - 0.2, symdiff, 0.4, label="形状改变应力界（对称差）", color="#C44E52")
ax.bar(x + 0.2, geomw, 0.4, label="位置交换几何带宽", color="#8172B3")
ax.set_ylabel("几何同粒计数变化（体素对）")
ax.set_title("几何通道：位置严格不变（恒等式 18/18）")
ax.set_xticks(x, SHORT, rotation=15)
ax.legend(fontsize=8)
for i, n in enumerate(pairs):
    ax.annotate(f"交换对={n}", (x[i] + 0.2, 0), textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=7)

fig.tight_layout()
out = Path("results/figs/fig_three_channels.png")
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=150)
print("saved", out)