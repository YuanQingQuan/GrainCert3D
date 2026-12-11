"""Summarise the disjoint-window hybrid runs against the old jittered protocol."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

MATERIALS = ("PureIron", "E309L", "BeladiFerrite", "NIST_IN718", "SmallIN100")
METHODS = ("hybrid", "surface", "sdf", "nearest")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stat(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"n": int(len(values)), "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()), "max": float(values.max())}


def boot_ci(diffs, samples=10000):
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0:
        return [None, None]
    if len(diffs) == 1:
        return [float(diffs[0]), float(diffs[0])]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(diffs), size=(samples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def main():
    report = {"materials": {}, "aggregate": {}}
    pooled = {m: [] for m in METHODS}
    pooled_best = Counter()
    for material in MATERIALS:
        indep_path = Path(f"results/exp4/hybrid_{material}_4x_indep.json")
        old_path = Path(f"results/exp4/hybrid_{material}_4x.json")
        entry = {"indep": indep_path.exists(), "old": old_path.exists()}
        if indep_path.exists():
            indep = load(indep_path)
            windows = indep["windows"]
            hidden = {m: [w["metrics"][m]["hidden_deg"] for w in windows] for m in METHODS}
            boundary_f1 = [w["metrics"]["hybrid"]["hidden_boundary_f1_1vox"] for w in windows]
            boundary_deg = [w["metrics"]["hybrid"]["hidden_boundary_deg"] for w in windows]
            interior_deg = [w["metrics"]["hybrid"]["hidden_interior_deg"] for w in windows]
            best_counts = {m: 0 for m in METHODS}
            selections = Counter()
            for w in windows:
                best = min(METHODS, key=lambda k: w["metrics"][k]["hidden_deg"])
                best_counts[best] += 1
                pooled_best[best] += 1
                selections.update(w["selected"])
                for m in METHODS:
                    pooled[m].append(w["metrics"][m]["hidden_deg"])
            diffs = np.asarray(hidden["hybrid"]) - np.asarray(hidden["surface"])
            entry["indep_summary"] = {
                "windows": len(windows),
                "skipped": indep.get("skipped", []),
                "stats": {m: stat(hidden[m]) for m in METHODS},
                "hybrid_minus_surface": {"mean": float(diffs.mean()) if len(diffs) else None,
                                         "ci95": boot_ci(diffs)},
                "hybrid_minus_sdf": {"mean": float(np.mean(np.asarray(hidden["hybrid"]) - np.asarray(hidden["sdf"]))) if windows else None,
                                     "ci95": boot_ci(np.asarray(hidden["hybrid"]) - np.asarray(hidden["sdf"]))},
                "wins_vs": {m: int(sum(a < b for a, b in zip(hidden["hybrid"], hidden[m])))
                            for m in ("surface", "sdf", "nearest")},
                "best_method_counts": best_counts,
                "selection_counts": dict(selections),
                "hybrid_boundary_f1": stat(boundary_f1),
                "hybrid_boundary_deg": stat(boundary_deg),
                "hybrid_interior_deg": stat(interior_deg),
                "origins": [w["origin_zyx"] for w in windows],
                "grains": [w["grains"] for w in windows],
                "seconds": [round(w["seconds"], 1) for w in windows],
            }
        if old_path.exists():
            old = load(old_path)
            old_windows = old["runs"]
            old_hidden = {m: [w["metrics"][m]["hidden_deg"] for w in old_windows] for m in METHODS}
            entry["old_summary"] = {
                "windows": len(old_windows),
                "stats": {m: stat(old_hidden[m]) for m in METHODS},
                "origins": [w["origin_zyx"] for w in old_windows],
            }
        report["materials"][material] = entry

    qualifying = {m: e for m, e in report["materials"].items()
                  if e.get("indep_summary") and e["indep_summary"]["windows"]}
    per_material = {m: e["indep_summary"]["stats"]["hybrid"]["mean"] for m, e in qualifying.items()}
    per_surface = {m: e["indep_summary"]["stats"]["surface"]["mean"] for m, e in qualifying.items()}
    report["aggregate"] = {
        "materials_with_indep": len(qualifying),
        "total_windows": int(sum(e["indep_summary"]["windows"] for e in qualifying.values())),
        "material_mean_hybrid": per_material,
        "material_mean_surface": per_surface,
        "materials_hybrid_better_than_surface": int(sum(
            per_material[m] < per_surface[m] for m in per_material)),
        "pooled": {m: stat(pooled[m]) for m in METHODS},
        "pooled_hybrid_minus_nearest": {
            "mean": float(np.mean(np.asarray(pooled["hybrid"]) - np.asarray(pooled["nearest"]))),
            "ci95": boot_ci(np.asarray(pooled["hybrid"]) - np.asarray(pooled["nearest"])),
        },
        "pooled_hybrid_minus_sdf": {
            "mean": float(np.mean(np.asarray(pooled["hybrid"]) - np.asarray(pooled["sdf"]))),
            "ci95": boot_ci(np.asarray(pooled["hybrid"]) - np.asarray(pooled["sdf"])),
        },
        "best_method_counts_overall": dict(pooled_best),
    }
    out = Path("results/exp4/independent_windows_summary.json")
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    lines = ["# 非重叠窗口 hybrid 结果汇总", "",
             "冻结协议，64³ 非重叠窗，4× 缺片，固定相位；隐藏层只用于评分。", ""]
    lines += ["| 材料 | 窗数 | hybrid | surface | SDF | 最近截面 | hybrid−surface [95%CI] | 胜 surface | 胜 SDF | 全方法最优 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MATERIALS:
        e = report["materials"][m]
        s = e.get("indep_summary")
        if not s:
            lines.append(f"| {m} | 0 | - | - | - | - | - | - | - | - |")
            continue
        st = s["stats"]
        ci = s["hybrid_minus_surface"]["ci95"]
        lines.append(
            f"| {m} | {s['windows']} | {st['hybrid']['mean']:.3f}° | {st['surface']['mean']:.3f}° | "
            f"{st['sdf']['mean']:.3f}° | {st['nearest']['mean']:.3f}° | "
            f"{s['hybrid_minus_surface']['mean']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
            f"{s['wins_vs']['surface']}/{s['windows']} | {s['wins_vs']['sdf']}/{s['windows']} | "
            f"{max(s['best_method_counts'], key=s['best_method_counts'].get)} |")
    lines += ["", "## 与旧的抖动窗对比（hybrid 平均隐藏取向差）", "",
              "| 材料 | 旧 5 窗 | 新非重叠窗 | 窗数 |", "|---|---|---|---|"]
    for m in MATERIALS:
        e = report["materials"][m]
        old = e.get("old_summary", {}).get("stats", {}).get("hybrid", {}).get("mean")
        new = e.get("indep_summary", {}).get("stats", {}).get("hybrid", {}).get("mean")
        n = e.get("indep_summary", {}).get("windows", 0)
        lines.append(f"| {m} | {old:.3f}° | {new:.3f}° | {n} |" if old is not None and new is not None
                     else f"| {m} | - | - | {n} |")
    lines += ["", "## 汇总（26 个非重叠窗）", ""]
    agg = report["aggregate"]
    p = agg["pooled"]
    hn = agg["pooled_hybrid_minus_nearest"]
    hs = agg["pooled_hybrid_minus_sdf"]
    lines.append(f"- 全方法池化均值：hybrid {p['hybrid']['mean']:.3f}°、surface {p['surface']['mean']:.3f}°、"
                 f"SDF {p['sdf']['mean']:.3f}°、最近截面 {p['nearest']['mean']:.3f}°。")
    lines.append(f"- hybrid − 最近截面 = {hn['mean']:+.3f}° [{hn['ci95'][0]:+.3f}, {hn['ci95'][1]:+.3f}]；"
                 f"hybrid − SDF = {hs['mean']:+.3f}° [{hs['ci95'][0]:+.3f}, {hs['ci95'][1]:+.3f}]。")
    lines.append(f"- 全方法最优窗数：{agg['best_method_counts_overall']}。")
    lines += ["", "## 被跳过的低索引率窗", ""]
    for m in MATERIALS:
        for sk in report["materials"][m].get("indep_summary", {}).get("skipped", []):
            lines.append(f"- {m} {sk['origin_zyx']} indexed={sk['indexed_fraction']:.3f}")
    Path("results/exp4/independent_windows_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
