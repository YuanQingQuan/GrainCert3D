"""Summarise the experiment-6 chord-constraint ablation.

Pools every disjoint window across materials and reports, for each arm:
mean hidden orientation error, paired differences against the simple baselines
with bootstrap confidence intervals, per-window best counts, and the validity gate
outcome.  The last part matters most: a constraint that rejects the true
microstructure is not a physical condition, so its reconstruction numbers cannot be
used as evidence for the theory no matter how they look.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path
import sys

import numpy as np

MATERIALS = ("PureIron", "E309L", "BeladiFerrite", "NIST_IN718", "SmallIN100")
ARMS = ("nearest", "sdf", "surface", "hybrid_unconstrained", "hybrid_chord_budget")
CONTRASTS = (("hybrid_chord_budget", "nearest"), ("hybrid_chord_budget", "sdf"),
             ("hybrid_chord_budget", "surface"),
             ("hybrid_unconstrained", "nearest"), ("hybrid_unconstrained", "sdf"))


def bootstrap(diff, draws=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(draws, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main():
    records = {}
    for material in MATERIALS:
        path = Path(f"results/exp4/chord_constraint_{material}_4x.json")
        if not path.exists():
            print(f"missing {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        records[material] = data
    if not records:
        return 1
    rows = []
    gates = []
    for material, data in records.items():
        for window in data["windows"]:
            row = {"material": material, "window": window["index"]}
            for arm in ARMS:
                metric = window["metrics"].get(arm)
                row[arm] = metric["hidden_deg"] if metric else float("nan")
            rows.append(row)
            gates.append(window["validity_gate"]["chord_budget"])
    summary = {
        "materials": list(records),
        "windows": len(rows),
        "pooled": {},
        "contrasts": {},
        "best_counts": {},
        "validity_gate": {
            "budget_admits_truth_windows": int(sum(g["admits_truth"] for g in gates)),
            "windows_checked": len(gates),
            "budget_violating_columns_mean": float(np.mean([g["violating_columns"] for g in gates])),
            "budget_total_columns_mean": float(np.mean([g["total_columns"] for g in gates])),
            "r1_slack_on_truth_max": max(
                window["validity_gate"]["r1_identity"]["slack_on_truth"]
                for data in records.values() for window in data["windows"]),
        },
    }
    for arm in ARMS:
        values = np.array([r[arm] for r in rows], dtype=float)
        summary["pooled"][arm] = {"n": int(np.isfinite(values).sum()),
                                  "mean": float(np.nanmean(values)),
                                  "std": float(np.nanstd(values))}
    for left, right in CONTRASTS:
        diff = np.array([r[left] - r[right] for r in rows], dtype=float)
        lo, hi = bootstrap(diff)
        summary["contrasts"][f"{left}_minus_{right}"] = {
            "mean": float(diff.mean()), "ci95": [lo, hi],
            "wins": int((diff < 0).sum()), "losses": int((diff > 0).sum()),
        }
    counts = {arm: 0 for arm in ARMS}
    for r in rows:
        values = {arm: r[arm] for arm in ARMS if np.isfinite(r[arm])}
        counts[min(values, key=values.get)] += 1
    summary["best_counts"] = counts
    out = Path("results/exp4/chord_constraint_summary.json")
    out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["pooled"], indent=1))
    print(json.dumps(summary["contrasts"], indent=1))
    print("best counts", counts)
    print("validity gate", summary["validity_gate"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
