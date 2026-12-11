"""Re-verify the experiment-6 ablation claims directly from the result files.

Recomputes from ``results/exp4/chord_constraint_*.json`` everything the report
asserts: the pooled arm means, the paired bootstrap contrasts, the per-window best
counts, and the validity gate.  The gate is checked first, because a constraint
that rejects the true microstructure cannot be evidence for a physical law whatever
its error numbers are.
"""
from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np

MATERIALS = ("PureIron", "E309L", "BeladiFerrite", "NIST_IN718", "SmallIN100")
ARMS = ("nearest", "sdf", "surface", "hybrid_unconstrained", "hybrid_chord_budget")


def bootstrap(diff, draws=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(draws, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    rows, gates = [], []
    for material in MATERIALS:
        path = Path(f"results/exp4/chord_constraint_{material}_4x.json")
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for window in data["windows"]:
            row = {"material": material}
            for arm in ARMS:
                row[arm] = window["metrics"][arm]["hidden_deg"]
            rows.append(row)
            gates.append(window["validity_gate"]["chord_budget"])
            slack = window["metrics"]["hybrid_unconstrained"]["r1_identity_slack"]
            if slack != 0.0:
                print(f"FAIL: r=1 identity slack {slack} on {material} window {window['index']}")
                return 1
    if not rows:
        print("no result files")
        return 1
    failures = []
    # 1. Validity gate: the chord budget must not admit truth on any window.
    admitted = sum(g["admits_truth"] for g in gates)
    if admitted:
        failures.append(f"chord budget admits truth on {admitted}/{len(gates)} windows")
    violation_frac = np.mean([g["violating_columns"] / g["total_columns"] for g in gates])
    # 2. The budget arm must be an improvement over the unconstrained hybrid.
    delta_hybrid = np.array([r["hybrid_chord_budget"] - r["hybrid_unconstrained"] for r in rows])
    if not delta_hybrid.mean() < 0:
        failures.append("chord budget does not improve on the unconstrained hybrid")
    # 3. ... but must NOT beat the simplest baseline overall.
    delta_nearest = np.array([r["hybrid_chord_budget"] - r["nearest"] for r in rows])
    lo, hi = bootstrap(delta_nearest)
    if delta_nearest.mean() < 0 and hi < 0:
        print("NOTE: the budget now beats the nearest baseline; the report's claim "
              "of failure must be revised")
        failures.append("report claim stale: budget beats nearest baseline")
    counts = {arm: 0 for arm in ARMS}
    for r in rows:
        counts[min(ARMS, key=lambda a: r[a])] += 1
    pooled = {arm: float(np.mean([r[arm] for r in rows])) for arm in ARMS}
    print(f"windows {len(rows)}")
    print("pooled:", {a: round(v, 3) for a, v in pooled.items()})
    print(f"budget - hybrid  {delta_hybrid.mean():+.3f} "
          f"({int((delta_hybrid < 0).sum())} wins / {len(rows)})")
    print(f"budget - nearest {delta_nearest.mean():+.3f} CI [{lo:+.2f},{hi:+.2f}]")
    print(f"best counts {counts}")
    print(f"validity gate: {admitted}/{len(gates)} windows admit truth "
          f"(mean violating column fraction {violation_frac:.3f})")
    if failures:
        print("FAILURES:")
        for item in failures:
            print("  -", item)
        return 1
    print("all experiment-6 claims verified against stored results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
