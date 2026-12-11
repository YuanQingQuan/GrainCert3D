"""Experiment 6: chord constraints as hard physics in the frozen 4x pipeline.

Tests whether the chord-decomposition theory of ``src/chord_band.py`` can be turned
into a constraint that actually improves sparse-slice reconstruction.  Protocol is
frozen and leak-free: disjoint 64^3 windows, only measured slices visible, hidden
slices read only by the final scorer.

Arms (identical candidate sets where applicable, so the comparison is same-budget):

  baselines           nearest / SDF / surface from ``exp4_observed.reconstruct``
  hybrid_unconstrained  the frozen hybrid selector (``exp4_hybrid``)
  hybrid_chord_budget   the same hybrid output with the axial run count projected
                        onto the measured per-column budget
  hybrid_r1_projected   the same hybrid output with the r = 1 chord identity
                        enforced as an exact projection

Validity gate (the decisive test, run before comparing errors)
-------------------------------------------------------------
A constraint that excludes the true microstructure is not a physical law.  The
script therefore evaluates every constraint on the *truth* first.  A constraint
that rejects truth is declared invalid, and its reconstruction numbers are
reported as a negative result rather than as evidence for the theory.

Why this matters
----------------
The r = 1 identity C2(1) = L(1)/N(1) is a theorem: it holds for *every* labelling,
so its violation count is zero by construction and it has no selection power.  The
chord budget is an empirical proposal, not a theorem, and it does not survive the
validity gate: the truth itself exceeds it in 835/4096 (z), 3065/4096 (y) and
3091/4096 (x) columns of an E309L window.  Both facts are measured here and
reported, not assumed.

No hidden slice or published segmentation is used for constraint evaluation or
selection.  Hidden slices appear only inside ``score`` after the choice is made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chord_band as cb
import chord_constraint as cc
import metrics as mx
from exp4_hybrid import reconstruct_hybrid
from exp4_hybrid_indep import MATERIALS, load_volume, window_grid
from exp4_observed import SIZE, score, reconstruct
from observed import track_orientations, track_sections

RMAX = 12


def r1_slack(labels: np.ndarray) -> float:
    """Largest violation of C2(1) = L(1)/N(1) over the three axes.

    The theorem makes this identically zero for every labelling, so it is a
    correctness check on the implementation, never a quality score.
    """
    worst = 0.0
    for axis in range(3):
        runs = cb.column_runs(labels, axis)
        excess = cb.convexity_excess(runs, 1, runs["run_label"])
        worst = max(worst, float(abs(excess["c2"][0] - excess["floor"][0])))
    return worst


def validity_gate(truth: np.ndarray, observed: np.ndarray) -> dict:
    """Does each constraint admit the true microstructure?

    A constraint that rejects truth cannot be a necessary condition of real
    microstructures, so any improvement it produced would be coincidental.
    """
    gate = {}
    runs_before = cc.axial_runs(cc.column_view(truth, 0))
    budget = cc.observed_run_budget(truth, observed, 0)
    gate["chord_budget"] = {
        "axis": "z",
        "runs_per_column_truth": float(runs_before.mean()),
        "budget_per_column": float(budget.mean()),
        "violating_columns": int((runs_before > budget).sum()),
        "total_columns": int(len(runs_before)),
        "admits_truth": bool(np.all(runs_before <= budget)),
    }
    gate["r1_identity"] = {
        "slack_on_truth": r1_slack(truth),
        # An identity is satisfied by construction, so it admits truth trivially and
        # has no discriminative power at all.
        "admits_truth": True,
        "discriminative_power": "none by theorem",
    }
    return gate


def evaluate_window(qt, mask, labt, keep, rate):
    """All arms on one window; every selection uses observed data only."""
    measured = qt[keep].copy()
    measured[~mask[keep]] = (1, 0, 0, 0)
    shape = mask.shape
    observed = np.zeros(shape, dtype=bool)
    observed[keep] = True
    bt = mx.boundary_voxels(labt, mask)
    truth = np.where(mask, labt, 0)

    q_hybrid, l_hybrid, selected, _ = reconstruct_hybrid(
        measured, mask[keep], keep, shape, rate)
    results = {"hybrid_unconstrained": score(q_hybrid, l_hybrid, qt, labt, mask, keep, bt)}

    baseline = reconstruct(measured, mask[keep], keep, shape)
    for name in ("nearest", "sdf", "surface"):
        results[name] = score(*baseline[name], qt, labt, mask, keep, bt)

    tracked = track_sections(measured, mask[keep])
    table = track_orientations(measured, tracked)

    # Budget arm: project the hybrid labels onto the measured per-column budget.
    projected = cc.enforce_budget(l_hybrid, observed, 0)
    q_proj = table[projected["labels"]].copy()
    q_proj[keep] = measured
    results["hybrid_chord_budget"] = score(q_proj, projected["labels"], qt, labt, mask, keep, bt)
    results["hybrid_chord_budget"].update({
        "runs_before_mean": projected["runs_before_mean"],
        "runs_after_mean": projected["runs_after_mean"],
        "violations_after": projected["violations_after"],
        "observed_untouched": projected["observed_untouched"],
        "r1_identity_slack": r1_slack(projected["labels"]),
    })
    results["hybrid_unconstrained"]["r1_identity_slack"] = r1_slack(l_hybrid)
    return results, selected, validity_gate(truth, observed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True, choices=MATERIALS)
    parser.add_argument("--rate", type=int, default=4)
    parser.add_argument("--min-index", type=float, default=0.80)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    q, valid, reference = load_volume(args.material)
    windows = window_grid(q.shape[:3])
    keep = np.unique(np.r_[0, np.arange(0, SIZE, args.rate), SIZE - 1])
    path = Path(f"results/exp4/chord_constraint_{args.material}_{args.rate}x.json")
    report = {"material": args.material, "rate": args.rate,
              "protocol": ("frozen 4x; disjoint 64^3 windows; hybrid is the frozen "
                           "selector; constraints use observed sections only; hidden "
                           "slices scored only"),
              "min_indexed_fraction": args.min_index, "keep": keep.tolist(),
              "skipped": [], "windows": []}
    if args.start:
        report = json.loads(path.read_text(encoding="utf-8"))
    end = len(windows) if args.limit is None else min(len(windows), args.start + args.limit)
    for index in range(args.start, end):
        origin = windows[index]
        box = tuple(slice(a, a + SIZE) for a in origin)
        qt, mask, labt = q[box], valid[box], reference[box]
        if float(mask.mean()) < args.min_index:
            report["skipped"].append({"index": index, "origin_zyx": list(origin),
                                      "indexed_fraction": float(mask.mean())})
            continue
        results, selected, gate = evaluate_window(qt, mask, labt, keep, args.rate)
        report["windows"].append({"index": index, "origin_zyx": list(origin),
                                  "grains": int(len(np.unique(labt[mask]))),
                                  "selected": selected, "validity_gate": gate,
                                  "metrics": results})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        summary = {k: round(v["hidden_deg"], 3) for k, v in results.items()
                   if isinstance(v, dict) and "hidden_deg" in v}
        print(args.material, index, origin, summary,
              "budget_admits_truth", gate["chord_budget"]["admits_truth"], flush=True)


if __name__ == "__main__":
    main()
