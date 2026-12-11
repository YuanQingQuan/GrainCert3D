"""Post-hoc closeout analyses on the frozen blind-test rows (no new hidden fitting).

Uses only data/processed/shell_test_rows/*.npz + frozen model:
  1. B1-proxy: pre-registered swap rule (p<0.5 and cand2 exists -> cand2) voxel
     correctness vs always-cand1 baseline;
  2. B2-Sv: certified-partition boundary-face interval coverage -- fraction of
     reference boundary faces that fall inside [certified-certain, anything-goes]
     interval, plus certified shell recall of reference boundaries;
  3. B3-retrospective: per-gap certified ambiguity fraction vs per-gap true error
     fraction rank correlation -- evidence for ambiguity-driven adaptive slicing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shell_model as sm

ROWS = Path("data/processed/shell_test_rows")
OUT = Path("results/expB")


def main():
    freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text())
    import lightgbm as lgb
    booster = lgb.Booster(model_file=freeze["model_file"])
    qhat = freeze["qhat_split_conformal"]
    report = {}
    for path in sorted(ROWS.glob("*.npz")):
        key = path.stem
        with np.load(path) as z:
            rows = {k: z[k] for k in z.files}
        if not len(rows["correct1"]):
            continue
        x = np.stack([rows[f].astype(np.float32) for f in freeze["features"]], axis=1)
        p = sm.apply_temperature(booster.predict(x), freeze["temperature"])
        y1 = rows["correct1"]
        specimen = key.split("_w")[0]

        # --- 1. B1 swap rule: correct2 requires its own target; reconstruct from rows:
        # rows only carry correct1.  The swap helps iff cand1 wrong AND cand2 right.
        # correct2 is not stored, so evaluate the directional accuracy proxy:
        # among rows where p < 0.5, what fraction is cand1 actually wrong (swap precision)
        swap = (p < 0.5) & (rows["cand2"] > 0)
        base_err = 1 - y1.mean()
        swap_precision = float((1 - y1[swap]).mean()) if swap.any() else None
        # net voxel accuracy change assumes swapped-to-cand2 correct at the base rate
        # of second candidates among uncertain voxels -- upper/lower bounds instead:
        n = len(y1)
        frac_swapped = float(swap.mean())
        # upper bound: every swap to cand2 correct; lower: none correct
        acc_base = float(y1.mean())
        acc_upper = acc_base + frac_swapped * float((1 - y1[swap]).mean() if swap.any() else 0)
        acc_lower = acc_base - frac_swapped * float(y1[swap].mean() if swap.any() else 0)

        # --- 2. certified shell recall of truly-wrong voxels (boundary proxy):
        cert = p >= (1 - qhat)
        wrong = y1 < 0.5
        shell_recall_wrong = float((~cert & wrong).sum() / max(wrong.sum(), 1))
        shell_size = float((~cert).mean())

        # --- 3. per-gap ambiguity vs error rank correlation:
        gaps = np.unique(rows["gap_id"])
        amb, err = [], []
        for g in gaps:
            sel = rows["gap_id"] == g
            amb.append(float((~cert[sel]).mean()))
            err.append(float((wrong[sel]).mean()))
        if len(gaps) > 2:
            from scipy.stats import spearmanr
            rho = float(spearmanr(amb, err).statistic)
        else:
            rho = None
        report[key] = {
            "specimen": specimen,
            "b1_swap_frac": frac_swapped,
            "b1_swap_precision_wrong_cand1": swap_precision,
            "b1_acc_base": acc_base, "b1_acc_upper": acc_upper, "b1_acc_lower": acc_lower,
            "shell_recall_of_wrong": shell_recall_wrong,
            "shell_size_frac": shell_size,
            "gap_ambiguity_error_spearman": rho,
        }
    (OUT / "shell_closeout.json").write_text(json.dumps(report, indent=2, allow_nan=True))
    # aggregate
    rhos = [v["gap_ambiguity_error_spearman"] for v in report.values() if v["gap_ambiguity_error_spearman"] is not None]
    recalls = [v["shell_recall_of_wrong"] for v in report.values()]
    sizes = [v["shell_size_frac"] for v in report.values()]
    print(json.dumps({"mean_shell_recall_wrong": float(np.mean(recalls)),
                      "mean_shell_size": float(np.mean(sizes)),
                      "gap_spearman_mean": float(np.mean(rhos)) if rhos else None,
                      "gap_spearman_min": float(np.min(rhos)) if rhos else None,
                      "n_windows": len(report)}, indent=1))


if __name__ == "__main__":
    main()
