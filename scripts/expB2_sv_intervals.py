"""B2 closeout: projected boundary-density (S_v) interval coverage on frozen rows.

For every test window, rebuild the certified partition over hidden voxels:
certified singleton voxels keep cand1, ambiguous voxels are undecided (0).
Over hidden-hidden voxel adjacencies:
  sv_true : fraction of pairs whose REFERENCE grains differ
  sv_min  : fraction of pairs CERTAIN to differ (both certified, labels differ)
  sv_max  : fraction of pairs that could differ (labels differ OR either ambiguous)
Gate criterion: sv_min <= sv_true <= sv_max in >= 80% of windows.
Approximation disclosed: faces touching measured sections are excluded from all
three quantities consistently.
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
    report = {}
    for path in sorted(ROWS.glob("*.npz")):
        key = path.stem
        with np.load(path) as z:
            rows = {k: z[k] for k in z.files}
        if not len(rows["correct1"]):
            continue
        x = np.stack([rows[f].astype(np.float32) for f in freeze["features"]], axis=1)
        p = sm.apply_temperature(booster.predict(x), freeze["temperature"])
        cert = p >= freeze["tau_crc"]
        zs, ys, xs = rows["z"].astype(int), rows["y"].astype(int), rows["x"].astype(int)
        lab = rows["cand1"].astype(np.int64)
        refg = rows["ref_grain"].astype(np.int64)
        cert_lab = np.where(cert, lab, 0)
        idx = {}
        for i in range(len(zs)):
            idx[(int(zs[i]), int(ys[i]), int(xs[i]))] = i
        n_pair = n_true = n_min = n_max = 0
        for (z0, y0, x0), i in idx.items():
            for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                j = idx.get((z0 + d[0], y0 + d[1], x0 + d[2]))
                if j is None:
                    continue
                n_pair += 1
                true_diff = refg[i] != refg[j]
                certain_diff = (cert_lab[i] > 0) and (cert_lab[j] > 0) and (cert_lab[i] != cert_lab[j])
                possible_diff = (cert_lab[i] != cert_lab[j]) or cert_lab[i] == 0 or cert_lab[j] == 0
                n_true += bool(true_diff)
                n_min += bool(certain_diff)
                n_max += bool(possible_diff)
        if not n_pair:
            continue
        sv_true, sv_min, sv_max = n_true / n_pair, n_min / n_pair, n_max / n_pair
        report[key] = {"sv_true": sv_true, "sv_min": sv_min, "sv_max": sv_max,
                       "covered": bool(sv_min <= sv_true <= sv_max),
                       "width": sv_max - sv_min}
    cov = [v["covered"] for v in report.values()]
    widths = [v["width"] for v in report.values()]
    summary = {"n_windows": len(report), "interval_coverage_frac": float(np.mean(cov)) if cov else None,
               "mean_width": float(np.mean(widths)) if widths else None,
               "gate": ">= 0.80 coverage", "pass": bool(np.mean(cov) >= 0.8) if cov else None}
    (OUT / "sv_interval_coverage.json").write_text(json.dumps({"summary": summary, "per_window": report},
                                                              indent=2, allow_nan=True))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
