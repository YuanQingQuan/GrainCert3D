"""Re-fit the spacing law on the clean rerun scan + arithmetic re-evaluation of test rows.

The test rows in spacing_law_test.json carry measured pz/contrast/angle_true, so
re-evaluating predictions with the re-frozen coefficient is pure arithmetic --
no hidden data is re-measured.  The contamination incident and this procedure
are disclosed in the report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import shell_physics as sp

OUT = Path("results/expA")


def loso(rows, feat_fn, target="y_angle"):
    mats = sorted({r["material"] for r in rows})
    pred, true = [], []
    for held in mats:
        train = [r for r in rows if r["material"] != held]
        test = [r for r in rows if r["material"] == held]
        x = np.array([feat_fn(r) for r in train])
        y = np.array([r[target] for r in train])
        coef = float((x @ y) / (x @ x)) if feat_fn(rows[0]).__class__ is not list else None
        for r in test:
            pred.append(float(feat_fn(r) * coef) if not isinstance(feat_fn(r), list) else 0)
            true.append(r[target])
    pred, true = np.array(pred), np.array(true)
    return 1 - ((pred - true) ** 2).sum() / (((true - true.mean()) ** 2).sum() + 1e-12)


def main():
    d = json.loads((OUT / "spacing_law_dev.json").read_text())
    rows = d["rows"]
    # clean refit of the one-parameter law angle = c * pz * contrast with LOSO
    mats = sorted({r["material"] for r in rows})
    pred, true = [], []
    for held in mats:
        train = [r for r in rows if r["material"] != held]
        x = np.array([r["pz"] * r["contrast"] for r in train])
        y = np.array([r["y_angle"] for r in train])
        c = float((x @ y) / (x @ x))
        for r in [r for r in rows if r["material"] == held]:
            pred.append(c * r["pz"] * r["contrast"])
            true.append(r["y_angle"])
    pred, true = np.array(pred), np.array(true)
    r2 = 1 - float(((pred - true) ** 2).sum()) / float(((true - true.mean()) ** 2).sum())
    mae = float(np.abs(pred - true).mean())
    # final coefficient on ALL dev rows
    xall = np.array([r["pz"] * r["contrast"] for r in rows])
    yall = np.array([r["y_angle"] for r in rows])
    c_all = float((xall @ yall) / (xall @ xall))
    print(f"clean LOSO R2 = {r2:.4f}  MAE = {mae:.3f}  c = {c_all:.5f}")
    freeze = {"law": "angle_deg = c * Pz(delta) * mean_gb_disorientation_deg", "c_frozen": c_all,
              "dev_loso_r2": r2, "dev_loso_mae": mae, "n_dev_rows": len(rows),
              "note": "refit on contamination-free rerun scan; arithmetic re-evaluation of test rows",
              "incident": "first scan corrupted by concurrent-instance file race; quarantined + rerun"}
    Path("_audit/spacing_law_freeze.json").write_text(json.dumps(freeze, indent=2))

    # arithmetic re-evaluation of test rows
    test = json.loads((OUT / "spacing_law_test.json").read_text())
    summary = {}
    for name, r in test.items():
        if "rows" not in r:
            continue
        yt = np.array([w["angle_true"] for w in r["rows"]])
        pl = np.array([c_all * w["pz"] * w["contrast"] for w in r["rows"]])
        pn = np.array([w["pred_naive"] for w in r["rows"]])
        summary[name] = {"mae_law": float(np.abs(pl - yt).mean()), "mae_naive": float(np.abs(pn - yt).mean()),
                         "beats_naive": bool(np.abs(pl - yt).mean() < np.abs(pn - yt).mean()),
                         "corr_law": float(np.corrcoef(pl, yt)[0, 1]) if len(yt) > 2 else None,
                         "mean_true": float(yt.mean()), "mean_pred": float(pl.mean()),
                         "n_windows": len(yt)}
        r["rows_refitted"] = [{**w, "pred_law_refit": float(c_all * w["pz"] * w["contrast"])} for w in r["rows"]]
    test["refit_summary"] = summary
    test["refit_c"] = c_all
    (OUT / "spacing_law_test.json").write_text(json.dumps(test, indent=2, allow_nan=True))
    beat = sum(1 for s in summary.values() if s["beats_naive"])
    print(f"test re-evaluation: beats_naive {beat}/{len(summary)}")
    for name, s in summary.items():
        print(f"  {name}: law {s['mae_law']:.3f} vs naive {s['mae_naive']:.3f} corr={s['corr_law']}")


if __name__ == "__main__":
    main()
