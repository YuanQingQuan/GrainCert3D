"""Dev-stage model fitting, honest LOSO evaluation, and artifact freezing.

Produces:
  results/expB/shell_dev_metrics.json -- LOSO metrics, feature importance,
      dev certificate coverage/efficiency at alpha = 0.10;
  data/processed/shell_dataset/frozen_model.txt -- LightGBM trained on ALL dev rows;
  _audit/shell_model_freeze.json -- hash chain: model file, temperature,
      conformal thresholds, feature list, dataset hashes.

After this script runs, NOTHING about the model may be re-tuned.  Test-specimen
evaluation consumes the frozen artifacts exactly once.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conformal_cert as cc
import shell_model as sm
from exp4_external import sha256

OUT = Path("results/expB")
OUT.mkdir(parents=True, exist_ok=True)
ALPHA = 0.10


def main():
    rows_by_key = sm.load_rows()
    print(f"[dev] loaded {len(rows_by_key)} windows", flush=True)

    # ---- honest LOSO skill estimate (reporting only; not used for tuning) ----
    loso, oof = sm.loso_eval(rows_by_key)
    print(json.dumps({m: {k: v for k, v in r.items() if k != "n_rows"} for m, r in loso.items()},
                     indent=1), flush=True)

    # ---- dev certificate behaviour with out-of-fold probabilities ----
    qhat_dev, dev_evals = cc.window_level_calibration(rows_by_key, oof, alpha=ALPHA)
    cov = [e["coverage"] for e in dev_evals.values()]
    sing = [e["singleton_frac"] for e in dev_evals.values()]
    dev_cert = {"alpha": ALPHA, "qhat": qhat_dev,
                "coverage_mean": float(np.mean(cov)), "coverage_min": float(np.min(cov)),
                "singleton_frac_mean": float(np.mean(sing)),
                "per_window": dev_evals}

    # ---- final frozen artifacts: train on ALL dev rows ----
    xall = np.concatenate([sm.design_matrix(r) for r in rows_by_key.values() if len(r["correct1"])])
    yall = np.concatenate([r["correct1"] for r in rows_by_key.values() if len(r["correct1"])])
    model = sm.train_lgbm(xall, yall)
    pall = model.predict_proba(xall)[:, 1]
    temp = sm.fit_temperature(pall, yall)
    pcal = sm.apply_temperature(pall, temp)
    # frozen conformal thresholds (window-level exchangeability across all dev windows)
    qhat_frozen = cc.conformal_threshold(1 - pcal, ALPHA)
    tau_crc = cc.risk_controlled_threshold(pcal, yall, ALPHA)
    model_path = Path("data/processed/shell_dataset/frozen_model.txt")
    model.booster_.save_model(str(model_path))

    freeze = {
        "model_file": str(model_path),
        "model_sha256": sha256(model_path),
        "features": list(sm.FEATURES),
        "temperature": temp,
        "alpha": ALPHA,
        "qhat_split_conformal": qhat_frozen,
        "tau_crc": tau_crc,
        "dataset_sha256": {f.name: sha256(f) for f in sorted(Path("data/processed/shell_dataset").glob("*.npz"))},
        "n_train_rows": int(len(yall)),
        "train_base_rate": float(yall.mean()),
    }
    Path("_audit/shell_model_freeze.json").write_text(json.dumps(freeze, indent=2))

    importance = dict(zip(sm.FEATURES, model.booster_.feature_importance(importance_type="gain").tolist()))
    report = {
        "loso": loso,
        "dev_certificate": dev_cert,
        "temperature": temp,
        "feature_importance_gain": importance,
        "train_rows": int(len(yall)),
    }
    (OUT / "shell_dev_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=True))
    print(f"[dev] frozen. qhat={qhat_frozen:.4f} tau_crc={tau_crc:.4f} T={temp:.3f}", flush=True)
    print(f"[dev] certificate coverage mean={dev_cert['coverage_mean']:.4f} min={dev_cert['coverage_min']:.4f} "
          f"singleton={dev_cert['singleton_frac_mean']:.4f}", flush=True)


if __name__ == "__main__":
    main()
