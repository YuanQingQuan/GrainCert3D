"""ShellCert lightweight probability model: LightGBM on hidden-free shell features.

The model predicts P(top-1 transport candidate is correct) per hidden voxel.
That single calibrated scalar is simultaneously
  * the conformity score for conformal risk control (pillar B2), and
  * the decision statistic for point-prediction swaps (pillar B1).

No absolute orientation ever enters the inputs, so the trained model is
invariant to crystal point group operations and global specimen rotation by
construction (all crystallographic content enters through symmetry-reduced
misorientation only).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES = ("cost1", "margin12", "rel_margin", "rawdist1", "depth_t", "edge_dist", "gap",
            "n_candidates", "support", "miso12", "persistent1", "flow_mag")

DATASET = Path("data/processed/shell_dataset")


def load_rows(keys=None):
    """Load dataset rows as {key: dict of arrays}."""
    meta = json.loads((DATASET / "meta.json").read_text())
    out = {}
    for key in meta:
        if keys is not None and key not in keys:
            continue
        with np.load(DATASET / f"{key}.npz") as z:
            out[key] = {name: z[name] for name in z.files}
        out[key]["material"] = meta[key]["material"]
    return out


def design_matrix(rows):
    return np.stack([rows[name].astype(np.float32) for name in FEATURES], axis=1)


def train_lgbm(x, y, seed=20261203, num_leaves=63, lr=0.08, n_estimators=400):
    import lightgbm as lgb
    model = lgb.LGBMClassifier(n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=lr,
                               subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1,
                               min_child_samples=200)
    model.fit(x, y)
    return model


def loso_eval(rows_by_key, seed=20261203):
    """Leave-one-specimen-out evaluation inside the dev set.

    Returns per-held-out-specimen metrics and out-of-fold probabilities for
    every row (needed downstream for conformal calibration without leakage).
    """
    materials = sorted({v["material"] for v in rows_by_key.values()})
    report = {}
    oof = {}
    for held in materials:
        xtr, ytr = [], []
        for key, rows in rows_by_key.items():
            if rows["material"] == held or not len(rows["correct1"]):
                continue
            xtr.append(design_matrix(rows))
            ytr.append(rows["correct1"])
        x_train = np.concatenate(xtr)
        y_train = np.concatenate(ytr)
        model = train_lgbm(x_train, y_train, seed=seed)
        probs_all = []
        for key, rows in rows_by_key.items():
            if rows["material"] != held or not len(rows["correct1"]):
                continue
            x = design_matrix(rows)
            p = model.predict_proba(x)[:, 1]
            probs_all.append(p)
            oof[key] = p
        p = np.concatenate(probs_all)
        y = np.concatenate([rows["correct1"] for k, rows in rows_by_key.items()
                            if rows["material"] == held and len(rows["correct1"])])
        report[held] = binary_metrics(y, p)
        report[held]["n_rows"] = int(len(y))
    return report, oof


def binary_metrics(y, p):
    from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
    out = {"auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
           "brier": float(brier_score_loss(y, p)),
           "logloss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))),
           "base_rate": float(np.mean(y))}
    # shell-ambiguity ranking quality: top-decile confidence capture of correct voxels
    order = np.argsort(-p)
    n10 = max(1, len(y) // 10)
    out["precision_at_10pct"] = float(y[order[:n10]].mean())
    out["error_capture_bottom10pct"] = float(1 - y[order[-n10:]].mean())
    return out


def fit_temperature(p, y, grid=None):
    """Simple temperature scaling on logit(p); returns T minimising log-loss."""
    if grid is None:
        grid = np.geomspace(0.3, 3.0, 28)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    best_t, best_loss = 1.0, np.inf
    for t in grid:
        q = 1 / (1 + np.exp(-logit / t))
        loss = -np.mean(y * np.log(np.clip(q, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-7, 1)))
        if loss < best_loss:
            best_loss, best_t = loss, float(t)
    return best_t


def apply_temperature(p, t):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-logit / t))
