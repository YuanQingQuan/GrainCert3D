"""ONE-SHOT frozen-test evaluation of ShellCert on external specimens.

Confirmatory protocol: consumes _audit/shell_model_freeze.json exactly as frozen,
no threshold or hyperparameter is modified here.  Writes
  results/expB/shell_test_blind.json   -- per-specimen/per-window metrics
  data/processed/shell_test_rows/*.npz -- extracted rows for downstream volume scoring

Specimens: BeladiFerrite, SmallIN100, AA6014_IA_interior, AA6014_NoIA,
Zircaloy4Nb_beta, Ti64BisQue (hexagonal), Al6016-T4 LabDCT, Al1050 LabDCT.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import conformal_cert as cc
import crystal as cr
import shell_model as sm
from exp4_hybrid_indep import load_volume, window_grid
from expB_shell_dataset import extract_window, crop
from hexagonal import disorientation as hex_disorientation

OUT = Path("results/expB")
OUT.mkdir(parents=True, exist_ok=True)
ROWS = Path("data/processed/shell_test_rows")
ROWS.mkdir(parents=True, exist_ok=True)


def load_npz(path):
    with np.load(path) as z:
        return z["quat"], z["mask"], z["lab"]


def load_al1050():
    import h5py
    from exp7_al1050_labdct import from_rodrigues  # reuse validated conversion
    with h5py.File("data/raw/crispy_lab_dct_Al1050.h5", "r") as f:
        dct = f["LabDCT/Data"]
        label = dct["GrainId"][...].astype(np.int32)
        phase = dct["PhaseId"][...]
        mask = (label > 0) & (dct["Mask"][...] > 0) & (phase == 1)
        rod = dct["Rodrigues"][...]
        q = np.zeros((*label.shape, 4), dtype=np.float32)
        q[..., 0] = 1
        q[mask] = from_rodrigues(rod[mask])
    return q, mask, label


def specimen_registry():
    reg = {}

    def simple(name, path=None, material=None, miso=None):
        def loader():
            if material:
                return load_volume(material)
            return load_npz(path)
        reg[name] = {"loader": loader, "miso": miso}

    simple("BeladiFerrite", material="BeladiFerrite")
    simple("SmallIN100", material="SmallIN100")
    simple("AA6014_IA_interior", path="data/processed/AA6014_IA_interior.npz")
    simple("AA6014_NoIA", path="data/processed/AA6014_NoIA_remote.npz")
    simple("Zircaloy4Nb_beta", path="data/processed/Zircaloy4Nb_beta.npz")
    simple("Ti64BisQue", path="data/processed/Ti64BisQue_center64.npz", miso=hex_disorientation)
    simple("Al6016-T4", path="data/processed/Al6016_labdct.npz")
    reg["Al1050"] = {"loader": load_al1050, "miso": None}
    return reg


def evaluate_specimen(name, q, valid, ref_lab, model, freeze, miso=None):
    windows = window_grid(valid.shape)
    per_window = {}
    allp, ally = [], []
    for origin in windows:
        if crop(valid, origin).mean() < 0.8:
            continue
        key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
        rowpath = ROWS / f"{key}.npz"
        if rowpath.exists():
            with np.load(rowpath) as z:
                packed = {k: z[k] for k in z.files}
        else:
            packed, ok, runtime = extract_window(q, valid, ref_lab, origin, miso_fn=miso)
            np.savez_compressed(rowpath, **packed)
        if not len(packed["correct1"]):
            continue
        x = np.stack([packed[f].astype(np.float32) for f in freeze["features"]], axis=1)
        p = model.predict_proba(x)[:, 1]
        p = sm.apply_temperature(p, freeze["temperature"])
        y = packed["correct1"]
        cert = cc.evaluate_certificate(p, y, freeze["qhat_split_conformal"])
        m = sm.binary_metrics(y, p)
        per_window[key] = {**cert, **m, "n_rows": int(len(y))}
        allp.append(p)
        ally.append(y)
    if not allp:
        return {"error": "no valid windows"}, per_window
    p = np.concatenate(allp)
    y = np.concatenate(ally)
    pooled = {**cc.evaluate_certificate(p, y, freeze["qhat_split_conformal"]), **sm.binary_metrics(y, p)}
    pooled["n_windows"] = len(per_window)
    pooled["n_rows"] = int(len(y))
    return pooled, per_window


def main():
    freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text())
    import lightgbm as lgb
    booster = lgb.Booster(model_file=freeze["model_file"])

    class BoosterWrap:
        def predict_proba(self, x):
            p = booster.predict(x)
            return np.stack([1 - p, p], axis=1)

    model = BoosterWrap()
    report = {}
    for name, spec in specimen_registry().items():
        print(f"[blind-test] {name}", flush=True)
        try:
            q, valid, ref_lab = spec["loader"]()
        except Exception as exc:
            report[name] = {"error": f"load failed: {exc}"}
            print(f"  load failed: {exc}", flush=True)
            continue
        try:
            pooled, per_window = evaluate_specimen(name, q, valid, ref_lab, model, freeze, miso=spec["miso"])
        except Exception as exc:
            report[name] = {"error": f"evaluation failed: {exc}"}
            print(f"  evaluation failed: {exc}", flush=True)
            continue
        report[name] = {"pooled": pooled, "per_window": per_window}
        (OUT / "shell_test_blind.json").write_text(json.dumps(report, indent=2, allow_nan=True))
        if "coverage" in pooled:
            print(f"  coverage={pooled['coverage']:.4f} singleton={pooled['singleton_frac']:.4f} "
                  f"auroc={pooled['auroc']:.4f} base={pooled['base_rate']:.4f} nw={pooled['n_windows']}", flush=True)
    (OUT / "shell_test_blind.json").write_text(json.dumps(report, indent=2, allow_nan=True))
    # pooled gate summary
    covs, aurocs, sing = [], [], []
    for name, r in report.items():
        p = r.get("pooled", {})
        if "coverage" in p:
            covs.append(p["coverage"])
            aurocs.append(p["auroc"])
            sing.append(p["singleton_frac"])
    summary = {"n_specimens_scored": len(covs),
               "coverage_mean": float(np.mean(covs)) if covs else None,
               "coverage_min": float(np.min(covs)) if covs else None,
               "singleton_frac_mean": float(np.mean(sing)) if sing else None,
               "auroc_min": float(np.min(aurocs)) if aurocs else None,
               "auroc_mean": float(np.mean(aurocs)) if aurocs else None}
    (OUT / "shell_test_summary.json").write_text(json.dumps(summary, indent=2))
    print("[blind-test] summary:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
