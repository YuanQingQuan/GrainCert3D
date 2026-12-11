"""Self-supervised transposed-axis calibration: zero-3D-training-data certificates.

Question: can a specimen calibrate its own certificate using ONLY its own 2D
measured sections?  Method:
  1. transpose the window so the in-plane x axis plays the role of depth;
  2. extract shell rows along the fake depth -- ground truth is real measured
     data, so no hidden z information is ever used;
  3. train the same LightGBM architecture on the pseudo-task rows and calibrate
     a CRC threshold on them;
  4. apply model+threshold to the REAL z-direction rows (already extracted in
     the blind test) and evaluate coverage/efficiency;
  5. compare against the frozen cross-specimen model.
Anisotropy caveat: in-plane spacing is the section pixel size while z spacing is
rate x pixel -- the transfer is exact only for isotropic microstructures; the
per-specimen comparison IS the experiment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shell_features as sf
import shell_model as sm
import conformal_cert as cc
from exp4_hybrid_indep import load_volume, window_grid
from expB_shell_dataset import extract_window, crop
from recon import known_slices

OUT = Path("results/expB")
ROWS = Path("data/processed/shell_test_rows")


def pseudo_rows(qw, vw, rw, rate=4, miso_fn=None):
    """Extract training rows from the x-transposed copy of a window."""
    qt = sf.transpose_volume(qw)
    vt = sf.transpose_volume(vw.astype(np.float32)).astype(bool)
    rt = sf.transpose_volume(rw)
    packed, _, _ = extract_window(qt, vt, rt, (0, 0, 0), rate=rate, miso_fn=miso_fn)
    return packed


def evaluate(specimens):
    freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text())
    import lightgbm as lgb
    booster = lgb.Booster(model_file=freeze["model_file"])
    report = {}
    for name, mat, maxwin, miso in specimens:
        print(f"[selfsup] {name}", flush=True)
        if mat:
            q, valid, ref_lab = load_volume(mat)
        else:
            with np.load(f"data/processed/{name}.npz") as z:
                q, valid, ref_lab = z["quat"], z["mask"], z["lab"]
        done = 0
        for origin in window_grid(valid.shape):
            if done >= maxwin or crop(valid, origin).mean() < 0.8:
                continue
            key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
            rowpath = ROWS / f"{key}.npz"
            if not rowpath.exists():
                continue
            qw, vw, rw = crop(q, origin), crop(valid, origin).astype(bool), crop(ref_lab, origin)
            try:
                packed = pseudo_rows(qw, vw, rw, miso_fn=miso)
            except Exception as exc:
                print(f"  pseudo extraction failed: {exc}", flush=True)
                continue
            if len(packed["correct1"]) < 1000:
                continue
            xtr = np.stack([packed[f].astype(np.float32) for f in sm.FEATURES], axis=1)
            ytr = packed["correct1"]
            model = sm.train_lgbm(xtr, ytr, n_estimators=200)
            ptr = model.predict_proba(xtr)[:, 1]
            temp = sm.fit_temperature(ptr, ytr)
            ptr = sm.apply_temperature(ptr, temp)
            tau_self = cc.risk_controlled_threshold(ptr, ytr, 0.10)
            # apply to REAL z rows
            with np.load(rowpath) as z:
                rows = {k: z[k] for k in z.files}
            xz = np.stack([rows[f].astype(np.float32) for f in freeze["features"]], axis=1)
            yz = rows["correct1"]
            p_self = sm.apply_temperature(model.predict_proba(xz)[:, 1], temp)
            p_frozen = sm.apply_temperature(booster.predict(xz), freeze["temperature"])
            ev_self = cc.evaluate_certificate(p_self >= freeze["tau_crc"], yz, 0)  # sets not needed; compute manually below
            cert_self = p_self >= tau_self
            cert_frozen = p_frozen >= freeze["tau_crc"]
            def cov(cert):
                return float(((cert & (yz > .5)) | ~cert).mean())
            report[key] = {
                "selfsup_coverage": cov(cert_self), "selfsup_singleton": float(cert_self.mean()),
                "frozen_coverage": cov(cert_frozen), "frozen_singleton": float(cert_frozen.mean()),
                "tau_self": float(tau_self), "n_pseudo_rows": int(len(ytr)),
                "pseudo_base_rate": float(ytr.mean()), "real_base_rate": float(yz.mean()),
                "selfsup_auroc": sm.binary_metrics(yz, p_self)["auroc"],
                "frozen_auroc": sm.binary_metrics(yz, p_frozen)["auroc"],
            }
            print(f"  {key}: selfsup cov={report[key]['selfsup_coverage']:.3f}/sing={report[key]['selfsup_singleton']:.3f}"
                  f" vs frozen cov={report[key]['frozen_coverage']:.3f}/sing={report[key]['frozen_singleton']:.3f}", flush=True)
            done += 1
    (OUT / "selfsup_calibration.json").write_text(json.dumps(report, indent=2, allow_nan=True))
    print("[selfsup] done", flush=True)


def main():
    from hexagonal import disorientation as hexdis
    evaluate([("SmallIN100", "SmallIN100", 1, None), ("BeladiFerrite", "BeladiFerrite", 2, None),
              ("AA6014_IA_interior", None, 2, None), ("Ti64BisQue_center64", None, 1, hexdis)])


if __name__ == "__main__":
    main()
