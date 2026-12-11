"""Gate A confirmatory scan: frozen spacing law vs naive law on test specimens.

One-shot: uses c frozen in _audit/spacing_law_freeze.json.  For every valid
64^3 window of every test specimen (rate 4): measure 2D-only Pz/contrast/d_eq
and the true bounded_flow hidden angular error, then compare prediction MAE of
  law   : angle = c * Pz * contrast
  naive : angle = specimen-mean-scaled Delta/d_eq baseline (rate/d_eq x contrast)
No coefficients are fit here.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from expA_spacing_law import scan_window
from exp4_hybrid_indep import load_volume, window_grid
from expB_shell_test import specimen_registry, crop  # reuse loaders

OUT = Path("results/expA")
RATE4 = (4,)


def main():
    freeze = json.loads(Path("_audit/spacing_law_freeze.json").read_text())
    c = freeze["c_frozen"]
    report = {}
    for name, spec in specimen_registry().items():
        print(f"[gateA-test] {name}", flush=True)
        try:
            q, valid, ref_lab = spec["loader"]()
        except Exception as exc:
            report[name] = {"error": str(exc)}
            continue
        rows = []
        try:
            origins = window_grid(valid.shape)
        except ValueError as exc:
            report[name] = {"error": str(exc)}
            continue
        for origin in origins:
            if crop(valid, origin).mean() < 0.8:
                continue
            try:
                res = scan_window(q, valid, ref_lab, name, origin, rates=RATE4)
            except Exception as exc:
                print(f"  window {origin} failed: {exc}", flush=True)
                continue
            entry = res["4"]
            f, t = entry["features"], entry["target"]
            if not np.isfinite(t["mean_angle"]):
                continue
            pred_law = c * f["pz_mean"] * f["gb_contrast"]
            pred_naive = (4.0 / f["d_eq"]) * f["gb_contrast"] if np.isfinite(f["d_eq"]) else np.nan
            rows.append({"window": f"w{origin[0]}_{origin[1]}_{origin[2]}",
                         "pz": f["pz_mean"], "contrast": f["gb_contrast"], "d_eq": f["d_eq"],
                         "angle_true": t["mean_angle"], "pred_law": pred_law, "pred_naive": pred_naive})
        if rows:
            yt = np.array([r["angle_true"] for r in rows])
            pl = np.array([r["pred_law"] for r in rows])
            pn = np.array([r["pred_naive"] for r in rows])
            report[name] = {
                "n_windows": len(rows),
                "mae_law": float(np.abs(pl - yt).mean()),
                "mae_naive": float(np.abs(pn - yt).mean()),
                "beats_naive": bool(np.abs(pl - yt).mean() < np.abs(pn - yt).mean()),
                "mean_angle_true": float(yt.mean()),
                "mean_pred_law": float(pl.mean()),
                "mean_pred_naive": float(pn.mean()),
                "corr_law": float(np.corrcoef(pl, yt)[0, 1]) if len(rows) > 2 else None,
                "rows": rows,
            }
            print(f"  mae_law={report[name]['mae_law']:.3f} mae_naive={report[name]['mae_naive']:.3f} "
                  f"beats={report[name]['beats_naive']}", flush=True)
            (OUT / "spacing_law_test.json").write_text(json.dumps(report, indent=2, allow_nan=True))
        else:
            report[name] = {"error": "no valid windows"}
    (OUT / "spacing_law_test.json").write_text(json.dumps(report, indent=2, allow_nan=True))
    beat = sum(1 for r in report.values() if r.get("beats_naive"))
    total = sum(1 for r in report.values() if "beats_naive" in r)
    print(f"[gateA-test] beats_naive {beat}/{total}", flush=True)


if __name__ == "__main__":
    main()
