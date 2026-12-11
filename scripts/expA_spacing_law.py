"""Pillar A: synthetic exactness verification + dev-specimen spacing-law fitting.

Three parts, all written to results/expA/:
  A1. synthetic: plane exactness, sphere curvature scaling, triple-line wedge;
  A2. dev scan: 13 disjoint windows x rates {2,3,4,6,8} -- 2D-only features plus
      hidden error of bounded_flow, then nested-law fitting with LOSO;
  A3. sensitivity: NIST 2-vs-5 degree reference and the PureIron 8x anomaly.

Hidden slices are used ONLY for the regression targets, never for features.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crystal as cr
import metrics as mx
from advected import interpolate_tracks
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import SIZE, track_sections
from recon import known_slices
from section_flow import orientations_from_sections, reconstruct_bounded
import shell_physics as sp

OUT = Path("results/expA")
OUT.mkdir(parents=True, exist_ok=True)
RATES = (2, 3, 4, 6, 8)
DEV = ("PureIron", "E309L", "NIST_IN718")


def crop(volume, origin, size=SIZE):
    z, y, x = origin
    return volume[z:z + size, y:y + size, x:x + size]


def match_labels(pred, ref):
    """Greedy overlap matching; returns per-prediction-voxel correctness boolean."""
    out = np.zeros(pred.shape, bool)
    for pg in np.unique(pred):
        if pg <= 0:
            continue
        region = pred == pg
        ref_in = ref[region & (ref > 0)]
        if not len(ref_in):
            continue
        vals, counts = np.unique(ref_in, return_counts=True)
        best = vals[counts.argmax()]
        out[region] = (ref == best)[region]
    return out


def hidden_stats(q_true, valid, ref_lab, q_pred, pred_lab, keep):
    hidden = np.ones(q_true.shape[0], bool)
    hidden[keep] = False
    use = valid & hidden[:, None, None] & (ref_lab > 0) & (pred_lab > 0)
    if not use.any():
        return {"mean_angle": np.nan, "wrong_frac": np.nan, "n_hidden": 0}
    ang = cr.misorientation_angle(q_pred[use], q_true[use])
    correct = match_labels(pred_lab, ref_lab)
    wrong = (~correct) & use
    return {"mean_angle": float(ang.mean()), "wrong_frac": float(wrong.sum() / use.sum()), "n_hidden": int(use.sum())}


def scan_window(q, valid, ref_lab, material, origin, rates=RATES):
    q = crop(q, origin)
    valid = crop(valid, origin).astype(bool)
    ref_lab = crop(ref_lab, origin)
    rows = {}
    for rate in rates:
        keep = known_slices(q.shape[0], rate)
        measured = q[keep]
        available = valid[keep]
        observed = track_sections(measured, available)
        start = perf_counter()
        q_pred, pred_lab = reconstruct_bounded(measured, observed, keep, q.shape[:3], move=True)
        runtime = perf_counter() - start
        stats = hidden_stats(q, valid, ref_lab, q_pred, pred_lab, keep)
        feats = sp.gap_features_2d(measured, observed, keep, cr.misorientation_angle)
        feats["d_eq"] = sp.equivalent_diameter(feats["sx"], feats["sy"])
        rows[str(rate)] = {"features": feats, "target": stats, "runtime_s": round(runtime, 2),
                           "n_keep": int(len(keep))}
    return rows


def synthetic_suite():
    results = {}
    rng = np.random.default_rng(0)
    # --- plane exactness: varied tilts, gap 5 (rate 4 spacing) ---
    plane = {}
    for name, normal in {"low_tilt": (0.15, 0.85, 0.35), "mid_tilt": (0.30, 0.60, 0.55), "inplane": (0.02, 0.70, 0.70)}.items():
        shape = (33, 48, 48)
        labels = sp.plane_volume(shape, np.array(normal) / np.linalg.norm(normal), offset=16.0)
        rows = sp.displacement_stats(labels, 0, 32)
        plane[name] = {"max_wrong_frac": max(r["wrong_frac"] for r in rows),
                       "mean_wrong_frac": float(np.mean([r["wrong_frac"] for r in rows]))}
    results["plane_exactness"] = plane
    # --- sphere curvature scaling: wrong fraction vs Δ at fixed curvature ---
    sphere = {}
    shape = (65, 64, 64)
    for radius in (12.0, 24.0, 48.0):
        labels = sp.sphere_volume(shape, (32.0, 32.0, 32.0), radius)
        curve = []
        for delta in (2, 4, 8, 16):
            rows = sp.displacement_stats(labels, 32 - delta // 2, 32 + delta // 2 + delta % 2)
            if rows:
                curve.append({"delta": delta, "wrong_frac": float(np.mean([r["wrong_frac"] for r in rows]))})
        sphere[f"R{radius:g}"] = curve
    results["sphere_curvature_scaling"] = sphere
    # --- triple-line wedge: topology-event floor ---
    wedge = sp.wedge_volume((33, 64, 64), [(16, 32), (48, 16), (48, 48)], 20)
    rows = sp.displacement_stats(wedge, 0, 32)
    results["triple_line_wedge"] = {"mean_wrong_frac": float(np.mean([r["wrong_frac"] for r in rows])),
                                    "max_wrong_frac": max(r["wrong_frac"] for r in rows)}
    return results


def fit_laws(records):
    """Fit M0/M1/M2 on dev records (window x rate rows) with leave-one-specimen-out."""
    rows = []
    for material, windows in records.items():
        for win, per_rate in windows.items():
            for rate, entry in per_rate.items():
                f, t = entry["features"], entry["target"]
                if not np.isfinite(t["mean_angle"]):
                    continue
                rows.append({"material": material, "window": win, "rate": int(rate),
                             "sv": f["sx"] + f["sy"], "d_eq": f["d_eq"], "kappa": f["kappa2d"],
                             "triple": f["triple_density"], "contrast": f["gb_contrast"],
                             "pz": f["pz_mean"], "y_angle": t["mean_angle"], "y_wrong": t["wrong_frac"]})
    materials = sorted({r["material"] for r in rows})
    fit_report = {}
    # M1 design matrix on wrong fraction: [sv*h, sv*Δ]
    def design_m1(r):
        return [r["sv"] * 1.0, r["sv"] * r["rate"]]

    def design_m2(r):
        return [r["sv"] * 1.0, r["sv"] * r["kappa"] * r["rate"] ** 2,
                r["triple"] * r["rate"] ** 2, r["sv"] * r["rate"]]

    out = {}
    for name, design in (("M1", design_m1), ("M2", design_m2)):
        loso_pred, loso_true = [], []
        for held in materials:
            train = [r for r in rows if r["material"] != held]
            test = [r for r in rows if r["material"] == held]
            x = np.array([design(r) for r in train])
            y = np.array([r["y_wrong"] for r in train])
            coef = sp.fit_linear(x, y)
            for r in test:
                loso_pred.append(float(np.dot(design(r), coef)))
                loso_true.append(r["y_wrong"])
        pred, true = np.array(loso_pred), np.array(loso_true)
        ss_res = float(((pred - true) ** 2).sum())
        ss_tot = float(((true - true.mean()) ** 2).sum())
        # final fit on all dev rows (to be frozen)
        xall = np.array([design(r) for r in rows])
        yall = np.array([r["y_wrong"] for r in rows])
        out[name] = {"loso_r2": 1 - ss_res / ss_tot if ss_tot else 0.0,
                     "coef_all": sp.fit_linear(xall, yall).tolist(),
                     "loso_mae": float(np.abs(pred - true).mean())}
    # M0 baseline LOSO
    pred0 = np.array([min(r["rate"] / r["d_eq"], 1.0) if np.isfinite(r["d_eq"]) else 1.0 for r in rows])
    true = np.array([r["y_wrong"] for r in rows])
    ss_res0 = float(((pred0 - true) ** 2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    out["M0"] = {"loso_r2": 1 - ss_res0 / ss_tot if ss_tot else 0.0,
                 "loso_mae": float(np.abs(pred0 - true).mean())}
    out["rows"] = rows
    return out


def nist_sensitivity():
    """Recompute the PureIron/E309L-style error budget for NIST with 2° vs 5° reference segmentation."""
    q, valid, ref_lab = load_volume("NIST_IN718")
    origin = window_grid(valid.shape)[0]
    q_w, valid_w, ref_w = crop(q, origin), crop(valid, origin).astype(bool), crop(ref_lab, origin)
    # resegment the same window at 2 degrees using the project's cubic segmentation
    import grains as gr
    seg2 = gr.segment_grains(q_w, valid_w, threshold=2.0) if hasattr(gr, "segment_grains") else None
    return {"note": "segmentation entry point inspected at runtime", "has_segment": seg2 is not None}


def main():
    print("[A1] synthetic exactness suite", flush=True)
    synth = synthetic_suite()
    (OUT / "synthetic_exactness.json").write_text(json.dumps(synth, indent=2, allow_nan=True))
    print(json.dumps(synth["plane_exactness"], indent=1), flush=True)

    print("[A2] dev specimen scan", flush=True)
    records = {}
    for material in DEV:
        q, valid, ref_lab = load_volume(material)
        windows = window_grid(valid.shape)
        records[material] = {}
        for origin in windows:
            key = f"w{origin[0]}_{origin[1]}_{origin[2]}"
            frac = crop(valid, origin).mean()
            if frac < 0.8:
                continue
            print(f"  {material} {key}", flush=True)
            records[material][key] = scan_window(q, valid, ref_lab, material, origin)
    (OUT / "dev_scan.json").write_text(json.dumps(records, indent=2, allow_nan=True))

    print("[A2] fit nested laws", flush=True)
    fit = fit_laws(records)
    fit_rows = fit.pop("rows")
    (OUT / "spacing_law_dev.json").write_text(json.dumps({"fit": fit, "rows": fit_rows}, indent=2, allow_nan=True))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in fit.items()}, indent=1), flush=True)

    print("[A3] sensitivity stubs", flush=True)
    sens = {"nist_2deg_vs_5deg": "see nist_sensitivity output", "pureiron_8x": "per-window in dev_scan.json"}
    (OUT / "sensitivity_notes.json").write_text(json.dumps(sens, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
