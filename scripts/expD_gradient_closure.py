"""expD closure: orientation-gradient (KAM-style) downstream validation of certificates.

Question: does the conformal certificate protect orientation-gradient analysis?
For each blind-test window, rebuild the certified reconstruction orientation field
(qg[cand1] per hidden voxel), compute in-plane neighbor misorientation fields for
truth and reconstruction on the same hidden-voxel population, and measure:
  - zone agreement: mean |G_recon - G_truth| in certified vs uncertified zones
  - spurious gradient spikes (recon high, truth low): fraction flagged by certificate
  - naive vs certified-population mean-gradient fidelity
Uses only frozen artifacts (rows + frozen model) and source volumes; no refitting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lightgbm as lgb

import crystal as cr
import shell_model as sm
import shell_features as sf
from observed import track_sections
from recon import known_slices
from expB_shell_test import specimen_registry
from expB_shell_dataset import crop

ROWS = Path("data/processed/shell_test_rows")
OUT = Path("results/expD")
OUT.mkdir(parents=True, exist_ok=True)
RATE = 4
SPIKE_HI = 10.0   # degrees: recon gradient this large
SPIKE_LO = 5.0    # degrees: truth gradient below this = spurious spike


def parse_origin(key):
    part = key.split("_w")[-1]
    z, y, x = part.split("_")
    return (int(z), int(y), int(x))


def specimen_of(key, reg):
    for name in reg:
        if key.startswith(name + "_w"):
            return name
    return None


def neighbor_pairs(idx_map):
    pairs = []
    for (z, y, x), i in idx_map.items():
        for dy, dx in ((0, 1), (1, 0)):
            j = idx_map.get((z, y + dy, x + dx))
            if j is not None:
                pairs.append((i, j))
    return np.array(pairs, dtype=np.int64)


def gradient_field(miso_vals, pairs, n):
    acc = np.zeros(n, np.float64)
    cnt = np.zeros(n, np.float64)
    np.add.at(acc, pairs[:, 0], miso_vals)
    np.add.at(acc, pairs[:, 1], miso_vals)
    np.add.at(cnt, pairs[:, 0], 1)
    np.add.at(cnt, pairs[:, 1], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def main():
    freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text())
    booster = lgb.Booster(model_file=freeze["model_file"])
    reg = specimen_registry()
    cache = {}
    report = {}
    for path in sorted(ROWS.glob("*.npz")):
        key = path.stem
        name = specimen_of(key, reg)
        if name is None:
            continue
        if name not in cache:
            cache[name] = reg[name]["loader"]()
        q, valid, ref_lab = cache[name]
        miso_fn = reg[name]["miso"] or cr.misorientation_angle
        origin = parse_origin(key)
        with np.load(path) as z:
            rows = {k: z[k] for k in z.files}
        if not len(rows["correct1"]):
            continue
        x = np.stack([rows[f].astype(np.float32) for f in freeze["features"]], axis=1)
        p = sm.apply_temperature(booster.predict(x), freeze["temperature"])
        cert = p >= freeze["tau_crc"]

        qw = crop(q, origin)
        vw = crop(valid, origin).astype(bool)
        keep = known_slices(qw.shape[0], RATE)
        measured = qw[keep]
        tracks = track_sections(measured, vw[keep])
        grains = np.unique(np.concatenate([t[t > 0] for t in tracks]))
        qg = sf.candidate_orientations(measured, tracks, grains)

        zs, ys, xs = rows["z"].astype(int), rows["y"].astype(int), rows["x"].astype(int)
        n = len(zs)
        tq = qw[zs, ys, xs]
        cand = rows["cand1"].astype(int)
        ok = np.array([int(c) in qg for c in cand])
        rq = np.zeros((n, 4), np.float32)
        rq[:, 0] = 1
        for g, qq in qg.items():
            sel = cand == g
            rq[sel] = qq

        idx_map = {(int(zs[i]), int(ys[i]), int(xs[i])): i for i in range(n)}
        pairs = neighbor_pairs(idx_map)
        if not len(pairs):
            continue
        mt = miso_fn(tq[pairs[:, 0]], tq[pairs[:, 1]])
        mr = miso_fn(rq[pairs[:, 0]], rq[pairs[:, 1]])
        Gt = gradient_field(mt, pairs, n)
        Gr = gradient_field(mr, pairs, n)
        valid_rows = ok & np.isfinite(Gt) & np.isfinite(Gr)

        gerr = np.abs(Gr - Gt)
        czone = valid_rows & cert
        uzone = valid_rows & ~cert
        spurious = valid_rows & (Gr >= SPIKE_HI) & (Gt < SPIKE_LO)
        missed = valid_rows & (Gt >= SPIKE_HI) & (Gr < SPIKE_LO)
        flagged_sp = float(np.mean(~cert[spurious])) if spurious.any() else None
        flagged_ms = float(np.mean(~cert[missed])) if missed.any() else None
        naive_mean = float(np.nanmean(Gr[valid_rows]))
        truth_mean = float(np.nanmean(Gt[valid_rows]))
        cert_mean_r = float(np.nanmean(Gr[czone])) if czone.any() else None
        cert_mean_t = float(np.nanmean(Gt[czone])) if czone.any() else None
        try:
            from sklearn.metrics import roc_auc_score
            big = (gerr[valid_rows] > 5.0).astype(int)
            if big.sum() and (1 - big).sum():
                auroc = float(roc_auc_score(big, 1 - p[valid_rows]))
            else:
                auroc = None
        except Exception:
            auroc = None
        report[key] = {
            "n_rows": int(valid_rows.sum()),
            "gerr_mean_certified": float(np.nanmean(gerr[czone])) if czone.any() else None,
            "gerr_mean_uncertified": float(np.nanmean(gerr[uzone])) if uzone.any() else None,
            "n_spurious": int(spurious.sum()), "spurious_flagged_frac": flagged_sp,
            "n_missed": int(missed.sum()), "missed_flagged_frac": flagged_ms,
            "grad_mean_truth": truth_mean, "grad_mean_naive_recon": naive_mean,
            "grad_mean_certified_recon": cert_mean_r, "grad_mean_certified_truth": cert_mean_t,
            "grad_inflation_naive": naive_mean / truth_mean if truth_mean else None,
            "auroc_grad_error": auroc,
        }
        print(key, "spurious", int(spurious.sum()), "flagged",
              round(flagged_sp, 3) if flagged_sp is not None else "-", flush=True)

    keys = [k for k, v in report.items() if v.get("spurious_flagged_frac") is not None]
    agg = {
        "per_window": report,
        "summary": {
            "n_windows": len(report),
            "gerr_certified_mean": float(np.mean([v["gerr_mean_certified"] for v in report.values() if v["gerr_mean_certified"] is not None])),
            "gerr_uncertified_mean": float(np.mean([v["gerr_mean_uncertified"] for v in report.values() if v["gerr_mean_uncertified"] is not None])),
            "spurious_flagged_mean": float(np.mean([report[k]["spurious_flagged_frac"] for k in keys])) if keys else None,
            "total_spurious": int(sum(v["n_spurious"] for v in report.values())),
            "grad_inflation_naive_mean": float(np.mean([v["grad_inflation_naive"] for v in report.values() if v["grad_inflation_naive"]])),
            "auroc_grad_mean": float(np.mean([v["auroc_grad_error"] for v in report.values() if v["auroc_grad_error"] is not None])),
        },
        "definitions": {
            "G": "mean in-plane symmetry-reduced misorientation to +x/+y neighbors within hidden-voxel population, degrees",
            "spurious spike": "G_recon>=10deg while G_truth<5deg",
            "flagged": "voxel not in certified set (frozen tau_crc); certificate user would discard it",
        },
    }
    (OUT / "gradient_closure.json").write_text(json.dumps(agg, indent=2))
    print("SUMMARY:", json.dumps(agg["summary"], indent=1))


if __name__ == "__main__":
    main()
