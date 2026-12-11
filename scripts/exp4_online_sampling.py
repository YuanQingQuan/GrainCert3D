"""Compare causal EBSD acquisition with fixed spacing at the same plane count."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from exp4_active_sections import AL, score_field, solve
from exp4_external import load_input
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import SIZE, cr


MATERIALS = ("PureIron", "NIST_IN718", AL)
TOTAL = 13
MIN_GAP, MAX_GAP = 3, 8


def causal_keeps(read, last, total):
    """Measure in increasing depth using contrast from the last measured interval."""
    keep = [0]
    q, mask = read(0)
    contrast_sum = 0.
    covered_depth = 0
    recent_rate = 0.
    rates = []
    for remaining in range(total - 1, 0, -1):
        left = last - keep[-1]
        nominal = left / remaining
        min_step = max(MIN_GAP, left - MAX_GAP * (remaining - 1))
        max_step = min(MAX_GAP, left - MIN_GAP * (remaining - 1))
        if min_step > max_step:
            raise ValueError("Sampling geometry and plane budget are incompatible")
        if not contrast_sum:
            preferred = nominal
        elif not recent_rate:
            preferred = max_step
        else:
            preferred = nominal * np.sqrt(contrast_sum / covered_depth / recent_rate)
        step = min(max(round(preferred), min_step), max_step)
        z = keep[-1] + step
        b, valid = read(z)
        both = mask & valid
        if both.any():
            change = float(cr.misorientation_angle(q[both], b[both]).mean())
            recent_rate = change / step
            contrast_sum += change
            covered_depth += step
        rates.append(recent_rate)
        keep.append(z)
        q, mask = b, valid
    return tuple(keep), rates


def evaluate(q, mask, reference):
    fixed = tuple(np.rint(np.linspace(0, len(q) - 1, TOTAL)).astype(int).tolist())
    adaptive, assessed_rate = causal_keeps(lambda z: (q[z], mask[z]), len(q) - 1, TOTAL)
    fields = {keep: solve(q, mask, keep) for keep in dict.fromkeys((fixed, adaptive))}
    common = mask & (reference > 0)
    hidden = np.ones(mask.shape, dtype=bool)
    for keep, (_, labels) in fields.items():
        common &= labels > 0
        hidden[list(keep)] = False
    metrics = {name: score_field(*fields[keep], q, reference, common, hidden)
               for name, keep in (("uniform", fixed), ("causal", adaptive))}
    return {"uniform_keep": fixed, "causal_keep": adaptive, "last_interval_angle_rate": assessed_rate,
            "common_hidden_voxels": int((common & hidden).sum()), "metrics": metrics}


def rate_diagnostic(q, mask):
    fixed = np.rint(np.linspace(0, len(q) - 1, TOTAL)).astype(int)
    rates = []
    for a, b in zip(fixed[:-1], fixed[1:]):
        shared = mask[a] & mask[b]
        if not shared.any():
            return None
        rates.append(float(cr.misorientation_angle(q[a][shared], q[b][shared]).mean() / (b - a)))
    rates = np.asarray(rates)
    corr = spearmanr(rates[1:], rates[:-1]).statistic if np.ptp(rates) > 0 else np.nan
    running_mean = np.cumsum(rates[:-1]) / np.arange(1, len(rates))
    return {"angle_rates": rates.tolist(), "lag1_spearman": float(corr) if np.isfinite(corr) else None,
            "last_rate_mae": float(np.abs(rates[1:] - rates[:-1]).mean()),
            "running_mean_mae": float(np.abs(rates[1:] - running_mean).mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=MATERIALS, required=True)
    parser.add_argument("--rate-diagnostic", action="store_true")
    args = parser.parse_args()
    material = args.material
    if material == AL:
        q, mask, ref, *_ = load_input(Path("data/processed/AA6014_NoIA_remote.npz"),
                                     Path("_audit/aa6014_noia_external.json"))
    else:
        q, mask, ref = load_volume(material)
    rows = []
    suffix = "_rates" if args.rate_diagnostic else ""
    path = Path(f"results/exp4/online_sections_{material}{suffix}.json")
    for origin in window_grid(mask.shape):
        cube = tuple(slice(i, i + SIZE) for i in origin)
        if mask[cube].mean() >= .8:
            if args.rate_diagnostic:
                row = {"rates": rate_diagnostic(q[cube], mask[cube])}
            else:
                row = evaluate(q[cube], mask[cube], ref[cube])
            rows.append({"origin_zyx": origin, **row})
            path.write_text(json.dumps({"material": material, "planes": TOTAL, "windows": rows}, indent=2,
                                       allow_nan=False), encoding="utf-8")
            if args.rate_diagnostic:
                print(material, origin, row["rates"]["lag1_spearman"] if row["rates"] else None, flush=True)
            else:
                print(material, origin, {k: round(m["hidden_deg"], 3) for k, m in row["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
