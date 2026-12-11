"""Experiment 2: test the local-global certificates on real BCC/FCC data.

1. Fit one- and two-scale exponential mixtures to measured C2(r).
2. Verify the correlation-budget identity S_V = sum_i w_i/lambda_i.
3. Quantify the slope identity, Markov band and cluster capacity.
4. Synthetic recovery test of the mixture fitter.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import certify as cf  # noqa: E402

OUT = Path("results/exp2")
OUT.mkdir(parents=True, exist_ok=True)

# --- synthetic recovery test -------------------------------------------------
rng = np.random.default_rng(0)
r = np.arange(1, 61, dtype=float)
true = {"w": [0.6, 0.4], "lam": [8.0, 45.0]}
c2_true = sum(w * np.exp(-r / l) for w, l in zip(true["w"], true["lam"]))
fit = cf.fit_exponential_mixture(r, c2_true, n_terms=2, lam_min=1, lam_max=200)
print("synthetic true w/lam", true, "fit", np.round(fit["w"], 3), np.round(fit["lam"], 1),
      "sv_fit", round(fit["sv_fit"], 4), "rmse", round(fit["rmse"], 4))
synth = {"true": true, "fit_w": fit["w"].tolist(), "fit_lam": fit["lam"].tolist(),
         "sv_fit": fit["sv_fit"], "sv_true": float(np.sum(np.array(true["w"]) / np.array(true["lam"]))),
         "rmse": fit["rmse"]}

# --- real data ---------------------------------------------------------------
summary = {}
for name in ["PureIron_BCC", "E309L_FCC"]:
    with open(f"results/exp1/{name}.json", encoding="utf-8") as f:
        d1 = json.load(f)
    rows = {}
    for direction in ["x", "y", "z"]:
        R = d1["directions"][direction]
        r = np.array(R["r"])
        c2 = np.array(R["c2"])
        sv = float(R["sv"])
        dmax = float(R["dmax"])
        fit1 = cf.fit_exponential_mixture(r, c2, n_terms=1, lam_min=1, lam_max=4 * r.max())
        fit2 = cf.fit_exponential_mixture(r, c2, n_terms=2, lam_min=1, lam_max=4 * r.max())
        leff_int = cf.l_eff_integral(r, c2)
        # one-term fit gives the effective single correlation length
        slope_meas = (1.0 - c2[0]) / r[0]
        rep = cf.certificate(sv, c2[0], r[0], c2, r, dmax, leff_int)
        tgt = {"w": fit2["w"].tolist(), "lam": fit2["lam"].tolist()}
        infeas = cf.target_infeasibility(tgt, sv, dmax)
        rows[direction] = {
            "sv": sv, "dmax": dmax, "c2_r1": float(c2[0]), "slope_r1": float(slope_meas),
            "slope_ratio": float(slope_meas / sv),
            "fit1_w": fit1["w"].tolist(), "fit1_lam": fit1["lam"].tolist(),
            "fit1_sv": fit1["sv_fit"], "fit1_rmse": fit1["rmse"],
            "fit2_w": fit2["w"].tolist(), "fit2_lam": fit2["lam"].tolist(),
            "fit2_sv": fit2["sv_fit"], "fit2_rmse": fit2["rmse"],
            "l_eff_integral": leff_int, "l_eff_over_dmax": leff_int / dmax,
            "l_eff_over_sv_inv": leff_int * sv,
            "cluster_capacity": rep.cluster_capacity,
            "sv_identity_error": fit2["sv_fit"] / sv - 1.0,
            "band_violation": rep.band_max_violation,
            "feasible_necessary": infeas,
        }
        print(f"{name} {direction}: SV={sv:.4f} slope1={slope_meas:.4f} ratio={slope_meas/sv:.3f} "
              f"fit1 lam={fit1['lam'][0]:.1f} w={fit1['w'][0]:.3f} sv_err={fit1['sv_fit']/sv-1:+.3f} | "
              f"fit2 w={np.round(fit2['w'],2)} lam={np.round(fit2['lam'],1)} sv_err={fit2['sv_fit']/sv-1:+.3f} "
              f"Leff={leff_int:.1f} Leff/Dmax={leff_int/dmax:.2f} SVLeff={leff_int*sv:.2f}")
    summary[name] = {"directions": rows, "grains": d1["grains"], "shape": d1["shape"]}

with open(OUT / "certificate_results.json", "w", encoding="utf-8") as f:
    json.dump({"synthetic": synth, "real": summary}, f, indent=1)
print("saved", OUT / "certificate_results.json")
