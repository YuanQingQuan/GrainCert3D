import json

d2 = json.load(open("results/exp2/certificate_results.json", encoding="utf-8"))
print("--- exp2 real")
for mat, v in d2["real"].items():
    g = v["grains"]
    print(mat, g)
    for u in ("x", "y", "z"):
        r = v["directions"][u]
        print(f"  {u}: S={r['sv']:.4f} slope_ratio={r['slope_ratio']:.3f} "
              f"L_eff={r['l_eff_integral']:.1f} Lambda={r['l_eff_over_sv_inv']:.3f} "
              f"Dmax={r['dmax']:.0f} capacity={r['cluster_capacity']:.2f} "
              f"band_violation={r['band_violation']:.4f}")

d3 = json.load(open("results/exp3/extrapolation_grid.json", encoding="utf-8"))
print("--- exp3 a,b,N,tol,agreement", d3["a"], d3["b"], d3["N"], d3["tol"], d3["agreement"])
real = [r for r in d3["rows"] if r["realisable"]]
feas = [r for r in d3["rows"] if r["predicted"] == "feasible"]
print("realisable", len(real), "predicted feasible", len(feas))
print("d*/d_pred on feasible", sorted(round(r["d_star"] / r["d_pred"], 2) for r in feas))

fit = json.load(open("results/exp3/directional_identity_fit.json", encoding="utf-8"))
print("--- fit", {k: fit[k] for k in ("a", "b", "r2", "rel_sd", "rel_absmax", "n_cases", "b_pure", "b_pure_sd")})

d5 = json.load(open("results/exp5/two_d_to_three_d.json", encoding="utf-8"))
print("--- exp5")
for m, v in d5.items():
    b = v["best"]
    print(m, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in b.items()
              if k not in ("boundary", "grains")}, "bIoU", round(b["boundary"]["f1"], 3))

d8 = json.load(open("results/exp8/scale_resources.json", encoding="utf-8"))
print("--- exp8")
for k, v in d8.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
