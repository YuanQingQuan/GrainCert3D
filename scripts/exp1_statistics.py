"""Experiment 1: local-global statistical database for two real 3D datasets.

Computes directional grain-boundary area density, same-grain two-point probability,
grain morphology, caliper support, texture and misorientation descriptors, and
tests the exact small-r identity  -dC2/dr|0 = S_V(u).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stats as st  # noqa: E402
import crystal as cr  # noqa: E402

OUT = Path("results/exp1")
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "PureIron_BCC": dict(vol="data/processed/PureIron_full.npz", seg="data/processed/PureIron_full_seg.npz"),
    "E309L_FCC": dict(vol="data/processed/E309L_full.npz", seg="data/processed/E309L_full_seg.npz"),
}

for name, files in DATASETS.items():
    t0 = time.time()
    v = np.load(files["vol"])
    s = np.load(files["seg"])
    q, mask, phase = v["quat"], v["mask"], v["phase"]
    lab = s["lab"]
    # voxel-unit spacing (dz not published for this dataset)
    sp = np.array([1.0, 1.0, 1.0])
    sv = st.boundary_sv(lab, mask, sp)
    print("=" * 70)
    print(name, "shape", lab.shape, "grains", lab.max(), "valid", mask.mean().round(3))
    print("SV (voxel^-1):", {k: round(float(x), 5) for k, x in sv["SV"].items()})

    c2 = st.c2_all(lab, mask, rmax=90, spacing=sp)
    cal = {d: st.grain_caliper(lab, d) for d in ["x", "y", "z", "xy", "xz", "yz", "xyz"]}
    dmax = {d: float(np.max(cal[d])) for d in cal}

    rows = {}
    for d, res in c2.items():
        r = res["r"]
        c = res["c2"]
        # small-r slope: least squares on first 3 lags
        k = min(3, len(r))
        slope = -np.polyfit(r[:k], c[:k], 1)[0] if k >= 2 else np.nan
        # expected first-order slope from S_V
        sv_d = float(sv["SV"][d])
        # violation of the band 1-C2 <= r*S_V
        band_viol = float(np.max((1.0 - c) - r * sv_d))
        rows[d] = {
            "r": r.tolist(), "c2": c.tolist(), "npairs": res["npairs"].tolist(),
            "sv": sv_d, "slope_small_r": float(slope),
            "slope_over_sv": float(slope / sv_d) if sv_d > 0 else np.nan,
            "band_max_violation": band_viol,
            "c2_beyond_dmax": float(np.max(c[r > dmax[d]])) if np.any(r > dmax[d]) else None,
            "dmax": dmax[d],
        }
        print(f"  {d:4s} SV={sv_d:.5f} slope={slope:.5f} ratio={slope/sv_d:.3f} "
              f"band_viol={band_viol:+.4f} dmax={dmax[d]:.1f} c2@dmax+={rows[d]['c2_beyond_dmax']}")

    # grain morphology and texture
    tab = {"deq": s["deq"], "aspect": s["aspect"]}
    deq = s["deq"]
    morph = {"n_grains": int(lab.max()), "deq_mean": float(deq.mean()), "deq_p50": float(np.median(deq)),
             "deq_p90": float(np.percentile(deq, 90)), "deq_max": float(deq.max()),
             "aspect_p50": float(np.median(s["aspect"])), "aspect_p90": float(np.percentile(s["aspect"], 90)),
             "volume_fraction_valid": float(mask.mean())}
    H = st.odf_histogram(q, mask, bins=18)
    mdf = st.mdf_histogram(q, mask, bins=60)
    np.save(OUT / f"{name}_odf.npy", H)
    np.save(OUT / f"{name}_mdf_hist.npy", mdf["hist"])
    result = {"dataset": name, "shape": list(lab.shape), "grains": morph,
              "sv": {k: float(x) for k, x in sv["SV"].items()},
              "face_counts": sv["face_counts"], "directions": rows,
              "mdf_mean_deg": float(mdf["angle"].mean()), "mdf_p90_deg": float(np.percentile(mdf["angle"], 90)),
              "elapsed_s": time.time() - t0}
    with open(OUT / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print("  grains", morph)
    print("  mdf mean/p90", result["mdf_mean_deg"], result["mdf_p90_deg"], "time", round(time.time() - t0, 1))
