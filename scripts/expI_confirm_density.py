"""ExpI step 3: the single (second-look) evaluation of the pre-specified density-conditioned boundary envelope
on the confirmation windows (amendment 3 in _audit/expH_amendment.md, written before this ran).

Arms, all with the FROZEN pre-registered cubic calibration (_audit/expG_sa_freeze.json); nothing is re-fitted:
  V0        plain pre-registered boundary envelope (must reproduce results/expH/confirm.json)
  V2-0.5    adopted:  x max(D_lo / D_test, 1)^0.5,  D_lo = lowest calibration-window density (13 dev windows)
  V2-1.0    sensitivity (identical to V2-0.5 on every dev fold)
  V1-0.5    sensitivity: x max(D_ref / D_test, 1)^0.5,  D_ref = mean calibration-window density
  W0 / W2   the post-hoc window-level pair envelope, without / with the V2-0.5 scaling
  V3        dev-rejected (9/13 violations in nested LOSO); printed for description only, not an arm
Also checks that V2-0.5 leaves the 24 blind windows' pre-registered boundary-stratum results unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import sa_cert as sa
from expG_certify import load_window
from expI_bnd_density import ALPHAS, DEV, run, v3_envelope

SPECIMENS = ["BeladiFerrite", "AA6014_IA_interior", "AA6014_NoIA", "SmallIN100", "Al1050", "Ti64BisQue"]


def main():
    prereg = json.loads(Path("_audit/expG_sa_freeze.json").read_text())
    amd = json.loads(Path("_audit/expH_sa_freeze.json").read_text())
    first = json.loads(Path("results/expH/confirm.json").read_text())
    dev_keys = json.loads((DEV / "summary.json").read_text())
    dev = {k: load_window(DEV, k) for k in dev_keys}
    d_lo, d_ref = float(min(float(w["density"]) for w in dev.values())), prereg["ref_density"]
    G_B, W_B = np.array(prereg["pair_G"]["B"]), np.array(amd["groups"]["cubic"]["window_pair_G"]["B"])   # cubic group only (the
    # top-level amd["window_pair_G"] still holds the mixed cubic+HCP curves that evaluation correction (ii) replaced)

    cdir = Path("results/expH/confirm")
    wins = {p.stem: load_window(cdir, p.stem) for p in sorted(cdir.glob("*.npz"))}
    d_test = float(np.mean([float(w["density"]) for w in wins.values()]))
    s2h, s2, s1h, s1 = (sa.range_scale(d_test, d_lo, 0.5), sa.range_scale(d_test, d_lo, 1.0),
                        sa.range_scale(d_test, d_ref, 0.5), sa.range_scale(d_test, d_ref, 1.0))
    print(f"confirmation windows: {len(wins)}  D_test {d_test:.4f}  D_lo {d_lo:.4f}  D_ref {d_ref:.4f}  "
          f"scale V2-0.5 {s2h:.2f}  V2-1.0 {s2:.2f}  V1-0.5 {s1h:.2f}  V1-1.0 {s1:.2f}")
    out = {"D_test": d_test, "D_lo": d_lo, "D_ref": d_ref, "arms": {}}
    repro_prereg, repro_window = 0.0, 0.0
    for alpha in ALPHAS:
        tag = f"{int(round(alpha * 100)):02d}"
        print(f"\n alpha = {alpha}")
        for name, G, sc in (("V0 pre-registered", G_B, 1.0), ("V2-0.5 adopted", G_B, s2h),
                            ("V2-1.0 sensitivity", G_B, s2), ("V1-0.5 sensitivity", G_B, s1h),
                            ("V1-1.0 sensitivity", G_B, s1),
                            ("W0 window-level (1b)", W_B, 1.0), ("W2-0.5 window-level", W_B, s2h)):
            rows = run(wins, G, alpha, sc)
            for r in rows.values():
                j = int(np.argmin(np.abs(sa.GRID - r["tau"]))) if r["tau"] >= 0 else -1
                r["env_unscaled"] = float(G[j]) if r["tau"] >= 0 else float("nan")
                r["env_scaled_unclipped"] = r["env_unscaled"] * sc if r["tau"] >= 0 else float("nan")
            out["arms"][f"{name}|{alpha}"] = rows
            v = np.array([r["risk"] for r in rows.values()])
            print(f"  {name:24s} violating {int((v > alpha).sum())}/{len(v)}  worst {v.max():.4f}  |  "
                  + "  ".join(f"risk {r['risk']:.4f} cert {r['cert']:.3f} err|cert {r['cond_err']:.3f} tau {r['tau']:.3f} G {r['env_unscaled']:.2f} G*s {r['env_scaled_unclipped']:.2f}" for r in rows.values()))
            if name == "V0 pre-registered":
                repro_prereg = max(repro_prereg, max(abs(r["risk"] - first[k]["prereg"][f"sa{tag}_risk_B"]) for k, r in rows.items()))
            if name == "W0 window-level (1b)":
                repro_window = max(repro_window, max(abs(r["risk"] - first[k]["amended"][f"pw{tag}_risk_B"]) for k, r in rows.items()))
    print(f"\n reproduction of the first evaluation: pre-registered arm max diff {repro_prereg:.2e}, window-level arm max diff {repro_window:.2e}")
    assert repro_prereg < 1e-12 and repro_window < 1e-12, "the unscaled arms must reproduce results/expH/confirm.json"

    # V3 (dev-rejected): what the dev-fitted density relation would have predicted
    G3, b = v3_envelope(dev, d_test)
    out["v3_descriptive"] = {"slope": b}
    print(f"\n V3 (REJECTED on dev nested LOSO; descriptive only): slope fitted on the 13 dev windows = {b:+.3f}")
    for alpha in ALPHAS:
        rows = run(wins, G3, alpha)
        out["v3_descriptive"][str(alpha)] = rows
        v = np.array([r["risk"] for r in rows.values()])
        print(f"  a={alpha:.2f} violating {int((v > alpha).sum())}/{len(v)} worst {v.max():.4f} | "
              + "  ".join(f"risk {r['risk']:.4f} cert {r['cert']:.3f} err|cert {r['cond_err']:.3f} G {r['env']:.2f}" for r in rows.values()))

    # consistency: V2-0.5 must not change the 24 blind windows' pre-registered / amendment-1a boundary results
    print("\n consistency check on the 24 blind windows (V2-0.5 vs stored rows):")
    bdir, hdir = Path("results/expG/blind"), Path("results/expG/ti64_cal")
    pre_rows = json.loads(Path("results/expG/blind_sa_cert.json").read_text())["rows"]
    amd_rows = json.loads(Path("results/expH/blind_amendment.json").read_text())["rows"]
    hex_g = amd["groups"]["hexagonal"]
    d_lo_hex = min(float(load_window(hdir, k)["density"]) for k in json.loads((hdir / "summary.json").read_text()))
    out["blind_check"] = {}
    for m in SPECIMENS:
        keys = [p.stem for p in sorted(bdir.glob(f"{m}_w*.npz"))]
        test = {k: load_window(bdir, k) for k in keys}
        G, lo = (np.array(hex_g["pair_G"]["B"]), d_lo_hex) if m == "Ti64BisQue" else (G_B, d_lo)
        d_t = float(np.mean([float(w["density"]) for w in test.values()]))
        sc = sa.range_scale(d_t, lo, 0.5)
        stored = amd_rows if m == "Ti64BisQue" else pre_rows
        diff = 0.0
        for alpha in ALPHAS:
            tag = f"{int(round(alpha * 100)):02d}"
            rows = run(test, G, alpha, sc)
            diff = max(diff, max(max(abs(r["risk"] - stored[k][f"sa{tag}_risk_B"]), abs(r["cert"] - stored[k][f"sa{tag}_cert_B"])) for k, r in rows.items()))
        v = np.array([r["risk"] for r in rows.values()])
        print(f"  {m:>20s}  D_test {d_t:.4f}  D_lo {lo:.4f}  scale {sc:.2f}  max|V2-0.5 - stored| {diff:.2e}")
        out["blind_check"][m] = {"D_test": d_t, "D_lo": lo, "scale": sc, "max_abs_diff": diff}
    json.dump(out, open("results/expI/confirm_density.json", "w"), indent=1)


if __name__ == "__main__":
    main()
