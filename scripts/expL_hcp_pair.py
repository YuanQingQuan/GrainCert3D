"""ExpL step 9 (HCP, diagnostic): does the sectioning fix also help the boundary-pair layer?

expL_hcp_fix.py showed that a 2 deg grain sectioning removes most of the HCP voxel error.  The boundary-pair
certificate (the project's headline positive result, amendment 5) was calibrated on the FROZEN hexagonal pipeline;
this script re-evaluates it on the hex5 / hex2 reconstructions of the HCP calibration windows and the blind Ti64
window, using the same arms, the same endpoint definitions and the same single-specimen window-level envelope.
Scoring only; the blind window has been used before, so this is a diagnostic, not a one-shot evaluation.
Checks: for hex5 the tolerance-endpoint rows must reproduce results/expJ/frozen_eval_tol.json for the Ti64 window.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import expJ_bnd_eval as be
from expG_certify import load_window
from expG_core import boundary_tolerance_error, window_context
from expJ_bnd_dump import jobs_blind, jobs_hcp
from hexagonal import HEX_SYM_QUATS


def add_tolerance(w: dict, key: str) -> dict:
    """pair_err_tol is computed by expJ_bnd_dump.save(); the expL_hcp_fix dumps do not carry it. Recompute it here
    from the stored pair fields and the window's orientation / validity volumes (amendment-5 definition)."""
    if "pair_err_tol" in w:
        return w
    jobs = {**{k: v for k, v in jobs_hcp()}, **{k: v for k, v in dict(jobs_blind()).items()}}
    q, valid, ref_lab, crystal, material, origin = jobs[key]
    qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, HEX_SYM_QUATS)
    b = w["pair_bnd"].astype(bool)
    idx = np.flatnonzero(b)
    err = np.zeros(len(b), np.int8)
    err[idx] = boundary_tolerance_error(w["pair_zu"][idx].astype(int), w["pair_yu"][idx].astype(int), w["pair_xu"][idx].astype(int),
                                       w["pair_ax"][idx].astype(int), w["pair_m_recon"][idx], qw, vw, lambda a, b_: __import__("hexagonal").disorientation(a, b_))
    w["pair_err_tol"] = err
    return w


def run(variant: str, endpoint: str) -> dict:
    be.ENDPOINT = endpoint
    root = Path("results/expL/hcp_fix") / variant
    cal = {p.stem: add_tolerance(load_window(root / "cal", p.stem), p.stem) for p in sorted((root / "cal").glob("*.npz"))}
    blind = {p.stem: add_tolerance(load_window(root / "blind", p.stem), p.stem) for p in sorted((root / "blind").glob("*.npz"))}
    feat_c = {k: be.features(w) for k, w in cal.items()}
    feat_b = {k: be.features(w) for k, w in blind.items()}
    G = be.calibrate_bnd(cal, feat_c, single_specimen=True)
    return {"cal": be.evaluate_bnd(cal, feat_c, G), "blind": be.evaluate_bnd(blind, feat_b, G), "n_cal": len(cal)}


def main():
    out = {}
    for variant in ("hex5", "hex2"):
        for ep in ("tol", "strict"):
            out[f"{variant}/{ep}"] = run(variant, ep)
            r = next(iter(out[f"{variant}/{ep}"]["blind"].values()))
            print(f"{variant} endpoint={ep:6s} blind: n_B {r['n_B']} | " + " ".join(
                f"{arm}{tag}: risk {r[f'{arm}{tag}_risk']:.4f} cert {r[f'{arm}{tag}_cert']:.3f} cond {r[f'{arm}{tag}_cond']:.3f} ok {r[f'{arm}{tag}_ok']:.3f}"
                for arm in ("S0",) for tag in ("10", "05")), flush=True)
    # check hex5 / tol against the stored frozen evaluation of the Ti64 window
    stored = json.loads(Path("results/expJ/frozen_eval_tol.json").read_text(encoding="utf-8"))["blind"]
    k = next(k for k in stored if "Ti64" in k)
    r = out["hex5/tol"]["blind"][k]
    d = max(abs(r[f"S0{tag}_{f}"] - stored[k][f"S0{tag}_{f}"]) for tag in ("10", "05") for f in ("risk", "cert", "ok"))
    print(f"check (hex5, tolerance endpoint, {k}) vs results/expJ/frozen_eval_tol.json: max abs diff {d:.2e}")
    assert d < 1e-9, "hex5 does not reproduce the frozen boundary-layer evaluation"
    print("\nboundary-pair certificate on the HCP windows (single-specimen window-level envelope, calibration = 5 HCP windows)")
    print(f"   {'variant/endpoint':18s} {'arm':6s} {'alpha':5s} | {'calib: viol/worst/cert/err|cert/ok':44s} | blind Ti64: risk / cert / err|cert / ok")
    for key, res in out.items():
        for arm in ("S0", "S_any", "S_both"):
            for tag in ("10", "05"):
                cal_v = np.array([x[f"{arm}{tag}_risk"] for x in res["cal"].values()])
                cal_c = np.mean([x[f"{arm}{tag}_cert"] for x in res["cal"].values()])
                cal_cond = np.nanmean([x[f"{arm}{tag}_cond"] for x in res["cal"].values()])
                cal_ok = np.mean([x[f"{arm}{tag}_ok"] for x in res["cal"].values()])
                b = next(iter(res["blind"].values()))
                print(f"   {key:18s} {arm:6s} 0.{tag}  | {int((cal_v > int(tag) / 100).sum())}/{len(cal_v)} worst {cal_v.max():.4f} cert {cal_c:.3f} cond {cal_cond:.3f} ok {cal_ok:.3f}"
                      f"      | {b[f'{arm}{tag}_risk']:.4f} / {b[f'{arm}{tag}_cert']:.3f} / {b[f'{arm}{tag}_cond']:.3f} / {b[f'{arm}{tag}_ok']:.3f}")
    json.dump(out, open("results/expL/hcp_pair_layers.json", "w"), indent=1)


if __name__ == "__main__":
    main()
