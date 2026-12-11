"""ExpL step 2 (amendment 7B): the LightGBM v1 (ShellCert) per-voxel selection re-scored under the voxel tolerance
endpoint, next to SA-CRC on the neural reconstruction -- a same-endpoint comparison.  Scoring only: nothing is
selected, fitted or re-thresholded here.

LightGBM v1 certificates (frozen in _audit/shell_model_freeze.json): CRC tau = 0.5 and split-conformal
qhat = 0.4319, both certifying ShellCert's own transport winner (cand1) where P(correct) is high enough.  Rows:
data/processed/shell_test_rows/<window>.npz (expB_shell_test).  Its predicted grain is mapped to the reference
label exactly as in expB (track_sections on the measured sections, endpoint_reference_map), and the tolerance-aware
error is the amendment-6 definition applied to that grain: strictly wrong AND the grain occupies neither the voxel
nor any of its 26 neighbours in the reference labels.
Consistency gates (the comparison is not reported if they fail): the split-conformal per-window coverage / singleton
reproduce results/expB/shell_test_blind.json and the CRC per-specimen coverage / singleton reproduce
results/expB/cert_construction_comparison.json; SA-CRC's strictly calibrated sets reproduce results/expK/voxel_blind.json.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import sa_cert as sa
import shell_model as sm
import symm_shell_3d as s3d
from expB_shell_dataset import crop, endpoint_reference_map
from expB_shell_test import specimen_registry
from exp4_hybrid_indep import window_grid
from expG_core import _win, window_context
from expK_voxel_eval import error, envelopes, load

ALPHA, NEIGH = 0.10, ((0, 0), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def tolerant_error(rw, keep, z, y, x, pred_ref, strict):
    """Tolerance-aware error (26 neighbours, the measured slices at the gap ends are the truth) for rows of one window."""
    sec = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)
    out = np.zeros(len(z), bool)
    gap = np.searchsorted(sec, z, side="right") - 1                 # rows with window slice z belong to the gap below section gap
    for g in np.unique(gap):
        lo, hi = int(sec[g]), int(sec[g + 1])
        idx = np.flatnonzero(gap == g)
        P = np.zeros((hi - lo - 1,) + rw.shape[1:], np.int64)
        d = z[idx] - lo - 1
        P[d, y[idx], x[idx]] = pred_ref[idx]
        near = np.zeros(P.shape, bool)
        for dz in (-1, 0, 1):
            src = rw[lo + 1 + dz:hi + dz]                              # slice below / same / above (measured at the gap ends)
            ny, nx = P.shape[1:]
            for dy, dx in NEIGH:
                yd, ys = _win(ny, dy)
                xd, xs = _win(nx, dx)
                near[:, yd, xd] |= src[:, ys, xs] == P[:, yd, xd]
        own = (P > 0) & (P == rw[lo + 1:hi])
        tol = strict[idx] & ~(own | near)[d, y[idx], x[idx]]
        out[idx] = tol
    return out


def main():
    freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text(encoding="utf-8"))
    model = Path(freeze["model_file"])
    assert hashlib.sha256(model.read_bytes()).hexdigest() == freeze["model_sha256"], "frozen LightGBM model hash mismatch"
    import lightgbm as lgb
    booster = lgb.Booster(model_file=str(model))
    stored_split = json.loads(Path("results/expB/shell_test_blind.json").read_text(encoding="utf-8"))
    stored_crc = json.loads(Path("results/expB/cert_construction_comparison.json").read_text(encoding="utf-8"))
    stored_sa = json.loads(Path("results/expK/voxel_blind.json").read_text(encoding="utf-8"))
    reg = specimen_registry()
    rows_out = {}
    for name in ("BeladiFerrite", "AA6014_IA_interior", "AA6014_NoIA", "SmallIN100", "Al1050", "Ti64BisQue"):
        q, valid, ref_lab = reg[name]["loader"]()
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
            with np.load(Path("data/processed/shell_test_rows") / f"{key}.npz") as z:
                rows = {k: z[k] for k in z.files}
            x = np.stack([rows[f].astype(np.float32) for f in freeze["features"]], axis=1)
            p = sm.apply_temperature(booster.predict(x), freeze["temperature"])
            qw, vw, rw, keep, measured, _ = window_context(q, valid, ref_lab, tuple(origin))
            tracks = s3d.track_sections(measured, vw[keep])                # exactly the call of expB_shell_dataset.extract_window
            ref_map = endpoint_reference_map(tracks, rw, keep)
            z_, y_, x_ = (rows[k].astype(int) for k in ("z", "y", "x"))
            pred_ref = np.array([ref_map.get(int(g), 0) for g in rows["cand1"]], np.int64)
            assert len(z_) == len(p) and np.all(rows["ref_grain"] == rw[z_, y_, x_]), f"{key}: rows do not address the reference labels"
            strict = rows["correct1"] < 0.5
            assert np.array_equal(pred_ref != rows["ref_grain"], strict), f"{key}: cand1 correctness does not reproduce"
            tol = tolerant_error(rw, keep, z_, y_, x_, pred_ref, strict)
            r = {"material": name, "n": int(len(p)), "err_strict": float(strict.mean()), "err_tol": float(tol.mean())}
            for cname, tau in (("crc", freeze["tau_crc"]), ("split", 1.0 - freeze["qhat_split_conformal"])):
                c = p >= tau
                r[f"lg_{cname}_singleton"] = float(c.mean())
                r[f"lg_{cname}_strict_risk"] = float((c & strict).mean())
                r[f"lg_{cname}_tol_risk"] = float((c & tol).mean())
            rows_out[key] = r
    # SA-CRC on the neural reconstruction: the frozen configuration re-derived (no selection), scored under both endpoints
    dev, hcp, blind = load("dev"), load("hcp"), load("blind")
    for name in sorted({w["material"] for w in blind.values()}):
        keys = [k for k in blind if blind[k]["material"] == name]
        hexa = str(blind[keys[0]].get("crystal", "cubic")) == "hexagonal"
        cal = hcp if hexa else dev
        d_test = float(np.mean([float(blind[k]["density"]) for k in keys]))
        envs = {ep: envelopes(cal, ep, hexa) for ep in ("strict", "tol3")}
        for k in keys:
            w = blind[k]
            s, n = 1.0 - w["vox_p_chosen"], len(w["vox_p_chosen"])
            r = rows_out[k]
            assert r["n"] == n, f"{k}: voxel counts differ between the LightGBM rows and the SA-CRC dump ({r['n']} vs {n})"
            e_strict, e_tol = error(w, "strict"), error(w, "tol3")
            r["net_err_strict"], r["net_err_tol"] = float(e_strict.mean()), float(e_tol.mean())
            if not hexa:
                assert abs(float(e_strict.mean()) - r["err_strict"]) < 0.03, f"{k}: strict error of cand1 ({r['err_strict']:.4f}) and of the gated network ({e_strict.mean():.4f}) differ too much"
            for cal_ep in ("strict", "tol3"):
                for arm, key_ in (("V0", "G"), ("W", "G_w")):
                    env = envs[cal_ep]
                    ratio = float(np.sqrt(max(d_test / env["d_ref"], 1.0)))
                    tau = sa.sa_threshold(s, env[key_], ALPHA, ratio)
                    c = (s <= tau) if tau >= 0 else np.zeros(n, bool)
                    r[f"sa_{arm}_cal{cal_ep}_singleton"] = float(c.mean())
                    r[f"sa_{arm}_cal{cal_ep}_strict_risk"] = float((c & e_strict).mean())
                    r[f"sa_{arm}_cal{cal_ep}_tol_risk"] = float((c & e_tol).mean())
    # consistency gates
    d_split = max(abs(1 - r["lg_split_strict_risk"] - stored_split[r["material"]]["per_window"][k]["coverage"]) for k, r in rows_out.items())
    d_split_s = max(abs(r["lg_split_singleton"] - stored_split[r["material"]]["per_window"][k]["singleton_frac"]) for k, r in rows_out.items())
    d_sa = max(abs(r["sa_V0_calstrict_singleton"] - stored_sa[k]["V0_strict_10_singleton"]) for k, r in rows_out.items())
    mats = sorted({r["material"] for r in rows_out.values()})
    # the stored CRC comparison file reports the unweighted mean over a specimen's windows (checked: exact to 1e-7)
    crc_cov = {m: float(np.mean([1 - r["lg_crc_strict_risk"] for r in rows_out.values() if r["material"] == m])) for m in mats}
    crc_sing = {m: float(np.mean([r["lg_crc_singleton"] for r in rows_out.values() if r["material"] == m])) for m in mats}
    d_crc = max(max(abs(crc_cov[m] - stored_crc[m]["crc_coverage"]) for m in mats), max(abs(crc_sing[m] - stored_crc[m]["crc_singleton"]) for m in mats))
    print(f"consistency gates: LightGBM split per-window coverage {d_split:.2e} / singleton {d_split_s:.2e} vs results/expB/shell_test_blind.json | "
          f"LightGBM CRC per-specimen coverage/singleton {d_crc:.2e} vs results/expB/cert_construction_comparison.json | SA-CRC strict V0 singleton {d_sa:.2e} vs results/expK/voxel_blind.json")
    assert max(d_split, d_split_s, d_crc, d_sa) < 1e-6, "consistency gate failed: the comparison is not reported"
    print(f"window count {len(rows_out)}")
    print("\nper specimen, alpha = 0.10 (n-weighted).  cov = 1 - risk.  'strict' / 'tol' = the endpoint the certified set is scored with")
    print(f"   {'specimen':20s} | {'LightGBM v1 CRC tau=0.5':>44s} | {'SA-CRC tol-calibrated V0':>44s} | {'SA-CRC strict-calibrated V0':>44s} | {'SA-CRC tol-calibrated W':>44s}")
    print(f"   {'':20s} | {'singleton  strict cov  tol cov':>44s} | {'singleton  strict cov  tol cov':>44s} | {'singleton  strict cov  tol cov':>44s} | {'singleton  strict cov  tol cov':>44s}")
    table = {}
    for m in mats:
        rs = [r for r in rows_out.values() if r["material"] == m]
        avg = lambda f: float(np.average([r[f] for r in rs], weights=[r["n"] for r in rs]))
        cells = []
        for pre in ("lg_crc", "sa_V0_caltol3", "sa_V0_calstrict", "sa_W_caltol3"):
            cells.append(f"{avg(pre + '_singleton'):9.4f}  {1 - avg(pre + '_strict_risk'):9.4f}  {1 - avg(pre + '_tol_risk'):9.4f}")
            table.setdefault(m, {})[pre] = {"singleton": avg(pre + "_singleton"), "strict_cov": 1 - avg(pre + "_strict_risk"), "tol_cov": 1 - avg(pre + "_tol_risk")}
        print(f"   {m:20s} | " + " | ".join(cells) + f"   (voxel error strict {avg('err_strict'):.4f} tol {avg('err_tol'):.4f})")
    for m in mats:
        rs = [r for r in rows_out.values() if r["material"] == m]
        avg = lambda f: float(np.average([r[f] for r in rs], weights=[r["n"] for r in rs]))
        table[m]["lg_split"] = {"singleton": avg("lg_split_singleton"), "strict_cov": 1 - avg("lg_split_strict_risk"), "tol_cov": 1 - avg("lg_split_tol_risk")}
    print("   LightGBM v1 split-conformal: " + " | ".join(f"{m[:10]} {table[m]['lg_split']['singleton']:.3f} / {table[m]['lg_split']['strict_cov']:.4f} / {table[m]['lg_split']['tol_cov']:.4f}" for m in mats))
    print("\n   voxel error of the two reconstructions (strict / tolerance-aware): " + " | ".join(
        f"{m[:10]} LightGBM's cand1 {np.average([r['err_strict'] for r in rows_out.values() if r['material'] == m], weights=[r['n'] for r in rows_out.values() if r['material'] == m]):.4f} / "
        f"{np.average([r['err_tol'] for r in rows_out.values() if r['material'] == m], weights=[r['n'] for r in rows_out.values() if r['material'] == m]):.4f}; gated network "
        f"{np.average([r['net_err_strict'] for r in rows_out.values() if r['material'] == m], weights=[r['n'] for r in rows_out.values() if r['material'] == m]):.4f} / "
        f"{np.average([r['net_err_tol'] for r in rows_out.values() if r['material'] == m], weights=[r['n'] for r in rows_out.values() if r['material'] == m]):.4f}" for m in mats))
    print("\nwindows violating alpha = 0.10 (of all windows):")
    for label, pre in (("LightGBM v1 CRC", "lg_crc"), ("LightGBM v1 split", "lg_split"), ("SA-CRC tol-calibrated V0", "sa_V0_caltol3"), ("SA-CRC strict-calibrated V0", "sa_V0_calstrict"),
                       ("SA-CRC tol-calibrated W", "sa_W_caltol3")):
        vs, vt = np.array([r[pre + "_strict_risk"] for r in rows_out.values()]), np.array([r[pre + "_tol_risk"] for r in rows_out.values()])
        print(f"   {label:28s} strict endpoint {int((vs > ALPHA).sum()):2d}/{len(vs)} (worst {vs.max():.4f}) | tolerance endpoint {int((vt > ALPHA).sum()):2d}/{len(vt)} (worst {vt.max():.4f})")
    print("\nsame endpoint, singleton difference SA-CRC (tolerance-calibrated V0) minus LightGBM v1 CRC, per specimen: "
          + " | ".join(f"{m[:10]} {100 * (table[m]['sa_V0_caltol3']['singleton'] - table[m]['lg_crc']['singleton']):+.1f} pts" for m in mats))
    json.dump({"rows": rows_out, "table": table}, open("results/expL/lgbm_same_endpoint.json", "w"), indent=1)


if __name__ == "__main__":
    main()
