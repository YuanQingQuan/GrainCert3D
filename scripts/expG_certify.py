"""ExpG step 9: SA-CRC calibration + evaluation (one code path for the dev nested re-check and the blind test).

calibrate(windows)  -- everything that is learned, from labelled windows only:
    pair envelopes G_B, G_I  (error score 1 - p_agree; strata predicted-boundary / interior)
    voxel envelope           (error score 1 - p_chosen, frozen gated rule)
    c   : missed-boundary share per unit measured boundary-pair density (self-calibrated interval)
    dB  : conformal inflation of the boundary-pair interval
    ref_density : mean measured boundary-pair density of the calibration windows
evaluate(windows)   -- per window, using ONLY its unlabelled scores and measured-section statistics:
    frozen expF baselines (re-scored, not re-tuned), SA-CRC pair / voxel certificates at alpha = 0.10, 0.05,
    SA voxel with linear (conservative) density scaling, self-calibrated gradient interval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import sa_cert as sa

ALPHAS = (0.10, 0.05)
ALPHA_INT = 0.10
FROZEN = json.loads(Path("_audit/expF_freeze.json").read_text())


def load_window(folder: Path, key: str) -> dict:
    with np.load(folder / f"{key}.npz", allow_pickle=True) as z:
        d = {name: z[name] for name in z.files}
    d["material"] = str(d["material"])
    return d


def _quantile(x: np.ndarray, level: float) -> float:
    s = np.sort(np.asarray(x, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 0.0
    rank = min(int(np.ceil((n + 1) * level)), n)
    return float(s[rank - 1])


def _crystal(w: dict) -> str:
    return str(w.get("crystal", "cubic"))


def _risk_envelopes(wins: dict[str, dict], units: str) -> dict:
    """Pair / voxel risk envelopes and reference density of a set of windows.

    units = "specimen": one tail curve per material, envelope = worst specimen + between-specimen disagreement
    units = "window"  : one tail curve per window   (used when a crystal group holds a single specimen)
    """
    if units == "specimen":
        keys = sorted({w["material"] for w in wins.values()})

        def members(k):
            return [w for w in wins.values() if w["material"] == k]
    else:
        keys = sorted(wins)

        def members(k):
            return [wins[k]]
    out = {"units": units, "n_units": len(keys), "pair_G": {}}
    for st, is_b in (("B", True), ("I", False)):
        tails = [sa.lower_tail(np.concatenate([1.0 - w["pair_p_agree"][w["pair_bnd"] == is_b] for w in members(k)]),
                               np.concatenate([w["pair_err"][w["pair_bnd"] == is_b] for w in members(k)])) for k in keys]
        out["pair_G"][st] = sa.envelope(tails, n_min=200).tolist()
    out["vox_G"] = sa.envelope([sa.lower_tail(np.concatenate([1.0 - w["vox_p_chosen"] for w in members(k)]),
                                              np.concatenate([w["vox_wrong"] for w in members(k)])) for k in keys],
                               n_min=2000).tolist()
    # post-hoc sensitivity only (amendments 1b / 1b'): envelopes whose units are windows, computed inside the same subset
    out["window_pair_G"] = {st: sa.envelope([sa.lower_tail(1.0 - w["pair_p_agree"][w["pair_bnd"] == is_b], w["pair_err"][w["pair_bnd"] == is_b])
                                                   for w in wins.values()], n_min=200).tolist() for st, is_b in (("B", True), ("I", False))}
    out["window_vox_G"] = sa.envelope([sa.lower_tail(1.0 - w["vox_p_chosen"], w["vox_wrong"]) for w in wins.values()], n_min=2000).tolist()
    out["ref_density"] = float(np.mean([float(w["density"]) for w in wins.values()]))
    out["d_lo"] = float(min(float(w["density"]) for w in wins.values()))     # lower end of the calibration density range
    return out


def calibrate(wins: dict[str, dict], by_crystal: bool = False) -> dict:
    calib = _risk_envelopes(wins, "specimen")
    calib.update({"materials": sorted({w["material"] for w in wins.values()}), "alpha": list(ALPHAS), "alpha_int": ALPHA_INT})
    num = sum(float((w["pair_m_true"][~w["pair_bnd"]] > 5).sum()) for w in wins.values())
    den = sum(float(w["density"]) * int((~w["pair_bnd"]).sum()) for w in wins.values())
    calib["c"] = num / max(den, 1.0)
    conf = []
    for m in calib["materials"]:
        ws = [w for w in wins.values() if w["material"] == m]
        y = np.concatenate([w["pair_m_true"][w["pair_bnd"]] for w in ws])
        lo = np.concatenate([w["pair_m_lo"][w["pair_bnd"]] for w in ws])
        hi = np.concatenate([w["pair_m_hi"][w["pair_bnd"]] for w in ws])
        conf.append(np.maximum(np.maximum(lo - y, y - hi), 0.0))
    calib["dB"] = max(_quantile(x, 1 - ALPHA_INT) for x in conf)
    # crystal-point-group envelopes (Mondrian by a label-free, always known attribute)
    calib["groups"] = {}
    crystals = sorted({_crystal(w) for w in wins.values()})
    if by_crystal and len(crystals) > 1:
        for c in crystals:
            sub = {k: w for k, w in wins.items() if _crystal(w) == c}
            if len(sub) == len(wins):
                continue
            single = len({w["material"] for w in sub.values()}) < 2
            calib["groups"][c] = _risk_envelopes(sub, "window" if single else "specimen")
    return calib


def adaptive_q(m_same: np.ndarray, m_bnd: np.ndarray, density: float, c: float, level: float) -> float:
    r = float(np.clip(c * density, 0.0, 1.0))
    grid = np.arange(0.0, 62.95, 0.05)
    fs = np.searchsorted(np.sort(m_same), grid, side="right") / max(len(m_same), 1)
    fb = np.searchsorted(np.sort(m_bnd), grid, side="right") / max(len(m_bnd), 1)
    ok = np.nonzero((1 - r) * fs + r * fb >= level)[0]
    return float(grid[ok[0]]) if len(ok) else 62.95


def evaluate(wins: dict[str, dict], calib: dict) -> dict[str, dict]:
    group = calib.get("groups", {}).get(_crystal(next(iter(wins.values()))))
    G_B, G_I = (np.array((group or calib)["pair_G"][s]) for s in ("B", "I"))
    G_vox = np.array((group or calib)["vox_G"])
    W_B = np.array((group or calib).get("window_pair_G", (group or calib)["pair_G"])["B"])
    G_vox_w = np.array((group or calib).get("window_vox_G", (group or calib)["vox_G"]))
    ref_density = (group or calib)["ref_density"]
    d_test = float(np.mean([float(w["density"]) for w in wins.values()]))
    ratio = max(d_test / ref_density, 1.0)
    # amendment 3 (post-hoc): boundary envelope inflated linearly below the calibration density range (default
    # gamma = 1, the dev-selected exponent); NaN for frozen calibration files that predate the rule (no "d_lo")
    d_lo = (group or calib).get("d_lo", float("nan"))
    scale_B = sa.range_scale(d_test, d_lo)
    fz = FROZEN
    rows = {}
    for key, w in wins.items():
        b = w["pair_bnd"]
        err = w["pair_err"].astype(bool)
        s_B, s_I = 1.0 - w["pair_p_agree"][b], 1.0 - w["pair_p_agree"][~b]
        e_B, e_I = err[b], err[~b]
        s_vox, e_vox = 1.0 - w["vox_p_chosen"], w["vox_wrong"].astype(bool)
        spur = w["pair_spur"]
        r = {"density": float(w["density"]), "density_ratio": ratio, "envelope_group": (group or {}).get("units", "specimen-all"),
             "n_B": int(b.sum()), "n_I": int((~b).sum()),
             "n_vox": int(len(s_vox)), "spur_n": int(spur.sum()), "bnd_err_rate": float(e_B.mean()), "int_err_rate": float(e_I.mean()),
             "vox_err_rate": float(e_vox.mean())}

        # ---- frozen expF baselines (thresholds as frozen; certified iff p >= tau)
        for tag, tp in (("10", fz["tau_pair_crc_10"]), ("05", fz["tau_pair_crc_05"])):
            cert = np.where(b, w["pair_p_agree"] >= tp["boundary"], w["pair_p_agree"] >= tp["interior"])
            r[f"base{tag}_risk_B"] = float((cert[b] & e_B).mean())
            r[f"base{tag}_risk_I"] = float((cert[~b] & e_I).mean())
            r[f"base{tag}_cert_B"] = float(cert[b].mean())
            r[f"base{tag}_cert_I"] = float(cert[~b].mean())
            r[f"base{tag}_spur_flag"] = float((~cert[spur]).mean()) if spur.any() else float("nan")
        cv = w["vox_p_chosen"] >= fz["tau_vox_crc"]
        r["base_vox_coverage"] = float(1 - ((cv) & e_vox).mean())
        r["base_vox_singleton"] = float(cv.mean())
        r["base_vox_tau"] = fz["tau_vox_crc"]
        raw_cov = (w["pair_m_true"] >= w["pair_m_lo"] - 1e-6) & (w["pair_m_true"] <= w["pair_m_hi"] + 1e-6)
        r["base_int_coverage"] = float(raw_cov.mean())
        r["base_int_width"] = float((w["pair_m_hi"] - w["pair_m_lo"]).mean())

        # ---- SA-CRC
        for alpha in ALPHAS:
            tag = f"{int(round(alpha * 100)):02d}"
            tau_B = sa.sa_threshold(s_B, G_B, alpha)
            tau_I = sa.sa_threshold(s_I, G_I, alpha, ratio)
            cB, cI = s_B <= tau_B, s_I <= tau_I
            cert = np.zeros(len(b), bool)
            cert[b], cert[~b] = cB, cI
            r[f"sa{tag}_tau_B"], r[f"sa{tag}_tau_I"] = tau_B, tau_I
            r[f"sa{tag}_risk_B"] = float((cB & e_B).mean()) if tau_B >= 0 else 0.0
            r[f"sa{tag}_risk_I"] = float((cI & e_I).mean()) if tau_I >= 0 else 0.0
            r[f"sa{tag}_cert_B"] = float(cB.mean()) if tau_B >= 0 else 0.0
            r[f"sa{tag}_cert_I"] = float(cI.mean()) if tau_I >= 0 else 0.0
            r[f"sa{tag}_spur_flag"] = float((~cert[spur]).mean()) if spur.any() else float("nan")
            # post-hoc sensitivity only: window-level pair envelope in the boundary stratum
            tau_Bw = sa.sa_threshold(s_B, W_B, alpha)
            cBw = s_B <= tau_Bw
            r[f"pw{tag}_risk_B"] = float((cBw & e_B).mean()) if tau_Bw >= 0 else 0.0
            r[f"pw{tag}_cert_B"] = float(cBw.mean()) if tau_Bw >= 0 else 0.0
            # post-hoc only (amendment 3): boundary envelope scaled below the calibration density range
            if np.isfinite(d_lo):
                tau_Bd = sa.sa_threshold(s_B, G_B, alpha, scale_B)
                cBd = s_B <= tau_Bd
                r[f"pd{tag}_risk_B"] = float((cBd & e_B).mean()) if tau_Bd >= 0 else 0.0
                r[f"pd{tag}_cert_B"] = float(cBd.mean()) if tau_Bd >= 0 else 0.0
            else:
                r[f"pd{tag}_risk_B"] = r[f"pd{tag}_cert_B"] = float("nan")
            # post-hoc sensitivity only (amendment 1b'): window-level voxel envelope
            tau_w = sa.sa_threshold(s_vox, G_vox_w, alpha, float(np.sqrt(ratio)))
            cw = (s_vox <= tau_w) if tau_w >= 0 else np.zeros(len(s_vox), bool)
            r[f"wv{tag}_coverage"] = float(1 - ((cw) & e_vox).mean())
            r[f"wv{tag}_singleton"] = float(cw.mean())
            for name, sc in (("sqrt", float(np.sqrt(ratio))), ("lin", ratio)):
                tau_v = sa.sa_threshold(s_vox, G_vox, alpha, sc)
                c = (s_vox <= tau_v) if tau_v >= 0 else np.zeros(len(s_vox), bool)
                r[f"sa{tag}_{name}_tau"] = tau_v
                r[f"sa{tag}_{name}_coverage"] = float(1 - ((c) & e_vox).mean())
                r[f"sa{tag}_{name}_singleton"] = float(c.mean())

        # ---- self-calibrated gradient interval
        q = adaptive_q(w["m_same"], w["m_bnd"], float(w["density"]), calib["c"], 1 - ALPHA_INT)
        L = np.where(b, np.maximum(w["pair_m_lo"] - calib["dB"], 0.0), 0.0)
        U = np.where(b, w["pair_m_hi"] + calib["dB"], q)
        y = w["pair_m_true"]
        cov = (y >= L - 1e-6) & (y <= U + 1e-6)
        r["int_q"] = q
        r["int_coverage"] = float(cov.mean())
        r["int_coverage_I"] = float(cov[~b].mean())
        r["int_coverage_B"] = float(cov[b].mean()) if b.any() else float("nan")
        r["int_width"] = float((U - L).mean())
        r["int_width_I"] = float((U - L)[~b].mean())
        rows[key] = r
    return rows


def summarize(rows: dict[str, dict], wins: dict[str, dict]) -> list[str]:
    mats = sorted({w["material"] for w in wins.values()})
    out = []
    n = len(rows)

    def cnt(field, limit, below=False):
        v = np.array([r[field] for r in rows.values()])
        return int((v < limit).sum()) if below else int((v > limit).sum())

    out.append(f"windows={n}  specimens={len(mats)}")
    out.append("  validity: number of windows violating the target (lower is better)")
    out.append(f"    {'arm':34s} " + " ".join(f"{m[:11]:>12s}" for m in mats) + f" {'ALL':>12s}")
    for label, fld, lim, below in (
        ("pair B  pooled expF  a=.10", "base10_risk_B", 0.10, False), ("pair I  pooled expF  a=.10", "base10_risk_I", 0.10, False),
        ("pair B  SA-CRC       a=.10", "sa10_risk_B", 0.10, False), ("pair I  SA-CRC       a=.10", "sa10_risk_I", 0.10, False),
        ("pair B  pooled expF  a=.05", "base05_risk_B", 0.05, False), ("pair I  pooled expF  a=.05", "base05_risk_I", 0.05, False),
        ("pair B  SA-CRC       a=.05", "sa05_risk_B", 0.05, False), ("pair I  SA-CRC       a=.05", "sa05_risk_I", 0.05, False),
        ("voxel   pooled expF  cov>=.90", "base_vox_coverage", 0.90, True), ("voxel   SA sqrt     cov>=.90", "sa10_sqrt_coverage", 0.90, True),
        ("voxel   SA linear   cov>=.90", "sa10_lin_coverage", 0.90, True),
        ("voxel   SA sqrt     cov>=.95", "sa05_sqrt_coverage", 0.95, True),
        ("interval expF raw   cov>=.90", "base_int_coverage", 0.90, True), ("interval self-cal  cov>=.90", "int_coverage", 0.90, True),
    ):
        cells = []
        for m in mats + ["ALL"]:
            rs = [r for k, r in rows.items() if m == "ALL" or wins[k]["material"] == m]
            v = np.array([r[fld] for r in rs])
            bad = int((v < lim).sum()) if below else int((v > lim).sum())
            worst = float(v.min()) if below else float(v.max())
            cells.append(f"{bad:3d}/{len(rs):<3d} {worst:6.3f}")
        out.append(f"    {label:34s} " + " ".join(f"{c:>12s}" for c in cells[:len(mats)]) + f" {cells[-1]:>12s}")
    out.append("  efficiency / value:  mean over windows of the specimen")
    for label, fld in (
        ("pair cert I  expF a=.10", "base10_cert_I"), ("pair cert I  SA   a=.10", "sa10_cert_I"), ("pair cert B  SA   a=.10", "sa10_cert_B"),
        ("spurious flagged expF a=.10", "base10_spur_flag"), ("spurious flagged SA   a=.10", "sa10_spur_flag"),
        ("spurious flagged expF a=.05", "base05_spur_flag"), ("spurious flagged SA   a=.05", "sa05_spur_flag"),
        ("voxel singleton expF", "base_vox_singleton"), ("voxel singleton SA a=.10", "sa10_sqrt_singleton"), ("voxel singleton SA a=.05", "sa05_sqrt_singleton"),
        ("interval width expF", "base_int_width"), ("interval width self-cal", "int_width"),
    ):
        cells = []
        for m in mats:
            rs = [r for k, r in rows.items() if wins[k]["material"] == m]
            wsum = np.average([r[fld] for r in rs])
            cells.append(f"{wsum:12.3f}")
        out.append(f"    {label:34s} " + " ".join(cells))
    out.append("    density ratio (test / calibration):  " + " ".join(f"{rows[next(k for k in rows if wins[k]['material'] == m)]['density_ratio']:12.2f}" for m in mats))
    return out
