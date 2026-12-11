"""ExpG step 4 (dev only): a learned LABEL-FREE pair score, and SA-CRC on top of it.

Nested leave-one-specimen-out.  For the held-out specimen:
  * calibration = OOF pairs of the other two specimens (each already predicted by a model that never saw
    its own specimen);
  * the pair score is a LightGBM model of P(pair error > 5 deg) built ONLY from label-free pair features;
    its inputs on the calibration windows are themselves cross-fitted (two window folds), so the risk
    curves used by SA-CRC are not in-sample optimistic;
  * SA-CRC picks the threshold from the held-out specimen's own unlabelled score distribution.

Score convention everywhere in this file: HIGHER = more likely wrong; a pair is certified iff score <= tau.
Compared: frozen score (1 - p_agree)  vs  LightGBM score, each with
  pooled CRC (expF), SA-CRC, SA-CRC + boundary-density rescaling of the interior stratum.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from exp4_hybrid_indep import load_volume
from expB_shell_dataset import crop
from expG_nested_loso import MATS, boundary_density, crc_pooled
from recon import known_slices

OOF = Path("results/expG/oof_dev")
OUT = Path("results/expG")
GRID = np.round(np.linspace(0.0, 0.999, 1000), 4)
TOL = 5.0
N_MIN_TAIL = 200
CP_LEVEL = 0.90
MARGIN = True   # G(tau) = worst calibration specimen + max pairwise spread between calibration specimens


def cp_upper(k: int, n: int, level: float = CP_LEVEL) -> float:
    if n == 0 or k >= n:
        return 1.0
    from scipy.stats import beta
    return float(beta.ppf(level, k + 1, n - k))


def lower_tail(s: np.ndarray, e: np.ndarray, grid: np.ndarray = GRID):
    """Counts of (pairs, erroneous pairs) with score <= t for every t on the grid."""
    order = np.argsort(s, kind="stable")
    ss, ee = s[order], e[order].astype(np.int64)
    idx = np.searchsorted(ss, grid, side="right")
    cum = np.cumsum(ee)
    n_t = idx
    k_t = np.where(idx > 0, cum[np.clip(idx - 1, 0, len(ee) - 1)], 0)
    return n_t, k_t


def features(d: dict) -> np.ndarray:
    cu, cv = d["cost0_u"], d["cost0_v"]
    mu, mv = d["margin_u"], d["margin_v"]
    cols = [
        d["p_agree"], d["p_min"], d["p_both"], d["p_novel_any"], np.minimum(d["m_recon"], 62.9) / 63.0,
        np.minimum(d["m_lo"], 62.9) / 63.0, np.minimum(d["m_hi"], 62.9) / 63.0, d["same_grain"],
        mu, mv, np.minimum(mu, mv), np.maximum(mu, mv), np.abs(cu), np.abs(cv), cu - cv, cu * cv,
        d["area0_u"], d["area0_v"], np.minimum(d["area0_u"], d["area0_v"]),
        d["ent_u"], d["ent_v"], np.maximum(d["ent_u"], d["ent_v"]), d["p_nov_u"], d["p_nov_v"], np.maximum(d["p_nov_u"], d["p_nov_v"]),
        d["n_cand_u"], d["n_cand_v"], d["u_zyx"][:, 0].astype(np.float32),
    ]
    return np.stack(cols, axis=1).astype(np.float32)


def load_all() -> tuple[dict[str, dict], dict[str, tuple[int, int, int]]]:
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    W, origins = {}, {}
    for k, v in meta.items():
        with np.load(OOF / f"{k}.npz", allow_pickle=True) as z:
            ok = z["pair_ok"].astype(bool)
            d = {name[5:]: z[name][ok] for name in z.files if name.startswith("pair_") and name != "pair_gap"}
        d["material"] = v["material"]
        d["err"] = (np.abs(d["m_recon"] - d["m_true"]) > TOL).astype(np.int8)
        d["bnd"] = d["m_recon"] >= TOL
        d["spur"] = (d["m_recon"] >= 10.0) & (d["m_true"] < TOL)
        W[k] = d
        origins[k] = tuple(v["origin"])
    return W, origins


def fit_lgbm(W: dict, keys: list[str], n_b: int = 120_000, n_i: int = 300_000, seed: int = 0) -> lgb.LGBMClassifier:
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in keys:
        d = W[k]
        n = len(d["err"])
        for mask, cap in ((d["bnd"], n_b), (~d["bnd"], n_i)):
            idx = np.nonzero(mask)[0]
            if len(idx) > cap:
                idx = np.sort(rng.choice(idx, cap, replace=False))
            sub = {a: b[idx] for a, b in d.items() if isinstance(b, np.ndarray) and len(b) == n}
            X.append(features(sub))
            y.append(d["err"][idx])
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=300,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
                               n_jobs=8, verbose=-1, random_state=seed)
    model.fit(np.concatenate(X), np.concatenate(y))
    return model


def predict(model, d: dict) -> np.ndarray:
    return model.predict_proba(features(d))[:, 1].astype(np.float32)


def g_curve(W: dict, keys: list[str], score: str, is_b: bool, scale: float = 1.0) -> np.ndarray:
    """Upper bound on P(err | score <= tau) for a specimen no harder than the hardest calibration specimen."""
    raws, ups = [], []
    for m in sorted({W[k]["material"] for k in keys}):
        ks = [k for k in keys if W[k]["material"] == m]
        s = np.concatenate([W[k][score][W[k]["bnd"] == is_b] for k in ks])
        e = np.concatenate([W[k]["err"][W[k]["bnd"] == is_b] for k in ks])
        n_t, k_t = lower_tail(s, e)
        raws.append(np.divide(k_t, np.maximum(n_t, 1)))
        ups.append(np.array([cp_upper(int(a), int(b)) if a >= N_MIN_TAIL else np.nan for a, b in zip(k_t, n_t)]))
    raws, ups = np.array(raws), np.array(ups)
    with np.errstate(invalid="ignore"):
        worst = np.nanmax(ups, axis=0)
        spread = np.nanmax(raws, axis=0) - np.nanmin(raws, axis=0)
    g = np.where(np.isnan(worst), 1.0, worst)
    if MARGIN:
        g = np.where(np.isnan(spread), g, g + spread)
    g = np.where(np.all(np.isnan(ups), axis=0), 1.0, g)
    return np.minimum(g * scale, 1.0)


def evaluate(d: dict, score: str, tau: dict) -> dict:
    out = {}
    cert = np.zeros(len(d["err"]), bool)
    for name, mask in (("B", d["bnd"]), ("I", ~d["bnd"])):
        c = d[score][mask] <= tau[name]
        cert[mask] = c
        e = d["err"][mask].astype(bool)
        out[f"risk_{name}"] = float((c & e).mean())
        out[f"cert_{name}"] = float(c.mean())
        out[f"perr_{name}"] = float(e[c].mean()) if c.any() else float("nan")
        out[f"auc_{name}"] = float(roc_auc_score(e, d[score][mask]))
    sp = d["spur"]
    out["spur_n"] = int(sp.sum())
    out["spur_flag"] = float((~cert[sp]).mean()) if sp.any() else float("nan")
    return out


def main():
    t0 = time.time()
    W, origins = load_all()
    keys_all = sorted(W)
    dens = {k: boundary_density(W[k]["material"], origins[k]) for k in keys_all}
    for k in keys_all:
        W[k]["pagree"] = 1.0 - W[k]["p_agree"]

    for held in MATS:
        cal = [k for k in keys_all if W[k]["material"] != held]
        test = [k for k in keys_all if W[k]["material"] == held]
        for f in (cal[0::2], cal[1::2]):
            model = fit_lgbm(W, [k for k in cal if k not in f])
            for k in f:
                W[k]["lgbm"] = predict(model, W[k])
        model = fit_lgbm(W, cal)
        for k in test:
            W[k]["lgbm"] = predict(model, W[k])
        for k in keys_all:
            if W[k]["material"] == held:
                np.save(OUT / "oof_dev" / f"{k}_lgbm.npy", W[k]["lgbm"])
        print(f"[lgbm] held-out={held} done at {time.time() - t0:.0f}s", flush=True)
    imp = None

    results = {}
    for score in ("pagree", "lgbm"):
        for alpha in (0.10, 0.05):
            for scheme in ("pooled", "sa", "sa+density"):
                rows = {}
                for held in MATS:
                    cal = [k for k in keys_all if W[k]["material"] != held]
                    test = [k for k in keys_all if W[k]["material"] == held]
                    held_dens = float(np.mean([dens[k] for k in test]))
                    tau = {}
                    for st, is_b in (("B", True), ("I", False)):
                        if scheme == "pooled":
                            s_list = [W[k]["p_agree"][W[k]["bnd"] == is_b] for k in cal]
                            e_list = [W[k]["err"][W[k]["bnd"] == is_b] for k in cal]
                            tau[st] = 1.0 - crc_pooled(s_list, e_list, alpha)
                            continue
                        scale = 1.0
                        if scheme == "sa+density" and st == "I":
                            scale = max(held_dens / float(np.mean([dens[k] for k in cal])), 1.0)
                        g = g_curve(W, cal, score, is_b, scale)
                        s_test = np.concatenate([W[k][score][W[k]["bnd"] == is_b] for k in test])   # label-free
                        p_low = lower_tail(s_test, np.zeros(len(s_test), np.int8))[0] / len(s_test)
                        ok = np.nonzero(p_low * g <= alpha)[0]
                        tau[st] = float(GRID[ok[-1]]) if len(ok) else -1.0   # largest admissible = most efficient
                    for k in test:
                        r = evaluate(W[k], score, tau)
                        r["tau_B"], r["tau_I"] = tau["B"], tau["I"]
                        rows[k] = r
                results[(score, alpha, scheme)] = rows
                rb = np.array([r["risk_B"] for r in rows.values()])
                ri = np.array([r["risk_I"] for r in rows.values()])
                spur_n = np.array([r["spur_n"] for r in rows.values()])
                spur_f = np.array([r["spur_flag"] for r in rows.values()])
                print("\n" + "=" * 112)
                print(f"score={score:6s} alpha={alpha:.2f} scheme={scheme:11s} | windows violating: B={int((rb > alpha).sum())}/13 I={int((ri > alpha).sum())}/13 | "
                      f"max risk B={rb.max():.4f} I={ri.max():.4f} | mean cert B={np.mean([r['cert_B'] for r in rows.values()]):.3f} "
                      f"I={np.mean([r['cert_I'] for r in rows.values()]):.3f} | spurious flagged={float((spur_f * spur_n).sum() / spur_n.sum()):.3f}")
                for m in MATS:
                    rs = [r for k, r in rows.items() if W[k]["material"] == m]
                    print(f"   {m:12s} tau(B,I)=({rs[0]['tau_B']:.3f},{rs[0]['tau_I']:.3f}) risk B max={max(r['risk_B'] for r in rs):.4f} I max={max(r['risk_I'] for r in rs):.4f} | "
                          f"cert B={np.mean([r['cert_B'] for r in rs]):.3f} I={np.mean([r['cert_I'] for r in rs]):.3f} | "
                          f"P(err|cert) B={np.nanmean([r['perr_B'] for r in rs]):.3f} | spurious flagged={sum(r['spur_flag'] * r['spur_n'] for r in rs) / sum(r['spur_n'] for r in rs):.3f} | "
                          f"AUROC(B,I)=({np.mean([r['auc_B'] for r in rs]):.3f},{np.mean([r['auc_I'] for r in rs]):.3f})")
    json.dump({f"{s}_a{a}_{sch}": v for (s, a, sch), v in results.items()}, open(OUT / "nested_loso_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
