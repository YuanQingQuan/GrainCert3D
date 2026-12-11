"""ExpI step 2: can a density-conditioned boundary-stratum envelope be validated on dev?

Boundary stratum B (predicted boundary pairs).  Candidate rules, all written here BEFORE any evaluation on the
confirmation windows; every quantity is learned from dev windows only.

  V0      plain SA-CRC boundary envelope (pre-registered): G_B(tau)
  V1-g    G_B(tau) * max(D_ref / D_test, 1)^g,   D_ref = mean density of the calibration windows (the interior rule inverted)
  V2-g    G_B(tau) * max(D_lo  / D_test, 1)^g,   D_lo  = lowest calibration WINDOW density (scale only outside the range)
  V3      logit-linear density adjustment of the calibration curves fitted on the calibration specimens
          (slope b pooled over the score grid), then the usual worst-specimen + disagreement + CP envelope

Two dev protocols, the held-out specimen never contributing to calibration:
  (a) nested LOSO: calibration = the other two specimens (specimen-level envelope)
  (b) stress folds: calibration = ONE specimen (window-level envelope over its windows), test = each of the other
      two specimens, evaluated one specimen at a time with its own density (as deployed).
      "dense -> coarse" (NIST -> PureIron/E309L) is the dev analogue of the confirmation situation (test 6x coarser).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import sa_cert as sa
from expG_certify import calibrate, load_window

DEV = Path("results/expG/dev_gated")
ALPHAS = (0.10, 0.05)
GAMMAS = (0.5, 1.0)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def specimen_tails(wins: dict[str, dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    mats = sorted({w["material"] for w in wins.values()})
    out = {}
    for m in mats:
        ws = [w for w in wins.values() if w["material"] == m]
        out[m] = sa.lower_tail(np.concatenate([1.0 - w["pair_p_agree"][w["pair_bnd"]] for w in ws]),
                               np.concatenate([w["pair_err"][w["pair_bnd"]] for w in ws]))
    return out


def v3_envelope(cal_wins: dict[str, dict], d_test: float) -> np.ndarray:
    tails = specimen_tails(cal_wins)
    dens = {m: float(np.mean([float(w["density"]) for w in cal_wins.values() if w["material"] == m])) for m in tails}
    mats = sorted(tails)
    raw = np.array([np.divide(k, np.maximum(n, 1)) for n, k in (tails[m] for m in mats)])
    sup = np.array([tails[m][0] >= 200 for m in mats])
    x = np.array([np.log(dens[m]) for m in mats])
    if len(mats) < 2 or np.ptp(x) < 1e-9:
        return sa.envelope([tails[m] for m in mats], n_min=200), 0.0
    both = sup.all(axis=0)
    if not both.any():
        return sa.envelope([tails[m] for m in mats], n_min=200), 0.0
    y = logit(raw)
    # least squares with a per-grid intercept, pooled over the grid points supported by every specimen:
    # b = sum_tau sum_m (x_m - xbar)(y_m(tau) - ybar(tau)) / [ n_tau * sum_m (x_m - xbar)^2 ]
    num = float(((x[:, None] - x.mean()) * (y - y.mean(axis=0)))[:, both].sum())
    b = num / (both.sum() * float(((x - x.mean()) ** 2).sum()))
    adj = sigmoid(y + b * (np.log(d_test) - x)[:, None])
    env_raw = sa.envelope([tails[m] for m in mats], n_min=200)
    plain = np.minimum(np.max(np.where(sup, raw, -np.inf), axis=0) + np.where(sup.all(axis=0), np.ptp(np.where(sup, raw, 0), axis=0), 0.0), 1.0)
    inflate = np.clip(env_raw - plain, 0.0, 1.0)                       # Clopper-Pearson inflation of the plain envelope
    worst = np.max(np.where(sup, adj, -np.inf), axis=0)
    gap = np.where(sup.sum(axis=0) >= 2, np.ptp(np.where(sup, adj, 0), axis=0), 0.0)
    g = np.where(sup.any(axis=0), np.minimum(worst + gap + inflate, 1.0), 1.0)
    return np.clip(g, 0.0, 1.0), b


def run(test: dict[str, dict], G: np.ndarray, alpha: float, scale: float = 1.0) -> dict[str, dict]:
    out = {}
    for k, w in test.items():
        b = w["pair_bnd"].astype(bool)
        s, e = 1.0 - w["pair_p_agree"][b], w["pair_err"].astype(bool)[b]
        tau = sa.sa_threshold(s, G, alpha, scale)
        c = (s <= tau) if tau >= 0 else np.zeros(len(s), bool)
        n_t = int(np.searchsorted(np.sort(s), tau, side="right")) if tau >= 0 else 0
        env = float(np.minimum(G * scale, 1.0)[int(np.argmin(np.abs(sa.GRID - tau)))]) if tau >= 0 else float("nan")
        out[k] = {"risk": float((c & e).mean()), "cert": float(c.mean()), "cond_err": float(e[c].mean()) if c.any() else float("nan"),
                  "tau": tau, "env": env, "density": float(w["density"]), "material": w["material"]}
    return out


def table(label: str, rows: dict[str, dict], alpha: float) -> str:
    v = np.array([r["risk"] for r in rows.values()])
    mats = sorted({r["material"] for r in rows.values()})
    per = " ".join(f"{m[:9]}:{int(sum(r['risk'] > alpha for r in rows.values() if r['material'] == m))}/{sum(1 for r in rows.values() if r['material'] == m)}"
                   f" cert {np.mean([r['cert'] for r in rows.values() if r['material'] == m]):.3f} risk {np.mean([r['risk'] for r in rows.values() if r['material'] == m]):.3f}" for m in mats)
    abst = sum(r["cert"] == 0 for r in rows.values())
    return f"  {label:26s} a={alpha:.2f}  viol {int((v > alpha).sum()):2d}/{len(v):<2d} worst {v.max():.4f}  abstain {abst:2d}  mean cert {np.mean([r['cert'] for r in rows.values()]):.3f} | {per}"


def variants(cal_wins: dict[str, dict], test: dict[str, dict]):
    calib = calibrate(cal_wins)
    G0 = np.array(calib["pair_G"]["B"])
    d_test = float(np.mean([float(w["density"]) for w in test.values()]))
    d_ref, d_lo = calib["ref_density"], float(min(float(w["density"]) for w in cal_wins.values()))
    out = {"V0": (G0, 1.0)}
    for g in GAMMAS:
        out[f"V1-{g}"] = (G0, sa.range_scale(d_test, d_ref, g))
        out[f"V2-{g}"] = (G0, sa.range_scale(d_test, d_lo, g))
    G3, b = v3_envelope(cal_wins, d_test)
    out["V3"] = (G3, 1.0)
    return out, {"D_test": d_test, "D_ref": d_ref, "D_lo": d_lo, "b_v3": b}


def main():
    keys = json.loads((DEV / "summary.json").read_text())
    dev = {k: load_window(DEV, k) for k in keys}
    mats = sorted({w["material"] for w in dev.values()})
    report = {"nested": {}, "stress": {}, "slopes": []}
    print("=== (a) nested LOSO: calibration = the other two specimens ===")
    allrows = {}
    for h in mats:
        cal = {k: w for k, w in dev.items() if w["material"] != h}
        test = {k: w for k, w in dev.items() if w["material"] == h}
        vs, info = variants(cal, test)
        report["slopes"].append({"held_out": h, **info})
        print(f"\n held out {h}: " + " ".join(f"{k}={v:.4g}" for k, v in info.items()))
        for name, (G, sc) in vs.items():
            for alpha in ALPHAS:
                r = run(test, G, alpha, sc)
                allrows.setdefault((name, alpha), {}).update(r)
                report["nested"][f"{name}|{alpha}|{h}"] = r
    print("\n summary over the 13 held-out windows")
    for alpha in ALPHAS:
        for name in ("V0", "V1-0.5", "V1-1.0", "V2-0.5", "V2-1.0", "V3"):
            print(table(name, allrows[(name, alpha)], alpha))

    print("\n=== (b) stress folds: calibration = ONE specimen, test = each of the other two, evaluated one specimen at a time ===")
    srows = {}
    for c in mats:
        cal = {k: w for k, w in dev.items() if w["material"] == c}
        for h in (m for m in mats if m != c):
            test = {k: w for k, w in dev.items() if w["material"] == h}
            vs, info = variants(cal, test)
            print(f"\n calibration {c} -> test {h}: " + " ".join(f"{k}={v:.4g}" for k, v in info.items()))
            for name, (G, sc) in vs.items():
                for alpha in ALPHAS:
                    r = run(test, G, alpha, sc)
                    srows.setdefault((name, alpha), {}).update({f"{c}->{k}": v for k, v in r.items()})
                    report["stress"][f"{name}|{alpha}|{c}->{h}"] = r
    print("\n summary over the 26 window-tests (each window tested under two single-specimen calibrations)")
    for alpha in ALPHAS:
        for name in ("V0", "V1-0.5", "V1-1.0", "V2-0.5", "V2-1.0", "V3"):
            print(table(name, srows[(name, alpha)], alpha))
    print("\n dense -> coarse stress fold only (calibration NIST_IN718, test PureIron + E309L):")
    for alpha in ALPHAS:
        for name in ("V0", "V1-0.5", "V1-1.0", "V2-0.5", "V2-1.0"):
            print(table(name, {k: v for k, v in srows[(name, alpha)].items() if k.startswith("NIST")}, alpha))

    # mechanism check on dev only: does the precision of the predicted boundaries follow the density?
    print("\n=== mechanism (dev, 13 windows): precision of predicted boundaries vs density ===")
    xs, y1, y2, y3 = [], [], [], []
    for k, w in dev.items():
        b = w["pair_bnd"].astype(bool)
        t, s = (w["pair_m_true"] >= 5.0)[b], (1.0 - w["pair_p_agree"])[b]
        low = np.argsort(s, kind="stable")[: max(int(0.10 * len(s)), 1)]
        xs.append(w["density"]); y1.append(t.mean()); y2.append(t[low].mean()); y3.append(sens := float(b[w["pair_m_true"] >= 5.0].mean()))
    from scipy.stats import spearmanr
    for name, y in (("precision P(T|B)", y1), ("precision among lowest-score 10%", y2), ("recall P(B|T)", y3)):
        r_all = spearmanr(xs, y)
        print(f"  {name:36s} spearman rho = {r_all.statistic:+.2f} (p = {r_all.pvalue:.3f}) over 13 windows; "
              f"per specimen: " + " ".join(f"{m[:9]} {np.mean([v for v, w in zip(y, dev.values()) if w['material'] == m]):.3f} (D {np.mean([v for v, w in zip(xs, dev.values()) if w['material'] == m]):.4f})" for m in mats))
    json.dump(report, open("results/expI/bnd_density_dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()
