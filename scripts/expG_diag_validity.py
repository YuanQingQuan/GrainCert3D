"""ExpG step 2 (dev only): where does the pooled Pair-CRC lose conditional validity?

Reads the OOF dumps in results/expG/oof_dev (one per dev window, each predicted by a model that never saw
its specimen) and prints, per specimen / stratum / label-free covariate bin:
  * risk curves  R(tau) = P(score >= tau AND pair error > 5 deg)
  * the per-window ideal threshold tau* (smallest tau with risk <= alpha)
  * label-free window descriptors, to see which ones track tau*
Nothing here is a method; it is the diagnosis that decides the method.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

OOF = Path("results/expG/oof_dev")
ALPHA = (0.10, 0.05)
TOL = 5.0


def load_all() -> dict[str, dict]:
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    out = {}
    for k in meta:
        with np.load(OOF / f"{k}.npz", allow_pickle=True) as z:
            d = {name: z[name] for name in z.files}
        d["material"] = meta[k]["material"]
        ok = d["pair_ok"].astype(bool)
        for name in list(d):
            if name.startswith("pair_") and name not in ("pair_u_zyx", "pair_v_zyx", "pair_gap"):
                d[name] = d[name][ok]
        d["err"] = (np.abs(d["pair_m_recon"] - d["pair_m_true"]) > TOL).astype(np.float32)
        d["bnd"] = d["pair_m_recon"] >= TOL
        d["spur"] = (d["pair_m_recon"] >= 10.0) & (d["pair_m_true"] < TOL)
        out[k] = d
    return out


def crc_threshold(s: np.ndarray, e: np.ndarray, alpha: float, grid: np.ndarray) -> float:
    """Smallest tau on the grid with the window-count-corrected risk <= alpha (same rule as expF)."""
    n = len(s)
    if n < 2:
        return 1.0
    order = np.argsort(-s)
    ss, ee = s[order], e[order]
    cum_err = np.cumsum(ee)
    # for each grid tau, certified = s >= tau
    idx = np.searchsorted(-ss, -grid, side="right")  # number certified
    ce = np.where(idx > 0, cum_err[np.clip(idx - 1, 0, n - 1)], 0)
    risk = ce * (n / (n - 1)) / n + 1.0 / n
    ok = np.nonzero(risk <= alpha)[0]
    return float(grid[ok[0]]) if len(ok) else 1.0


def risk_at(s, e, tau):
    return float(((s >= tau) & (e > 0.5)).mean())


def main():
    W = load_all()
    grid = np.round(np.linspace(0.30, 0.999, 700), 4)
    mats = ("PureIron", "E309L", "NIST_IN718")

    print("=" * 100)
    print("1. Pooled vs per-specimen Pair-CRC (all 13 dev OOF windows as calibration)")
    for alpha in ALPHA:
        allB = np.concatenate([W[k]["pair_p_agree"][W[k]["bnd"]] for k in W])
        allBe = np.concatenate([W[k]["err"][W[k]["bnd"]] for k in W])
        allI = np.concatenate([W[k]["pair_p_agree"][~W[k]["bnd"]] for k in W])
        allIe = np.concatenate([W[k]["err"][~W[k]["bnd"]] for k in W])
        tB = crc_threshold(allB, allBe, alpha, grid)
        tI = crc_threshold(allI, allIe, alpha, grid)
        print(f"alpha={alpha}: pooled tau B={tB:.3f} I={tI:.3f}")
        for m in mats:
            ks = [k for k in W if W[k]["material"] == m]
            for st, tau in (("B", tB), ("I", tI)):
                s = np.concatenate([W[k]["pair_p_agree"][W[k]["bnd"] == (st == "B")] for k in ks])
                e = np.concatenate([W[k]["err"][W[k]["bnd"] == (st == "B")] for k in ks])
                own = crc_threshold(s, e, alpha, grid)
                per_win = [risk_at(W[k]["pair_p_agree"][W[k]["bnd"] == (st == "B")], W[k]["err"][W[k]["bnd"] == (st == "B")], tau) for k in ks]
                print(f"   {m:12s} stratum {st}: n={len(s):8d} risk@pooled={risk_at(s, e, tau):.4f}  per-window max={max(per_win):.4f} "
                      f"min={min(per_win):.4f} | specimen-own tau*={own:.3f}  cert_frac@pooled={float((s >= tau).mean()):.3f}")

    print("\n" + "=" * 100)
    print("2. Calibration curves by specimen: P(err | score bin) in the boundary stratum")
    edges = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    for st in ("B", "I"):
        print(f"-- stratum {st}")
        print(f"{'score bin':>12s} " + " ".join(f"{m:>22s}" for m in mats) + "   (n / P(err) / share of specimen pairs)")
        for lo, hi in zip(edges[:-1], edges[1:]):
            row = []
            for m in mats:
                s = np.concatenate([W[k]["pair_p_agree"][W[k]["bnd"] == (st == "B")] for k in W if W[k]["material"] == m])
                e = np.concatenate([W[k]["err"][W[k]["bnd"] == (st == "B")] for k in W if W[k]["material"] == m])
                b = (s >= lo) & (s < hi)
                row.append(f"{b.sum():8d} {e[b].mean() if b.any() else float('nan'):6.3f} {b.mean():6.3f}")
            print(f"[{lo:4.2f},{hi:4.2f}) " + " ".join(f"{r:>22s}" for r in row))

    print("\n" + "=" * 100)
    print("3. Does a LOCAL label-free grain-size proxy explain the specimen shift?  P(err | score bin x area bin), boundary stratum")
    a_edges = [0.0, 0.60, 0.70, 0.80, 0.90, 1.01]   # area0 = clip(log1p(min(A_left,A_right))/6, 0, 1)
    for st in ("B", "I"):
        print(f"-- stratum {st}; rows: score bin, cols: area bin; each cell: per-specimen P(err) PureIron/E309L/NIST")
        print(f"{'score bin':>12s} " + " ".join(f"{f'area[{lo:.2f},{hi:.2f})':>34s}" for lo, hi in zip(a_edges[:-1], a_edges[1:])))
        for lo, hi in zip(edges[:-1], edges[1:]):
            cells = []
            for alo, ahi in zip(a_edges[:-1], a_edges[1:]):
                parts = []
                for m in mats:
                    s = np.concatenate([W[k]["pair_p_agree"][(W[k]["bnd"] == (st == "B"))] for k in W if W[k]["material"] == m])
                    e = np.concatenate([W[k]["err"][(W[k]["bnd"] == (st == "B"))] for k in W if W[k]["material"] == m])
                    a = np.concatenate([np.minimum(W[k]["pair_area0_u"], W[k]["pair_area0_v"])[(W[k]["bnd"] == (st == "B"))] for k in W if W[k]["material"] == m])
                    b = (s >= lo) & (s < hi) & (a >= alo) & (a < ahi)
                    parts.append(f"{e[b].mean():.3f}" if b.sum() >= 30 else "  -  ")
                cells.append("/".join(parts))
            print(f"[{lo:4.2f},{hi:4.2f}) " + " ".join(f"{c:>34s}" for c in cells))

    print("\n" + "=" * 100)
    print("4. Label-free window descriptors vs the per-window ideal boundary-stratum threshold tau* (alpha=0.10)")
    print(f"{'window':>22s} {'tau*':>6s} {'risk@pooled':>11s} {'mean_s':>7s} {'q10_s':>6s} {'frac_s<.5':>9s} {'frac_s<.7':>9s} {'mean_pmin':>9s} {'mean_ent':>8s} {'novel':>6s} {'med_area':>8s} {'bnd_frac':>8s} {'mean_miso':>9s} {'spur_share':>10s}")
    allB = np.concatenate([W[k]["pair_p_agree"][W[k]["bnd"]] for k in W])
    allBe = np.concatenate([W[k]["err"][W[k]["bnd"]] for k in W])
    tB = crc_threshold(allB, allBe, 0.10, grid)
    desc = {}
    for k in sorted(W):
        d = W[k]
        s, e = d["pair_p_agree"][d["bnd"]], d["err"][d["bnd"]]
        tau_star = crc_threshold(s, e, 0.10, grid)
        r = {
            "tau_star": tau_star, "risk_pooled": risk_at(s, e, tB),
            "mean_s": float(s.mean()), "q10_s": float(np.quantile(s, 0.10)), "frac_s_lt_05": float((s < 0.5).mean()), "frac_s_lt_07": float((s < 0.7).mean()),
            "mean_pmin": float(d["pair_p_min"][d["bnd"]].mean()), "mean_ent": float(np.maximum(d["pair_ent_u"], d["pair_ent_v"])[d["bnd"]].mean()),
            "novel": float(np.maximum(d["pair_p_nov_u"], d["pair_p_nov_v"])[d["bnd"]].mean()), "med_area": float(np.median(np.minimum(d["pair_area0_u"], d["pair_area0_v"])[d["bnd"]])),
            "bnd_frac": float(d["bnd"].mean()), "mean_miso": float(d["pair_m_recon"].mean()),
            "spur_share": float(d["spur"].mean()), "err_rate": float(e.mean()),
        }
        desc[k] = r
        print(f"{k:>22s} {r['tau_star']:6.3f} {r['risk_pooled']:11.4f} {r['mean_s']:7.3f} {r['q10_s']:6.3f} {r['frac_s_lt_05']:9.3f} {r['frac_s_lt_07']:9.3f} {r['mean_pmin']:9.3f} {r['mean_ent']:8.3f} {r['novel']:6.3f} {r['med_area']:8.3f} {r['bnd_frac']:8.3f} {r['mean_miso']:9.2f} {r['spur_share']:10.3f}")
    print("\nSpearman correlation of each descriptor with tau* across the 13 windows:")
    from scipy.stats import spearmanr
    ks = list(desc)
    for name in desc[ks[0]]:
        if name == "tau_star":
            continue
        x = [desc[k][name] for k in ks]
        y = [desc[k]["tau_star"] for k in ks]
        if np.std(x) > 0:
            print(f"   {name:14s} rho={spearmanr(x, y).correlation:+.3f}")
    json.dump(desc, open("results/expG/dev_window_descriptors.json", "w"), indent=1)


if __name__ == "__main__":
    main()
