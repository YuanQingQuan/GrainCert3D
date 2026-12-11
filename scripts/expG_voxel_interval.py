"""ExpG step 5 (dev only): voxel-level certificate and gradient interval under the same nested LOSO.

Voxel certificate (deployed rule of the frozen protocol: confidence-gated swap, margin 0.4):
  certified singleton iff p_chosen >= tau;  risk = P(certified AND wrong) = 1 - coverage.
  pooled = expF rule;  sa = SA-CRC on the specimen's own label-free p_chosen distribution;
  sa+density / sa+sqrt = interior-risk rescaled by the observed boundary-pair density ratio.

Gradient interval for the true neighbour misorientation m_true, target coverage 1 - alpha_int:
  raw        : [m_lo, m_hi] from the plausible candidate set (expF definition)
  conf       : per stratum conformal inflation, [max(0, m_lo - d), m_hi + d], d = worst calibration
               specimen's (1 - alpha_int) quantile of the conformity score, finite-sample rank
  naive      : [m_recon - d, m_recon + d] with the same conformal d on |m_recon - m_true|
  conf+gate  : conf, evaluated on pairs certified by the SA pair certificate (frozen score);
               uncertified pairs are flagged rather than given an interval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from expG_nested_loso import MATS, boundary_density, crc_pooled
from expG_pair_score import GRID, TOL, cp_upper, load_all, lower_tail

OUT = Path("results/expG")
GATE = 0.40
ALPHA_INT = 0.10


def vox_arrays(path: Path):
    with np.load(path, allow_pickle=True) as z:
        v = {name[4:]: z[name] for name in z.files if name.startswith("vox_")}
    swapped = (v["p_win"] - v["p0"]) >= GATE
    p = np.where(swapped, v["p_win"], v["p0"]).astype(np.float32)
    wrong = np.where(swapped, 1 - v["y_win"], 1 - v["y_base"]).astype(np.int8)
    return p, wrong, swapped


def conf_quantile(scores: list[np.ndarray], level: float) -> float:
    """Finite-sample (1 - level) quantile on the pooled calibration scores."""
    s = np.sort(np.concatenate(scores))
    n = len(s)
    rank = min(int(np.ceil((n + 1) * (1 - level))), n)
    return float(s[rank - 1])


def main():
    W, origins = load_all()
    keys_all = sorted(W)
    dens = {k: boundary_density(W[k]["material"], origins[k]) for k in keys_all}
    P = {k: vox_arrays(Path("results/expG/oof_dev") / f"{k}.npz") for k in keys_all}

    # ------------------------------------------------------------------ voxel certificate
    res_vox = {}
    for alpha in (0.10, 0.05):
        for scheme in ("pooled", "worstspec", "sa", "sa+sqrt", "sa+density"):
            rows = {}
            for held in MATS:
                cal = [k for k in keys_all if W[k]["material"] != held]
                test = [k for k in keys_all if W[k]["material"] == held]
                held_dens = float(np.mean([dens[k] for k in test]))
                per_spec, pooled_p, pooled_e, raws, ups, sups = [], [], [], [], [], []
                for m in sorted({W[k]["material"] for k in cal}):
                    ks = [k for k in cal if W[k]["material"] == m]
                    p = np.concatenate([P[k][0] for k in ks])
                    e = np.concatenate([P[k][1] for k in ks])
                    pooled_p.append(p)
                    pooled_e.append(e)
                    order = np.argsort(-p)
                    ps, es = p[order], e[order].astype(np.int64)
                    idx = np.searchsorted(-ps, -GRID, side="right")
                    n_t, k_t = idx, np.where(idx > 0, np.cumsum(es)[np.clip(idx - 1, 0, len(es) - 1)], 0)
                    risk = k_t * (len(p) / (len(p) - 1)) / len(p) + 1.0 / len(p)
                    ok = np.nonzero(risk <= alpha)[0]
                    per_spec.append(float(GRID[ok[0]]) if len(ok) else 1.0)
                    raws.append(np.divide(k_t, np.maximum(n_t, 1)))
                    sup = n_t >= 2000
                    sups.append(sup)
                    ups.append(np.array([cp_upper(int(a), int(b)) if ok_ else 0.0 for a, b, ok_ in zip(k_t, n_t, sup)]))
                if scheme == "pooled":
                    tau_p = crc_pooled(pooled_p, pooled_e, alpha)
                elif scheme == "worstspec":
                    tau_p = max(per_spec)
                else:
                    raws, ups, sups = np.array(raws), np.array(ups), np.array(sups)
                    sup = sups.all(axis=0)
                    # worst calibration specimen + largest gap ever observed between two calibration specimens
                    margin = float(np.max((raws.max(axis=0) - raws.min(axis=0))[sup])) if sup.any() else 0.0
                    g = np.where(sup, np.minimum(ups.max(axis=0) + margin, 1.0), 1.0)
                    scale = 1.0
                    if scheme == "sa+sqrt":
                        scale = float(np.sqrt(max(held_dens / np.mean([dens[k] for k in cal]), 1.0)))
                    elif scheme == "sa+density":
                        scale = float(max(held_dens / np.mean([dens[k] for k in cal]), 1.0))
                    p_test = np.concatenate([P[k][0] for k in test])                 # label-free
                    a = np.sort(p_test)
                    p_hi = (len(p_test) - np.searchsorted(a, GRID, side="left")) / len(p_test)
                    ok = np.nonzero(p_hi * np.minimum(g * scale, 1.0) <= alpha)[0]
                    tau_p = float(GRID[ok[0]]) if len(ok) else 1.0                # smallest admissible tau = most efficient
                for k in test:
                    p, e, sw = P[k]
                    c = p >= tau_p
                    r = {"tau": tau_p, "coverage": float(1 - ((c) & (e > 0)).mean()),
                         "singleton": float(c.mean()), "acc": float(1 - e.mean()),
                         "n": int(len(p)), "swapped": float(sw.mean())}
                    rows[k] = r
            res_vox[(alpha, scheme)] = rows
            cov = np.array([r["coverage"] for r in rows.values()])
            sing = np.array([r["singleton"] for r in rows.values()])
            print("\n" + "=" * 100)
            print(f"VOXEL alpha={alpha:.2f} scheme={scheme:11s} | windows with coverage < 1-alpha: {int((cov < 1 - alpha).sum())}/13 | "
                  f"min coverage={cov.min():.4f} mean={cov.mean():.4f} | mean singleton={sing.mean():.4f}")
            for m in MATS:
                rs = [r for k, r in rows.items() if W[k]["material"] == m]
                print(f"   {m:12s} tau={rs[0]['tau']:.3f} coverage min={min(r['coverage'] for r in rs):.4f} mean={np.mean([r['coverage'] for r in rs]):.4f} | "
                      f"singleton={np.mean([r['singleton'] for r in rs]):.4f} | acc(gated)={np.mean([r['acc'] for r in rs]):.4f}")

    # ------------------------------------------------------------------ gradient interval
    print("\n" + "#" * 100)
    print(f"GRADIENT INTERVAL, target coverage {1 - ALPHA_INT:.2f}")
    res_int = {}
    for scheme in ("raw", "conf", "naive", "conf+gate", "naive+gate"):
        rows = {}
        for held in MATS:
            cal = [k for k in keys_all if W[k]["material"] != held]
            test = [k for k in keys_all if W[k]["material"] == held]
            # SA pair certificate (frozen score, with margin + density) used only for the gated variants
            tau_pair = {}
            for st, is_b in (("B", True), ("I", False)):
                s_list = [W[k]["p_agree"][W[k]["bnd"] == is_b] for k in cal]
                e_list = [W[k]["err"][W[k]["bnd"] == is_b] for k in cal]
                tau_pair[st] = 1.0 - crc_pooled(s_list, e_list, ALPHA_INT)   # pooled pair CRC (expF), adequate for gating here
            d_B, d_S, d_all = [], [], []
            for m in sorted({W[k]["material"] for k in cal}):
                ks = [k for k in cal if W[k]["material"] == m]
                y = np.concatenate([W[k]["m_true"] for k in ks])
                lo = np.concatenate([W[k]["m_lo"] for k in ks])
                hi = np.concatenate([W[k]["m_hi"] for k in ks])
                b = np.concatenate([W[k]["bnd"] for k in ks])
                score = np.maximum(np.maximum(lo - y, y - hi), 0.0)
                d_B.append(score[b])
                d_S.append(score[~b])
                d_all.append(np.abs(np.concatenate([W[k]["m_recon"] for k in ks]) - y))
            dB = max(conf_quantile([x], ALPHA_INT) for x in d_B)
            dS = max(conf_quantile([x], ALPHA_INT) for x in d_S)
            dN = max(conf_quantile([x], ALPHA_INT) for x in d_all)
            for k in test:
                d = W[k]
                cert = np.where(d["bnd"], d["p_agree"] >= tau_pair["B"], d["p_agree"] >= tau_pair["I"])
                b = d["bnd"]
                y = d["m_true"]
                if scheme.startswith("raw"):
                    L, U = d["m_lo"].astype(np.float64), d["m_hi"].astype(np.float64)
                elif scheme.startswith("naive"):
                    L, U = np.maximum(d["m_recon"] - dN, 0.0), d["m_recon"] + dN
                else:
                    L = np.where(b, np.maximum(d["m_lo"] - dB, 0.0), 0.0)
                    U = np.where(b, d["m_hi"] + dB, dS)
                cov = (y >= L - 1e-6) & (y <= U + 1e-6)
                use = cert if scheme.endswith("gate") else np.ones(len(y), bool)
                rows[k] = {"coverage": float(cov[use].mean()), "width": float((U - L)[use].mean()),
                           "coverage_B": float(cov[use & b].mean()) if (use & b).any() else float("nan"),
                           "coverage_S": float(cov[use & ~b].mean()), "width_B": float((U - L)[use & b].mean()) if (use & b).any() else float("nan"),
                           "frac_scored": float(use.mean())}
        res_int[scheme] = rows
        cv = np.array([r["coverage"] for r in rows.values()])
        print(f"  scheme={scheme:11s} | windows with coverage < target: {int((cv < 1 - ALPHA_INT).sum())}/13 | min={cv.min():.3f} mean={cv.mean():.3f} | "
              f"mean width={np.mean([r['width'] for r in rows.values()]):.2f} (boundary {np.mean([r['width_B'] for r in rows.values()]):.2f}) | scored frac={np.mean([r['frac_scored'] for r in rows.values()]):.3f}")
        for m in MATS:
            rs = [r for k, r in rows.items() if W[k]["material"] == m]
            print(f"     {m:12s} coverage min={min(r['coverage'] for r in rs):.3f} mean={np.mean([r['coverage'] for r in rs]):.3f} "
                  f"(B {np.mean([r['coverage_B'] for r in rs]):.3f} / S {np.mean([r['coverage_S'] for r in rs]):.3f}) | width={np.mean([r['width'] for r in rs]):.2f} (B {np.mean([r['width_B'] for r in rs]):.2f})")
    json.dump({"voxel": {f"a{a}_{s}": v for (a, s), v in res_vox.items()}, "interval": res_int},
              open(OUT / "nested_loso_voxel_interval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
