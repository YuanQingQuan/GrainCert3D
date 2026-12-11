"""ExpG step 3 (dev only): nested leave-one-specimen-out comparison of certificate calibrations.

Calibration data = OOF pairs of the two *other* dev specimens (each predicted by a model that never saw
its own specimen).  Test = every window of the held-out specimen.  Nothing is tuned on the test specimen.

Schemes
  pooled     : one threshold per stratum from the pooled calibration pairs            (= expF)
  worstspec  : per-specimen CRC thresholds, take the strictest (group-robust, no adaptivity)
  sa         : SA-CRC.  g(tau) = worst calibration specimen's upper confidence bound on
               P(err | score >= tau);  tau_w = min{tau : P_w(score >= tau) * g(tau) <= alpha},
               where P_w(.) is the test specimen's own LABEL-FREE score distribution.
  sa+density : sa, with the interior stratum's g(tau) rescaled by the ratio of observed
               boundary-pair densities on the measured sections (missed boundaries scale with
               the amount of boundary that exists), clipped from below at 1 (never certifies more
               than plain sa would if the specimen looks coarser).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from exp4_hybrid_indep import load_volume
from expB_shell_dataset import crop
from recon import known_slices

OOF = Path("results/expG/oof_dev")
OUT = Path("results/expG")
RATE = 4
TOL = 5.0
MATS = ("PureIron", "E309L", "NIST_IN718")
GRID = np.round(np.linspace(0.20, 0.999, 800), 4)
N_MIN_TAIL = 200


def load_pairs() -> tuple[dict[str, dict], dict[str, tuple[int, int, int]]]:
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    W, origins = {}, {}
    for k, v in meta.items():
        with np.load(OOF / f"{k}.npz", allow_pickle=True) as z:
            d = {name[5:]: z[name] for name in z.files if name.startswith("pair_") and name not in ("pair_u_zyx", "pair_v_zyx", "pair_gap")}
            vox = {name[4:]: z[name] for name in z.files if name.startswith("vox_")}
        ok = d["ok"].astype(bool)
        for name in d:
            d[name] = d[name][ok]
        d["material"] = v["material"]
        d["err"] = (np.abs(d["m_recon"] - d["m_true"]) > TOL).astype(np.float32)
        d["bnd"] = d["m_recon"] >= TOL
        d["spur"] = (d["m_recon"] >= 10.0) & (d["m_true"] < TOL)
        d["vox"] = vox
        W[k] = d
        origins[k] = tuple(v["origin"])
    return W, origins


def boundary_density(material: str, origin: tuple[int, int, int]) -> float:
    """Label-free: share of in-plane neighbour pairs on the MEASURED sections that cross a grain boundary."""
    q, valid, ref = load_volume(material)
    rw = crop(ref, origin)
    vw = crop(valid, origin).astype(bool)
    keep = known_slices(rw.shape[0], RATE)
    n = d = 0
    for k in keep:
        lab = rw[k]
        ok = vw[k] & (lab > 0)
        for ax in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax], b[ax] = slice(0, -1), slice(1, None)
            m = ok[tuple(a)] & ok[tuple(b)]
            n += int(m.sum())
            d += int((lab[tuple(a)][m] != lab[tuple(b)][m]).sum())
    return d / max(n, 1)


def cp_upper(k: int, n: int, level: float = 0.90) -> float:
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(level, k + 1, n - k))


def tail(s: np.ndarray, e: np.ndarray, grid: np.ndarray = GRID):
    order = np.argsort(-s)
    ss, ee = s[order], e[order]
    idx = np.searchsorted(-ss, -grid, side="right")
    cum = np.cumsum(ee.astype(np.int64))
    n_t = idx
    k_t = np.where(idx > 0, cum[np.clip(idx - 1, 0, len(ee) - 1)], 0)
    return n_t, k_t


def crc_pooled(s_list, e_list, alpha):
    """expF rule: smallest grid tau with corrected P(score>=tau AND err) <= alpha on the pooled pairs."""
    n = sum(len(s) for s in s_list)
    n_t = np.zeros(len(GRID), np.int64)
    k_t = np.zeros(len(GRID), np.int64)
    for s, e in zip(s_list, e_list):
        a, b = tail(s, e)
        n_t += a
        k_t += b
    risk = k_t * (n / max(n - 1, 1)) / n + 1.0 / n
    ok = np.nonzero(risk <= alpha)[0]
    return float(GRID[ok[0]]) if len(ok) else 1.0


def evaluate(d: dict, tau: dict[str, float]):
    """Per-stratum risk / certified fraction, plus spurious-flag statistics, for one window."""
    out = {}
    spur_all = d["spur"]
    cert = np.zeros(len(spur_all), bool)
    for st_name, mask in (("B", d["bnd"]), ("I", ~d["bnd"])):
        s, e = d["p_agree"][mask], d["err"][mask]
        c = s >= tau[st_name]
        cert[mask] = c
        out[f"risk_{st_name}"] = float((c & (e > 0.5)).mean())
        out[f"cert_{st_name}"] = float(c.mean())
        out[f"perr_cert_{st_name}"] = float(e[c].mean()) if c.any() else float("nan")
        out[f"n_{st_name}"] = int(mask.sum())
    out["spur_n"] = int(spur_all.sum())
    out["spur_flag"] = float((~cert[spur_all]).mean()) if spur_all.any() else float("nan")
    out["spur_flag_B"] = float((d["p_agree"][spur_all] < tau["B"]).mean()) if spur_all.any() else float("nan")
    gerr = np.abs(d["m_recon"] - d["m_true"])
    out["gerr_cert"] = float(gerr[cert].mean()) if cert.any() else float("nan")
    out["gerr_uncert"] = float(gerr[~cert].mean()) if (~cert).any() else float("nan")
    return out


def main():
    W, origins = load_pairs()
    dens = {k: boundary_density(W[k]["material"], origins[k]) for k in W}
    print("observed boundary-pair density on measured sections (label-free):")
    for m in MATS:
        print(f"   {m:12s} " + " ".join(f"{dens[k]:.4f}" for k in sorted(W) if W[k]["material"] == m))

    # tail tables per window
    for k, d in W.items():
        for st_name, mask in (("B", d["bnd"]), ("I", ~d["bnd"])):
            d[f"tail_{st_name}"] = tail(d["p_agree"][mask], d["err"][mask])

    results = {}
    for alpha in (0.10, 0.05):
        for scheme in ("pooled", "worstspec", "sa", "sa+density"):
            rows = {}
            for held in MATS:
                cal_m = [m for m in MATS if m != held]
                test_keys = [k for k in sorted(W) if W[k]["material"] == held]
                held_dens = float(np.mean([dens[k] for k in test_keys]))
                # test specimen's label-free score distribution (all its windows pooled, per stratum)
                s_test = {st: np.concatenate([W[k]["p_agree"][W[k]["bnd"] == (st == "B")] for k in test_keys]) for st in ("B", "I")}
                tau = {}
                for st in ("B", "I"):
                    in_st = st == "B"
                    per_spec, pooled_s, pooled_e = [], [], []
                    g = np.zeros(len(GRID))          # worst calibration specimen (upper confidence bound)
                    support = np.zeros(len(GRID), bool)
                    for m in cal_m:
                        ks = [k for k in sorted(W) if W[k]["material"] == m]
                        s_list = [W[k]["p_agree"][W[k]["bnd"] == in_st] for k in ks]
                        e_list = [W[k]["err"][W[k]["bnd"] == in_st] for k in ks]
                        per_spec.append(crc_pooled(s_list, e_list, alpha))
                        pooled_s += s_list
                        pooled_e += e_list
                        n_t = sum(W[k][f"tail_{st}"][0] for k in ks)
                        k_t = sum(W[k][f"tail_{st}"][1] for k in ks)
                        g_m = np.array([cp_upper(int(a), int(b)) if a >= N_MIN_TAIL else 0.0 for a, b in zip(k_t, n_t)])
                        sup_m = np.array([a >= N_MIN_TAIL for a in n_t])
                        scale = 1.0
                        if scheme == "sa+density" and st == "I":
                            # a specimen with more boundary per unit area has proportionally more missed boundaries
                            scale = max(held_dens / float(np.mean([dens[k] for k in ks])), 1.0)
                        g_m = np.minimum(g_m * scale, 1.0)
                        g = np.where(sup_m, np.maximum(g, g_m), g)
                        support |= sup_m
                    g = np.where(support, g, 1.0)
                    n_test = len(s_test[st])
                    p_test = tail(s_test[st], np.zeros(n_test, np.float32))[0] / n_test   # label-free
                    if scheme == "pooled":
                        tau[st] = crc_pooled(pooled_s, pooled_e, alpha)
                    elif scheme == "worstspec":
                        tau[st] = max(per_spec)
                    else:
                        ok = np.nonzero(p_test * g <= alpha)[0]
                        tau[st] = float(GRID[ok[0]]) if len(ok) else 1.0
                for k in test_keys:
                    r = evaluate(W[k], tau)
                    r["tau_B"], r["tau_I"] = tau["B"], tau["I"]
                    rows[k] = r
            results[(alpha, scheme)] = rows

            print("\n" + "=" * 118)
            print(f"alpha={alpha:.2f}  scheme={scheme}   (nested LOSO: held-out specimen never used for calibration)")
            print(f"{'window':>22s} {'tau_B':>6s} {'tau_I':>6s} | {'risk_B':>7s} {'cert_B':>7s} {'perr|B':>7s} | {'risk_I':>7s} {'cert_I':>7s} | {'spur_n':>7s} {'spurFlag':>8s} | {'gerr_c':>7s} {'gerr_u':>7s}")
            for k, r in rows.items():
                print(f"{k:>22s} {r['tau_B']:6.3f} {r['tau_I']:6.3f} | {r['risk_B']:7.4f} {r['cert_B']:7.3f} {r['perr_cert_B']:7.3f} | {r['risk_I']:7.4f} {r['cert_I']:7.3f} | "
                      f"{r['spur_n']:7d} {r['spur_flag']:8.3f} | {r['gerr_cert']:7.2f} {r['gerr_uncert']:7.2f}")
            rb = np.array([r["risk_B"] for r in rows.values()])
            ri = np.array([r["risk_I"] for r in rows.values()])
            spur_n = np.array([r["spur_n"] for r in rows.values()])
            spur_f = np.array([r["spur_flag"] for r in rows.values()])
            print(f"  SUMMARY  windows violating alpha: B={int((rb > alpha).sum())}/13  I={int((ri > alpha).sum())}/13 | "
                  f"max risk B={rb.max():.4f} I={ri.max():.4f} | mean cert B={np.mean([r['cert_B'] for r in rows.values()]):.3f} "
                  f"I={np.mean([r['cert_I'] for r in rows.values()]):.3f} | spurious flagged (pooled)={float((spur_f * spur_n).sum() / spur_n.sum()):.3f}")
            for m in MATS:
                rs = [r for k, r in rows.items() if W[k]["material"] == m]
                print(f"     {m:12s} risk B max={max(r['risk_B'] for r in rs):.4f} I max={max(r['risk_I'] for r in rs):.4f} | "
                      f"cert B={np.mean([r['cert_B'] for r in rs]):.3f} I={np.mean([r['cert_I'] for r in rs]):.3f} | "
                      f"spurious flagged={sum(r['spur_flag'] * r['spur_n'] for r in rs) / sum(r['spur_n'] for r in rs):.3f}")

    json.dump({f"a{a}_{'_'.join(s.split('+'))}": v for (a, s), v in results.items()},
              open(OUT / "nested_loso_pairs.json", "w"), indent=1)
    json.dump(dens, open(OUT / "dev_boundary_density.json", "w"), indent=1)


if __name__ == "__main__":
    main()
