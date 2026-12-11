"""ExpG step 6 (dev only): a gradient interval that calibrates itself on the specimen's own measured sections.

Target: an interval for the TRUE misorientation m_true of two in-plane neighbours on a hidden slice,
with per-window coverage >= 1 - alpha_int.

Why the expF interval fails (nested LOSO, dev):  its width is set by cross-specimen conformal quantiles, and a
held-out specimen with a different intra-granular orientation spread or a different boundary density breaks it
(coverage 0.15 on NIST_IN718 when calibrated on PureIron + E309L).

Self-calibrated interval
  * interior pair (predicted m_recon < 5 deg):  G = [0, Q_w]
        Q_w = smallest q with  (1 - r_w) F_same,w(q) + r_w F_bnd,w(q) >= 1 - alpha_int
    where F_same,w / F_bnd,w are the misorientation distributions of same-grain / different-grain in-plane
    neighbour pairs on the window's MEASURED sections (observed data), r_w = c * D_w, D_w is the measured
    boundary-pair density and c is the only cross-specimen scalar (missed-boundary share per unit density).
  * boundary pair:  G = [max(0, m_lo - dB), m_hi + dB], dB = worst calibration specimen's conformal inflation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
from exp4_hybrid_indep import load_volume
from expB_shell_dataset import crop
from expG_pair_score import TOL
from recon import known_slices

OOF = Path("results/expG/oof_dev")
OUT = Path("results/expG")
RATE = 4
MATS = ("PureIron", "E309L", "NIST_IN718")
ALPHA_INT = 0.10


def measured_stats(material: str, origin: tuple[int, int, int]):
    """Misorientation of in-plane neighbour pairs on the measured sections, split same / different grain."""
    q, valid, ref = load_volume(material)
    qw, vw, rw = crop(q, origin), crop(valid, origin).astype(bool), crop(ref, origin)
    keep = known_slices(rw.shape[0], RATE)
    same, bnd = [], []
    for k in keep:
        ok = vw[k] & (rw[k] > 0)
        for ax in (0, 1):
            a = [slice(None)] * 2
            b = [slice(None)] * 2
            a[ax], b[ax] = slice(0, -1), slice(1, None)
            m = ok[tuple(a)] & ok[tuple(b)]
            msa = cr.misorientation_angle(qw[k][tuple(a)][m], qw[k][tuple(b)][m]).astype(np.float32)
            diff = rw[k][tuple(a)][m] != rw[k][tuple(b)][m]
            same.append(msa[~diff])
            bnd.append(msa[diff])
    return np.concatenate(same), np.concatenate(bnd)


def load_pairs():
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
    W, origins = {}, {}
    for k, v in meta.items():
        with np.load(OOF / f"{k}.npz", allow_pickle=True) as z:
            ok = z["pair_ok"].astype(bool)
            d = {name[5:]: z[name][ok] for name in z.files if name.startswith("pair_") and name not in ("pair_gap", "pair_u_zyx", "pair_v_zyx")}
        d["material"] = v["material"]
        d["bnd"] = d["m_recon"] >= TOL
        W[k] = d
        origins[k] = tuple(v["origin"])
    return W, origins


def conf_quantile(scores, level: float) -> float:
    s = np.sort(np.concatenate(scores))
    n = len(s)
    rank = min(int(np.ceil((n + 1) * (1 - level))), n)
    return float(s[rank - 1])


def adaptive_q(m_same: np.ndarray, m_bnd: np.ndarray, dens: float, c: float, level: float) -> float:
    r = float(np.clip(c * dens, 0.0, 1.0))
    grid = np.arange(0.0, 62.95, 0.05)
    fs = np.searchsorted(np.sort(m_same), grid, side="right") / max(len(m_same), 1)
    fb = np.searchsorted(np.sort(m_bnd), grid, side="right") / max(len(m_bnd), 1)
    ok = np.nonzero((1 - r) * fs + r * fb >= level)[0]
    return float(grid[ok[0]]) if len(ok) else 62.95


def main():
    W, origins = load_pairs()
    keys = sorted(W)
    stats = {k: measured_stats(W[k]["material"], origins[k]) for k in keys}
    dens = json.loads((OUT / "dev_boundary_density.json").read_text())
    print("measured-section neighbour misorientation (median / p90 / share>5deg) and boundary density")
    for k in keys:
        s, b = stats[k]
        print(f"  {k:>22s} same: {np.median(s):5.2f} {np.quantile(s, .9):5.2f} {float((s > 5).mean()):.4f} | bnd: {np.median(b):5.1f} {np.quantile(b, .9):5.1f} n={len(b):6d} | D={dens[k]:.4f} | "
              f"interior err share={float((W[k]['m_true'][~W[k]['bnd']] > 5).mean()):.4f}  ratio={float((W[k]['m_true'][~W[k]['bnd']] > 5).mean()) / dens[k]:.3f}")

    rows_out = {}
    for held in MATS:
        cal = [k for k in keys if W[k]["material"] != held]
        test = [k for k in keys if W[k]["material"] == held]
        # the single cross-specimen scalar: missed-boundary share per unit of observed boundary-pair density
        num = sum(float((W[k]["m_true"][~W[k]["bnd"]] > 5).sum()) for k in cal)
        den = sum(dens[k] * int((~W[k]["bnd"]).sum()) for k in cal)
        c = num / den
        dI = [np.sort(W[k]["m_true"][~W[k]["bnd"]]) for k in cal]
        dI_worst = max(conf_quantile([x], ALPHA_INT) for x in dI)
        conf_B = []
        for m in sorted({W[k]["material"] for k in cal}):
            ks = [k for k in cal if W[k]["material"] == m]
            y = np.concatenate([W[k]["m_true"][W[k]["bnd"]] for k in ks])
            lo = np.concatenate([W[k]["m_lo"][W[k]["bnd"]] for k in ks])
            hi = np.concatenate([W[k]["m_hi"][W[k]["bnd"]] for k in ks])
            conf_B.append(np.maximum(np.maximum(lo - y, y - hi), 0.0))
        dB = max(conf_quantile([x], ALPHA_INT) for x in conf_B)
        print(f"\n=== held-out {held}: c={c:.3f} (from {[W[k]['material'] for k in cal][0]}+{[W[k]['material'] for k in cal][-1]}), conformal interior q={dI_worst:.2f}, dB={dB:.2f}")
        for k in test:
            d = W[k]
            b, y = d["bnd"], d["m_true"]
            s_ms, s_mb = stats[k]
            q_ad = adaptive_q(s_ms, s_mb, dens[k], c, 1 - ALPHA_INT)
            cover = {
                "raw": (y >= d["m_lo"] - 1e-6) & (y <= d["m_hi"] + 1e-6),
                "conformal": np.where(b, (y >= np.maximum(d["m_lo"] - dB, 0) - 1e-6) & (y <= d["m_hi"] + dB + 1e-6), y <= dI_worst + 1e-6),
                "selfcal": np.where(b, (y >= np.maximum(d["m_lo"] - dB, 0) - 1e-6) & (y <= d["m_hi"] + dB + 1e-6), y <= q_ad + 1e-6),
            }
            width = {
                "raw": d["m_hi"] - d["m_lo"],
                "conformal": np.where(b, np.minimum(d["m_hi"] + dB, 62.9) - np.maximum(d["m_lo"] - dB, 0), dI_worst),
                "selfcal": np.where(b, np.minimum(d["m_hi"] + dB, 62.9) - np.maximum(d["m_lo"] - dB, 0), q_ad),
            }
            r = {"q_ad": q_ad, "c": c, "q_conf": dI_worst, "dB": dB, "bnd_share": float(b.mean())}
            for sch in cover:
                r[f"cov_{sch}"] = float(cover[sch].mean())
                r[f"covS_{sch}"] = float(cover[sch][~b].mean())
                r[f"covB_{sch}"] = float(cover[sch][b].mean())
                r[f"w_{sch}"] = float(width[sch].mean())
                r[f"wS_{sch}"] = float(width[sch][~b].mean())
                r[f"wB_{sch}"] = float(width[sch][b].mean())
            rows_out[k] = r
            print(f"  {k:>22s} q_self={q_ad:5.2f} (conformal q={dI_worst:4.2f}) | coverage raw={r['cov_raw']:.3f} conformal={r['cov_conformal']:.3f} selfcal={r['cov_selfcal']:.3f} "
                  f"(S {r['covS_selfcal']:.3f} / B {r['covB_selfcal']:.3f}) | width selfcal={r['w_selfcal']:5.2f} (S {r['wS_selfcal']:4.2f}, B {r['wB_selfcal']:5.2f})")
    for sch in ("raw", "conformal", "selfcal"):
        cv = np.array([r[f"cov_{sch}"] for r in rows_out.values()])
        print(f"\nSUMMARY interval={sch:9s}: windows below target {int((cv < 1 - ALPHA_INT).sum())}/13 | min coverage={cv.min():.3f} mean={cv.mean():.3f} | mean width={np.mean([r[f'w_{sch}'] for r in rows_out.values()]):.2f} "
              f"(interior {np.mean([r[f'wS_{sch}'] for r in rows_out.values()]):.2f})")
        for m in MATS:
            rs = [r for k, r in rows_out.items() if W[k]["material"] == m]
            print(f"     {m:12s} coverage min={min(r[f'cov_{sch}'] for r in rs):.3f} mean={np.mean([r[f'cov_{sch}'] for r in rs]):.3f} | width={np.mean([r[f'w_{sch}'] for r in rs]):.2f}")
    json.dump(rows_out, open(OUT / "nested_loso_interval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
