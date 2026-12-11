"""ExpJ step 2: does a label-free column / adjacency score make the boundary certificate informative?

Amendment 4 (written before any evaluation) fixes the candidates and the criteria:
  S0                   1 - p_agree on all predicted-boundary pairs (= pre-registered SA-CRC)
  S_both / S_near / S_any   certify only inside a verified subset (still ranked by 1 - p_agree); envelope from
                      the calibration specimens' verified pairs; risk denominator = all predicted-boundary pairs
  S_d                 d_near + 0.01 * (1 - p_agree) on all predicted-boundary pairs
  S_lex               0 / 1 / 2 / 3 by verification level + 1e-3 * (1 - p_agree)
  C1 validity (0/13 at alpha = .10), C2 certified-and-correct fraction >= 2 x S0, C3 per specimen >= S0.
  dev     nested LOSO (calibration = the other two specimens)
  frozen  one evaluation with the frozen configuration on the 24 blind windows and the 2 confirmation windows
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

ROOT = Path("results/expJ")
ALPHAS = (0.10, 0.05)
ARMS = ("S0", "S_both", "S_near", "S_any", "S_d", "S_lex")
SUBSETS = {"S_both": "V_both", "S_near": "V_near", "S_any": "V_any"}
SCORE_OF = {"S0": "s0", "S_d": "s_d", "S_lex": "s_lex"}
# endpoint of the boundary stratum: "strict" = |m_recon - m_true| > 5 deg on the pair itself; "tol" = no matching true
# boundary within one voxel (amendment 5).  C2 / C3 are those of the amendment written for that endpoint.
ENDPOINT = "strict"
CRITERIA = {"strict": ("ok >= 2 x S0 (same folds)", "per specimen ok >= S0"),
            "tol": ("ok >= 0.30", "per specimen ok >= 0.15")}


def features(w: dict) -> dict:
    """Label-free per-pair verification flags and scores."""
    lo, hi, z = w["pair_lo"].astype(int), w["pair_hi"].astype(int), w["pair_zu"].astype(int)
    gA, gB = w["pair_gA"].astype(int), w["pair_gB"].astype(int)
    tb_u, ta_u, tb_v, ta_v = (w[n].astype(int) for n in ("pair_tb_u", "pair_ta_u", "pair_tb_v", "pair_ta_v"))
    mb_u, ma_u = (tb_u > 0) & (tb_u == gA), (ta_u > 0) & (ta_u == gA)
    mb_v, ma_v = (tb_v > 0) & (tb_v == gB), (ta_v > 0) & (ta_v == gB)
    below, above = (z - lo) < (hi - z), (hi - z) < (z - lo)
    near = lambda mb, ma: np.where(below, mb, np.where(above, ma, mb & ma))          # tie -> both slices
    d_b_u, d_a_u, d_b_v, d_a_v = (w[n].astype(np.float64) for n in ("pair_d_b_u", "pair_d_a_u", "pair_d_b_v", "pair_d_a_v"))
    dnear = lambda db, da: np.where(below, db, np.where(above, da, np.maximum(db, da)))
    s0 = 1.0 - w["pair_p_agree"].astype(np.float64)
    v_both, v_near, v_any = mb_u & ma_u & mb_v & ma_v, near(mb_u, ma_u) & near(mb_v, ma_v), (mb_u | ma_u) & (mb_v | ma_v)
    level = np.where(v_both, 0, np.where(v_near, 1, np.where(v_any, 2, 3)))
    return {"s0": s0, "V_both": v_both, "V_near": v_near, "V_any": v_any,
            "s_d": np.maximum(dnear(d_b_u, d_a_u), dnear(d_b_v, d_a_v)) + 0.01 * s0,
            "s_lex": level + 1e-3 * s0, "adj": w["pair_adj_all"].astype(int)}


def subset_threshold(s_v: np.ndarray, n_b: int, g: np.ndarray, alpha: float) -> float:
    """Largest grid tau with P_w(verified and s <= tau | B) * G(tau) <= alpha."""
    if len(s_v) == 0:
        return -1.0
    a = np.sort(s_v)
    p_low = np.searchsorted(a, sa.GRID, side="right") / max(n_b, 1)
    ok = np.nonzero(p_low * np.minimum(g, 1.0) <= alpha)[0]
    return float(sa.GRID[ok[-1]]) if len(ok) else -1.0


def specimens(wins: dict[str, dict]) -> list[str]:
    return sorted({w["material"] for w in wins.values()})


def error_of(w: dict) -> np.ndarray:
    """Boundary-stratum error of the active endpoint: strict pair error or the tolerance-aware one (amendment 5)."""
    return (w["pair_err_tol"] if ENDPOINT == "tol" else w["pair_err"]).astype(bool)


def calibrate_bnd(cal: dict[str, dict], feat: dict[str, dict], single_specimen: bool = False) -> dict[str, np.ndarray]:
    """Boundary-stratum envelopes of every arm from the calibration windows (units: specimens; windows if single)."""
    mats = specimens(cal)
    units = [[k] for k in cal] if (single_specimen and len(mats) == 1) else [[k for k in cal if cal[k]["material"] == m] for m in mats]

    def tails(score: str, flag: str | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for ks in units:
            s, e = [], []
            for k in ks:
                m = cal[k]["pair_bnd"].astype(bool)
                if flag is not None:
                    m = m & feat[k][flag]
                s.append(feat[k][score][m])
                e.append(error_of(cal[k])[m])
            out.append(sa.lower_tail(np.concatenate(s), np.concatenate(e)))
        return out

    G = {arm: sa.envelope(tails(score), n_min=200) for arm, score in SCORE_OF.items()}
    G.update({arm: sa.envelope(tails("s0", flag), n_min=200) for arm, flag in SUBSETS.items()})
    return G


def _store(r: dict, arm: str, alpha: float, cert: np.ndarray, e: np.ndarray, tau: float) -> None:
    tag = f"{int(round(alpha * 100)):02d}"
    r[f"{arm}{tag}_risk"] = float((cert & e).mean())
    r[f"{arm}{tag}_cert"] = float(cert.mean())
    r[f"{arm}{tag}_cond"] = float(e[cert].mean()) if cert.any() else float("nan")
    r[f"{arm}{tag}_ok"] = float((cert & ~e).mean())            # certified AND correct, fraction of predicted-boundary pairs
    r[f"{arm}{tag}_tau"] = tau


def evaluate_bnd(test: dict[str, dict], feat: dict[str, dict], G: dict[str, np.ndarray], scale: float = 1.0) -> dict[str, dict]:
    """scale: multiplier of the boundary envelope (amendment 3 density rule; 1 inside the calibration density range)."""
    rows = {}
    for k, w in test.items():
        b = w["pair_bnd"].astype(bool)
        err = error_of(w)[b]
        t = (w["pair_m_true"] >= 5.0)[b]
        f, n_b = feat[k], int(b.sum())
        r = {"n_B": n_b, "pi_B": float(t.mean()), "adj_pos_frac": float((f["adj"][b] > 0).mean())}
        for flag in ("V_both", "V_near", "V_any"):
            v = f[flag][b]
            r[f"{flag}_frac"] = float(v.mean())
            r[f"{flag}_err"] = float(err[v].mean()) if v.any() else float("nan")
            r[f"{flag}_pi"] = float(t[v].mean()) if v.any() else float("nan")
            r[f"{flag}_cover_T"] = float(v[t].sum() / max(t.sum(), 1))       # share of the true predicted boundaries verified
        for arm in ARMS:
            score = "s0" if arm in SUBSETS else SCORE_OF[arm]
            s = f[score][b]
            if arm in SUBSETS:
                v = f[SUBSETS[arm]][b]
                for alpha in ALPHAS:
                    tau = subset_threshold(s[v], n_b, G[arm] * scale, alpha)
                    cert = (v & (s <= tau)) if tau >= 0 else np.zeros(n_b, bool)
                    _store(r, arm, alpha, cert, err, tau)
                order = np.lexsort((s, ~v))                  # verified pairs first, then by the score
            else:
                for alpha in ALPHAS:
                    tau = sa.sa_threshold(s, G[arm], alpha, scale)
                    cert = (s <= tau) if tau >= 0 else np.zeros(n_b, bool)
                    _store(r, arm, alpha, cert, err, tau)
                order = np.argsort(s, kind="stable")
            low = order[: max(int(0.10 * n_b), 1)]
            r[f"{arm}_pi10"] = float(t[low].mean())
            r[f"{arm}_err10"] = float(err[low].mean())
        rows[k] = r
    return rows


def table(rows: dict[str, dict], wins: dict[str, dict], alpha: float) -> list[str]:
    tag = f"{int(round(alpha * 100)):02d}"
    mats = specimens(wins)
    ok_s0 = np.mean([r[f"S0{tag}_ok"] for r in rows.values()])
    out = [f"  alpha = {alpha:.2f}   endpoint = {ENDPOINT}   (viol = windows with realized risk > alpha; ok = mean fraction of predicted-boundary pairs certified AND correct)"]
    out.append(f"    criteria: C1 viol = 0;  C2 {CRITERIA[ENDPOINT][0]};  C3 {CRITERIA[ENDPOINT][1]}")
    for arm in ARMS:
        v = np.array([r[f"{arm}{tag}_risk"] for r in rows.values()])
        ok = np.mean([r[f"{arm}{tag}_ok"] for r in rows.values()])
        per = []
        for m in mats:
            rs = [r for k, r in rows.items() if wins[k]["material"] == m]
            a0 = np.mean([r[f"S0{tag}_ok"] for r in rs])
            per.append((np.mean([r[f"{arm}{tag}_ok"] for r in rs]), a0))
        c2 = ok >= 2 * ok_s0 if ENDPOINT == "strict" else ok >= 0.30
        c3 = all(a >= a0 for a, a0 in per) if ENDPOINT == "strict" else all(a >= 0.15 for a, _ in per)
        per_s = " ".join(f"{m[:9]} {a:.3f} (x{a / max(a0, 1e-12):.1f})" for m, (a, a0) in zip(mats, per))
        verdict = "C1+%s%s" % ("C2+" if c2 else "C2- ", "C3" if c3 else "C3-")
        out.append(f"    {arm:7s} viol {int((v > alpha).sum()):2d}/{len(v):<2d} worst {v.max():.4f} | cert {np.mean([r[f'{arm}{tag}_cert'] for r in rows.values()]):.3f} "
                   f"err|cert {np.nanmean([r[f'{arm}{tag}_cond'] for r in rows.values()]):.3f} | ok {ok:.4f} ({ok / max(ok_s0, 1e-12):.2f}x S0) | {verdict} | " + per_s)
    return out


def load(group: str) -> dict[str, dict]:
    return {p.stem: load_window(ROOT / group, p.stem) for p in sorted((ROOT / group).glob("*.npz"))}


def run_dev():
    dev = load("dev")
    feat = {k: features(w) for k, w in dev.items()}
    print("=== descriptive (dev, 13 windows): verified subsets of the predicted-boundary pairs ===")
    print("  (frac = share of predicted-boundary pairs verified; err = error rate inside; pi = share of true boundaries; covT = share of true predicted boundaries captured)")
    print(f"  {'window':26s} {'n_B':>6s} {'pi_B':>5s} | {'both%':>5s} {'err':>5s} {'pi':>5s} {'covT':>4s} | {'near%':>5s} {'err':>5s} {'pi':>5s} {'covT':>4s} | {'any%':>5s} {'err':>5s} {'pi':>5s} {'covT':>4s} | {'adj>0':>5s}")
    allrows = {}
    for h in specimens(dev):
        cal = {k: w for k, w in dev.items() if w["material"] != h}
        test = {k: w for k, w in dev.items() if w["material"] == h}
        rows = evaluate_bnd(test, feat, calibrate_bnd(cal, feat))
        allrows.update(rows)
        for k, r in rows.items():
            cells = [f"{100 * r[f'{flag}_frac']:5.1f} {r[f'{flag}_err']:5.2f} {r[f'{flag}_pi']:5.2f} {r[f'{flag}_cover_T']:4.2f}" for flag in ("V_both", "V_near", "V_any")]
            print(f"  {k:26s} {r['n_B']:6d} {r['pi_B']:5.2f} | " + " | ".join(cells) + f" | {r['adj_pos_frac']:5.2f}")
    for alpha in ALPHAS:
        print(f"\n=== nested LOSO (calibration = the other two specimens), all 13 held-out windows ===")
        for line in table(allrows, dev, alpha):
            print(line)
    print("\n pi among the lowest-score 10% of predicted-boundary pairs (mean over the 13 windows):")
    for arm in ARMS:
        print(f"    {arm:7s} pi {np.mean([r[f'{arm}_pi10'] for r in allrows.values()]):.3f}  err {np.mean([r[f'{arm}_err10'] for r in allrows.values()]):.3f}")
    json.dump(allrows, open(ROOT / f"dev_nested{'_tol' if ENDPOINT == 'tol' else ''}.json", "w"), indent=1)


def run_frozen():
    """Frozen configuration: cubic envelope = 13 dev windows; hexagonal group = 5 HCP windows (window-level envelope).
    The amendment-3 density rule multiplies the envelopes of specimens below the calibration density range."""
    dev, hcp = load("dev"), load("hcp")
    feat = {**{f"dev_{k}": features(w) for k, w in dev.items()}, **{f"hcp_{k}": features(w) for k, w in hcp.items()}}
    G_c = calibrate_bnd({f"dev_{k}": w for k, w in dev.items()}, feat)
    G_h = calibrate_bnd({f"hcp_{k}": w for k, w in hcp.items()}, feat, single_specimen=True)
    lo_c, lo_h = min(float(w["density"]) for w in dev.values()), min(float(w["density"]) for w in hcp.values())
    stored = json.loads(Path("results/expH/blind_amendment.json").read_text())["rows"]
    blind = load("blind")
    fb = {k: features(w) for k, w in blind.items()}
    rows_b, scales_b = {}, {}
    for m in specimens(blind):
        keys = [k for k in blind if blind[k]["material"] == m]
        hexa = str(blind[keys[0]].get("crystal", "cubic")) == "hexagonal"
        sc = sa.range_scale(float(np.mean([float(blind[k]["density"]) for k in keys])), lo_h if hexa else lo_c)
        scales_b[m] = sc
        rows_b.update(evaluate_bnd({k: blind[k] for k in keys}, fb, G_h if hexa else G_c, sc))
    conf = load("confirm")
    fc = {k: features(w) for k, w in conf.items()}
    sc_c = sa.range_scale(float(np.mean([float(w["density"]) for w in conf.values()])), lo_c)
    rows_c = evaluate_bnd(conf, fc, G_c, 1.0)
    rows_c2 = evaluate_bnd(conf, fc, G_c, sc_c)
    tag = "_tol" if ENDPOINT == "tol" else ""
    print(f"=== BLIND: 24 expF windows, frozen calibration (cubic envelope = 13 dev windows; Ti64 = hexagonal group); endpoint = {ENDPOINT} ===")
    print("  density-rule scale per specimen: " + " ".join(f"{m[:9]} {s:.2f}" for m, s in scales_b.items()))
    for alpha in ALPHAS:
        for line in table(rows_b, blind, alpha):
            print(line)
        t = f"{int(round(alpha * 100)):02d}"
        v0 = np.array([stored[k][f"sa{t}_risk_B"] for k in rows_b])
        ok0 = np.mean([stored[k][f"sa{t}_cert_B"] - stored[k][f"sa{t}_risk_B"] for k in rows_b])
        print(f"    reference: stored STRICT-endpoint SA-CRC rows (pre-registered; Ti64 amendment 1a)  viol {int((v0 > alpha).sum())}/24 worst {v0.max():.4f} | "
              f"cert {np.mean([stored[k][f'sa{t}_cert_B'] for k in rows_b]):.3f} | ok {ok0:.4f}")
    print(f"\n=== CONFIRMATION: 2 Zircaloy-beta windows, frozen cubic calibration; endpoint = {ENDPOINT} ===")
    for alpha in ALPHAS:
        print(f"  without the density rule (scale 1):")
        for line in table(rows_c, conf, alpha):
            print(line)
        print(f"  with the density rule (scale {sc_c:.2f}):")
        for line in table(rows_c2, conf, alpha):
            print(line)
    for name, rows in (("blind", rows_b), ("confirm", rows_c)):
        print(f"\n {name}: pi among the lowest-score 10%: " + "  ".join(f"{arm} {np.mean([r[f'{arm}_pi10'] for r in rows.values()]):.3f}" for arm in ARMS))
        print(f" {name}: verified subsets: " + " | ".join(
            f"{flag} frac {100 * np.mean([r[f'{flag}_frac'] for r in rows.values()]):.1f}% err {np.nanmean([r[f'{flag}_err'] for r in rows.values()]):.2f} pi {np.nanmean([r[f'{flag}_pi'] for r in rows.values()]):.2f}"
            for flag in ("V_both", "V_near", "V_any")))
    print("\n per blind specimen, V_both / V_near: " + " | ".join(
        f"{m[:9]} both {100 * np.mean([r['V_both_frac'] for k, r in rows_b.items() if blind[k]['material'] == m]):.1f}% (err {np.nanmean([r['V_both_err'] for k, r in rows_b.items() if blind[k]['material'] == m]):.2f})"
        f" near {100 * np.mean([r['V_near_frac'] for k, r in rows_b.items() if blind[k]['material'] == m]):.1f}% (err {np.nanmean([r['V_near_err'] for k, r in rows_b.items() if blind[k]['material'] == m]):.2f})" for m in specimens(blind)))
    print(" per confirmation window (S0): " + " | ".join(
        f"{k[-13:]} strict err of all B {float(conf[k]['pair_err'][conf[k]['pair_bnd']].mean()):.2f} tol err of all B {float(conf[k]['pair_err_tol'][conf[k]['pair_bnd']].mean()):.2f}"
        for k in conf))
    json.dump({"endpoint": ENDPOINT, "blind": rows_b, "confirm": rows_c, "confirm_density_rule": rows_c2, "scales": {"blind": scales_b, "confirm": sc_c}},
              open(ROOT / f"frozen_eval{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    ENDPOINT = sys.argv[2] if len(sys.argv) > 2 else "strict"
    {"dev": run_dev, "frozen": run_frozen}[mode]()
