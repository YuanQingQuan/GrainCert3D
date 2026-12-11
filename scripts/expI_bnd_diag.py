"""ExpI step 1 (diagnostic, dev first): what makes the boundary-stratum error rate differ between windows?

For the predicted-boundary stratum B (m_recon >= 5 deg) the certified error rate decomposes as

    P(err | s <= tau, B) = e_F(tau) * (1 - pi(tau)) + e_T(tau) * pi(tau),
    pi(tau) = P(true boundary | s <= tau, B)          (precision of the predicted boundaries among certified pairs)
    e_F     = error rate among spurious predicted boundaries,  e_T = among true ones

and pi depends on the prior  P(T | B) = sensitivity * f_T / f_B,  f_T ~ D (measured-section density, label-free),
f_B = predicted-boundary fraction (label-free).  This script prints every factor per window for the dev windows
(the only windows allowed to inform a design) and, separately, for the blind / confirmation windows (descriptive).
No threshold, constant or envelope is chosen here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from expG_certify import load_window

GROUPS = {
    "dev": Path("results/expG/dev_gated"),
    "blind": Path("results/expG/blind"),
    "confirm": Path("results/expH/confirm"),
    "hcp_cal": Path("results/expG/ti64_cal"),
}
QS = (0.05, 0.10, 0.20)


def factors(w: dict) -> dict:
    b = w["pair_bnd"].astype(bool)
    err = w["pair_err"].astype(bool)
    t = w["pair_m_true"] >= 5.0
    s = 1.0 - w["pair_p_agree"]
    n = len(b)
    out = {"D": float(w["density"]), "n": int(n), "n_B": int(b.sum()), "f_B": float(b.mean()), "f_T": float(t.mean()),
           "kappa": float(t.mean() / max(w["density"], 1e-12)), "x": float(w["density"] / max(b.mean(), 1e-12)),
           "sens": float(b[t].mean()), "prec": float(t[b].mean()),
           "e_B": float(err[b].mean()), "e_F": float(err[b & ~t].mean()) if (b & ~t).any() else float("nan"),
           "e_T": float(err[b & t].mean()) if (b & t).any() else float("nan")}
    sb, eb, tb = s[b], err[b], t[b]
    order = np.argsort(sb, kind="stable")
    for q in QS:
        k = max(int(round(q * len(sb))), 1)
        idx = order[:k]
        out[f"g@{q}"] = float(eb[idx].mean())
        out[f"pi@{q}"] = float(tb[idx].mean())
        out[f"eF@{q}"] = float(eb[idx][~tb[idx]].mean()) if (~tb[idx]).any() else float("nan")
        out[f"eT@{q}"] = float(eb[idx][tb[idx]].mean()) if tb[idx].any() else float("nan")
    return out


def main(groups=("dev", "blind", "confirm", "hcp_cal")):
    report = {}
    for g in groups:
        folder = GROUPS[g]
        keys = [p.stem for p in sorted(folder.glob("*.npz"))]
        wins = {k: load_window(folder, k) for k in keys}
        print(f"\n=== {g}: {len(wins)} windows ===")
        print(f"{'window':44s} {'D':>6s} {'f_B':>6s} {'f_T':>6s} {'kap':>5s} {'x':>5s} {'sens':>5s} {'prec':>5s} "
              f"{'e_B':>5s} {'e_F':>5s} {'e_T':>5s} | " + " | ".join(f" g@{q:<4} pi@{q:<4} eF@{q:<4} eT@{q:<4}" for q in QS))
        rows = {}
        for k, w in wins.items():
            f = factors(w)
            rows[k] = f
            print(f"{k[:44]:44s} {f['D']:6.4f} {f['f_B']:6.4f} {f['f_T']:6.4f} {f['kappa']:5.2f} {f['x']:5.2f} {f['sens']:5.2f} {f['prec']:5.2f} "
                  f"{f['e_B']:5.2f} {f['e_F']:5.2f} {f['e_T']:5.2f} | "
                  + " | ".join(f" {f[f'g@{q}']:6.3f} {f[f'pi@{q}']:7.3f} {f[f'eF@{q}']:6.3f} {f[f'eT@{q}']:6.3f}" for q in QS))
        mats = sorted({w["material"] for w in wins.values()})
        print("  specimen means:")
        for m in mats:
            rs = [f for k, f in rows.items() if wins[k]["material"] == m]
            print(f"    {m[:22]:22s} D {np.mean([f['D'] for f in rs]):.4f} f_B {np.mean([f['f_B'] for f in rs]):.4f} x {np.mean([f['x'] for f in rs]):.2f} "
                  f"sens {np.mean([f['sens'] for f in rs]):.2f} prec {np.mean([f['prec'] for f in rs]):.2f} "
                  + " ".join(f"[q={q}: g {np.mean([f[f'g@{q}'] for f in rs]):.3f} pi {np.mean([f[f'pi@{q}'] for f in rs]):.3f} "
                             f"eF {np.nanmean([f[f'eF@{q}'] for f in rs]):.3f} eT {np.nanmean([f[f'eT@{q}'] for f in rs]):.3f}]" for q in QS))
        report[g] = rows
    json.dump(report, open("results/expI/bnd_diag.json", "w"), indent=1)


if __name__ == "__main__":
    Path("results/expI").mkdir(exist_ok=True)
    main(tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("dev", "blind", "confirm", "hcp_cal"))
