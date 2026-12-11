"""ExpG step 7 (dev only): nested leave-one-specimen-out evaluation of SA-CRC through the deployed code path.

Uses src/sa_cert.py (the exact functions the blind test will call).  Calibration = OOF data of the two other
dev specimens; test = all windows of the held-out specimen; the test specimen contributes ONLY its
unlabelled scores and its measured-section boundary density.

Pair certificate : strata B (predicted boundary pair, m_recon >= 5 deg) / I (interior); interior risk
                   rescaled by the measured boundary-pair density ratio (>= 1).
Voxel certificate: error score 1 - p_chosen under the frozen gated rule; density scale 1 / sqrt / linear.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import sa_cert as sa
from expG_nested_loso import MATS, boundary_density
from expG_pair_score import TOL, load_all
from expG_voxel_interval import vox_arrays

OOF = Path("results/expG/oof_dev")
OUT = Path("results/expG")
ALPHAS = (0.10, 0.05)


def main():
    W, origins = load_all()
    keys = sorted(W)
    dens = {k: boundary_density(W[k]["material"], origins[k]) for k in keys}
    P = {k: vox_arrays(OOF / f"{k}.npz") for k in keys}
    scores = {"frozen": {k: 1.0 - W[k]["p_agree"] for k in keys}}
    summary = {}

    print("=" * 118)
    print("PAIR CERTIFICATE (nested LOSO).  risk = P(certified AND |m_recon - m_true| > 5 deg) inside the stratum")
    for name, S in scores.items():
        for alpha in ALPHAS:
            for scheme in ("pooled", "sa", "sa+density", "sa+density+window"):
                rows = {}
                for held in MATS:
                    cal = [k for k in keys if W[k]["material"] != held]
                    test = [k for k in keys if W[k]["material"] == held]
                    held_dens = float(np.mean([dens[k] for k in test]))
                    tau = {}
                    for st, is_b in (("B", True), ("I", False)):
                        s_cal = [S[k][W[k]["bnd"] == is_b] for k in cal]
                        e_cal = [W[k]["err"][W[k]["bnd"] == is_b] for k in cal]
                        if scheme == "pooled":
                            tau[st] = sa.crc_pooled([1.0 - W[k]["p_agree"][W[k]["bnd"] == is_b] for k in cal], e_cal, alpha)
                            continue
                        tails = []
                        for m in sorted({W[k]["material"] for k in cal}):
                            ks = [k for k in cal if W[k]["material"] == m]
                            tails.append(sa.lower_tail(np.concatenate([S[k][W[k]["bnd"] == is_b] for k in ks]),
                                                       np.concatenate([W[k]["err"][W[k]["bnd"] == is_b] for k in ks])))
                        g = sa.envelope(tails)
                        scale = 1.0
                        if scheme.startswith("sa+density") and st == "I":
                            scale = max(held_dens / float(np.mean([dens[k] for k in cal])), 1.0)
                        if scheme.endswith("window"):
                            tau[st] = {k: sa.sa_threshold(S[k][W[k]["bnd"] == is_b], g, alpha, scale) for k in test}   # unlabelled
                        else:
                            s_test = np.concatenate([S[k][W[k]["bnd"] == is_b] for k in test])      # unlabelled
                            tau[st] = sa.sa_threshold(s_test, g, alpha, scale)
                    for k in test:
                        d = W[k]
                        r = {}
                        tau_k = {st: (t[k] if isinstance(t, dict) else t) for st, t in tau.items()}
                        cert = np.zeros(len(d["err"]), bool)
                        for st, mask in (("B", d["bnd"]), ("I", ~d["bnd"])):
                            c = S[k][mask] <= tau_k[st]
                            cert[mask] = c
                            e = d["err"][mask].astype(bool)
                            r[f"risk_{st}"] = float((c & e).mean())
                            r[f"cert_{st}"] = float(c.mean())
                            r[f"auc_{st}"] = float(roc_auc_score(e, S[k][mask]))
                            r[f"tau_{st}"] = tau_k[st]
                        sp = d["spur"]
                        r["spur_n"] = int(sp.sum())
                        r["spur_flag"] = float((~cert[sp]).mean()) if sp.any() else float("nan")
                        rows[k] = r
                summary[f"pair_{name}_a{alpha}_{scheme}"] = rows
                rb = np.array([r["risk_B"] for r in rows.values()])
                ri = np.array([r["risk_I"] for r in rows.values()])
                spur_n = np.array([r["spur_n"] for r in rows.values()])
                spur_f = np.array([r["spur_flag"] for r in rows.values()])
                print(f"\n{scheme:11s} score={name:6s} alpha={alpha:.2f} | windows violating alpha: B={int((rb > alpha).sum()):2d}/13 I={int((ri > alpha).sum()):2d}/13 | "
                      f"max risk B={rb.max():.4f} I={ri.max():.4f} | mean certified B={np.mean([r['cert_B'] for r in rows.values()]):.3f} "
                      f"I={np.mean([r['cert_I'] for r in rows.values()]):.3f} | spurious flagged={float((spur_f * spur_n).sum() / spur_n.sum()):.3f}")
                for m in MATS:
                    rs = [r for k, r in rows.items() if W[k]["material"] == m]
                    print(f"   {m:12s} tau(B,I)=({rs[0]['tau_B']:.3f},{rs[0]['tau_I']:.3f}) | risk B max={max(r['risk_B'] for r in rs):.4f} I max={max(r['risk_I'] for r in rs):.4f} | "
                          f"cert B={np.mean([r['cert_B'] for r in rs]):.3f} I={np.mean([r['cert_I'] for r in rs]):.3f} | "
                          f"P(err|cert) B={(sum(r['risk_B'] for r in rs) / max(sum(r['cert_B'] for r in rs), 1e-9)):.3f} | "
                          f"spurious flagged={sum(r['spur_flag'] * r['spur_n'] for r in rs) / sum(r['spur_n'] for r in rs):.3f} | AUROC(B,I)=({np.mean([r['auc_B'] for r in rs]):.3f},{np.mean([r['auc_I'] for r in rs]):.3f})")

    print("\n" + "=" * 118)
    print("VOXEL CERTIFICATE (nested LOSO).  risk = P(certified AND wrong) = 1 - coverage; frozen gated swap rule")
    for alpha in ALPHAS:
        for scheme in ("pooled", "sa", "sa+sqrt", "sa+density"):
            rows = {}
            for held in MATS:
                cal = [k for k in keys if W[k]["material"] != held]
                test = [k for k in keys if W[k]["material"] == held]
                held_dens = float(np.mean([dens[k] for k in test]))
                s_cal = [1.0 - P[k][0] for k in cal]
                e_cal = [P[k][1] for k in cal]
                if scheme == "pooled":
                    tau = sa.crc_pooled(s_cal, e_cal, alpha)
                else:
                    tails = [sa.lower_tail(np.concatenate([1.0 - P[k][0] for k in cal if W[k]["material"] == m]),
                                           np.concatenate([P[k][1] for k in cal if W[k]["material"] == m]))
                             for m in sorted({W[k]["material"] for k in cal})]
                    g = sa.envelope(tails, n_min=2000)
                    ratio = max(held_dens / float(np.mean([dens[k] for k in cal])), 1.0)
                    scale = {"sa": 1.0, "sa+sqrt": float(np.sqrt(ratio)), "sa+density": float(ratio)}[scheme]
                    s_test = np.concatenate([1.0 - P[k][0] for k in test])            # unlabelled
                    tau = sa.sa_threshold(s_test, g, alpha, scale)
                for k in test:
                    p, e, _ = P[k]
                    c = (1.0 - p) <= tau if tau >= 0 else np.zeros(len(p), bool)
                    rows[k] = {"tau": tau, "coverage": float(1 - ((c) & (e > 0)).mean()), "singleton": float(c.mean())}
            summary[f"vox_{scheme}_a{alpha}"] = rows
            cov = np.array([r["coverage"] for r in rows.values()])
            sing = np.array([r["singleton"] for r in rows.values()])
            print(f"\n{scheme:11s} alpha={alpha:.2f} | windows with coverage < 1-alpha: {int((cov < 1 - alpha).sum()):2d}/13 | min coverage={cov.min():.4f} mean={cov.mean():.4f} | mean singleton={sing.mean():.4f}")
            for m in MATS:
                rs = [r for k, r in rows.items() if W[k]["material"] == m]
                print(f"   {m:12s} tau={rs[0]['tau']:.3f} coverage min={min(r['coverage'] for r in rs):.4f} mean={np.mean([r['coverage'] for r in rs]):.4f} | singleton={np.mean([r['singleton'] for r in rs]):.4f}")
    json.dump(summary, open(OUT / "nested_loso_sa_cert.json", "w"), indent=1)


if __name__ == "__main__":
    main()
