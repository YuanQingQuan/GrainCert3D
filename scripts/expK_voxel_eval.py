"""ExpK step 2: the voxel certificate under a tolerance-aware voxel error (amendment 6).

Endpoint (scoring only): tol_err3 = strictly wrong (pre-registered voxel error) AND the predicted grain occupies
neither the voxel nor any of its 26 neighbours.  Secondary endpoint: in-plane 8 neighbours (tol_err).
Arms (the two voxel-certificate forms already in the project; nothing else is introduced):
  V0  pre-registered SA-CRC voxel form: score 1 - p_chosen, specimen-level envelope (worst specimen + disagreement +
      Clopper-Pearson), sqrt density scaling for specimens denser than the calibration reference
  W   post-hoc window-level envelope (amendment 1b')
Both are evaluated under the strict error (reference) and under the tolerance-aware error.
  dev    nested LOSO (calibration = the other two specimens)
  blind  frozen configuration (cubic envelope = 13 dev windows; Ti64 = hexagonal group, 5 HCP windows), one run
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

ALPHAS = (0.10, 0.05)
# LightGBM v1 certificate (results/expB/cert_construction_comparison.json; expB's own blind test), per specimen:
# (coverage, singleton)
LGBM = {"BeladiFerrite": (0.9015, 0.938), "AA6014_IA_interior": (0.978, 0.985), "AA6014_NoIA": (0.971, 0.987),
        "SmallIN100": (0.852, 0.912), "Al1050": (0.961, 0.981), "Ti64BisQue": (0.916, 0.671)}


def error(w: dict, endpoint: str) -> np.ndarray:
    return {"strict": w["vox_wrong"], "tol": w["vox_tol_err"], "tol3": w["vox_tol_err3"]}[endpoint].astype(bool)


def envelopes(cal: dict[str, dict], endpoint: str, single_specimen: bool) -> dict:
    """Specimen-level envelope (window-level if the group holds a single specimen) + window-level envelope + density."""
    mats = sorted({w["material"] for w in cal.values()})
    units = [[k] for k in cal] if (single_specimen or len(mats) == 1) else [[k for k in cal if cal[k]["material"] == m] for m in mats]

    def tails(groups):
        return [sa.lower_tail(np.concatenate([1.0 - cal[k]["vox_p_chosen"] for k in ks]), np.concatenate([error(cal[k], endpoint) for k in ks]))
                for ks in groups]
    return {"G": sa.envelope(tails(units), n_min=2000), "G_w": sa.envelope(tails([[k] for k in cal]), n_min=2000),
            "d_ref": float(np.mean([float(w["density"]) for w in cal.values()]))}


def evaluate_group(test: dict[str, dict], cal: dict[str, dict], single: bool) -> dict[str, dict]:
    """Every (endpoint, arm) combination; thresholds use ONLY unlabelled scores, the density and the calibration windows."""
    rows = {}
    envs = {ep: envelopes(cal, ep, single) for ep in ("strict", "tol", "tol3")}
    d_test = float(np.mean([float(w["density"]) for w in test.values()]))      # specimen-level, as in expG_certify.evaluate
    for k, w in test.items():
        s = 1.0 - w["vox_p_chosen"]
        r = {"material": w["material"], "n": int(len(s))}
        for ep in ("strict", "tol", "tol3"):
            e = error(w, ep)
            for arm, key in (("V0", "G"), ("W", "G_w")):
                env = envs[ep]
                ratio = float(np.sqrt(max(d_test / env["d_ref"], 1.0)))
                for alpha in ALPHAS:
                    tag = f"{int(round(alpha * 100)):02d}"
                    tau = sa.sa_threshold(s, env[key], alpha, ratio)
                    c = (s <= tau) if tau >= 0 else np.zeros(len(s), bool)
                    r[f"{arm}_{ep}_{tag}_risk"] = float((c & e).mean())
                    r[f"{arm}_{ep}_{tag}_singleton"] = float(c.mean())
                    r[f"{arm}_{ep}_{tag}_strict_risk"] = float((c & error(w, "strict")).mean())
            r[f"err_{ep}_all"] = float(e.mean())
        rows[k] = r
    return rows


def table(rows: dict[str, dict], alpha: float, title: str) -> list[str]:
    tag = f"{int(round(alpha * 100)):02d}"
    mats = sorted({r["material"] for r in rows.values()})
    out = [f"  {title}  alpha = {alpha:.2f}   (viol = windows with realized risk > alpha; cov = tolerance-aware coverage; strict cov = strict coverage of the SAME certified set)"]
    for arm in ("V0", "W"):
        for ep in ("strict", "tol", "tol3"):
            v = np.array([r[f"{arm}_{ep}_{tag}_risk"] for r in rows.values()])
            sing = np.mean([r[f"{arm}_{ep}_{tag}_singleton"] for r in rows.values()])
            sc = 1 - np.mean([r[f"{arm}_{ep}_{tag}_strict_risk"] for r in rows.values()])
            per = " ".join(f"{m[:9]} sing {np.mean([r[f'{arm}_{ep}_{tag}_singleton'] for k, r in rows.items() if r['material'] == m]):.3f}" for m in mats)
            out.append(f"    {arm} calibrated on {ep:6s} viol {int((v > alpha).sum()):2d}/{len(v):<2d} worst {v.max():.4f} | cov {1 - v.mean():.4f} strict cov {sc:.4f} "
                       f"singleton {sing:.4f} | {per}")
    return out


def load(group: str) -> dict[str, dict]:
    return {p.stem: load_window(Path("results/expJ") / group, p.stem) for p in sorted((Path("results/expJ") / group).glob("*.npz"))}


def run_dev():
    dev = load("dev")
    rows = {}
    for h in sorted({w["material"] for w in dev.values()}):
        cal = {k: w for k, w in dev.items() if w["material"] != h}
        test = {k: w for k, w in dev.items() if w["material"] == h}
        rows.update(evaluate_group(test, cal, single=False))
    print("=== dev nested LOSO, 13 held-out windows: voxel certificate under the three endpoints ===")
    print("  mean voxel error over all hidden voxels: " + " | ".join(f"{ep} " + " ".join(f"{m[:9]} {np.mean([r[f'err_{ep}_all'] for r in rows.values() if r['material'] == m]):.4f}" for m in sorted({r['material'] for r in rows.values()})) for ep in ("strict", "tol", "tol3")))
    for alpha in ALPHAS:
        for line in table(rows, alpha, "all 13 windows"):
            print(line)
    for h in sorted({r["material"] for r in rows.values()}):
        rs = {k: r for k, r in rows.items() if r["material"] == h}
        for alpha in ALPHAS[:1]:
            for line in table(rs, alpha, f"held out {h}"):
                print(line)
    json.dump(rows, open("results/expK/voxel_dev.json", "w"), indent=1)


def run_blind():
    dev, hcp, blind = load("dev"), load("hcp"), load("blind")
    rows = {}
    for m in sorted({w["material"] for w in blind.values()}):
        keys = [k for k in blind if blind[k]["material"] == m]
        hexa = str(blind[keys[0]].get("crystal", "cubic")) == "hexagonal"
        rows.update(evaluate_group({k: blind[k] for k in keys}, hcp if hexa else dev, single=hexa))
    stored = json.loads(Path("results/expH/blind_amendment.json").read_text())["rows"]
    d_v0 = max(abs(rows[k]["V0_strict_10_singleton"] - stored[k]["sa10_sqrt_singleton"]) for k in rows)
    d_w = max(abs(rows[k]["W_strict_10_singleton"] - stored[k]["wv10_singleton"]) for k in rows)
    d_r = max(abs((1 - rows[k]["V0_strict_10_risk"]) - stored[k]["sa10_sqrt_coverage"]) for k in rows)
    print(f"consistency: strict-endpoint V0 / W reproduce the stored pre-registered / amendment-1b' rows (max abs diff singleton {d_v0:.2e} / {d_w:.2e}, coverage {d_r:.2e})")
    assert max(d_v0, d_w, d_r) < 1e-9
    print("=== BLIND, 24 expF windows, frozen configuration: voxel certificate under the three endpoints ===")
    print("  mean voxel error over all hidden voxels: " + " | ".join(f"{ep} " + " ".join(
        f"{m[:9]} {np.mean([r[f'err_{ep}_all'] for r in rows.values() if r['material'] == m]):.4f}" for m in sorted({r['material'] for r in rows.values()})) for ep in ("strict", "tol", "tol3")))
    for alpha in ALPHAS:
        for line in table(rows, alpha, "all 24 windows"):
            print(line)
    print("\n  per specimen, alpha = 0.10: tolerance-aware V0 (window-level W in brackets) vs stored strict SA-CRC vs frozen expF vs LightGBM v1")
    for m in sorted({r["material"] for r in rows.values()}):
        ks = [k for k in rows if rows[k]["material"] == m]
        n = np.array([rows[k]["n"] for k in ks])
        def avg(field):
            return float(np.average([rows[k][field] for k in ks], weights=n))
        tol_cov, tol_sing = 1 - avg("V0_tol3_10_risk"), avg("V0_tol3_10_singleton")
        strict_cov_same = 1 - avg("V0_tol3_10_strict_risk")
        w_cov, w_sing = 1 - avg("W_tol3_10_risk"), avg("W_tol3_10_singleton")
        sa_sing = float(np.average([stored[k]["sa10_sqrt_singleton"] for k in ks], weights=n))
        sa_cov = float(np.average([stored[k]["sa10_sqrt_coverage"] for k in ks], weights=n))
        base_cov = float(np.average([stored[k]["base_vox_coverage"] for k in ks], weights=n))
        base_sing = float(np.average([stored[k]["base_vox_singleton"] for k in ks], weights=n))
        lc, ls = LGBM[m]
        print(f"    {m[:20]:20s} tolerant V0 cov {tol_cov:.4f} singleton {tol_sing:.3f} (strict cov of the same set {strict_cov_same:.4f}) | W {w_cov:.4f}/{w_sing:.3f} "
              f"| strict SA-CRC {sa_cov:.4f}/{sa_sing:.3f} | frozen expF {base_cov:.4f}/{base_sing:.3f} | LightGBM v1 {lc:.4f}/{ls:.3f}")
    json.dump(rows, open("results/expK/voxel_blind.json", "w"), indent=1)


if __name__ == "__main__":
    {"dev": run_dev, "blind": run_blind}[sys.argv[1] if len(sys.argv) > 1 else "dev"]()
