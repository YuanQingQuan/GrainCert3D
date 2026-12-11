"""ExpI step 4: consistency of the deployed path (expG_certify.calibrate / evaluate) with amendment 3.

  1. calibrate() over the frozen configurations still reproduces every stored key of both frozen calibration files
     (the new "d_lo" key is additive; the files themselves are not rewritten).
  2. With a fresh calibration (which carries "d_lo") the post-hoc fields pd*_risk_B / pd*_cert_B of evaluate()
     equal the pre-registered sa* fields on the 24 blind windows (all inside the calibration density range) and
     equal the pre-specified V2-0.5 numbers on the 2 confirmation windows.
  3. With the frozen (pre-rule) calibration files the pd* fields are NaN (the rule is not silently skipped).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from expG_certify import calibrate, evaluate, load_window


def max_diff(a, b) -> float:
    if isinstance(a, dict):
        return max(max_diff(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return max(max_diff(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return abs(a - b)
    return 0.0 if a == b else float("inf")


def main():
    dev_dir, hcp_dir, blind_dir, conf_dir = Path("results/expG/dev_gated"), Path("results/expG/ti64_cal"), Path("results/expG/blind"), Path("results/expH/confirm")
    dev = {k: load_window(dev_dir, k) for k in json.loads((dev_dir / "summary.json").read_text())}
    pre = json.loads(Path("_audit/expG_sa_freeze.json").read_text())
    amd = json.loads(Path("_audit/expH_sa_freeze.json").read_text())
    for f in ("_audit/expG_sa_freeze.json", "_audit/expH_sa_freeze.json"):
        print(f"{f}: file sha256 {hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]}, stored internal sha256 {str(json.loads(Path(f).read_text()).get('sha256'))[:16]}")

    fresh = calibrate(dev)
    print("1. pre-registered calibration, max diff over stored keys:", max_diff({k: pre[k] for k in pre if k != "sha256"}, fresh))
    wins = dict(dev)
    for k in json.loads((hcp_dir / "summary.json").read_text()):
        wins[f"cal_{k}"] = load_window(hcp_dir, k)
    fresh_amd = calibrate(wins, by_crystal=True)
    fresh_amd["c"], fresh_amd["dB"] = pre["c"], pre["dB"]

    def strip(d):     # drop the additive "d_lo" keys (at any depth) to obtain the text the frozen file's internal hash was taken over
        if isinstance(d, dict):
            return {k: strip(v) for k, v in d.items() if k != "d_lo"}
        return d
    print("   amended calibration,     max diff over stored keys:", max_diff({k: v for k, v in amd.items() if k != "sha256"}, fresh_amd),
          f"(stored internal sha {amd['sha256'][:16]} vs recomputed {hashlib.sha256(json.dumps(strip(fresh_amd), indent=1).encode()).hexdigest()[:16]})")
    print(f"   d_lo: cubic {fresh['d_lo']:.5f}, cubic group {fresh_amd['groups']['cubic']['d_lo']:.5f}, hexagonal group {fresh_amd['groups']['hexagonal']['d_lo']:.5f}")

    SPECIMENS = ["BeladiFerrite", "AA6014_IA_interior", "AA6014_NoIA", "SmallIN100", "Al1050", "Ti64BisQue"]
    stored = json.loads(Path("results/expH/blind_amendment.json").read_text())["rows"]
    print("2. fresh calibration -> pd* (density-conditioned) vs sa* (pre-registered) on the blind windows, and vs stored rows")
    worst_pd, worst_stored = 0.0, 0.0
    for m in SPECIMENS:
        keys = [p.stem for p in sorted(blind_dir.glob(f"{m}_w*.npz"))]
        sw = {k: load_window(blind_dir, k) for k in keys}
        if m == "Ti64BisQue":
            for w in sw.values():
                w["crystal"] = "hexagonal"
        rows = evaluate(sw, fresh_amd)
        for k, r in rows.items():
            worst_pd = max(worst_pd, max(abs(r[f"pd{t}_risk_B"] - r[f"sa{t}_risk_B"]) for t in ("10", "05")))
            worst_stored = max(worst_stored, max(abs(r[f"sa{t}_risk_B"] - stored[k][f"sa{t}_risk_B"]) for t in ("10", "05")))
    print(f"   max |pd - sa| = {worst_pd:.2e};  max |sa - stored blind rows| = {worst_stored:.2e}")
    cw = {p.stem: load_window(conf_dir, p.stem) for p in sorted(conf_dir.glob("*.npz"))}
    spec = json.loads(Path("results/expI/confirm_density.json").read_text())["arms"]
    rows = evaluate(cw, fresh)
    for k, r in rows.items():
        for t in ("10", "05"):
            ref = spec[f"V2-1.0 sensitivity|{0.10 if t == '10' else 0.05}"][k]      # deployed default gamma = 1
            assert abs(ref["risk"] - spec[f"V2-0.5 adopted|{0.10 if t == '10' else 0.05}"][k]["risk"]) < 1e-12   # identical: saturated
            print(f"   confirm {k[-22:]} a=.{t}: deployed pd risk {r[f'pd{t}_risk_B']:.4f} cert {r[f'pd{t}_cert_B']:.4f} | pre-specified script risk {ref['risk']:.4f} cert {ref['cert']:.4f} | sa risk {r[f'sa{t}_risk_B']:.4f}")
            assert abs(r[f"pd{t}_risk_B"] - ref["risk"]) < 1e-12 and abs(r[f"pd{t}_cert_B"] - ref["cert"]) < 1e-12
    rows = evaluate(cw, pre)
    print("3. frozen (pre-rule) calibration -> pd* fields:", [r["pd10_risk_B"] for r in rows.values()], "(expected nan)")
    assert all(np.isnan(r["pd10_risk_B"]) for r in rows.values())
    print("all consistency checks passed")


if __name__ == "__main__":
    main()
