"""Gate C: unified Beladi 12-window benchmark table + gate audit aggregation.

Aggregates only already-frozen/validated artifacts; computes nothing new on
hidden data except combining numbers:
  - qrbsa_beladi_local_training.json : nearest / bounded_flow / qrbsa per-window
  - shell_test_blind.json            : ShellCert certificate metrics on Beladi
  - polymicros audit                 : ROGSH non-injectivity (representation failure)
Outputs results/expC/unified_beladi_benchmark.json and results/expC/gate_audit.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("results/expC")
OUT.mkdir(parents=True, exist_ok=True)


def aggregate_qrbsa():
    d = json.loads(Path("results/exp4/qrbsa_beladi_local_training.json").read_text())
    agg = {}
    for r in d["rows"]:
        for m, s in r["scores"].items():
            if not isinstance(s, dict):
                continue
            a = agg.setdefault(m, {"hidden_deg": [], "strict_f1": [], "c2": [], "contact_f1": []})
            if np.isfinite(s.get("hidden_deg", np.nan)):
                a["hidden_deg"].append(s["hidden_deg"])
            if np.isfinite(s.get("strict_f1", np.nan)):
                a["strict_f1"].append(s["strict_f1"])
            c2 = s.get("c2_rmse_zyx")
            if c2 is not None and np.isfinite(np.mean(c2)):
                a["c2"].append(float(np.mean(c2)))
            if np.isfinite(s.get("contact_f1", np.nan)):
                a["contact_f1"].append(s["contact_f1"])
    out = {}
    for m, v in agg.items():
        out[m] = {"mean_angle_deg": float(np.mean(v["hidden_deg"])) if v["hidden_deg"] else None,
                  "p_strict_f1": float(np.mean(v["strict_f1"])) if v["strict_f1"] else None,
                  "c2_rmse": float(np.mean(v["c2"])) if v["c2"] else None,
                  "contact_f1": float(np.mean(v["contact_f1"])) if v["contact_f1"] else None,
                  "n_windows": len(v["strict_f1"])}
    out["_training"] = {"seconds": d["training"]["seconds"], "peak_bytes": d["training"]["peak_bytes"],
                        "device": d["device"], "steps": d["steps"]}
    return out


def shellcert_beladi():
    p = Path("results/expB/shell_test_blind.json")
    if not p.exists():
        return {"status": "blind test not finished"}
    d = json.loads(p.read_text())
    b = d.get("BeladiFerrite", {}).get("pooled", {})
    return {"coverage": b.get("coverage"), "singleton_frac": b.get("singleton_frac"),
            "auroc": b.get("auroc"), "base_correct1": b.get("base_rate"),
            "certified_precision": b.get("certified_precision"),
            "note": "certificate metrics; ShellCert does not alter the point reconstruction in v1"}


def polymicros_audit():
    p = Path("results/exp4/polymicros_beladi_orientation_audit.json")
    if not p.exists():
        return {"status": "missing"}
    d = json.loads(p.read_text())
    out = {"note": "ROGSH 3-channel code invariant under z90 sample rotation; exact-code lookup audit",
           "scope": "arXiv:2506.11055v1 + public code commit 9fb97e16"}
    for key in ("z90", "nearest", "lookup", "exact"):
        if key in d:
            out[key] = d[key]
    if "summary" in d:
        out["summary"] = d["summary"]
    return out


def main():
    table = {
        "benchmark": "Beladi ferrite, 12 disjoint 64^3 windows, 4x protocol, common hidden support, 5-degree segmentation",
        "point_reconstruction": aggregate_qrbsa(),
        "shellcert_certificate": shellcert_beladi(),
        "polymicros_representation_audit": polymicros_audit(),
    }
    (OUT / "unified_beladi_benchmark.json").write_text(json.dumps(table, indent=2, allow_nan=True))
    print('wrote', OUT / 'unified_beladi_benchmark.json')


if __name__ == "__main__":
    main()
