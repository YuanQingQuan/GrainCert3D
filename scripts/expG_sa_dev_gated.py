"""ExpG step 10a: nested leave-one-specimen-out re-check of the deployed SA-CRC (gated rule), then freeze.

Dev only.  For each held-out specimen the calibration object is built from the two other specimens and the
held-out specimen is evaluated through expG_certify.evaluate, which sees only its unlabelled scores and its
measured-section statistics.  Afterwards the calibration on all three dev specimens is frozen to
_audit/expG_sa_freeze.json; that file is what the blind test consumes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import sa_cert as sa
from expG_certify import calibrate, evaluate, load_window, summarize

DEV = Path("results/expG/dev_gated")
FREEZE = Path("_audit/expG_sa_freeze.json")
MATS = ("PureIron", "E309L", "NIST_IN718")


def main():
    summary = json.loads((DEV / "summary.json").read_text())
    wins = {k: load_window(DEV, k) for k in summary}
    nested = {}
    print("=" * 118)
    print("NESTED LOSO (dev, gated rule): calibration on the two other specimens; held-out specimen = unlabelled scores + measured stats")
    for held in MATS:
        calib = calibrate({k: w for k, w in wins.items() if w["material"] != held})
        test = {k: w for k, w in wins.items() if w["material"] == held}
        rows = evaluate(test, calib)
        nested.update(rows)
        print(f"\n--- held-out {held}:  c={calib['c']:.3f} dB={calib['dB']:.2f} ref_density={calib['ref_density']:.4f}")
        for line in summarize(rows, test):
            print(line)
        print("    per window: " + " | ".join(f"{k.split('_w')[1]}: B {r['sa10_risk_B']:.3f}/{r['sa05_risk_B']:.3f} I {r['sa10_risk_I']:.3f}/{r['sa05_risk_I']:.3f} "
                                             f"cov {r['sa10_sqrt_coverage']:.3f}/{r['sa05_sqrt_coverage']:.3f} int {r['int_coverage']:.3f}" for k, r in rows.items()))
    print("\n" + "=" * 118)
    print("POOLED OVER THE 13 HELD-OUT WINDOWS")
    for line in summarize(nested, wins):
        print(line)

    calib = calibrate(wins)
    text = json.dumps(calib, indent=1)
    calib["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    FREEZE.write_text(json.dumps(calib, indent=1))
    json.dump(nested, open("results/expG/nested_loso_gated.json", "w"), indent=1)
    print(f"\n[FROZEN] {FREEZE}  c={calib['c']:.4f} dB={calib['dB']:.3f} ref_density={calib['ref_density']:.5f} sha256={calib['sha256'][:16]}")
    print("envelope G at selected error-score cut points (tau: G_B / G_I / G_vox):")
    G_B, G_I, G_vox = np.array(calib["pair_G"]["B"]), np.array(calib["pair_G"]["I"]), np.array(calib["vox_G"])
    for t in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
        i = int(np.argmin(np.abs(sa.GRID - t)))
        print(f"    {t:.2f}: {G_B[i]:.3f} / {G_I[i]:.3f} / {G_vox[i]:.4f}")


if __name__ == "__main__":
    main()
