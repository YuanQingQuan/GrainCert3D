"""ExpH step 2 (post-hoc amendment, see _audit/expH_amendment.md): symmetry-group SA-CRC on the blind windows.

Calibration = the 13 dev windows (cubic) + the disjoint HCP windows of the published Ti64 R3 volume.
Envelopes are conditional on the crystal point group, so every cubic blind specimen keeps exactly the frozen
cubic calibration (verified field by field against the pre-registered run); only the HCP specimen changes.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from expG_certify import ALPHAS, calibrate, evaluate, load_window

SPECIMENS = ["BeladiFerrite", "AA6014_IA_interior", "AA6014_NoIA", "SmallIN100", "Al1050", "Ti64BisQue"]
PREREG_FIELDS = ["sa10_risk_B", "sa10_risk_I", "sa05_risk_B", "sa05_risk_I", "sa10_sqrt_coverage", "sa10_sqrt_singleton",
                 "sa05_sqrt_coverage", "sa05_sqrt_singleton", "sa10_cert_B", "sa10_cert_I", "sa05_cert_B", "sa05_cert_I",
                 "sa10_spur_flag", "sa05_spur_flag", "int_coverage", "int_width", "base10_risk_B", "base_vox_coverage"]


def main():
    dev_dir, hcp_dir, blind_dir = Path("results/expG/dev_gated"), Path("results/expG/ti64_cal"), Path("results/expG/blind")
    wins = {k: load_window(dev_dir, k) for k in json.loads((dev_dir / "summary.json").read_text())}
    for k in json.loads((hcp_dir / "summary.json").read_text()):
        wins[f"cal_{k}"] = load_window(hcp_dir, k)
    calib = calibrate(wins, by_crystal=True)
    assert calib["groups"]["cubic"]["n_units"] == 3 and calib["groups"]["hexagonal"]["units"] == "window"
    # the gradient interval is not part of the amendment: keep the pre-registered scalars (cubic dev windows only)
    frozen = json.loads(Path("_audit/expG_sa_freeze.json").read_text())
    calib["c"], calib["dB"] = frozen["c"], frozen["dB"]
    text = json.dumps(calib, indent=1)
    calib["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    Path("_audit/expH_sa_freeze.json").write_text(json.dumps(calib, indent=1))
    print(f"[frozen amendment] cubic group units={calib['groups']['cubic']['n_units']} specimens, ref_density={calib['groups']['cubic']['ref_density']:.4f} | "
          f"hexagonal group units={calib['groups']['hexagonal']['n_units']} windows, ref_density={calib['groups']['hexagonal']['ref_density']:.4f} | sha256={calib['sha256'][:16]}")

    first = json.loads(Path("results/expG/blind_sa_cert.json").read_text())["rows"]
    all_rows, all_wins, max_diff = {}, {}, 0.0
    for name in SPECIMENS:
        keys = [p.stem for p in sorted(blind_dir.glob(f"{name}_w*.npz"))]
        sw = {k: load_window(blind_dir, k) for k in keys}
        if name == "Ti64BisQue":
            for w in sw.values():
                w["crystal"] = "hexagonal"
        rows = evaluate(sw, calib)
        all_rows.update(rows)
        all_wins.update(sw)
        if name != "Ti64BisQue":
            d = max(abs(rows[k][f] - first[k][f]) for k in rows for f in PREREG_FIELDS)
            max_diff = max(max_diff, d)
        else:
            print("\n=== Ti64BisQue under the hexagonal-group envelope (post-hoc amendment 1a) ===")
            for k, r in rows.items():
                print(f"  {k}: voxel coverage a=.10 {first[k]['sa10_sqrt_coverage']:.4f} -> {r['sa10_sqrt_coverage']:.4f} (singleton {first[k]['sa10_sqrt_singleton']:.3f} -> {r['sa10_sqrt_singleton']:.3f}) | "
                      f"a=.05 {first[k]['sa05_sqrt_coverage']:.4f} -> {r['sa05_sqrt_coverage']:.4f} (singleton {first[k]['sa05_sqrt_singleton']:.3f} -> {r['sa05_sqrt_singleton']:.3f}) | "
                      f"pair B {first[k]['sa10_risk_B']:.4f}->{r['sa10_risk_B']:.4f}, I {first[k]['sa10_risk_I']:.4f}->{r['sa10_risk_I']:.4f} (a=.10) | "
                      f"B {first[k]['sa05_risk_B']:.4f}->{r['sa05_risk_B']:.4f}, I {first[k]['sa05_risk_I']:.4f}->{r['sa05_risk_I']:.4f} (a=.05) | "
                      f"spurious flagged {first[k]['sa10_spur_flag']:.3f}->{r['sa10_spur_flag']:.3f} | group={r['envelope_group']} ratio={r['density_ratio']:.2f}")
    print(f"\ncubic blind windows: max |amended - pre-registered| over {len(PREREG_FIELDS)} fields = {max_diff:.2e}  (0 = unchanged)")

    n = len(all_rows)
    print("\n" + "=" * 100)
    print("ENDPOINTS after amendment 1a (A2 for Ti64 now uses the hexagonal-group envelope; everything cubic unchanged)")
    for label, f, lim, below in (("A1 pair B a=.10", "sa10_risk_B", 0.10, False), ("A1 pair I a=.10", "sa10_risk_I", 0.10, False),
                                 ("A1 pair B a=.05", "sa05_risk_B", 0.05, False), ("A1 pair I a=.05", "sa05_risk_I", 0.05, False),
                                 ("A2 voxel cov>=.90", "sa10_sqrt_coverage", 0.90, True), ("A2 voxel cov>=.95", "sa05_sqrt_coverage", 0.95, True),
                                 ("A4 interval cov>=.90", "int_coverage", 0.90, True),
                                 ("post-hoc 1b: window-level pair B a=.05", "pw05_risk_B", 0.05, False),
                                 ("post-hoc 1b': window-level voxel cov>=.90", "wv10_coverage", 0.90, True),
                                 ("post-hoc 1b': window-level voxel cov>=.95", "wv05_coverage", 0.95, True),
                                 ("post-hoc 1b: window-level pair B a=.10", "pw10_risk_B", 0.10, False)):
        v = np.array([r[f] for r in all_rows.values()])
        bad = int((v < lim).sum()) if below else int((v > lim).sum())
        worst = float(v.min()) if below else float(v.max())
        per = " ".join(f"{m[:9]}:{int((np.array([r[f] for k, r in all_rows.items() if all_wins[k]['material'] == m]) < lim).sum()) if below else int((np.array([r[f] for k, r in all_rows.items() if all_wins[k]['material'] == m]) > lim).sum())}/{sum(1 for k in all_rows if all_wins[k]['material'] == m)}" for m in SPECIMENS)
        print(f"  {label:40s} violating {bad:2d}/{n}  worst {worst:.4f} | {per}")
    print("\npost-hoc 1b (window-level pair envelope), certified boundary fraction a=.05: "
          + " ".join(f"{m[:9]}:{np.mean([r['pw05_cert_B'] for k, r in all_rows.items() if all_wins[k]['material'] == m]):.3f}->{np.mean([r['sa05_cert_B'] for k, r in all_rows.items() if all_wins[k]['material'] == m]):.3f}" for m in SPECIMENS)
          + "  (window-level -> pre-registered specimen-level)")
    print("post-hoc 1b' voxel singleton a=.10 (window-level -> pre-registered): " + " ".join(
        f"{m[:9]}:{np.mean([r['wv10_singleton'] for k, r in all_rows.items() if all_wins[k]['material'] == m]):.3f}->{np.mean([r['sa10_sqrt_singleton'] for k, r in all_rows.items() if all_wins[k]['material'] == m]):.3f}" for m in SPECIMENS))
    print("post-hoc 1b' voxel coverage a=.10 min by specimen: " + " ".join(
        f"{m[:9]}:{min(r['wv10_coverage'] for k, r in all_rows.items() if all_wins[k]['material'] == m):.4f}" for m in SPECIMENS))
    print("per-specimen mean voxel risk a=.10: " + " ".join(
        f"{m[:9]}:{1 - np.average([r['sa10_sqrt_coverage'] for k, r in all_rows.items() if all_wins[k]['material'] == m], weights=[r['n_vox'] for k, r in all_rows.items() if all_wins[k]['material'] == m]):.4f}" for m in SPECIMENS))
    Path("results/expH").mkdir(exist_ok=True)
    json.dump({"amendment_sha256": calib["sha256"], "cubic_max_abs_diff": max_diff, "rows": all_rows},
              open("results/expH/blind_amendment.json", "w"), indent=1)


if __name__ == "__main__":
    main()
