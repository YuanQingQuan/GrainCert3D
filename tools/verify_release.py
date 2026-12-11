#!/usr/bin/env python3
"""Verify the GrainCert3D reproducibility package.

Checks, in order:
  1. required artefacts and window counts;
  2. the frozen checkpoint and SA-CRC calibration hashes;
  3. unit tests (unless --skip-tests);
  4. numeric replay of the 24-window SA-CRC table;
  5. numeric replay of the ±1-voxel ExpJ table;
  6. all packed-file SHA-256 values (unless --skip-hashes).

The script never writes into results/; it only reads the shipped artefacts.
Run from any directory; it changes to the package root itself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

EXPECTED = {
    "expG_n_windows": 24,
    "expG_n_specimens": 6,
    "expG_base_B_violations": 24,
    "expG_sa_B_violations": 0,
    "expG_sa_B_worst": 0.09917290064271415,
    "expG_sa_I_worst": 0.05785708209522189,
    "expG_base_int_violations": 19,
    "expG_int_violations": 0,
    "expG_int_min": 0.9061700134575296,
    "expG_vox_pre_violations": 2,
    "expG_vox_pre_min": 0.848388671875,
    "expG_spur_base": 0.7880428697342318,
    "expG_spur_10": 0.8856338157566083,
    "expG_spur_05": 0.9379835836364628,
    "expG_strict_cert": 0.14313554653162638,
    "expG_strict_ok": 0.06874962434403355,
    "expG_strict_cond_err": 0.5307570679511073,
    "expJ_tol10_violations": 0,
    "expJ_tol10_worst": 0.09435254451585713,
    "expJ_tol10_cert": 0.33830593771214673,
    "expJ_tol10_ok": 0.2919624772407244,
    "expJ_tol10_cond": 0.14479493691946918,
    "expJ_tol05_violations": 1,
    "expJ_tol05_worst": 0.055449330783938815,
}


def ok(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def close(a: float, b: float, atol: float = 1e-9) -> bool:
    if isinstance(a, float) and math.isnan(a) and isinstance(b, float) and math.isnan(b):
        return True
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol)


def check_required() -> None:
    required = [
        "src/sa_cert.py",
        "src/symm_shell_3d.py",
        "scripts/expG_certify.py",
        "scripts/expG_blind.py",
        "scripts/expJ_bnd_eval.py",
        "tests/test_sa_cert.py",
        "_audit/expF_freeze.json",
        "_audit/expG_sa_freeze.json",
        "_audit/expH_sa_freeze.json",
        "results/expG/blind_sa_cert.json",
        "results/expJ/frozen_eval_tol.json",
        "results/expH/blind_amendment.json",
        "results/expH/confirm.json",
        "data/processed/symmshell_dev/frozen_symmshell3d.pt",
    ]
    missing = [p for p in required if not (ROOT / p).exists()]
    ok(not missing, f"missing required artefacts: {missing}")


def check_counts() -> None:
    def npz_count(rel: str) -> int:
        return len(list((ROOT / rel).glob("*.npz")))

    counts = {
        "results/expG/blind": 24,
        "results/expG/oof_dev": 13,
        "results/expG/dev_gated": 13,
        "results/expG/ti64_cal": 5,
        "results/expJ/blind": 24,
        "results/expJ/dev": 13,
        "results/expJ/confirm": 2,
        "results/expJ/hcp": 5,
        "results/expL/hcp_fix/hex2/cal": 5,
        "results/expL/hcp_fix/hex2/blind": 1,
        "results/expL/hcp_fix/hex5/cal": 5,
        "results/expL/hcp_fix/hex5/blind": 1,
    }
    for rel, expected in counts.items():
        got = npz_count(rel)
        ok(got == expected, f"{rel}: expected {expected} npz files, got {got}")


def check_frozen() -> None:
    freeze = json.loads((ROOT / "_audit/expF_freeze.json").read_text(encoding="utf-8"))
    ckpt = ROOT / freeze["model_ckpt"]
    ok(ckpt.exists(), f"checkpoint missing: {ckpt}")
    ok(sha256_file(ckpt) == freeze["model_sha256"], "checkpoint SHA-256 mismatch")
    ok(freeze["n_params"] == 152259, f"unexpected parameter count {freeze['n_params']}")

    calib = json.loads((ROOT / "_audit/expG_sa_freeze.json").read_text(encoding="utf-8"))
    claimed = calib.pop("sha256")
    text = json.dumps(calib, indent=1)
    ok(hashlib.sha256(text.encode()).hexdigest() == claimed,
       "expG_sa_freeze self-hash mismatch")

    amended = json.loads((ROOT / "_audit/expH_sa_freeze.json").read_text(encoding="utf-8"))
    claimed_h = amended.pop("sha256")
    text_h = json.dumps(amended, indent=1)
    ok(hashlib.sha256(text_h.encode()).hexdigest() == claimed_h,
       "expH_sa_freeze self-hash mismatch")


def check_checksums() -> None:
    path = ROOT / "checksums.sha256"
    if not path.exists():
        print("[warn] checksums.sha256 is absent; skipping packed-file hash pass")
        return
    checked = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        rel = rel.strip()
        target = ROOT / rel
        ok(target.exists(), f"checksum target missing: {rel}")
        ok(sha256_file(target) == digest, f"checksum mismatch: {rel}")
        checked += 1
    ok(checked > 800, f"checksum list too short ({checked})")
    print(f"[ok] {checked} packed-file checksums")


def numeric_compare(label: str, a: dict, b: dict, fields: list[str], atol: float = 1e-9) -> None:
    for key in fields:
        if key not in a or key not in b:
            raise AssertionError(f"{label}: missing field {key}")
        ok(close(a[key], b[key], atol), f"{label}.{key}: {a[key]} != {b[key]}")


def reproduce_expg() -> dict:
    import expG_certify

    calib = json.loads((ROOT / "_audit/expG_sa_freeze.json").read_text(encoding="utf-8"))
    calib.pop("sha256", None)
    folder = ROOT / "results/expG/blind"
    windows = {p.stem: expG_certify.load_window(folder, p.stem)
               for p in sorted(folder.glob("*.npz"))}
    ok(len(windows) == EXPECTED["expG_n_windows"], "expG blind window count")
    specimens = sorted({w["material"] for w in windows.values()})
    ok(len(specimens) == EXPECTED["expG_n_specimens"], f"unexpected specimens: {specimens}")

    rows = expG_certify.evaluate(windows, calib)
    stored = json.loads((ROOT / "results/expG/blind_sa_cert.json").read_text(encoding="utf-8"))["rows"]
    ok(set(rows) == set(stored), "expG row keys do not match the stored rows")
    fields = [
        "base10_risk_B", "sa10_risk_B", "sa10_risk_I",
        "base_int_coverage", "int_coverage",
        "sa10_sqrt_coverage", "sa05_sqrt_coverage",
        "sa10_spur_flag", "sa05_spur_flag",
    ]
    for key in rows:
        numeric_compare(f"expG[{key}]", rows[key], stored[key], fields)

    vals = list(rows.values())
    base_b = [r["base10_risk_B"] for r in vals]
    sa_b = [r["sa10_risk_B"] for r in vals]
    sa_i = [r["sa10_risk_I"] for r in vals]
    base_int = [r["base_int_coverage"] for r in vals]
    interval = [r["int_coverage"] for r in vals]
    vox = [r["sa10_sqrt_coverage"] for r in vals]
    spur_den = sum(r["spur_n"] for r in vals)
    spur_base = sum(r["base10_spur_flag"] * r["spur_n"] for r in vals) / spur_den
    spur_10 = sum(r["sa10_spur_flag"] * r["spur_n"] for r in vals) / spur_den
    spur_05 = sum(r["sa05_spur_flag"] * r["spur_n"] for r in vals) / spur_den
    strict_cert = sum(r["sa10_cert_B"] for r in vals) / len(vals)
    strict_ok = sum(r["sa10_cert_B"] - r["sa10_risk_B"] for r in vals) / len(vals)
    strict_cond = sum(r["sa10_risk_B"] / max(r["sa10_cert_B"], 1e-12) for r in vals) / len(vals)

    ok(sum(v > 0.10 for v in base_b) == EXPECTED["expG_base_B_violations"], "expG base B violations")
    ok(sum(v > 0.10 for v in sa_b) == EXPECTED["expG_sa_B_violations"], "expG SA B violations")
    ok(close(max(sa_b), EXPECTED["expG_sa_B_worst"]), "expG SA B worst")
    ok(close(max(sa_i), EXPECTED["expG_sa_I_worst"]), "expG SA I worst")
    ok(sum(v < 0.90 for v in base_int) == EXPECTED["expG_base_int_violations"], "expG base interval violations")
    ok(sum(v < 0.90 for v in interval) == EXPECTED["expG_int_violations"], "expG interval violations")
    ok(close(min(interval), EXPECTED["expG_int_min"]), "expG interval minimum")
    ok(sum(v < 0.90 for v in vox) == EXPECTED["expG_vox_pre_violations"], "expG pre-registered voxel violations")
    ok(close(min(vox), EXPECTED["expG_vox_pre_min"]), "expG pre-registered voxel minimum")
    ok(close(spur_base, EXPECTED["expG_spur_base"]), "expG spurious baseline")
    ok(close(spur_10, EXPECTED["expG_spur_10"]), "expG spurious a=.10")
    ok(close(spur_05, EXPECTED["expG_spur_05"]), "expG spurious a=.05")
    ok(close(strict_cert, EXPECTED["expG_strict_cert"]), "expG strict certified fraction")
    ok(close(strict_ok, EXPECTED["expG_strict_ok"]), "expG strict certified-and-correct")
    ok(close(strict_cond, EXPECTED["expG_strict_cond_err"]), "expG strict conditional error")

    return {
        "n_windows": len(rows),
        "n_specimens": len(specimens),
        "base_B_violations": sum(v > 0.10 for v in base_b),
        "sa_B_violations": sum(v > 0.10 for v in sa_b),
        "sa_B_worst": max(sa_b),
        "sa_I_worst": max(sa_i),
        "base_int_violations": sum(v < 0.90 for v in base_int),
        "int_violations": sum(v < 0.90 for v in interval),
        "int_min": min(interval),
        "vox_pre_violations": sum(v < 0.90 for v in vox),
        "vox_pre_min": min(vox),
        "spur_base": spur_base,
        "spur_10": spur_10,
        "spur_05": spur_05,
        "strict_cert": strict_cert,
        "strict_ok": strict_ok,
        "strict_cond_err": strict_cond,
    }


def reproduce_expj() -> dict:
    import expJ_bnd_eval as ej

    ej.ENDPOINT = "tol"
    dev, hcp = ej.load("dev"), ej.load("hcp")
    feat = {
        **{f"dev_{k}": ej.features(w) for k, w in dev.items()},
        **{f"hcp_{k}": ej.features(w) for k, w in hcp.items()},
    }
    G_c = ej.calibrate_bnd({f"dev_{k}": w for k, w in dev.items()}, feat)
    G_h = ej.calibrate_bnd({f"hcp_{k}": w for k, w in hcp.items()}, feat, single_specimen=True)
    lo_c = min(float(w["density"]) for w in dev.values())
    lo_h = min(float(w["density"]) for w in hcp.values())

    blind = ej.load("blind")
    fb = {k: ej.features(w) for k, w in blind.items()}
    rows_b = {}
    for m in sorted({w["material"] for w in blind.values()}):
        keys = [k for k in blind if blind[k]["material"] == m]
        hexa = str(blind[keys[0]].get("crystal", "cubic")) == "hexagonal"
        sc = ej.sa.range_scale(float(sum(float(blind[k]["density"]) for k in keys) / len(keys)),
                               lo_h if hexa else lo_c)
        rows_b.update(ej.evaluate_bnd({k: blind[k] for k in keys}, fb, G_h if hexa else G_c, sc))

    conf = ej.load("confirm")
    fc = {k: ej.features(w) for k, w in conf.items()}
    sc_c = ej.sa.range_scale(float(sum(float(w["density"]) for w in conf.values()) / len(conf)), lo_c)
    rows_c = ej.evaluate_bnd(conf, fc, G_c, 1.0)
    rows_c2 = ej.evaluate_bnd(conf, fc, G_c, sc_c)

    stored = json.loads((ROOT / "results/expJ/frozen_eval_tol.json").read_text(encoding="utf-8"))
    ok(set(rows_b) == set(stored["blind"]), "expJ blind row keys do not match")
    ok(set(rows_c) == set(stored["confirm"]), "expJ confirm row keys do not match")
    ok(set(rows_c2) == set(stored["confirm_density_rule"]), "expJ density-rule row keys do not match")
    fields = [f"{arm}{tag}_{stat}" for arm in ("S0", "S_both", "S_near", "S_any", "S_d", "S_lex")
              for tag in ("10", "05") for stat in ("risk", "cert", "cond", "ok", "tau")]
    fields += [f"{arm}_{stat}10" for arm in ("S0", "S_both", "S_near", "S_any", "S_d", "S_lex")
               for stat in ("pi", "err")]
    for key in rows_b:
        numeric_compare(f"expJ/blind[{key}]", rows_b[key], stored["blind"][key], fields, atol=1e-9)
    for key in rows_c:
        numeric_compare(f"expJ/confirm[{key}]", rows_c[key], stored["confirm"][key], fields, atol=1e-9)
        numeric_compare(f"expJ/confirm-density[{key}]", rows_c2[key], stored["confirm_density_rule"][key], fields, atol=1e-9)

    def aggregate(rows: dict) -> dict:
        out = {}
        for tag, alpha in (("10", 0.10), ("05", 0.05)):
            risks = [r[f"S0{tag}_risk"] for r in rows.values()]
            out[tag] = {
                "violations": sum(v > alpha for v in risks),
                "worst": max(risks),
                "cert": sum(r[f"S0{tag}_cert"] for r in rows.values()) / len(rows),
                "ok": sum(r[f"S0{tag}_ok"] for r in rows.values()) / len(rows),
                "cond": sum(r[f"S0{tag}_cond"] for r in rows.values()) / len(rows),
            }
        return out

    agg = aggregate(rows_b)
    ok(agg["10"]["violations"] == EXPECTED["expJ_tol10_violations"], "expJ tol10 violations")
    ok(close(agg["10"]["worst"], EXPECTED["expJ_tol10_worst"]), "expJ tol10 worst")
    ok(close(agg["10"]["cert"], EXPECTED["expJ_tol10_cert"]), "expJ tol10 cert")
    ok(close(agg["10"]["ok"], EXPECTED["expJ_tol10_ok"]), "expJ tol10 ok")
    ok(close(agg["10"]["cond"], EXPECTED["expJ_tol10_cond"]), "expJ tol10 cond")
    ok(agg["05"]["violations"] == EXPECTED["expJ_tol05_violations"], "expJ tol05 violations")
    ok(close(agg["05"]["worst"], EXPECTED["expJ_tol05_worst"]), "expJ tol05 worst")

    return {
        "blind_n": len(rows_b),
        "confirm_n": len(rows_c),
        "tol10": agg["10"],
        "tol05": agg["05"],
    }


def run_tests() -> None:
    import os
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT, text=True, capture_output=True, env=env,
    )
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-12:]
    print("\n".join(tail))
    ok(proc.returncode == 0, "pytest failed; see output above")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hashes", action="store_true", help="skip the full file checksum pass")
    ap.add_argument("--skip-tests", action="store_true", help="skip pytest")
    args = ap.parse_args()

    print(f"package root: {ROOT}")
    check_required()
    print("[ok] required artefacts")
    check_counts()
    print("[ok] window counts")
    check_frozen()
    print("[ok] frozen checkpoint and calibration hashes")

    if not args.skip_tests:
        run_tests()
        print("[ok] unit tests")
    if not args.skip_hashes:
        check_checksums()

    expg = reproduce_expg()
    print("[ok] expG SA-CRC replay")
    expj = reproduce_expj()
    print("[ok] expJ ±1-voxel replay")

    print("\n=== reproduced headline numbers ===")
    print(f"blind windows: {expg['n_windows']} / specimens: {expg['n_specimens']}")
    print(f"boundary risk: frozen {expg['base_B_violations']}/24 violating -> "
          f"SA-CRC {expg['sa_B_violations']}/24 (worst {expg['sa_B_worst']:.5f})")
    print(f"interval coverage: frozen {expg['base_int_violations']}/24 failing -> "
          f"SA-CRC {expg['int_violations']}/24 (min {expg['int_min']:.5f})")
    print(f"pre-registered voxel coverage: {expg['vox_pre_violations']}/24 failing "
          f"(min {expg['vox_pre_min']:.5f})")
    print(f"false-spike flagging (spike-weighted): {expg['spur_base']:.4f} -> "
          f"{expg['spur_10']:.4f} (a=.10) / {expg['spur_05']:.4f} (a=.05)")
    print(f"strict boundary endpoint: cert={expg['strict_cert']:.4f} "
          f"ok={expg['strict_ok']:.4f} per-window cond_err={expg['strict_cond_err']:.4f}")
    print(f"±1-voxel risk: {expj['tol10']['violations']}/24 at a=.10 "
          f"(worst {expj['tol10']['worst']:.5f}); {expj['tol05']['violations']}/24 at a=.05")
    print(f"±1-voxel certified yield: {expj['tol10']['ok']:.4f}; "
          f"conditional error: {expj['tol10']['cond']:.4f}")
    print("\nVERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
