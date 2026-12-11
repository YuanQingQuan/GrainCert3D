"""Freeze the ShellCert v1 protocol: dev/test split, data hashes, hard gates.

Run this BEFORE any shell-model fitting.  The output file is the single source
of truth for the confirmatory protocol; later experiment scripts assert its
hash chain rather than re-reading tuning decisions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from exp4_external import sha256

OUT = Path("_audit/protocol_shell_cert_v1.json")

DEV = {
    "PureIron": {"file": "data/processed/PureIron_full.npz", "seg": "data/processed/PureIron_full_seg.npz",
                 "crystal": "cubic", "windows_expected": 3},
    "E309L": {"file": "data/processed/E309L_full.npz", "seg": "data/processed/E309L_full_seg.npz",
              "crystal": "cubic", "windows_expected": 2},
    "NIST_IN718": {"file": "data/processed/NIST_IN718.npz", "seg": None,
                   "crystal": "cubic", "windows_expected": 8},
}
TEST = {
    "BeladiFerrite": {"file": "data/processed/BeladiFerrite_full.npz", "seg": None,
                      "crystal": "cubic", "modality": "serial-EBSD", "role": "main benchmark (PolyMicros held-out source)"},
    "AA6014_IA_interior": {"file": "data/processed/AA6014_IA_interior.npz", "seg": None,
                           "crystal": "cubic", "modality": "serial-EBSD", "role": "independent high-index strip"},
    "AA6014_NoIA": {"file": "data/processed/AA6014_NoIA_remote.npz", "seg": None,
                    "crystal": "cubic", "modality": "serial-EBSD", "role": "external specimen"},
    "SmallIN100": {"file": "data/processed/SmallIN100_tutorial.npz", "seg": None,
                   "crystal": "cubic", "modality": "serial-EBSD", "role": "noisy reference"},
    "Al1050": {"file": "data/raw/crispy_lab_dct_Al1050.h5", "seg": None,
               "crystal": "cubic", "modality": "LabDCT", "role": "cross-modality"},
    "Al6016-T4": {"file": "data/raw/al6016_labdct_0989ee07.partial", "seg": None,
                  "crystal": "cubic", "modality": "LabDCT", "role": "cross-modality"},
    "Ti64R3_HCP": {"file": "data/processed/Ti64BisQue_center64.npz", "seg": None,
                   "crystal": "hexagonal", "modality": "TriBeam", "role": "cross-symmetry HCP"},
    "Zircaloy4Nb_beta": {"file": "data/processed/Zircaloy4Nb_beta.npz", "seg": None,
                         "crystal": "cubic", "modality": "serial-EBSD", "role": "dual-phase beta-BCC"},
    "Ti64BisQue": {"file": "data/processed/Ti64BisQue_center64.npz", "seg": None,
                   "crystal": "hexagonal", "modality": "TriBeam", "role": "dual-phase alpha+beta"},
}

GATES = {
    "gate_A_spacing_law": {
        "description": "2D-only prediction of 3D shell mismatch / angular error",
        "pass_criteria": {"loso_r2_min": 0.65, "external_specimens_beating_naive_min": 7, "external_total": 9},
        "fallback": "downgrade to empirical scaling + error decomposition, no law claim",
    },
    "gate_B1_shell_point_accuracy": {
        "description": "shell classifier beats bounded_flow on strict face F1 or shell angular error",
        "pass_criteria": {"external_specimens_improved_min": 6, "external_total": 9,
                          "constraint": "no degradation of hidden C2 RMSE"},
        "fallback": "record as negative point-prediction result; pillar B2 carries the AI claim",
    },
    "gate_B2_conformal_certificate": {
        "description": "CrossSpecimenCRC coverage/efficiency + downstream property intervals",
        "pass_criteria": {"alpha": 0.10, "mean_coverage_min": 0.87, "mean_set_size_max": 1.35,
                          "shell_miss_auroc_min": 0.85, "sv_interval_coverage_min": 0.80},
        "fallback": "report per-specimen coverage-efficiency trade-off honestly",
    },
    "gate_B3_adaptive_sectioning": {
        "description": "conformal-risk-driven next-slice choice beats uniform at equal budget",
        "pass_criteria": {"beats_uniform_on": "hidden angle error AND certified ambiguity volume"},
        "fallback": "disclose parity with crossing heuristic if that is the outcome",
    },
    "gate_C_unified_benchmark": {
        "description": "Beladi 12-window same-support comparison incl. Dong transformer, within resource limits",
        "pass_criteria": {"download_bytes_max": 5_000_000, "vram_bytes_max": 6_500_000_000,
                          "model_params_max": 1_000_000},
    },
}

PROTOCOL = {
    "version": "shell_cert_v1",
    "frozen_utc": "2026-12-03",
    "seed": 20261203,
    "dev": DEV,
    "test": TEST,
    "gates": GATES,
    "honesty_clause": (
        "bounded_flow / linked_centroid are retrospective baselines (evaluated before this freeze); "
        "spacing-law coefficients, shell models, conformal calibrators, adaptive slicing and the Dong "
        "transformer follow dev-freeze-test confirmatory protocol."),
    "window_size": 64,
    "valid_fraction_min": 0.8,
    "rates": [2, 3, 4, 6, 8],
    "primary_rate": 4,
}


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists; the protocol is frozen. Delete manually only before any fitting.")
    record = dict(PROTOCOL)
    hashes = {}
    for group in ("dev", "test"):
        for name, meta in record[group].items():
            entry = {}
            for key in ("file", "seg"):
                path = meta.get(key)
                if path and Path(path).exists():
                    entry[key] = sha256(Path(path))
                elif path:
                    entry[key] = f"MISSING:{path}"
            hashes[name] = entry
    record["data_sha256"] = hashes
    deps = ["scripts/freeze_shell_protocol.py", "src/chord_band.py", "src/section_flow.py",
            "src/linked_sections.py", "src/metrics.py", "src/crystal.py", "src/hexagonal.py",
            "src/observed.py", "src/advected.py", "src/grains.py"]
    record["code_sha256_at_freeze"] = {f: sha256(Path(f)) for f in deps if Path(f).exists()}
    temp = OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUT)
    print(f"frozen -> {OUT}")
    print("protocol sha256:", sha256(OUT))
    for name, entry in hashes.items():
        bad = [v for v in entry.values() if isinstance(v, str) and v.startswith("MISSING")]
        print(f"  {name}: {'OK' if not bad else 'MISSING FILES ' + str(bad)}")


if __name__ == "__main__":
    main()
