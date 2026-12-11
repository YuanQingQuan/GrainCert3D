> **Public FAIR repository.** Code is MIT-licensed; author-generated derived data are CC BY 4.0. The complete data archive is attached to the **v1.0.0 Release** (ten split volumes): https://github.com/YuanQingQuan/GrainCert3D/releases/tag/v1.0.0. Code and documentation are archived at DOI `10.5281/zenodo.25096643`. Raw publisher archives and third-party vendored code are not redistributed. See `ACCESS.md`, `DATA_ARCHIVE.md`, `THIRD_PARTY.md`, and `EXTERNAL_REPRO.md`.

# GrainCert3D reproducibility package

**Package version:** `1.0.0` (2026-12-11)  
**Frozen model:** `SymmShell3DNet`, 152,259 parameters, checkpoint SHA-256 `3eace71f…`  
**Primary evidence:** 13 development windows and 24 blind windows from six unseen alloys, plus a two-window β-Zircaloy confirmation set.

This package contains the reproducibility content only: core code, experiment scripts, unit tests, processed 3D volumes, per-window score arrays, frozen model/calibration, audit protocols, and verification tools. It does **not** contain the manuscript, figure PDFs, bibliography, submission files, third-party vendored code, or raw publisher archives.

## Quick start

All commands are run from the package root.

```bash
# 1. Integrity, frozen artefacts, unit tests, and numeric replay (CPU only)
python tools/verify_release.py

# 2. Same replay without the full checksum pass (faster)
python tools/verify_release.py --skip-hashes

# 3. Human-readable numeric replay, writes reproduced_core_metrics.json
python tools/reproduce_core.py
```

Expected on the packaged environment: **153 tests pass** and the verifier prints `VERIFICATION PASSED`.

### What is reproduced without a GPU

The package ships the frozen per-window outputs (`results/expG/blind`, `results/expG/oof_dev`, `results/expJ/...`). The verifier recomputes, from those arrays and the frozen calibration:

| quantity | packaged result |
|---|---|
| blind windows / specimens | 24 / 6 |
| boundary-pair risk, frozen calibration, α = 0.10 | **24/24** windows violate |
| boundary-pair risk, SA-CRC, α = 0.10 | **0/24** windows violate, worst 0.09917 |
| orientation-jump interval coverage, frozen → SA-CRC | 19/24 → **0/24** failures, minimum 0.90617 |
| voxel coverage, pre-registered SA-CRC, α = 0.10 | **2/24** failures (minimum 0.84839) |
| voxel coverage, post-hoc window envelope | **0/24** failures |
| false-spike flagging, frozen expF pair → SA-CRC at α = 0.10 / 0.05 | 0.7880 → **0.8856 / 0.9380** (spike-weighted) |
| ±1-voxel boundary risk, α = 0.10 / 0.05 | **0/24 / 1/24** |
| certified-and-correct boundary yield, strict → ±1 voxel | 0.0696 → **0.2920** |
| error rate among certified boundaries, strict → ±1 voxel | 0.531 → **0.145** |

The distinction between the pre-registered voxel result (2/24 failures) and the post-hoc window-envelope result (0/24) is intentional and is documented in `KNOWN_ISSUES.md`.

## Package layout

```
src/                        Core library: crystal symmetry, tracking, reconstruction, metrics, SA-CRC
scripts/                    Experiment pipeline (expA–expL, preparation, replay, score replay)
tests/                      153 unit tests
_audit/                     Frozen protocols, preregistration, amendment, dataset audits
data/processed/             Processed 3D volumes and derived window caches
results/expA … expL/        Experiment summaries and per-window score dumps
tools/                      Integrity, numeric-replay and input/output helpers
environment/                Dependency pins
checksums.sha256            SHA-256 for every packaged file (except this checksum file)
```

## Reproducibility levels

| level | what is recomputed | needs | entry point |
|---|---|---|---|
| L0 | file integrity + frozen hashes + unit tests | Python | `tools/verify_release.py` |
| L1 | certification / ±1-voxel numbers from frozen dumps | Python + NumPy/SciPy | `tools/verify_release.py`, `tools/reproduce_core.py` |
| L2 | model inference and new window dumps | CUDA GPU + processed volumes | `scripts/expG_blind.py`, `scripts/expJ_bnd_dump.py` |
| L3 | retraining and nested LOSO | CUDA GPU + full processed data | `scripts/expF_dev_and_freeze.py`, `scripts/expG_oof_dump.py` |

L0–L1 are the reviewer-facing checks. L2–L3 require the GPU environment described in `REPRODUCIBILITY.md`; they are not claimed to run on a CPU-only laptop.

## Data and code availability

The processed volumes and per-window score arrays are included so that the reported numbers can be checked without redistributing the original multi-hundred-megabyte archives. Dataset identities, licences, download URLs, and processing provenance are listed in `DATA_PROVENANCE.md`. Raw publisher archives and third-party vendored code are **not** redistributed; the preparation scripts and their SHA-256 manifests are included so they can be re-fetched.

The author-written code is released under the MIT licence (`LICENSE`); author-generated derived data are released under CC BY 4.0 (`DATA_LICENSE.md`), subject to the source dataset terms in `DATA_PROVENANCE.md`. Third-party code and raw archives are not redistributed (`THIRD_PARTY.md`, `EXTERNAL_REPRO.md`).

## Important reading

- `REPRODUCIBILITY.md` — exact commands, expected outputs, and the result-to-file map.
- `KNOWN_ISSUES.md` — pre-registered vs post-hoc endpoints, HCP and coarse-grain limits, Zircaloy failure, and data caveats.
- `DATA_PROVENANCE.md` — per-specimen source, licence, shape, checksum, and processing note.
- `README_zh.md` — Chinese quick guide.
