# Reproduction guide

This package is the reproducibility content only. It does **not** include the manuscript, figure PDFs, bibliography, or submission files. The guide distinguishes three things: (i) verifying the packaged files, (ii) recomputing the reported numbers from frozen per-window outputs, and (iii) re-running the network on processed volumes.

## 0. Environment

The reported runs used:

- Python 3.13.0
- NumPy 2.5.5, SciPy 1.18.1
- Matplotlib 3.11.2, scikit-image 0.26.0 (needed by some exploratory scripts, not by L0/L1)
- h5py 3.16.0, pytest 9.1.1
- PyTorch 2.13.0+cu126, CUDA 12.6, one NVIDIA RTX 4060 Laptop GPU
- LightGBM 4.7.0

Install the direct dependencies with:

```bash
python -m pip install -r environment/requirements.txt
```

For a CUDA-enabled PyTorch, install the matching wheel from the PyTorch index first; the generic `requirements.txt` intentionally does not guess a CUDA build. The exact package list observed on the reporting machine is in `environment/pip-freeze-relevant.txt`.

CPU-only L0–L1 reproduction does **not** need CUDA. The packaged per-window arrays contain the frozen model outputs, so the verifier never instantiates the network.

## 1. L0 — integrity, frozen hashes, unit tests

```bash
python tools/verify_release.py --skip-hashes
```

This checks:

- every required directory and expected window count;
- SHA-256 of `data/processed/symmshell_dev/frozen_symmshell3d.pt` against `_audit/expF_freeze.json`;
- the self-hash in `_audit/expG_sa_freeze.json`;
- `pytest tests -q` (153 tests);
- numeric equality of the recomputed certification table against the stored rows.

For a full hash pass over all packaged files (about 2.0 GB):

```bash
python tools/verify_release.py
```

## 2. L1 — recompute the reported numbers

```bash
python tools/reproduce_core.py
```

The script recomputes two independent evaluations from frozen arrays:

1. **SA-CRC blind evaluation** from `results/expG/blind/*.npz` and `_audit/expG_sa_freeze.json`.
2. **±1-voxel boundary evaluation** from `results/expJ/blind`, `results/expJ/dev`, `results/expJ/hcp` and `results/expJ/frozen_eval_tol.json`'s frozen calibration path.

Expected output (the verifier asserts these values):

| endpoint | result |
|---|---|
| blind windows | 24 |
| boundary-pair risk, frozen calibration, α = 0.10 | 24/24 windows violate |
| boundary-pair risk, SA-CRC, α = 0.10 | 0/24; worst 0.0991729 |
| boundary-pair risk, SA-CRC, α = 0.05 | 7/24; worst 0.0548 |
| interior-pair risk, SA-CRC, α = 0.10 | 0/24; worst 0.0578571 |
| orientation-jump interval coverage | 0/24 failures; minimum 0.906170 |
| voxel coverage, pre-registered SA-CRC, α = 0.10 | 2/24 failures; minimum 0.848389 |
| false-spike flagging, frozen expF pair / SA α=.10 / SA α=.05 | 0.7880 / 0.8856 / 0.9380 (spike-weighted; the 0.573 voxel baseline is in `results/expD/gradient_dose_response.json`) |
| ±1-voxel boundary risk, α = 0.10 / 0.05 | 0/24 / 1/24 |
| certified-and-correct yield, strict → ±1 voxel | 0.0696 → 0.2920 |
| error rate among certified boundaries, strict → ±1 voxel | 0.531 → 0.145 |

The exact per-window rows are stored in:

- `results/expG/blind_sa_cert.json`
- `results/expG/blind_sa_cert.txt`
- `results/expJ/frozen_eval_tol.json`
- `results/expJ/frozen_eval_tol.txt`
- `results/expH/blind_amendment.json`
- `results/expH/confirm.json`

A repository-level check: `scripts/expG_blind.py score` reproduces the numeric rows but may not reproduce the JSON byte-for-byte because the original file was serialized with a different indentation/ordering pass. The verifier therefore compares numbers, not bytes. `scripts/expJ_bnd_eval.py frozen tol` did reproduce its JSON byte-for-byte on the reporting machine.

## 3. L2 — re-run the network (GPU)

The full blind inference path is:

```bash
# 1. Frozen model is loaded from the checkpoint recorded in _audit/expF_freeze.json.
#    This writes results/expG/blind/*.npz.
python scripts/expG_blind.py dump

# 2. Score the frozen outputs with SA-CRC.
python scripts/expG_blind.py score

# 3. Generate the expJ fields used for strict and ±1-voxel endpoints.
python scripts/expJ_bnd_dump.py blind
python scripts/expJ_bnd_dump.py confirm
python scripts/expJ_bnd_dump.py hcp

# 4. Re-evaluate the tolerance endpoint.
python scripts/expJ_bnd_eval.py frozen tol
```

The scripts currently call `torch.device("cuda")`; a CUDA device is required. `expG_blind.py dump` asserts the checkpoint SHA-256 against `_audit/expF_freeze.json` before loading, and `expJ_bnd_dump.py` can rebuild arrays from cached probabilities with `python scripts/expJ_bnd_dump.py redo:blind` even on CPU.

## 4. L3 — retrain and re-freeze the model (GPU)

The development-only pipeline is:

```bash
# Extract the 13 development windows and run the 3-fold leave-one-specimen-out CV.
python scripts/expF_dev_and_freeze.py

# Dump out-of-fold probabilities for calibration development.
python scripts/expG_oof_dump.py

# Fit the pre-registered SA-CRC calibration and nested LOSO check.
python scripts/expG_sa_dev_gated.py

# Fit the post-hoc amended (crystal-group / window-envelope) calibration.
python scripts/expH_blind.py

# One-shot blind evaluation.
python scripts/expG_blind.py dump
python scripts/expG_blind.py score
```

`expF_dev_and_freeze.py` uses `torch.device("cuda")`, 14 epochs, seed 20261204, and three folds (`PureIron`, `E309L`, `NIST_IN718`). It freezes `_audit/expF_freeze.json` and the checkpoint. The blind path is one-shot: do not tune after seeing `results/expG/blind` or `results/expJ/blind`.

## 5. Result-to-file map

| reported result | evidence file | reproducing script |
|---|---|---|
| 5× lower angle error than local Q-RBSA replay on Beladi | `results/expD/hallucination_metrics_benchmark.json` (`qrbsa_1.hidden_deg_mean = 30.76`), `results/expF/blind_test_full.json` (`beladi_12w_benchmark.symmshell3d.mean_angle_deg = 6.152`) | `scripts/exp7_qrbsa_beladi_architecture_replay.py`, `scripts/expF_blind_test.py` |
| 24 blind windows from six unseen alloys | `results/expG/blind_sa_cert.json` (`rows`, 24 keys) | `scripts/expG_blind.py` |
| boundary risk 24/24 → 0/24 at α=.10 | `results/expG/blind_sa_cert.json` (`base10_risk_B`, `sa10_risk_B`) | `scripts/expG_blind.py score` |
| interval coverage 19/24 → 0/24 | `results/expG/blind_sa_cert.json` (`base_int_coverage`, `int_coverage`) | same |
| spurious spikes 0.573 → 0.886 / 0.938 | 0.573: `results/expD/gradient_dose_response.json` (voxel LightGBM baseline); 0.886/0.938: `results/expG/blind_sa_cert.json` (`sa10_spur_flag`, `sa05_spur_flag`) | `scripts/expD_gradient_closure.py`, `scripts/expG_blind.py`; spike-count weighted |
| voxel coverage 2/24 pre-registered, 0/24 with window envelope | `results/expG/blind_sa_cert.json` (`sa10_sqrt_coverage`), `results/expH/blind_amendment.json` (`wv10_coverage`) | `scripts/expG_blind.py`, `scripts/expH_blind.py` |
| ±1-voxel risk 0/24 at α=.10, 1/24 at α=.05 | `results/expJ/frozen_eval_tol.json` (`blind[*].S010_risk`, `S005_risk`) | `scripts/expJ_bnd_eval.py frozen tol` |
| yield 0.069 → 0.292, conditional error 0.531 → 0.145 | `results/expJ/frozen_eval_tol.json` (`S0*_ok`, `S0*_cond`) and `results/expG/blind_sa_cert.json` | `scripts/expJ_bnd_eval.py`, `scripts/expG_blind.py` |
| HCP 12.55% → 1.24% from 5°→2° segmentation | `results/expL/hcp_fix_hex5.json`, `results/expL/hcp_fix_hex2.json`, `results/expL/hcp_point_metrics.json` | `scripts/expL_hcp_fix.py hex2 --eval-only`, `hex5 --eval-only` |
| coarse β-Zircaloy boundary risk 0.115–0.136, 2/2 violations | `results/expH/confirm.json` | `scripts/expH_confirm.py score` |
| Zircaloy density envelope 0/2 by abstaining ~90% | `results/expI/confirm_density.json` | `scripts/expI_confirm_density.py` |
| 92.2% of strict errors resolved by ±1 voxel | `results/expK/voxel_error_decomposition_dev.json`, `results/expJ/truth_stability_all.json` | `scripts/expK_truth_drift.py`, `scripts/expJ_truth_stability.py` |

## 6. Known numeric conventions

- All orientation errors are symmetry-reduced disorientation angles on SO(3)/G, not Euler-angle differences.
- `m_recon` in the certification tables is the predicted boundary jump; `m_true` is the reference jump.
- The boundary stratum is `m_recon ≥ 5°`; the interior stratum is the complement.
- The ±1-voxel endpoint credits a predicted boundary pair if a matching true boundary exists anywhere in the 26-connected ±1-voxel neighbourhood. It is an **evaluation** endpoint, not an input to the model.
- The `0.531 → 0.145` error-rate pair is the conditional error among certified boundary pairs; `0.069 → 0.292` is the fraction of all predicted boundary pairs that are both certified and correct.
- The headline wording "eliminates all blind boundary-risk and coverage failures" refers to boundary-pair risk and orientation-jump interval coverage. Voxel coverage is 2/24 pre-registered; see `KNOWN_ISSUES.md`.

## 7. Directory hygiene

The package omits `__pycache__`, `.pytest_cache`, the manuscript, figure PDFs, bibliography, third-party vendored code, raw publisher archives, and exploratory `results/exp1–exp5` / `exp8` outputs that are not part of the frozen evidence chain. The corresponding exploratory source scripts remain in `scripts/` for provenance; external baselines are cloned via `EXTERNAL_REPRO.md`. If a script writes a result file while you are verifying, use a copy of the package or compare its output numerically; the package's `tools/` entry points never overwrite the shipped evidence.
