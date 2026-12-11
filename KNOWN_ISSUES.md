# Known issues, endpoint definitions, and claim limits

This file is part of the evidence, not a disclaimer added after the fact. It records where the headline wording differs from the pre-registered analysis, and which claims the packaged data do **not** support.

## 1. Pre-registered voxel coverage is 2/24, not 0/24

The headline claim that SA-CRC "eliminates all blind boundary-risk and coverage failures" needs the following exact results:

| endpoint | pre-registered SA-CRC | post-hoc window-envelope revision |
|---|---|---|
| boundary-pair risk, α = 0.10 | **0/24** violations (worst 0.09917) | 0/24 |
| interior-pair risk, α = 0.10 | **0/24** (worst 0.05786) | 0/24 |
| orientation-jump interval coverage ≥ 0.90 | **0/24** failures (min 0.90617) | 0/24 |
| voxel coverage ≥ 0.90, α = 0.10 | **2/24** failures (min 0.84839) | **0/24** (min 0.9176) |
| voxel coverage ≥ 0.95, α = 0.05 | **2/24** failures (min 0.89553) | **0/24** (min 0.9693) |

The 0/24 voxel figure requires the post-hoc window-level envelope (`results/expH/blind_amendment.json`, amendment 1b′). It was introduced after the blind voxel failures were seen. The package keeps both columns separate. Use "boundary-risk and interval-coverage failures are 0/24" without qualification; use "voxel coverage 0/24" only with the post-hoc qualifier.

The `expG/blind_sa_cert.json` values are pre-registered. `results/expH/blind_amendment.json` contains the amended rows. The verifier checks the pre-registered numbers.

## 2. The ±1-voxel endpoint is post-hoc

The strict voxel-pair endpoint is the pre-registered one. The ±1-voxel endpoint was defined after the strict error decomposition showed that 73.9% of strict errors are in-plane one-voxel shifts and another 18.3% are axial one-voxel shifts. The reported 0.069 → 0.292 yield and 0.531 → 0.145 conditional error are therefore **post-hoc endpoint redefinitions**, not pre-registered outcomes. They are supported by the frozen fields in `results/expJ/` and are reproducible, but should be labelled as post-hoc in any cover letter or response.

## 3. HCP gain comes from segmentation, not the network

On Ti-6Al-4V, changing the grain-segmentation threshold from 5° to 2° moves the voxel tolerant error from 12.55% to 1.24% while the network changes only about 0.3% of voxels. The network itself does not resolve the low-angle lath-boundary ambiguity. The HCP calibration windows are five non-overlapping regions from the **same** Ti64 specimen; there is no independent HCP specimen in this package. Do not claim cross-specimen HCP generalization.

## 4. β-Zircaloy boundary certificate fails

The two-window β-Zircaloy confirmation set is outside the calibration density range. The pre-registered SA-CRC boundary-pair risks are **0.1357** and **0.1146**, both above α = 0.10. The density envelope restores 0/2 by abstaining on roughly 90% of predicted boundary pairs; the remaining certified pairs are largely wrong. This is a scope limit, not a success. The interior, voxel, and interval certificates remain valid on this set.

## 5. Coarse-grain and single-window limits

- SmallIN100 contributes only one blind window. It is the main coarse-grain stress case and has a pre-registered voxel coverage of 0.847 (below 0.90).
- Beladi ferrite contributes 12 windows; its coverage is 0.881–0.933 depending on endpoint/arm.
- The blind set has three specimens with a single window (SmallIN100, Al1050, Ti64), so per-specimen means and pooled means can weight specimens differently. The reported "24 windows" are not 24 independent specimens.

## 6. Some scripts hard-code CUDA

`scripts/expF_dev_and_freeze.py`, `scripts/expF_blind_test.py`, `scripts/expG_blind.py`, `scripts/expG_oof_dump.py`, `scripts/expH_confirm.py`, and `scripts/expJ_bnd_dump.py` call `torch.device("cuda")`. This is the environment used for the reported run. The packaged L1/L2 paths avoid those calls. If you need CPU inference, add an explicit device flag and test the numerics; do not assume bitwise equality with the CUDA/float16 path.

## 7. JSON bytes are not a reproducibility target; numbers are

Rerunning `scripts/expG_blind.py score` produced the same numeric rows but a different JSON byte stream/hash, because the frozen file's serialization pass differed. The verifier compares numeric fields with tolerances. `scripts/expJ_bnd_eval.py frozen tol` reproduced its JSON byte-for-byte on the reporting machine. Use `checksums.sha256` to verify the **shipped** files; use `tools/verify_release.py` to verify the **numbers**.

## 8. Data redistribution

Only two small raw files are included (Al1050 Lab-DCT H5 and the Beladi ANG ZIP). The other raw archives are not redistributed. The processed volumes are derived data; confirm the source licences before public deposition. See `DATA_PROVENANCE.md`.

## 9. What the package does not establish

- It does not establish that SA-CRC is distribution-free under arbitrary alloy shift. The method assumes the new specimen is no harder, at equal score, than the hardest calibration specimen plus observed between-specimen disagreement. The Zircaloy result is a counterexample outside that assumption.
- It does not establish a CPFEM-ready watertight mesh. The boundary certificate marks where the reconstruction is reliable; it does not mesh the abstained transition zones.
- It does not establish that the statistical generative baselines are intrinsically incapable. The Q-RBSA replay is a local, architecture-matched baseline and the 5× number applies to that replay, not to every possible generative model.
