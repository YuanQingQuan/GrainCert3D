# Data provenance and redistribution

This package covers ten measured 3D volumes: three development specimens (Pure Iron, E309L, NIST IN718), six blind specimens (Beladi ferrite, SmallIN100, AA6014-NoIA, AA6014-IA, Al1050, Ti-6Al-4V), and one confirmation specimen (β-Zircaloy-4Nb). The package includes **processed evaluation volumes** and **per-window derived arrays**, not the original publisher archives (with two small exceptions noted below).

## 1. Specimen table

| specimen | role | published source / identifier | lattice | processed file | processed shape (z,y,x) | SHA-256 (processed) | included raw? |
|---|---|---|---|---|---|---|---|
| Pure Iron | development | Mendeley `5vg72jgbcs` v2, DOI `10.17632/5vg72jgbcs.2`, CC BY 4.0 | cubic BCC | `data/processed/PureIron_full.npz` | 89×196×194 | `f6b3779b…` | no |
| E309L | development | same Mendeley record | cubic FCC | `data/processed/E309L_full.npz` | 120×108×131 | `c5a296a3…` | no |
| NIST IN718 | development | NIST `mds2-2767`, DOI `10.18434/mds2-2767`; source file `9 - EBSD_2um_OrientationAnalysis_2deg.dream3d` | cubic FCC | `data/processed/NIST_IN718.npz` | 128×128×128 | `1f87d627…` | no |
| Beladi ferrite | blind | CMU Grain Boundary Data Archive `3D_Ferrite.zip`; paper DOI `10.1016/j.actamat.2012.11.017` | cubic BCC | `data/processed/BeladiFerrite_full.npz` | 68×267×234 | `c988e5da…` | no (raw archive not redistributed) |
| SmallIN100 | blind | DREAM.3D tutorial archive `SmallIN100.zip`, AFRL teaching sample | cubic Ni | `data/processed/SmallIN100_tutorial.npz` | 64×80×80 | `99298e82…` | no (archive not redistributed) |
| AA6014 NoIA | blind | Zenodo `10.5281/zenodo.19226606`, Manchester rolled AA6014 without intermediate annealing | cubic FCC | `data/processed/AA6014_NoIA_remote.npz` | 64×64×384 | `f34681d6…` | no |
| AA6014 IA | blind | same Zenodo record, interactive-annealing specimen | cubic FCC | `data/processed/AA6014_IA_interior.npz` | 64×64×384 | `524537cd…` | no |
| Al1050 | blind | `crispy` Lab-DCT asset `lab_dct_Al1050.h5`; documentation `https://axelhenningsson.github.io/crispy/#assets`; file internal name `3 FGI` | cubic FCC | derived by `scripts/exp7_al1050_labdct.py` from the source H5 | 64×103×109 native | source H5 `0893afb8…` | no (raw H5 not redistributed) |
| Ti-6Al-4V R3 | blind, HCP | UCSB BisQue R3 dataset, Mendeley `c5x7ckcfsp.1`; remote archive metadata in `_audit/ti64_r3_archive_phase_probe.json` | hexagonal D6 | `data/processed/Ti64BisQue_center64.npz` | 64×64×64 | `0c7de27a…` | no |
| β-Zircaloy-4Nb | confirmation | Zenodo `10.5281/zenodo.3785085`, Manchester β-processed Zircaloy-4–7Nb | cubic BCC β | `data/processed/Zircaloy4Nb_beta.npz` | 64×64×333 | `25bcf120…` | no |

The full SHA-256 list for every packaged file is in `checksums.sha256`; the abbreviated hashes above are only for orientation.

## 2. Processing notes

- **Pure Iron / E309L**: extracted from the public `h5ebsd` members by HTTP Range; only the selected volume is retained. The README's `datasetA` description gives the 855 MB archive size and the extracted byte budget.
- **NIST IN718**: remote HDF5 byte-range extraction of a 128³ crop from a 3.49 GB DREAM.3D file; the extraction used about 127 MB of range reads. The exact crop origin, spacing, phase table, and repository ETag are in `_audit/nist_in718_audit.json`.
- **Beladi ferrite**: 68 ANG slices from `3D_Ferrite.zip`; central 80×80 columns are represented in the working volume, with the published 0.2 µm nominal section spacing and 0.15 µm in-plane step. Details and per-member CRCs are in `_audit/beladi_ferrite_audit.json`.
- **SmallIN100**: ANG sections 20–83, central 80×80 crop, 5° cubic grain segmentation. Per-member SHA-256 and the archive audit are in `_audit/smallin100_audit.json`.
- **AA6014 NoIA / IA**: compressed CTF prefixes selected by HTTP Range; adjacent-section integer translation registration is applied before hiding layers. The stored arrays retain measured orientations; reference grain labels are the project's independent 5° segmentation. See `_audit/aa6014_noia_external.json` and `_audit/aa6014_ia_interior.json`.
- **Al1050**: Lab-DCT Rodrigues vectors converted to quaternions by the project's `exp7_al1050_labdct.from_rodrigues`; `PhaseId == 1` and positive grain IDs are the valid mask.
- **Ti-6Al-4V**: five non-overlapping 64³ calibration regions and one blind region from the R3 volume; low-angle lath boundaries make the 2°/5° segmentation choice material. See `_audit/ti64_calibration_windows.json` and `_audit/ti64_r3_ctf_catalog.json`.
- **β-Zircaloy**: 64³ windows from a β-processed, annealed Zircaloy-4–7Nb volume; the confirmation set is deliberately outside the calibration density range.

## 3. Redistribution and licence caution

The package is a **research reproducibility package**, not a re-publication of the source datasets. The processed arrays are derived from public archives, but the original archives may carry their own terms. Before public deposition:

1. Confirm the licence of each source archive, especially the CMU Beladi archive, the DREAM.3D SmallIN100 tutorial data, and the UCSB BisQue Ti64 data.
2. Keep the citations and DOIs above with any redistribution.
3. If a repository requires removing derived arrays, ship the `data_manifest.json`/`checksums.sha256` and the preparation scripts instead; L1 reproduction can still run from the per-window score dumps, which are much smaller.

The raw publisher archives are not included. To rebuild the Al1050 or Beladi fields, fetch them from the sources above and place them at:

- `data/raw/crispy_lab_dct_Al1050.h5`
- `data/raw/BeladiFerrite/3D_Ferrite.zip`

No raw publisher archive is redistributed in the public package.

## 4. Derived window caches

`results/expG/blind`, `results/expG/oof_dev`, `results/expJ/blind`, `results/expJ/dev`, `results/expJ/confirm`, `results/expJ/hcp`, and `results/expL/hcp_fix` contain per-window arrays derived from the processed volumes plus the frozen network. They are the primary L1 evidence. Their filenames encode the specimen and the 64³ window origin, e.g. `BeladiFerrite_w0_64_64.npz` means `(z,y,x) = (0,64,64)`.

The dev cache in `data/processed/symmshell_dev/` and the model checkpoint `frozen_symmshell3d.pt` are the inputs to the L3/L4 path. The checkpoint SHA-256 is recorded in `_audit/expF_freeze.json` and checked by `tools/verify_release.py`.
