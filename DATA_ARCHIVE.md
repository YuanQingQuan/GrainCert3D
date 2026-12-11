# Public data archive

Code/documentation DOI: https://doi.org/10.5281/zenodo.25096643

The full package is attached to the `v1.0.0` Release as ten split volumes:

```text
GrainCert3D_repro_v1.0.0_2026-12-12.zip.part00 ... .part09
GrainCert3D_repro_v1.0.0_2026-12-12.zip.sha256
GrainCert3D_repro_v1.0.0_2026-12-12.parts.sha256
RECONSTRUCT_README.txt
```

Expected full-zip SHA-256:

```text
852e2e4d788b32b9364c9d4fc90901b75ba13622750de814309b046c317cfe61
```

Reconstruct:

```bash
cat GrainCert3D_repro_v1.0.0_2026-12-12.zip.part* > GrainCert3D_repro_v1.0.0_2026-12-12.zip
sha256sum -c GrainCert3D_repro_v1.0.0_2026-12-12.zip.sha256
unzip GrainCert3D_repro_v1.0.0_2026-12-12.zip
cd GrainCert3D_repro_v1
python tools/verify_release.py
```

The archive contains the processed evaluation volumes and per-window arrays.
The repository itself contains the code, documentation, frozen checkpoint, and
numerical summaries.
