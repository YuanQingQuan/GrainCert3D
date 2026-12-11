# Public data archive

The full package is attached to the `v1.0.0` Release as ten split volumes:

```text
GrainCert3D_repro_v1.0.0_2026-12-12.zip.part00 ... .part09
GrainCert3D_repro_v1.0.0_2026-12-12.zip.sha256
GrainCert3D_repro_v1.0.0_2026-12-12.parts.sha256
RECONSTRUCT_README.txt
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
