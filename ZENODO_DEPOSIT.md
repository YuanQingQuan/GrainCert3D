# Zenodo deposit

The code/documentation snapshot is published at https://doi.org/10.5281/zenodo.25096643 (record 25096643).

# Zenodo deposit

The public GitHub Release is the current data archive. To mint a citable DOI,
deposit the reconstructed single zip in Zenodo.

## Metadata

- Title: `GrainCert3D reproducibility package v1.0.0`
- Upload type: Dataset
- Version: `1.0.0`
- Creators: Qingquan Yuan; Haonan Zhang; Xuhao Yang; Yujing Ran
- Access: Open
- Licence: CC BY 4.0 for author-generated derived data (source terms apply)
- Related software: `https://github.com/YuanQingQuan/GrainCert3D`
- Description: Processed 3D volumes, per-window score arrays, frozen
  calibration, and verification scripts for symmetry-aware 3D grain-boundary
  reconstruction and risk-controlled certification.

## Upload with a token

Do **not** put the token in this repository. Export it locally:

```bash
export ZENODO_TOKEN='...'
```

Create a deposition, upload the reconstructed single zip, and publish:

```bash
python - <<'PY'
import json, os, pathlib, requests
token = os.environ['ZENODO_TOKEN']
headers = {'Authorization': f'Bearer {token}'}
r = requests.post('https://zenodo.org/api/deposit/depositions',
                  json={}, headers=headers, timeout=60)
r.raise_for_status()
dep = r.json()
print('deposition:', dep['links']['html'])
path = pathlib.Path('GrainCert3D_repro_v1.0.0_2026-12-12.zip')
with path.open('rb') as f:
    u = requests.put(dep['links']['files'] + '/' + path.name,
                     data=f, headers=headers, timeout=3600)
u.raise_for_status()
print('uploaded:', path.name)
PY
```

Then add the metadata in the Zenodo web form, publish, and put the DOI in the
manuscript Data/Code availability section. The exact Zenodo API version may
differ; the web upload form is the safer route for a one-off deposit.
