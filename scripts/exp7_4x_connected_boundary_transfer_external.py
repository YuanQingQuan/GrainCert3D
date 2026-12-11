"""External specimen replay of the fixed 4× connected boundary transfer."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_external import load_input, sha256
from exp7_4x_connected_boundary_transfer import evaluate
from exp7_cap_selection import score_path
from exp7_endpoint_paths import cases
from exp7_frozen_4x_grain_geometry import cube

OUT = Path('results/exp4/connected_boundary_transfer_external_4x.json')
FREEZE = Path('_audit/connected_boundary_transfer_external_4x.json')
ZIRCALOY_SURVEY = Path('_audit/zircaloy_beta_visible_survey_189.json')
PRIMARY = ('PureIron','E309L','SmallIN100','NIST_IN718','AA6014_IA_interior','Zircaloy4Nb_beta')
AUXILIARY = ('AA6014_NoIA',)
DEPENDENCIES = ('scripts/exp7_4x_connected_boundary_transfer.py',
                'scripts/exp5_three_plane_connected_relaxation.py',
                'scripts/exp7_frozen_4x_grain_geometry.py', 'scripts/exp4_linked_sections.py',
                'scripts/exp4_section_flow.py', 'src/section_flow.py', 'src/linked_sections.py')


def write(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def source_cases(specimen, report):
    if specimen!='AA6014_NoIA':
        yield from cases(specimen,report)
        return
    data = load_input(Path('data/processed/AA6014_NoIA_remote.npz'),
                      Path('_audit/aa6014_noia_external.json'))[:3]
    for row in report['windows']:
        origin = row['origin_zyx']
        yield origin,cube(data,origin,64)


def run_window(item):
    specimen,archive,origin,record,arrays,keep = item
    with threadpool_limits(limits=2):
        metrics,audit = evaluate(*arrays,keep,(1.,1.,1.),record)
    return dict(specimen=specimen,archive=archive,origin_zyx=origin,
                sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],metrics=metrics,audit=audit)


def main():
    paths = {n:score_path(n) for n in PRIMARY+AUXILIARY}
    protocol = dict(primary=list(PRIMARY),auxiliary=list(AUXILIARY), method='two_sided',
                    dependencies={f:sha256(Path(f)) for f in (*DEPENDENCIES,f'scripts/{Path(__file__).name}')},
                    archives={p.as_posix():sha256(p) for p in (*paths.values(),ZIRCALOY_SURVEY)},
                    shape_units='lattice_voxel', comparisons=['bounded_flow','linked_centroid'])
    work = []
    for specimen,path in paths.items():
        report = json.loads(path.read_text(encoding='utf-8'))
        if specimen=='Zircaloy4Nb_beta':
            assert report['audit_sha256']==sha256(ZIRCALOY_SURVEY)
            keep = json.loads(ZIRCALOY_SURVEY.read_text(encoding='utf-8'))['keep']
        else:
            keep = report['keep']
        locations = []
        for (origin,arrays),row in zip(source_cases(specimen,report),report['windows'],strict=True):
            expected = row['origin_zyx'] if 'origin_zyx' in row else [0,*row['origin_yx']]
            assert list(origin)==expected and arrays[1].shape==(64,)*3
            locations.append(np.asarray(origin))
            work.append((specimen,path.name,list(origin),row,arrays,np.asarray(keep)))
        assert all(np.any(np.abs(a-b)>=64) for i,a in enumerate(locations) for b in locations[:i])
    if FREEZE.exists():
        assert protocol==json.loads(FREEZE.read_text(encoding='utf-8'))
    else:
        write(FREEZE,protocol)
    results = dict(complete=False,freeze_sha256=sha256(FREEZE),primary=list(PRIMARY),
                   auxiliary=list(AUXILIARY),rows=[])
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row in pool.map(run_window,work):
            results['rows'].append(row)
            write(OUT,results)
            print(row['specimen'],row['origin_zyx'],flush=True)
    assert len(results['rows'])==len(work)
    results['complete'] = True
    write(OUT,results)


if __name__=='__main__':
    main()
