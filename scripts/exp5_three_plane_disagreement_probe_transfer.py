"""Replay the frozen 32-edge selector on separate windows and a BCC specimen."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_external import sha256
from exp5_three_plane_disagreement_probes import experiment
from exp5_three_plane_fixed_directional_dose_replay import OUT as ARCHIVED, replay
from exp5_three_plane_frozen_specimen_transfer import load_center
from exp5_three_plane_hidden_boundary_ranking import save
from exp5_three_plane_split_merge_geometry_grid import CUTS

OUT = Path('results/exp5/three_plane_disagreement_probe_transfer.json')
BCC_SCORE = Path('results/exp4/linked_sections_Zircaloy4Nb_beta_visible_survey_189_4x.json')
SHIFTS = tuple(tuple(sign if i == axis else 0 for i in range(3))
               for axis in range(3) for sign in (-1, 1))


def run_case(arrays, record, offset, seed, prior=None, *, builder=experiment, provide_read_masks=False):
    def build(hidden, prediction_hidden, **observed_masks):
        fixed = prior['scores']['axial_to_diagonal_cost'] if prior else None
        return builder(None,None,hidden,prediction_hidden,prior,volume_orientation=arrays[0],
                       shifts=SHIFTS,fixed_reference=fixed,score_family=True,**observed_masks)

    digest = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
    if prior is not None:
        assert digest == prior['sha256']
    return dict(record, sha256=digest, offset=offset, seed=seed,
                **replay(*arrays,offset,seed,experiment_builder=build,extra_cut_fractions=CUTS,
                         provide_read_masks=provide_read_masks))


def run_bcc(rows, *, output=OUT, builder=experiment, provide_read_masks=False):
    bcc = json.loads(BCC_SCORE.read_text(encoding='utf-8'))
    assert bcc['start_layer'] == 189 and len(bcc['windows']) == 2
    for i, window in enumerate(bcc['windows']):
        y, x = window['origin_yx']
        origin = [bcc['start_layer'],y,x]
        name = 'Zircaloy4Nb_beta'
        path = Path(f'data/processed/{name}_visible_{origin[0]}_{y}_{x}.npz')
        assert window['volume_sha256'] == sha256(path)
        with np.load(path) as data:
            arrays = tuple(data[k] for k in ('quat','mask','lab'))
        assert arrays[1].shape == (64,)*3 and arrays[1].mean() == window['registered_beta_fraction']
        metadata = dict(specimen=name,cohort='separate_bcc_specimen',origin_zyx=origin,
                        beta_fraction=window['registered_beta_fraction'],source_sha256=window['volume_sha256'])
        offset = ((5,-7,4),(-5,7,-4))[i]
        rows.append(run_case(arrays,metadata,offset,726599+i,builder=builder,
                             provide_read_masks=provide_read_masks))
        save(rows,False,output)
        print(name, origin, next(iter(rows[-1]['selected'].values())), flush=True)
    assert len(rows) == 10
    save(rows,True,output)


def run(*, output=OUT, builder=experiment, provide_read_masks=False):
    source = json.loads(ARCHIVED.read_text(encoding='utf-8'))
    assert source['complete']
    rows = []
    for prior in source['rows']:
        name, origin = prior['specimen'], prior['origin_zyx']
        metadata = {k:prior[k] for k in ('specimen','cohort','origin_zyx')}
        rows.append(run_case(load_center(name,origin),metadata,prior['offset'],prior['seed'],prior,
                             builder=builder,provide_read_masks=provide_read_masks))
        save(rows,False,output)
        print(name, origin, next(iter(rows[-1]['selected'].values())), flush=True)
    assert len(rows) == 8
    run_bcc(rows,output=output,builder=builder,provide_read_masks=provide_read_masks)


if __name__ == '__main__':
    run()
