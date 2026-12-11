"""Compute an observed-support lower bound on the edit budget needed for diagonal RMSE."""
from pathlib import Path
import hashlib
import json

import numpy as np

from exp5_three_plane_exact_directional_budgets import SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_local_reconnection import ENDPOINT_OUT, OUT as LOCAL
from exp5_three_plane_pair_preserving_moves import N_AXIAL, same_pairs
from exp5_three_plane_unknown_position_chord_selection import footprint

OUT = Path('results/exp5/three_plane_local_edit_bound.json')


def exposures(row):
    arrays = load_center(row['specimen'],row['origin_zyx'])
    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
    q,valid,truth = arrays
    planned, actual = row['planned'],row['actual']
    guarded = [guard(mask,tuple(p for j,p in enumerate(planned) if j!=i))[0]
               for i,mask in enumerate(masks(valid.shape,'grid',planned))]
    _, read = perturb(q,valid,REGIMES['clean'],guarded,actual,np.random.default_rng(row['seed']))
    hidden = ~(footprint(read,row['reconstruction_position'],valid.shape) | footprint(read,actual,valid.shape))
    common = valid & (truth>0)
    _, counts = same_pairs(truth,common,hidden)
    return counts[N_AXIAL:], int(np.count_nonzero(common & hidden))


def main():
    protocol = json.loads(SPECIMENS.read_text(encoding='utf-8'))
    local = json.loads(LOCAL.read_text(encoding='utf-8'))
    rows = [r for r in local['rows'] if r['cohort']=='other_specimens']
    endpoint = json.loads(ENDPOINT_OUT.read_text(encoding='utf-8'))
    extra = {r['specimen']:r for r in endpoint['rows'] if r['cohort']=='other_specimens'}
    result = []
    for before,run in zip(protocol['rows'],rows,strict=True):
        assert before['specimen']==run['specimen'] and before['offset']==run['offset']
        counts, voxels = exposures(before)
        assert voxels==run['scored_hidden'] and (counts>0).all()
        errors = run['scores']
        gap = max(0.,errors['high_split']['off_axis_c2_rmse']-errors['fixed']['off_axis_c2_rmse'])
        rate = 2.*np.sqrt(np.mean((1./counts)**2))
        # Strict improvement needs a change in norm larger than the current excess error.
        lower = int(np.floor(gap/rate))+1 if gap>0 else 0
        additional = extra[run['specimen']]
        assert run['offset']==additional['offset'] and voxels==additional['scored_hidden']
        edits = run['repair']['edits'] | {k:v for k,v in additional['repair']['edits'].items() if k.startswith('endpoint_')}
        result.append(dict(specimen=run['specimen'], exposures=counts.tolist(), diagonal_excess=gap,
                           minimum_changed_voxels=lower, edits=edits,
                           impossible_with_budget=[name for name,count in edits.items() if count<lower]))
    assert len(result)==4
    OUT.write_text(json.dumps(dict(complete=True,scope='necessary lower bound relative to the high-angle split arm',
                                   rows=result),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for row in result:
        print(row['specimen'],row['minimum_changed_voxels'],row['impossible_with_budget'])


if __name__=='__main__':
    main()
