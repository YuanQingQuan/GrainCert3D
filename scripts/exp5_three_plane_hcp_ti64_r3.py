"""First frozen three-orthogonal-section replay on a measured HCP specimen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_external import sha256
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_fixed_directional_dose_replay import score_frozen
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, cr, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve
from grains import merge_small_grains
from hexagonal import HEX_SYM_QUATS, components
from prep_hcp_ti64_r3 import CATALOG, X_RANGE, Y_RANGE

OUT = Path('results/exp5/three_plane_hcp_ti64_r3.json')
RELABEL_OUT = Path('results/exp5/three_plane_hcp_ti64_r3_symmetry_relabel.json')
INVARIANCE_OUT = Path('results/exp5/three_plane_hcp_ti64_r3_partition_invariance.json')
REFERENCE = Path('results/exp4/linked_sections_Ti64R3_HCP_4x.json')
SIDE = 64
SEED = 391450


def measured_strip(record):
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    assert sha256(CATALOG)==record['source_catalog_sha256']
    q, valid = [], []
    y,x = record['origin_yx']
    rows, cols = np.indices((SIDE,384)) + np.asarray([y-Y_RANGE[0],x-X_RANGE[0]])[:,None,None]
    for entry,(dy,dx) in zip(catalog['rows'],record['registration_shifts_yx'],strict=True):
        path = Path(entry['cache'])
        assert sha256(path)==entry['cache_sha256']
        with np.load(path,allow_pickle=False) as f:
            yy,xx = rows+dy,cols+dx
            cy,cx = np.clip(yy,0,f['mask'].shape[0]-1), np.clip(xx,0,f['mask'].shape[1]-1)
            usable = (yy==cy) & (xx==cx) & f['mask'][cy,cx]
            frame = f['quat'][cy,cx].copy()
            frame[~usable] = (1,0,0,0)
            q.append(frame)
            valid.append(usable)
    return np.asarray(q),np.asarray(valid)


def observations(q, valid, shift, seed, relabel):
    planned = [n//2 for n in valid.shape]
    actual = [p+d for p,d in zip(planned,shift)]
    guarded = [guard(m,tuple(p for j,p in enumerate(planned) if j!=i))[0]
               for i,m in enumerate(masks(valid.shape,'grid',planned))]
    sections, read = perturb(q,valid,REGIMES['clean'],guarded,actual,np.random.default_rng(seed))
    if relabel:
        for plane, mask, operator in zip(sections,read,HEX_SYM_QUATS[[0,1,2]]):
            plane[mask] = cr.quat_mul(plane[mask],operator)
    train,_ = reserve(read,planned)
    inputs = [np.where(m[...,None],s,(1,0,0,0)).astype(s.dtype) for s,m in zip(sections,train)]
    return planned, actual, read, train, inputs


def transfer(q, valid, truth, shift, seed, relabel=False):
    planned, actual, read, train, inputs = observations(q, valid, shift, seed, relabel)
    choices = {'hexagonal':HEX_SYM_QUATS,'cubic_control':cr.CUBIC_SYM_QUATS}
    registration = {}
    for k,symmetry in choices.items():
        pos,ties = fit_positions(inputs,train,planned,sym_quats=symmetry)
        chosen = pos if pos is not None else planned
        registration[k] = dict(estimated=pos, used=chosen, ties=ties,
                               max_error=max(abs(x-y) for x,y in zip(actual,chosen)))
    hidden = ~footprint(read,actual,valid.shape)
    for r in registration.values():
        hidden &= ~footprint(read,r['used'],valid.shape)
    analysis = {}
    evaluated = {}
    fits = [('hexagonal','hexagonal'),('cubic_control','cubic_control'),('cubic_control','hexagonal')]
    for group,position_source in fits:
        sym = choices[group]
        pos = registration[position_source]['used']
        key = (group,tuple(pos))
        if key not in evaluated:
            own_hidden = ~footprint(read,pos,valid.shape)
            _, outcome = evaluate(q,valid,truth,inputs,train,pos,True,
                                  score_frozen(hidden,own_hidden,sym_quats=sym),score_controls=False,sym_quats=sym)
            evaluated[key] = outcome['split_merge']
        analysis[f'{group}_at_{position_source}'] = evaluated[key]
    assert len({r['scored_hidden'] for r in analysis.values()})==1
    return dict(actual=actual,registration=registration,fit_pixels=[int(x.sum()) for x in train],arms=analysis)


def invariance(q, valid, shift, seed):
    planned, actual, _, seen, original = observations(q,valid,shift,seed,False)
    _, _, _, again, equivalent = observations(q,valid,shift,seed,True)
    assert all(np.array_equal(a,b) for a,b in zip(seen,again))
    pose = fit_positions(original,seen,planned,sym_quats=HEX_SYM_QUATS)
    assert pose==fit_positions(equivalent,seen,planned,sym_quats=HEX_SYM_QUATS)
    assert pose[0]==actual
    fields = [partition(q,a,seen,pose[0],sym_quats=HEX_SYM_QUATS)[1] for a in (original,equivalent)]
    return dict(position=pose[0], label_voxels=int(fields[0].size),
                different_labels=int(np.count_nonzero(fields[0]!=fields[1])))


def main(relabel=False, check_invariance=False):
    r = json.loads(REFERENCE.read_text(encoding='utf-8'))
    q, mask = measured_strip(r)
    assert q.shape == (SIDE,SIDE,384,4)
    rows = []
    output = INVARIANCE_OUT if check_invariance else (RELABEL_OUT if relabel else OUT)
    for i,entry in enumerate(r['windows']):
        y,x = entry['origin_yx_on_nominal_raster']
        local_x = x - r['origin_yx'][1]
        p, valid = q[:,:,local_x:local_x+SIDE],mask[:,:,local_x:local_x+SIDE]
        assert abs(float(valid.mean())-entry['indexed_fraction'])<1e-12
        shift = (5,-7,4) if i%2==0 else (-5,7,-4)
        with threadpool_limits(limits=2):
            if check_invariance:
                result = invariance(p,valid,shift,SEED+i)
            else:
                reference_labels = merge_small_grains(components(p,valid),valid,min_voxels=16)
                result = transfer(p,valid,reference_labels,shift,SEED+i,relabel)
        rows.append(dict(specimen='Ti64_R3_alpha_only',origin_yx=[y,x],source_catalog_sha256=r['source_catalog_sha256'],
                         nominal_spacing_um_zyx=r['registered_steps_um_zyx'],offset=shift,seed=SEED+i,
                         plane_equivalent_rotations_deg=[0,60,120] if relabel else [0,0,0],**result))
        save(rows,False,output)
        print((y,x), result['different_labels'] if check_invariance else
              [x['max_error'] for x in result['registration'].values()],flush=True)
    assert len(rows)==6
    save(rows,True,output)


if __name__ == '__main__':
    main('--symmetry-relabel' in sys.argv[1:], '--check-invariance' in sys.argv[1:])
