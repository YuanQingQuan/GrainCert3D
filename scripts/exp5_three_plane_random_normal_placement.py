"""Test whether changing all three acquisition positions improves hidden recovery at fixed dose."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_frozen_specimen_transfer import OUT as PRIOR, load_center
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_two_view_axial_budget import experiment
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_random_normal_placement.json')
SINGLE_OUT = Path('results/exp5/three_plane_single_normal_displacement.json')
SEED = 745623


def plans(shape, rng, single_plane=False):
    center = [n//2 for n in shape]
    proposal = [int(rng.integers(GUARD_RADIUS,n-GUARD_RADIUS)) for n in shape]
    mirror = [n-1-p for n,p in zip(shape,proposal)]
    if single_plane:
        axis = max(range(len(shape)), key=lambda j:abs(proposal[j]-center[j]))
        proposal = [p if j==axis else center[j] for j,p in enumerate(proposal)]
        mirror = [p if j==axis else center[j] for j,p in enumerate(mirror)]
    return dict(center=center,random=proposal,mirror=mirror)


def observe(q, valid, planned, shift, seed):
    actual = [a+b for a,b in zip(planned,shift)]
    layout = [guard(m,tuple(p for j,p in enumerate(planned) if i!=j))[0]
              for i,m in enumerate(masks(valid.shape,'grid',planned))]
    assert all(int(m.sum())==2704 for m in layout)
    planes,read = perturb(q,valid,REGIMES['clean'],layout,actual,np.random.default_rng(seed))
    train,heldout = reserve(read,planned)
    fit = [np.where(m[...,None],q,(1,0,0,0)).astype(q.dtype) for q,m in zip(planes,train)]
    estimate,ties = fit_positions(fit,train,planned)
    position = estimate if estimate is not None else planned
    # Reserve excludes the possible crossing bands for every estimated position.
    assert not (footprint(train,actual,valid.shape)&footprint(heldout,actual,valid.shape)).any()
    assert not (footprint(train,position,valid.shape)&footprint(heldout,position,valid.shape)).any()
    return dict(actual=actual,position=position,ties=ties,max_error=max(abs(a-b) for a,b in zip(actual,position)),
                indexed=[int(m.sum()) for m in read],fit_pixels=[int(m.sum()) for m in train],
                heldout_pixels=[int(m.sum()) for m in heldout]), (planes,read,train,heldout,fit)


def run(single_plane=False):
    source = json.loads(PRIOR.read_text(encoding='utf-8'))
    assert source['complete']
    rng = np.random.default_rng(SEED)
    output_path = SINGLE_OUT if single_plane else OUT
    rows = []
    for row in source['rows']:
        name = row['specimen']
        q,valid,truth = load_center(name,row['origin_zyx'])
        assert [hashlib.sha256(v.tobytes()).hexdigest() for v in (q,valid,truth)]==row['sha256']
        designs = plans(valid.shape,rng,single_plane)
        assert len({tuple(x) for x in designs.values()})==3
        observed = {k:observe(q,valid,plan,row['offset'],row['seed']) for k,plan in designs.items()}
        hidden = np.ones(valid.shape,bool)
        for report,(_,read,_,_,_) in observed.values():
            for position in (report['position'],report['actual']):
                hidden &= ~footprint(read,position,valid.shape)
        output = {}
        for k,(report,(planes,read,train,holdout,fit)) in observed.items():
            position=report['position']
            predicted_hidden = ~footprint(read,position,valid.shape)
            with threadpool_limits(limits=2):
                _, result = evaluate(q,valid,truth,fit,train,position,True,
                    experiment(planes,holdout,hidden,predicted_hidden,None,include_fixed=True),score_controls=False)
            output[k] = dict(planned=designs[k], **report, **result['split_merge'])
        # The per-direction denominators in the signed audit are identical across all positions.
        assert len({tuple(d['signed_truth_audit']['pairs']) for d in output.values()})==1
        rows.append(dict(specimen=name, **{k:row[k] for k in ('origin_zyx','offset','seed','sha256')}, arms=output))
        save(rows,False,output_path)
        print(name,{k:(r['planned'],r['max_error']) for k,r in output.items()},flush=True)
    assert len(rows)==len(source['rows'])==4
    save(rows,True,output_path)


if __name__=='__main__':
    run('--single-plane' in sys.argv[1:])
