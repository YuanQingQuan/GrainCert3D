"""Measure the signed-correlation limit of two perfectly labelled orthogonal planes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_disjoint_window_transfer import OUT as WINDOWS
from exp5_three_plane_exact_directional_budgets import BANDS, sections
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import save, split_with_faces
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_full_plane_sign_limit.json')


def line_tables(base, truth, common, hidden, axis, lags):
    shape = tuple(n for i,n in enumerate(base.shape) if i!=axis)
    samples = np.zeros(shape,dtype=np.int64)
    residual = np.zeros_like(samples)
    for lag in lags:
        a,b = sections(axis,lag)
        valid = common[a] & common[b] & (hidden[a] | hidden[b])
        samples += valid.sum(axis=axis)
        residual += ((truth[a]==truth[b]) & valid).sum(axis=axis)
        residual -= ((base[a]==base[b]) & valid).sum(axis=axis)
    return residual,samples


def placement_stats(residual, samples, actual, planned, axis):
    lateral = [j for j in range(3) if j!=axis]
    g=int(residual.sum()); sign=int(np.sign(g))
    x,y = (actual[j] for j in lateral)
    row,col=residual.sum(axis=1),residual.sum(axis=0)
    nrow,ncol=samples.sum(axis=1),samples.sum(axis=0)
    # Intersecting planes each count the common line, which is subtracted once.
    combined = row[:,None]+col[None,:]-residual
    support = nrow[:,None]+ncol[None,:]-samples
    independently_agree = (np.sign(row[:,None])==np.sign(col[None,:])) & (row[:,None]!=0)
    correct=np.sign(combined)==sign
    agreed_correct=(np.sign(row)[:,None]==sign)&independently_agree
    near=np.ones_like(support,dtype=bool)
    for local,world in enumerate(lateral):
        grid=np.arange(support.shape[local]); use=np.abs(grid-planned[world])<=GUARD_RADIUS
        near &= use[:,None] if local==0 else use[None,:]
    stats={}
    for key,subset in (('any_position',support>0),('guarded_position',near&(support>0))):
        stats[key]=dict(positions=int(subset.sum()),sign_correct=int((correct&subset).sum()),
                        views_agree=int((independently_agree&subset).sum()),
                        agreed_correct=int((agreed_correct&subset).sum()))
    return dict(axis=axis, volume_pairs=int(samples.sum()), volume_delta=g,
                actual_union_delta=int(combined[x,y]), actual_row_delta=int(row[x]),actual_column_delta=int(col[y]),
                actual_support=int(support[x,y]), actual_sign_correct=bool(correct[x,y]),
                physical_placement_agrees=bool(independently_agree[x,y]), **stats)


def replay(q,valid,truth,row):
    planned,actual=row['planned'],row['actual']
    layout=[guard(m,tuple(p for j,p in enumerate(planned) if i!=j))[0]
            for i,m in enumerate(masks(valid.shape,'grid',planned))]
    observed,read=perturb(q,valid,REGIMES['clean'],layout,actual,np.random.default_rng(row['seed']))
    train,_=reserve(read,planned)
    fit=[np.where(m[...,None],a,(1,0,0,0)).astype(a.dtype) for a,m in zip(observed,train)]
    estimate,ties=fit_positions(fit,train,planned)
    assert estimate==row['inferred'] and ties==row['ties']
    used=row['reconstruction_position']
    hidden=~(footprint(read,used,valid.shape)|footprint(read,actual,valid.shape))
    with threadpool_limits(limits=2):
        _,labels,_,_=partition(q,fit,train,used)
    base=split_with_faces(labels,[np.zeros_like(labels[sections(axis,1)[0]],dtype=bool) for axis in range(3)])
    common=valid & (truth>0) & (base>0)
    data=[]
    for axis,lags in BANDS:
        delta,n=line_tables(base,truth,common,hidden,axis,lags)
        stat=placement_stats(delta,n,actual,planned,axis)
        data.append(dict(lags=list(lags),**stat))
    return data


def main():
    results=[]
    for cohort,path in (('other_specimens',SPECIMENS),('disjoint_windows',WINDOWS)):
        source=json.loads(path.read_text(encoding='utf-8'))
        assert source['complete']
        cache={}
        for row in source['rows']:
            name=row['specimen']
            if cohort=='other_specimens':
                arrays=load_center(name,row['origin_zyx'])
                assert [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]==row['sha256']
            else:
                if name not in cache:
                    cache.clear()
                    cache[name]=load(name)
                    assert [hashlib.sha256(x.tobytes()).hexdigest() for x in cache[name][1]]==row['parent_sha256']
                origin,parent=cache[name]
                window=tuple(slice(a-o,b-o) for (a,b),o in zip(row['box_zyx'],origin))
                arrays=tuple(x[window].copy() for x in parent)
            stats=replay(*arrays,row)
            results.append(dict(specimen=name,cohort=cohort,offset=row['offset'],bands=stats))
            save(results,False,OUT)
            print(name,sum(r['actual_sign_correct'] for r in stats),flush=True)
    assert len(results)==14
    save(results,True,OUT)


if __name__=='__main__':
    main()
