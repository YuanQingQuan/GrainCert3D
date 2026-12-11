"""Reallocate only validation pixels to spatially stratified long pairs at equal dose."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_disjoint_window_transfer import OUT as WINDOWS
from exp5_three_plane_exact_directional_budgets import PairBudget, added_counts, band_counts, signed_counts
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_fixed_directional_dose_replay import DOSE
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import cr, masks
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_two_view_axial_budget import infer_correction
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_equal_dose_validation_pairs.json')
SEED = 451153
LAGS = range(13,25)


def plane_offsets(mask, center):
    offsets = [np.arange(n)-p for n,p in zip(mask.shape,center)]
    return offsets


def pair_groups(mask, center):
    groups = defaultdict(list)
    for axis in (0,1):
        view = mask if axis==1 else mask.T
        other = 1-axis
        for lag in LAGS:
            line,start = np.where(view[:,:-lag] & view[:,lag:])
            for row,col in zip(line.tolist(),start.tolist()):
                key=(axis, int(lag>=19), int(row>=center[other]), int(col>=center[axis]))
                groups[key].append((axis,lag,row,col))
    return groups


def spread_pairs(train, old_calibration, center, rng):
    attempted = int(old_calibration.sum())
    y,x = plane_offsets(train, center)
    eligible = ~train & (np.abs(y[:,None])>GUARD_RADIUS) & (np.abs(x[None,:])>GUARD_RADIUS)
    groups = pair_groups(eligible,center)
    queues={k:[options[i] for i in rng.permutation(len(options))] for k,options in sorted(groups.items())}
    chosen=[]
    sampled=np.zeros_like(train)
    while queues and 2*len(chosen)+2 <= attempted:
        for k in tuple(queues):
            queue=queues[k]
            while queue:
                axis,lag,line,start=queue.pop()
                view=sampled if axis==1 else sampled.T
                if not (view[line,start] or view[line,start+lag]):
                    view[line,start]=view[line,start+lag]=True
                    chosen.append((axis,lag,line,start))
                    break
            if not queue:
                del queues[k]
            if 2*len(chosen)+2 > attempted:
                break
    remaining=attempted-int(sampled.sum())
    if remaining:
        free=np.flatnonzero(eligible & ~sampled)
        assert len(free)>=remaining
        sampled.ravel()[rng.choice(free,remaining,replace=False)]=True
    assert sampled.sum()==old_calibration.sum() and not np.any(sampled&train)
    return sampled, chosen


def paired_observations(read, indexed, references, pairing=None):
    measured,oracles=[],[]
    for normal,(q,mask,truth) in enumerate(zip(read,indexed,references)):
        selections=defaultdict(list)
        if pairing is not None:
            for axis,lag,line,start in pairing[normal]:
                selections[axis,lag].append((line,start))
        for axis in (0,1):
            view,points,labels=(mask,q,truth) if axis==1 else (mask.T,q.transpose(1,0,2),truth.T)
            for lag in LAGS:
                if pairing is None:
                    line,start=np.where(view[:,:-lag]&view[:,lag:])
                elif selections[axis,lag]:
                    line,start=np.asarray(selections[axis,lag]).T
                    keep=view[line,start]&view[line,start+lag]
                    line,start=line[keep],start[keep]
                else:
                    continue
                key=(normal,axis,axis+(axis>=normal),lag,line,start)
                observed=cr.misorientation_angle(points[line,start],points[line,start+lag]) < 5.
                left,right=labels[line,start],labels[line,start+lag]
                keep=(left>0)&(right>0)
                measured.append((*key,observed))
                oracles.append((*key[:4],line[keep],start[keep],(left==right)[keep]))
    return measured,oracles


def experiment(calibration, hidden, prediction_hidden):
    def run(pred,cuts,sections,seen,positions,truth,common,_):
        base, split, order, denied, plans, _ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        graph, available, totals=band_counts(base,split,prediction_hidden)
        fixed=round(DOSE*min(map(len,plans.values())))
        proposed=order['axial_to_diagonal_cost']
        scores=dict(base=metrics(base,truth,common,hidden),split=metrics(split,truth,common,hidden))
        signs={}
        for name,(measured,oracle) in calibration.items():
            estimated,support=infer_correction(base,positions,measured,endpoints_only=True)
            truth_site,site_support=infer_correction(base,positions,oracle,endpoints_only=True)
            cap=np.maximum(0,available+np.rint(estimated*totals).astype(np.int64))
            tracker=PairBudget(graph,cap)
            estimated_labels,accepted=merge(split,base,proposed,denied,fixed,accept=tracker)
            assert added_counts(split,estimated_labels,prediction_hidden)==tracker.used.tolist()
            scores[name]=metrics(estimated_labels,truth,common,hidden)
            control,matched=merge(split,base,proposed,denied,len(accepted))
            assert len(matched)==len(accepted)
            scores[f'{name}_matched_order']=metrics(control,truth,common,hidden)
            signs[name]=dict(correction=estimated.tolist(),same_site_oracle=truth_site.tolist(),fit_count=len(accepted),
                             observed_pairs=sum(len(x[-1]) for x in measured),
                             support=support,oracle_support=site_support)
        return dict(scores=scores,targets=signs,signed_truth=signed_counts(base,common,truth,hidden),
                    hidden_voxels=int((common&hidden).sum()),fixed_dose=fixed)
    return run


def replay(q,valid,truth,row):
    planned,actual = row['planned'],row['actual']
    guarded = [guard(m,tuple(p for j,p in enumerate(planned) if i!=j))[0]
               for i,m in enumerate(masks(valid.shape,'grid',planned))]
    proposed_train, original = reserve(guarded,planned)
    rng=np.random.default_rng(SEED+row['seed'])
    pairs=[spread_pairs(t,o,[p for i,p in enumerate(planned) if i!=j],rng)
           for j,(t,o) in enumerate(zip(proposed_train,original))]
    redistributed, design=zip(*pairs,strict=True)
    sections=[q.take(p,axis=i) for i,p in enumerate(actual)]
    physical=[valid.take(p,axis=i) for i,p in enumerate(actual)]
    reference=[truth.take(p,axis=i) for i,p in enumerate(actual)]
    train=[x&v for x,v in zip(proposed_train,physical)]
    old=[x&v for x,v in zip(original,physical)]
    relocated=[x&v for x,v in zip(redistributed,physical)]
    input_q=[np.where(m[...,None],s,(1,0,0,0)).astype(s.dtype) for s,m in zip(sections,train)]
    inferred,ties=fit_positions(input_q,train,planned)
    fit=planned if inferred is None else inferred
    prediction_hidden=~footprint(train,fit,valid.shape)
    hidden=prediction_hidden.copy()
    for mask in (train,old,relocated):
        hidden &= ~(footprint(mask,actual,valid.shape)|footprint(mask,fit,valid.shape))
    calibration=dict(original=paired_observations(sections,old,reference),
                     spread=paired_observations(sections,relocated,reference,design))
    with threadpool_limits(limits=2):
        _, d=evaluate(q,valid,truth,input_q,train,fit,True,experiment(calibration,hidden,prediction_hidden),score_controls=False)
    return dict(position=fit,actual=actual,ties=ties,planned_fit_pixels=[int(t.sum()) for t in proposed_train],
                calibration_pixels=[int(t.sum()) for t in original],
                old_indexed=[int(t.sum()) for t in old],spread_indexed=[int(t.sum()) for t in relocated],**d['split_merge'])


def main():
    results=[]
    for cohort, path in (('other_specimens',SPECIMENS),('disjoint_windows',WINDOWS)):
        d=json.loads(path.read_text(encoding='utf-8'))
        assert d['complete']
        cache={}
        for row in d['rows']:
            name=row['specimen']
            if cohort=='other_specimens':
                q=load_center(name,row['origin_zyx'])
                assert [hashlib.sha256(v.tobytes()).hexdigest() for v in q]==row['sha256']
            else:
                if name not in cache:
                    cache.clear()
                    cache[name]=load(name)
                    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in cache[name][1]]==row['parent_sha256']
                origin,parent=cache[name]
                roi=tuple(slice(a-o,b-o) for (a,b),o in zip(row['box_zyx'],origin))
                q=tuple(v[roi].copy() for v in parent)
            results.append(dict(specimen=name,cohort=cohort,offset=row['offset'],**replay(*q,row)))
            save(results,False,OUT)
            print(name,{k:v['observed_pairs'] for k,v in results[-1]['targets'].items()},flush=True)
    assert len(results)==14
    save(results,True,OUT)


if __name__=='__main__':
    main()
