"""Generate alternative grain geometry by varying both split and merge budgets."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import main
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_heldout_chord_selection import validation_error, validation_pairs
from exp5_three_plane_hidden_boundary_ranking import endpoints
from exp5_three_plane_observed_split_merge import merge, metrics

OUT = Path('results/exp5/three_plane_split_merge_geometry_grid.json')
CUTS = (.01,.025,.10)
MERGES = (.0,.25,.50,.75,1.)


def boundary_samples(q, masks):
    edges=[]
    for normal,(a,m) in enumerate(zip(q,masks)):
        for axis in range(2):
            x,y=endpoints(2,axis)
            mask=m[x]&m[y]
            observed=cr.misorientation_angle(a[x][mask],a[y][mask])>=5.
            edges.append((normal,x,y,mask,observed))
    return edges


def boundary_error(labels, positions, edges):
    counts=np.zeros((2,2),dtype=np.int64)
    for normal,a,b,mask,truth in edges:
        p=labels.take(positions[normal],axis=normal)
        proposed=(p[a]!=p[b])[mask]
        counts[0]+=int(truth.sum()),int((truth & ~proposed).sum())
        counts[1]+=int((~truth).sum()),int((~truth & proposed).sum())
    if np.any(counts[:,0] < 8):
        return None
    return float(np.mean(counts[:,1]/counts[:,0]))


def partitions(pred, cuts, cut_variants, sections, seen, positions, prediction_hidden):
    for index, (amount, edit) in enumerate(sorted({.05:cuts,**cut_variants}.items())):
        base,split,order,denied,plans,_=build_partition_family(pred,edit,sections,seen,positions,prediction_hidden)
        total=min(map(len,plans.values()))
        if index == 0:
            yield 'base',base,0.,0
        for fraction in MERGES:
            budget=round(fraction*total)
            candidate=split
            if budget:
                candidate,pairs=merge(split,base,order['axial_to_diagonal_cost'],denied,budget)
                assert len(pairs)==budget
            yield f'{amount:g}/{fraction:g}',candidate,amount,budget


def experiment(sampled,heldout,hidden,prediction_hidden,prior):
    edges=boundary_samples(sampled,heldout)
    chords=validation_pairs(sampled,heldout)

    def execute(pred,cuts,sections,seen,positions,truth,common,_,*,cut_variants):
        scores,validation,counts={},{},{}
        def score(key,labels,cut_fraction,merge_count):
            scores[key]=metrics(labels,truth,common,hidden)
            validation[key]=dict(chord=validation_error(labels,positions,chords,compare_chords=True)[0],
                                 boundary=boundary_error(labels,positions,edges))
            counts[key]=dict(cut_fraction=cut_fraction,merge_count=merge_count)
        for name,candidate,amount,budget in partitions(pred,cuts,cut_variants,sections,seen,positions,prediction_hidden):
            score(name,candidate,amount,budget)
        assert scores['base']==prior['scores']['base']
        assert scores['0.05/0']==prior['scores']['0.0']
        chosen={}
        for source in ('chord','boundary'):
            values=[(v[source],idx,k) for idx,(k,v) in enumerate(validation.items()) if v[source] is not None]
            chosen[source]=min(values)[-1] if values else 'base'
        ref=validation['base']
        combined=[(max(v['chord']-ref['chord'],v['boundary']-ref['boundary']),idx,k)
                  for idx,(k,v) in enumerate(validation.items())
                  if all(w is not None for w in (*v.values(),*ref.values()))]
        chosen['joint']=min(combined)[-1] if combined else 'base'
        return dict(scores=scores,validation=validation,counts=counts,selected=chosen,cap_audit={})
    return execute


if __name__=='__main__':
    main(observation_experiment=experiment,output=OUT,extra_cut_fractions=CUTS)
