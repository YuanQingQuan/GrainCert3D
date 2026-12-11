"""Replay the low-cut geometry on held-out acquisition windows without choosing a dose."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_fixed_directional_dose_replay import OUT as PRIOR, replay
from exp5_three_plane_frozen_specimen_transfer import load_center
from exp5_three_plane_hidden_boundary_ranking import save
from exp5_three_plane_observed_split_merge import merge, metrics

OUT=Path('results/exp5/three_plane_low_cut_frozen_replay.json')


def experiment_builder(hidden,prediction_hidden):
    def execute(pred,cuts,sections,seen,positions,truth,common,_,*,cut_variants):
        candidates={}
        accepted={}
        for k,mask,fraction in (('previous',cuts,.75),('low_cut',cut_variants[.01],.5)):
            base,split,order,denied,plans,_=build_partition_family(pred,mask,sections,seen,positions,prediction_hidden)
            count=round(fraction*min(map(len,plans.values())))
            result,chosen=merge(split,base,order['axial_to_diagonal_cost'],denied,count)
            assert len(chosen)==count
            candidates[k]=result
            accepted[k]=count
        candidates['base']=base
        return dict(scores={k:metrics(labels,truth,common,hidden) for k,labels in candidates.items()},
                    accepted=accepted,scored_hidden=int((common&hidden).sum()))
    return execute


def run():
    data=json.loads(PRIOR.read_text(encoding='utf-8')); assert data['complete']
    rows=[]
    for old in data['rows']:
        q=load_center(old['specimen'],old['origin_zyx'])
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in q]==old['sha256']
        r=replay(*q,old['offset'],old['seed'],experiment_builder=experiment_builder,extra_cut_fractions=(.01,))
        assert r['scores']['previous']==old['scores']['axial_to_diagonal_cost']
        assert r['scores']['base']==old['scores']['base']
        rows.append({k:old[k] for k in ('specimen','cohort','origin_zyx','offset','seed','sha256')}|r)
        save(rows,False,OUT)
        print(old['specimen'],old['origin_zyx'],r['accepted'],flush=True)
    assert len(rows)==8
    save(rows,True,OUT)


if __name__=='__main__':
    run()
