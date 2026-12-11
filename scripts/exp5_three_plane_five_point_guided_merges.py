"""Drive measured grain unions with directional moments of a compatible five-point template."""
from __future__ import annotations

from collections import defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from exp2_five_point_joint_feasibility import PAIRS
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import main, replay
from exp5_three_plane_five_point_target_selection import gather, observed_goal, partition_vector, project, windows
from exp5_three_plane_fixed_directional_dose_replay import DOSE
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_hidden_boundary_ranking import save
from exp5_three_plane_observed_split_merge import merge, metrics

OUT = Path('results/exp5/three_plane_five_point_guided_merges.json')
MULTI_OUT = Path('results/exp5/three_plane_five_point_guided_multiscale_merges.json')
ORACLE_OUT = Path('results/exp5/three_plane_five_point_guided_oracle.json')


def pair_graph(labels, features):
    width = int(labels.max())+1
    n = len(features)
    adjacency = defaultdict(dict)
    same, total = np.zeros(n,dtype=np.int64), np.zeros(n,dtype=np.int64)
    for k,(a,b) in enumerate(features):
        p,q = labels[a],labels[b]
        valid = (p>0)&(q>0)
        same[k]=np.count_nonzero(valid&(p==q))
        total[k]=int(valid.sum())
        diff=valid & (p!=q)
        u,v=p[diff],q[diff]
        items,count = np.unique(np.minimum(u,v).astype(np.int64)*width+np.maximum(u,v),return_counts=True)
        for item,mass in zip(items.tolist(),count.tolist()):
            i,j=divmod(item,width)
            if j not in adjacency[i]:
                adjacency[i][j]=adjacency[j][i]=np.zeros(n,dtype=np.int64)
            adjacency[i][j][k]=mass
    assert np.all(total>0)
    return adjacency,same,total


class GuidedUnions:
    def __init__(self, adjacency, same, total, target, weight, nlabels):
        self.adjacency=defaultdict(dict,{k:v.copy() for k,v in adjacency.items()})
        self.same=same.copy()
        self.total=total
        self.target=target
        self.weight=weight
        self.parent=np.arange(nlabels,dtype=np.int32)
        self.zero=np.zeros_like(same)
        self.history=[self.loss(same)]

    def root(self,i):
        while self.parent[i]!=i:
            self.parent[i]=self.parent[self.parent[i]]
            i=self.parent[i]
        return int(i)

    def loss(self,count):
        return np.sum(abs(count/self.total-self.target)*self.weight,axis=-1)

    def schedule(self, proposals):
        remaining=list(proposals)
        while remaining:
            active=[]; effects=[]
            for a,b in remaining:
                i,j=self.root(a),self.root(b)
                if i!=j:
                    active.append((a,b))
                    effects.append(self.adjacency[i].get(j,self.zero))
            if not active:
                return
            trials=self.loss(self.same+np.stack(effects))
            best=int(np.argmin(trials))
            yield active.pop(best)
            remaining=active

    def accepted(self,i,j):
        assert self.root(i)==i and self.root(j)==j
        left,right=self.adjacency[i],self.adjacency[j]
        self.same+=left.pop(j,self.zero)
        right.pop(i,None)
        for k,v in right.items():
            self.adjacency[k].pop(j)
            merged=left.get(k,self.zero)+v
            left[k]=self.adjacency[k][i]=merged
        del self.adjacency[j]
        self.parent[j]=i
        self.history.append(float(self.loss(self.same)))
        return True


def template_targets(base, field, measured, steps):
    templates={k:[] for k in ('raw','four','five')}
    weights, features, costs = [],[],[]
    for step in steps:
        for axis in range(3):
            box=windows(base.shape,step,axis)
            prior=partition_vector(base,box)
            raw,weight,count=observed_goal(field,measured,box,prior,prior_pairs=0)
            four,a=project(raw,weight,full=False)
            five,b=project(raw,weight,full=True)
            assert b>=a-1e-8
            for k,value in zip(templates,(raw,four,five)):
                templates[k].extend(value.tolist())
            features.extend((box[i],box[j]) for i,j in PAIRS)
            weights.extend((weight/weight.sum()/(3*len(steps))).tolist())
            costs.append(dict(step=step,axis=axis,pairs=count.tolist(),four_distance=a,five_distance=b))
    return templates,np.asarray(weights),features,costs


def experiment(sampled,heldout,hidden,prediction_hidden,prior,*,steps=(8,),oracle_diagnostic=False):
    def execute(pred,cuts,sections,seen,positions,truth,common,_):
        base,split,order,denied,plans,_=build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        budget=round(DOSE*min(map(len,plans.values())))
        proposals=order['axial_to_diagonal_cost']
        field,measured=gather(sampled,heldout,positions,pred.shape)
        targets,weights,features,costs=template_targets(base,field,measured,steps)
        if oracle_diagnostic:
            targets = {'oracle': [v for step in steps for axis in range(3)
                       for v in reference_template(truth,common,hidden,step,axis)]}
        graph,same,total=pair_graph(split,features)
        labels,chosen=merge(split,base,proposals,denied,budget)
        assert len(chosen)==budget
        results=dict(base=metrics(base,truth,common,hidden),split=metrics(split,truth,common,hidden),
                     fixed_direction=metrics(labels,truth,common,hidden))
        plans={}
        for k,p in targets.items():
            state=GuidedUnions(graph,same,total,np.asarray(p),weights,int(split.max())+1)
            candidate,accepted=merge(split,base,state.schedule(proposals),denied,budget,accept=state.accepted)
            # Greedy ordering can create a different maximal feasible set. Score an equal-count prefix control in that case.
            control,matched=merge(split,base,proposals,denied,len(accepted))
            assert len(accepted)==len(matched)
            recomputed=np.array([np.count_nonzero((candidate[a]>0)&(candidate[b]>0)&(candidate[a]==candidate[b]))
                                 for a,b in features],dtype=np.int64)
            np.testing.assert_array_equal(recomputed,state.same)
            results[k]=metrics(candidate,truth,common,hidden)
            results[f'{k}_matched']=metrics(control,truth,common,hidden)
            plans[k]=dict(accepted=accepted,matched=matched,loss_steps=state.history,
                          fixed_loss=float(state.loss(np.array([np.count_nonzero((control[a]>0)&(control[b]>0)
                                         &(control[a]==control[b])) for a,b in features]))))
        assert results['base']==prior['scores']['base'] and results['split']==prior['scores']['0.0']
        return dict(scores=results,plans=plans,templates=costs,budget=budget,cap_audit={})
    return execute


def reference_template(truth,common,hidden,step,axis):
    boxes=windows(truth.shape,step,axis)
    support=np.logical_and.reduce([common[b] for b in boxes]) & np.logical_or.reduce([hidden[b] for b in boxes])
    return partition_vector(truth,boxes,support).tolist()


def audit_oracle():
    data=json.loads(SPECIMENS.read_text(encoding='utf-8'))
    assert data['complete']
    rows=[]
    for row in data['rows']:
        arrays=load_center(row['specimen'],row['origin_zyx'])
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
        fit=replay(arrays,row,observation_experiment=partial(experiment,steps=(4,8,12),oracle_diagnostic=True))
        rows.append(dict(specimen=row['specimen'],oracle_uses_hidden_truth=True,**fit))
        print(row['specimen'],flush=True)
    assert len(rows)==4
    save(rows,True,ORACLE_OUT)


if __name__=='__main__':
    if '--oracle' in sys.argv[1:]:
        audit_oracle()
    elif '--multi-scale' in sys.argv[1:]:
        main(observation_experiment=partial(experiment,steps=(4,8,12)),output=MULTI_OUT)
    else:
        main(observation_experiment=experiment,output=OUT)
