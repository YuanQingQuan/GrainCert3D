"""Test four-/five-point projection of noisy observational targets in actual candidate selection."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linprog

from exp2_five_point_joint_feasibility import PAIRS,PENTAD,SUBSETS
from exp5_three_plane_exact_directional_budgets import main
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_heldout_chord_selection import candidate_partitions
from exp5_three_plane_observed_split_merge import metrics
from partition_constraints import INCIDENCE

OUT=Path('results/exp5/three_plane_five_point_target_selection.json')
UNREG_OUT=Path('results/exp5/three_plane_five_point_target_unregularized.json')
STEPS=(4,8,12)
PRIOR_PAIRS=8


def project(target, weight, *, full):
    fits=[(PENTAD,np.arange(len(PAIRS)))] if full else [(INCIDENCE,s) for s in SUBSETS]
    points = len(PAIRS)
    starts = np.r_[0,np.cumsum([m.shape[1] for m,_ in fits])]
    n = points*2+int(starts[-1])
    eq=[]; rhs=[]
    for (kernel,index),first,last in zip(fits,starts[:-1],starts[1:],strict=True):
        a=np.zeros((len(index)+1,n)); a[0,2*points+first:2*points+last]=1.
        a[1:,2*points+first:2*points+last]=kernel
        a[np.arange(1,len(index)+1),index]=-1.
        eq.append(a);rhs.extend([1.,*np.zeros(len(index))])
    inequalities=np.zeros((2*points,n)); I=np.eye(points)
    inequalities[:points,:points]=I; inequalities[points:,:points]=-I
    inequalities[:points,points:2*points]=-I; inequalities[points:,points:2*points]=-I
    result=linprog(np.r_[np.zeros(points),weight,np.zeros(starts[-1])],A_ub=inequalities,
                   b_ub=np.r_[target,-target],A_eq=np.concatenate(eq),b_eq=rhs,
                   bounds=[(0,1)]*points+[(0,None)]*(n-points),method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    fitted=result.x[:points]
    for (kernel,index),first,last in zip(fits,starts[:-1],starts[1:],strict=True):
        dist=result.x[2*points+first:2*points+last]
        np.testing.assert_allclose(kernel@dist,fitted[index],atol=1e-8,rtol=0)
    return fitted,float(result.fun)


def windows(shape,step,extra_axis):
    offsets=np.r_[np.zeros((1,3),dtype=int),np.eye(3,dtype=int)*step,np.eye(3,dtype=int)[extra_axis,None]*2*step]
    size=np.asarray(shape)-offsets.max(axis=0)
    return [tuple(slice(o,o+n) for o,n in zip(row,size)) for row in offsets]


def partition_vector(labels,boxes,common=None):
    values = [labels[box] for box in boxes]
    if common is not None:
        values=[x[common] for x in values]
    return np.array([np.mean(values[a]==values[b]) for a,b in PAIRS])


def gather(orientations,heldout,pos,shape):
    field=np.zeros((*shape,4),dtype=orientations[0].dtype)
    measured=np.zeros(shape,dtype=bool)
    for axis,(section,mask,plane) in enumerate(zip(orientations,heldout,pos)):
        assert not np.any(np.moveaxis(measured,axis,0)[plane]&mask)
        np.moveaxis(field,axis,0)[plane][mask]=section[mask]
        np.moveaxis(measured,axis,0)[plane]|=mask
    return field,measured


def observed_goal(field,measured,boxes,prior,prior_pairs=PRIOR_PAIRS):
    observed=np.array([int((measured[boxes[a]]&measured[boxes[b]]).sum()) for a,b in PAIRS])
    count=[]
    for a,b in PAIRS:
        support=measured[boxes[a]]&measured[boxes[b]]
        angle=cr.misorientation_angle(field[boxes[a]][support],field[boxes[b]][support])
        count.append(int((angle<5.).sum()))
    denominator=observed+prior_pairs
    p=np.divide(np.asarray(count)+prior_pairs*prior,denominator,out=prior.copy(),where=denominator>0)
    weight=np.sqrt((observed+1)/(observed+PRIOR_PAIRS))
    return p,weight,observed


def experiment(sampled,heldout,hidden,_prediction_hidden,prior,*,prior_pairs=PRIOR_PAIRS):
    def execute(pred,cuts,sections,seen,positions,truth,common,_):
        arms,budgets=candidate_partitions(pred,cuts,sections,seen,positions)
        field,measured=gather(sampled,heldout,positions,pred.shape)
        errors={k:{name:0. for name in arms} for k in ('raw','four','five')}
        scores={name:metrics(labels,truth,common,hidden) for name,labels in arms.items()}
        assert scores==prior['scores']
        checks=[]
        for step in STEPS:
            for axis in range(3):
                boxes=windows(pred.shape,step,axis)
                observed=observed_goal(field,measured,boxes,partition_vector(arms['base'],boxes),prior_pairs)
                raw,weights,count=observed
                if not count.any():
                    continue
                four,cost4=project(raw,weights,full=False)
                five,cost5=project(raw,weights,full=True)
                assert cost4<=cost5+1e-8
                templates=dict(raw=raw,four=four,five=five)
                good=np.logical_and.reduce([common[s] for s in boxes]) & np.logical_or.reduce([hidden[s] for s in boxes])
                ref=partition_vector(truth,boxes,good)
                target_error={name:float(np.mean(abs(p-ref))) for name,p in templates.items()}
                for candidate,labels in arms.items():
                    curve=partition_vector(labels,boxes)
                    for method,p in templates.items():
                        errors[method][candidate]+=float(np.average(abs(curve-p),weights=weights))
                checks.append(dict(step=step,extra_axis=axis,observed_pairs=count.tolist(),
                                   projection_costs=[cost4,cost5],errors_against_hidden_template=target_error))
        assert checks
        selected={k:min(v,key=v.get) for k,v in errors.items()}
        return dict(selected=selected,target_losses=errors,scores=scores,templates=checks,budgets=budgets,
                    prior_pairs=prior_pairs,cap_audit={})
    return execute


if __name__=='__main__':
    if '--no-prior' in sys.argv[1:]:
        from functools import partial
        main(observation_experiment=partial(experiment,prior_pairs=0),output=UNREG_OUT)
    else:
        main(observation_experiment=experiment,output=OUT)
