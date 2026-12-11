"""Distinguish five-point joint partition feasibility from agreeing four-point projections."""
from __future__ import annotations

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exp5_three_plane_field_of_view_transfer import SOURCES,load
from partition_constraints import INCIDENCE, PAIRS as FOUR_PAIRS, partitions

OUT=Path('results/exp2/five_point_joint_feasibility.json')
PAIRS=tuple(combinations(range(5),2))
PENTAD=np.asarray([[p[i]==p[j] for i,j in PAIRS] for p in partitions(size=5)],dtype=np.float64).T
FOUR=tuple(combinations(range(5),4))
SUBSETS=np.asarray([[PAIRS.index((u[i],u[j])) for i,j in FOUR_PAIRS] for u in FOUR])
GROUPS=tuple(combinations(range(5),2))
DIRECTIONS=np.asarray([[1 if (a in u)!=(b in u) else -1 for a,b in PAIRS] for u in GROUPS])
LAGS=(1,2,4,8,12,16,24)


def feasibility_path(p,d,*,full):
    kernels=[(PENTAD,np.arange(len(PAIRS)))] if full else [(INCIDENCE,s) for s in SUBSETS]
    lengths=[len(k[0].T) for k in kernels]
    cutoff=np.r_[0,np.cumsum(lengths)]
    n=sum(lengths)+1
    equations=[]; targets=[]
    for (geometry,index),start,stop in zip(kernels,cutoff[:-1],cutoff[1:],strict=True):
        rows=np.zeros((len(index)+1,n),dtype=float)
        rows[0,start:stop]=1
        rows[1:,start:stop]=geometry
        rows[1:,-1]=-d[index]
        equations.append(rows); targets.extend([1,*p[index]])
    solver=linprog(np.r_[np.zeros(n-1),-1.],A_eq=np.concatenate(equations),b_eq=targets,bounds=(0,None),method='highs')
    if not solver.success:
        raise ValueError(solver.message)
    witness=p+solver.x[-1]*d
    for (geometry,index),start,stop in zip(kernels,cutoff[:-1],cutoff[1:],strict=True):
        weights=solver.x[start:stop]
        np.testing.assert_allclose(geometry@weights,witness[index],rtol=0,atol=2e-8)
        np.testing.assert_allclose(weights.sum(),1.,rtol=0,atol=1e-9)
    return float(solver.x[-1]), witness


def observed_marginals(labels,valid,lag):
    n=np.asarray(labels.shape)-[2*lag,lag,lag]
    if min(n)<=0:
        raise ValueError('Stencil does not fit in measured volume')
    offsets=((0,0,0),(lag,0,0),(0,lag,0),(0,0,lag),(2*lag,lag,lag))
    tiles=[tuple(slice(o,o+size) for o,size in zip(at,n)) for at in offsets]
    common=np.logical_and.reduce([valid[s]&(labels[s]>0) for s in tiles])
    count=int(common.sum())
    if not count:
        raise ValueError('Empty common five-point support')
    sampled=[labels[s][common] for s in tiles]
    return np.asarray([np.count_nonzero(sampled[i]==sampled[j]) for i,j in PAIRS]),count


def stats(p):
    rays=[]
    for group,d in zip(GROUPS,DIRECTIONS,strict=True):
        four,witness=feasibility_path(p,d,full=False)
        five,_=feasibility_path(p,d,full=True)
        assert five<=four+1e-8
        excess=float(np.max(DIRECTIONS@witness-2))
        rays.append(dict(group_of_two=group,four_subset_limit=four,five_point_limit=five,
                         extra_exclusion=max(0.,four-five),maximum_signed_inequality_violation=excess,
                         four_feasible_witness=witness.tolist()))
    return rays


def main():
    assert PENTAD.shape==(10,52) and np.max(DIRECTIONS@PENTAD)==2
    example=stats(np.full(len(PAIRS),.5))
    payload=dict(pair_order=PAIRS,four_subsets=FOUR,synthetic_equal_pairs=example,rows=[])
    for material in SOURCES:
        origin,(_,valid,labels)=load(material)
        digest=hashlib.sha256(labels.tobytes()+valid.tobytes()).hexdigest()
        rows=[]
        for lag in LAGS:
            count,n=observed_marginals(labels,valid,lag)
            p=count/n
            assert np.max(DIRECTIONS@count)<=2*n
            rows.append(dict(lag=lag,anchors=n,counts=count.tolist(),rays=stats(p)))
        payload['rows'].append(dict(specimen=material,origin=origin,label_mask_sha256=digest,scales=rows))
        print(material,len(rows),sum(r['extra_exclusion']>1e-8 for q in rows for r in q['rays']),flush=True)
    temp=OUT.with_suffix('.tmp'); payload['complete']=True
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False),encoding='utf-8'); temp.replace(OUT)


if __name__=='__main__':
    main()
