"""Evaluate unknown plane coordinates with noisy, independently masked measurements."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_three_plane_field_of_view_reconstruction import observe
from exp5_three_plane_field_of_view_transfer import load, SIZE
from exp5_three_plane_grid_grain_coverage import OUT as ARCHIVE, grid_mask


OUT=Path("results/exp5/three_plane_grid_noisy_registration.json")
REGIMES={"clean":(0.,0.,0.,1),"mild":(.5,.10,.5,4),"strong":(2.,.30,1.,4)}
SHIFT=(5,-7,4)
SEED=420817
AGREE_DEG=6.
INLIER_PROBABILITY=.90


def rotation(rng, count, omega):
    axis=rng.normal(size=(count,3))
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    angle=np.deg2rad(rng.normal(scale=omega,size=count))/2
    return np.column_stack((np.cos(angle),axis*np.sin(angle)[:,None]))


def perturb(q,valid,profile,plan_mask,position,rng):
    sigma, dropout, bias, _=profile
    sections,masks=[],[]
    for axis,z in enumerate(position):
        a=q.take(z,axis=axis).copy()
        m=valid.take(z,axis=axis) & plan_mask[axis]
        m &= rng.random(m.shape)>=dropout
        if sigma:
            points=a[m]
            jitter=rotation(rng,m.size,sigma).reshape((*m.shape,4))
            points=cr.quat_mul(jitter[m],points)
            points=cr.quat_mul(np.broadcast_to(rotation(rng,1,bias),points.shape),points)
            a[m]=points
        a[~m]=(1,0,0,0)
        sections.append(a)
        masks.append(m)
    return sections,masks


def intersections(a,b,ma,mb):
    joint=ma[:,None,:] & mb[None,:,:]
    i,j,k=np.nonzero(joint)
    count=joint.sum(axis=-1)
    ang=cr.misorientation_angle(a[i,k],b[j,k])
    address=i*len(b)+j
    angle_sum=np.bincount(address,weights=ang,minlength=count.size).reshape(count.shape)
    num=np.bincount(address,weights=(ang<=AGREE_DEG),minlength=count.size).reshape(count.shape)
    p0=np.clip((num.sum()+1)/(count.sum()+2),.01,.80)
    ll=num*np.log(INLIER_PROBABILITY/p0)+(count-num)*np.log((1-INLIER_PROBABILITY)/(1-p0))
    return count.T,(62.8*count-angle_sum).T,ll.T


def infer(sections,masks,actual):
    z,y,x=sections
    mz,my,mx=masks
    yz=intersections(z,y,mz,my)
    xz=intersections(z.transpose(1,0,2),x,mz.T,mx)
    xy=intersections(y.transpose(1,0,2),x.transpose(1,0,2),my.T,mx.T)
    outcomes={}
    real=tuple(actual)
    for name,(a,b,c) in zip(("mask_only","coverage_penalty","evidence_ratio"),zip(yz,xz,xy)):
        score=a[:,:,None]+b[:,None,:]+c[None,:,:]
        good=np.isclose(score,score.max(),rtol=0.,atol=1e-9)
        ties=np.flatnonzero(good)
        picked=tuple(map(int,np.unravel_index(ties[0],score.shape)))
        outcomes[name]={"estimated":picked,"ties":len(ties),"actual_is_top":bool(good[real]),
                        "exact":picked==real,"unique_exact":picked==real and len(ties)==1,
                        "max_coordinate_error_voxels":max(abs(a-b) for a,b in zip(picked,real)),
                        "strictly_higher_scoring_offsets":int(np.count_nonzero(score>score[real]+1e-9))}
    return outcomes


def masks(shape,mode,planned):
    if mode=="grid":
        return [grid_mask(tuple(n for j,n in enumerate(shape) if j!=axis),
                          tuple(k for j,k in enumerate(planned) if j!=axis),SIZE**2)
                for axis in range(3)]
    # Use only the scan geometry, never reference orientations or indexing, to define the mask.
    q=np.broadcast_to([1.,0.,0.,0.],(*shape,4))
    return observe(q,np.ones(shape,dtype=bool),planned,"spread_rails")[1]


def save(doc):
    temp=OUT.with_suffix(".tmp")
    temp.write_text(json.dumps(doc,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(OUT)


def main():
    old=json.loads(ARCHIVE.read_text(encoding="utf-8"))
    assert old["complete"]
    master=np.random.default_rng(SEED)
    data={"complete":False,"seed":SEED,"profiles":REGIMES,"off_nominal_shift_zyx":SHIFT,"rows":[]}
    for w in old["rows"]:
        name=w["specimen"]
        _,(q,valid,ref)=load(name)
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in (q,valid,ref)]==w["source_sha256"]
        planned=w["positions_zyx"]
        layout={name:masks(valid.shape,name,planned) for name in ("spread_rails","grid")}
        outcomes=[]
        for state in ("nominal","off_nominal"):
            pos=[a+(b if state=="off_nominal" else 0) for a,b in zip(planned,SHIFT)]
            for level,profile in REGIMES.items():
                for _ in range(profile[-1]):
                    seed=int(master.integers(0,2**32-1))
                    result={}
                    with threadpool_limits(limits=2):
                        for kind,plan in layout.items():
                            sections,seen=perturb(q,valid,profile,plan,pos,np.random.default_rng(seed))
                            result[kind]={"solvers":infer(sections,seen,pos),
                                          "observed_counts":[int(m.sum()) for m in seen]}
                    outcomes.append({"placement":state,"actual":pos,"profile":level,"seed":seed,"layouts":result})
        data["rows"].append({"specimen":name,"planned":planned,"runs":outcomes})
        save(data)
        print(name,len(outcomes),flush=True)
    assert len(data["rows"])==5
    data["complete"]=True
    save(data)


if __name__=="__main__":
    main()
