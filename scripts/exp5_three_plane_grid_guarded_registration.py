"""Reserve a central square to keep intersection evidence after section drift."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_noisy_registration import OUT as PRIOR, REGIMES, infer, masks, perturb
from exp7_frozen_4x_grain_geometry import components


OUT=Path("results/exp5/three_plane_grid_guarded_registration.json")
GUARD_RADIUS=8


def guard(mask,cross):
    y,x=np.indices(mask.shape)
    dy,dx=np.abs(y-cross[0]),np.abs(x-cross[1])
    pad=(dy<=GUARD_RADIUS)&(dx<=GUARD_RADIUS)
    remove=int((pad&~mask).sum())
    candidates=np.flatnonzero(mask & ~pad & (dy>0) & (dx>0))
    order=np.argsort(-(dy*dy+dx*dx).ravel()[candidates],kind="stable")
    out=mask.copy()
    out.ravel()[candidates[order[:remove]]]=False
    out |= pad
    assert out.sum()==mask.sum() and np.all(out[pad])
    assert out[cross[0],:].all() and out[:,cross[1]].all()
    return out,remove


def coverage(ref,valid,seen,pos):
    covered=np.zeros(valid.shape,dtype=bool)
    for axis,(z,sampled) in enumerate(zip(pos,seen)):
        np.moveaxis(covered,axis,0)[z] |= sampled
    ids=np.unique(ref[covered & valid])
    return int(np.count_nonzero(ids>0))


def main():
    prior=json.loads(PRIOR.read_text(encoding="utf-8"))
    assert prior["complete"]
    rows=[]
    for w in prior["rows"]:
        _,(q,valid,ref)=load(w["specimen"])
        ref=components(np.where(valid,ref,0),connectivity=1)
        nominal=w["planned"]
        plain=masks(valid.shape,"grid",nominal)
        selected=[guard(a,tuple(k for j,k in enumerate(nominal) if j!=i)) for i,a in enumerate(plain)]
        altered=[g[0] for g in selected]
        outcomes=[]
        for test in w["runs"]:
            pos=test["actual"]
            profile=REGIMES[test["profile"]]
            seed=test["seed"]
            with threadpool_limits(limits=2):
                sections,seen=perturb(q,valid,profile,altered,pos,np.random.default_rng(seed))
                result=infer(sections,seen,pos)
            _,base=perturb(q,valid,profile,plain,pos,np.random.default_rng(seed))
            assert [int(x.sum()) for x in base]==test["layouts"]["grid"]["observed_counts"]
            outcomes.append({"placement":test["placement"],"profile":test["profile"],"seed":seed,"actual":pos,
                             "guarded":result,"grid":test["layouts"]["grid"]["solvers"],
                             "anchors_grid":coverage(ref,valid,base,pos),
                             "anchors_guarded":coverage(ref,valid,seen,pos)})
        rows.append({"specimen":w["specimen"],"reallocated_plane_pixels":[x[1] for x in selected],"runs":outcomes})
        print(w["specimen"],flush=True)
    temp=OUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"guard_radius":GUARD_RADIUS,"rows":rows},indent=2,allow_nan=False),
                               encoding="utf-8")
    temp.replace(OUT)


if __name__=="__main__":
    main()
