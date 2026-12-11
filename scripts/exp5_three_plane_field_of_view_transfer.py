"""Test equal-pixel, broader field sampling for long-lag directional statistics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp7_al1050_labdct import source_data, al6016_data
from exp4_observed import load_reference
from observed import _section_labels


OUTPUT=Path("results/exp5/three_plane_field_of_view_transfer.json")
LAGS=np.arange(13,25)
PATCH=26
SIZE=2*PATCH
SOURCES=("NIST_IN718","BeladiFerrite_full","E309L","Al1050","Al6016-T4")
SEED = 614237
DRAWS = 16


def load(name):
    if name in ("Al1050","Al6016-T4"):
        arrays,_=(source_data if name=="Al1050" else al6016_data)()
    elif name == "E309L":
        arrays=load_reference(name)
    else:
        with np.load(f"data/processed/{name}.npz") as data:
            arrays=tuple(data[k] for k in ("quat","mask","lab"))
    shape=tuple(min(n,128) for n in arrays[1].shape)
    origins=tuple((n-k)//2 for n,k in zip(arrays[1].shape,shape))
    box=tuple(slice(i,i+k) for i,k in zip(origins,shape))
    return origins,tuple(a[box].copy() for a in arrays)


def pairs(field, axis):
    view=np.moveaxis(field,axis,0)
    same=[]
    total=[]
    for lag in LAGS:
        a,b=view[:-lag],view[lag:]
        eligible=(a>0)&(b>0)
        same.append(np.count_nonzero(eligible & (a==b)))
        total.append(np.count_nonzero(eligible))
    return np.array([same,total],dtype=np.int64)


def rectangles(shape, layout, rng=None):
    if min(shape)<SIZE:
        raise ValueError("Plane is too short for a matched acquisition budget")
    if layout=="core":
        starts=tuple((n-SIZE)//2 if rng is None else int(rng.integers(0,n-SIZE+1)) for n in shape)
        return [tuple(slice(i,i+SIZE) for i in starts)]
    if rng is not None:
        intervals=[((0,n//2),(n//2,n)) for n in shape]
        boxes=[]
        for ya in intervals[0]:
            for xa in intervals[1]:
                starts=[int(rng.integers(a,b-PATCH+1)) for a,b in (ya,xa)]
                boxes.append(tuple(slice(i,i+PATCH) for i in starts))
        return boxes
    bounds=[((n-SIZE)//4,n-PATCH-(n-SIZE)//4) for n in shape]
    return [(slice(a,a+PATCH),slice(b,b+PATCH)) for a in bounds[0] for b in bounds[1]]


def plane_statistics(q,mask,labels,indices,layout,rng=None):
    estimates={name:np.zeros((3,2,len(LAGS)),dtype=np.int64) for name in ("orientation_only","reference_ids")}
    selected_indexed=0
    for normal, index in enumerate(indices):
        measured=q.take(index,axis=normal)
        valid=mask.take(index,axis=normal)
        reference=labels.take(index,axis=normal)
        boxes=rectangles(valid.shape,layout,rng)
        assert sum(np.prod(valid[b].shape) for b in boxes)==SIZE**2
        other=[a for a in range(3) if a!=normal]
        for box in boxes:
            m=valid[box]
            selected_indexed+=int(m.sum())
            local=_section_labels(measured[box],m,5.)
            for tag,data in (("orientation_only",local),("reference_ids",reference[box])):
                for view_axis,axis in enumerate(other):
                    estimates[tag][axis]+=pairs(data,view_axis)
    return estimates,selected_indexed


def evaluate(q,valid,lab):
    ref=np.where(valid,lab,0)
    # The reference score uses valid indexed pairs, including outside the observation footprint.
    parent=np.array([pairs(ref,a) for a in range(3)])
    crop=tuple(slice((n-SIZE)//2,(n-SIZE)//2+SIZE) for n in valid.shape)
    core=np.array([pairs(ref[crop],a) for a in range(3)])
    truth=parent[:,0]/parent[:,1]
    local=core[:,0]/core[:,1]
    rows=[]
    rng=np.random.default_rng(SEED)
    for num,den in ((1,3),(1,2),(2,3)):
        positions=[n*num//den for n in valid.shape]
        arms={}
        for layout in ("core","spread"):
            results,indexed=plane_statistics(q,valid,ref,positions,layout)
            for name, score in results.items():
                ratio=np.divide(score[:,0],score[:,1],out=np.full(truth.shape,np.nan),where=score[:,1]>0)
                if not np.isfinite(ratio).all():
                    raise ValueError("No scored axial pair in a required lag")
                arms[f"{layout}_{name}"]={"sampled_counts":score.tolist(),"attempted_pixels":3*SIZE**2,
                    "indexed_pixels":indexed,"parent_rmse_by_axis":np.sqrt(np.mean((ratio-truth)**2,axis=1)).tolist(),
                    "central_core_rmse_by_axis":np.sqrt(np.mean((ratio-local)**2,axis=1)).tolist(),
                    "mean_signed_error_by_axis":(ratio-truth).mean(axis=1).tolist()}
        repeats=[]
        for _ in range(DRAWS):
            draw={}
            for layout in ("core","spread"):
                raw,indexed=plane_statistics(q,valid,ref,positions,layout,rng)
                draw[layout]={"indexed_pixels":indexed}
                for name, tally in raw.items():
                    assert np.all(tally[:,1]>0)
                    estimate=tally[:,0]/tally[:,1]
                    draw[layout][name]=np.sqrt(np.mean((estimate-truth)**2,axis=1)).tolist()
            repeats.append(draw)
        rows.append({"plane_positions":positions,"arms":arms,"randomized_layouts":repeats})
    return {"shape":valid.shape,"truth_counts":parent.tolist(),"central_core_counts":core.tolist(),
            "core_to_parent_rmse_by_axis":np.sqrt(np.mean((local-truth)**2,axis=1)).tolist(),"rows":rows}


def main():
    rows=[]
    for name in SOURCES:
        origin,raw=load(name)
        with threadpool_limits(limits=2):
            result=evaluate(*raw)
        rows.append({"specimen":name,"origin_zyx":origin,"sha256":[hashlib.sha256(x.tobytes()).hexdigest() for x in raw],**result})
        print(name, result["shape"],flush=True)
    tmp=OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"lag_voxels":LAGS.tolist(),"layout_seed":SEED,"layout_repeats":DRAWS,
                               "specimens":rows},indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(OUTPUT)


if __name__=="__main__":
    main()
