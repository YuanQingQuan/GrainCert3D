"""Test equal-dose fragment merges with and without a crystallographic contact gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_chord_exchange import long_range_scores
from exp5_section_reach import off_axis_errors
from exp5_three_plane_field_of_view_reconstruction import observe, partition
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as GRID, grid_observations
from exp7_frozen_4x_grain_geometry import components, contact_pairs, score_geometry, shapes
from exp8_linked_resources import strict_faces


OUT=Path("results/exp5/three_plane_grid_fragment_merges.json")
MAX_RATIO=.25
LOW_ANGLE=5.
MIN_LOW_FRACTION=.5


def contact_graph(labels, field):
    width=int(labels.max())+1
    codes=[]
    low=[]
    for axis in range(3):
        left,right=[slice(None)]*3,[slice(None)]*3
        left[axis],right[axis]=slice(None,-1),slice(1,None)
        a,b=tuple(left),tuple(right)
        first,second=labels[a],labels[b]
        use=(first>0)&(second>0)&(first!=second)
        p,q=first[use],second[use]
        codes.append(np.minimum(p,q).astype(np.int64)*width+np.maximum(p,q))
        low.append(cr.misorientation_angle(field[a][use],field[b][use])<=LOW_ANGLE)
    keys,inverse,counts=np.unique(np.concatenate(codes),return_inverse=True,return_counts=True)
    low_count=np.bincount(inverse,weights=np.concatenate(low),minlength=len(keys)).astype(int)
    return keys//width,keys%width,counts,low_count


def plan(labels,field,seen):
    count=np.bincount(labels.ravel())
    observed=np.zeros(len(count),dtype=bool)
    observed[np.unique(labels[seen])]=True
    observed[0]=True
    a,b,faces,low=contact_graph(labels,field)
    sources=np.r_[a,b]
    targets=np.r_[b,a]
    faces=np.tile(faces,2)
    low=np.tile(low,2)
    eligible=(~observed[sources]) & (count[sources]<=MAX_RATIO*count[targets])
    sources,targets,faces,low=(v[eligible] for v in (sources,targets,faces,low))
    degree=np.bincount(sources,minlength=len(count))
    order=np.argsort(sources,kind="stable")
    ends=np.r_[0,np.cumsum(degree)]
    proposals={}
    for src in np.flatnonzero(degree):
        ids=order[ends[src]:ends[src+1]]
        supported=ids[low[ids]>=MIN_LOW_FRACTION*faces[ids]]
        if not len(supported):
            continue
        area_index=ids[np.lexsort((targets[ids],-faces[ids]))[0]]
        angle_index=supported[np.lexsort((targets[supported],-faces[supported],-low[supported]))[0]]
        proposals[int(src)]=(int(targets[area_index]),int(targets[angle_index]))
    direct=[np.arange(len(count),dtype=labels.dtype) for _ in range(2)]
    for src in sorted(proposals,key=lambda s:(-count[s],s)):
        for mapping,target in zip(direct,proposals[src]):
            assert count[target]>=4*count[src]
            mapping[src]=mapping[target]
    first,second=(m[labels] for m in direct)
    np.testing.assert_array_equal(first!=labels,second!=labels)
    assert np.array_equal(first[seen],labels[seen]) and np.array_equal(second[seen],labels[seen])
    return {"area":first,"angular":second},{"candidate_sources":len(proposals),
            "different_first_neighbors":sum(a!=b for a,b in proposals.values()),
            "altered_voxels":int(np.count_nonzero(first!=labels))}


def evaluate(q,valid,ref,record):
    pos=record["positions_zyx"]
    sections,masks=grid_observations(q,valid,pos)
    field,base,seen,_=partition(q,sections,masks,pos)
    _,prior_masks=observe(q,valid,pos,"spread_rails")
    hidden=~seen
    for a,(i,p) in enumerate(zip(pos,prior_masks)):
        np.moveaxis(hidden,a,0)[i] &= ~p
    common=valid & (ref>0) & (base>0)
    use=common & hidden
    assert int(use.sum())==record["scored_hidden_voxels"]
    old=record["metrics"]["grid"]
    assert strict_faces(base,ref,common,hidden)==old["strict_face_f1"]
    # Compare physically connected grains even if a transported label originally had islands.
    connected=components(base,connectivity=1)
    branches,audit=plan(connected,field,seen)
    truth=components(np.where(common,ref,0),connectivity=1)
    spacing=(1.,1.,1.)
    ref_edges=contact_pairs(truth,hidden)
    ref_shapes=shapes(truth,hidden,spacing)
    metrics={}
    for name,labels in (("grid",connected),*branches.items()):
        metrics[name]={"strict_face_f1":strict_faces(labels,ref,common,hidden),
                       "axial_c2_rmse":long_range_scores(labels,ref,common,hidden),
                       "off_axis_c2_rmse":off_axis_errors(labels,ref,common,hidden),
                       **score_geometry(labels,truth,common,hidden,spacing,ref_edges,ref_shapes)}
    assert metrics["grid"]["strict_face_f1"]==old["strict_face_f1"]
    assert metrics["grid"]["matched_iou_gt_half"]==old["matched_iou_gt_half"]
    assert metrics["grid"]["matched_contacts"]==old["matched_contacts"]
    audit["altered_hidden_scored_voxels"]=int(((branches["area"]!=connected)&use).sum())
    return {"positions_zyx":pos,"scored_hidden_voxels":int(use.sum()),"audit":audit,"metrics":metrics}


def save(data):
    tmp=OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(OUT)


def main():
    original=json.loads(GRID.read_text(encoding="utf8"))
    assert original["complete"]
    data={"complete":False,"size_ratio":MAX_RATIO,"low_angle_deg":LOW_ANGLE,
          "minimum_low_angle_face_fraction":MIN_LOW_FRACTION,"rows":[]}
    for prior in original["rows"]:
        name=prior["specimen"]
        origin,arrays=load(name)
        assert list(origin)==prior["origin_zyx"]
        digest=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        assert digest==prior["source_sha256"]
        with threadpool_limits(limits=2):
            row=evaluate(*arrays,prior)
        data["rows"].append({"specimen":name,"origin_zyx":origin,"source_sha256":digest,**row})
        save(data)
        print(name,row["audit"],flush=True)
    assert len(data["rows"])==5
    data["complete"]=True
    save(data)


if __name__=="__main__":
    main()
