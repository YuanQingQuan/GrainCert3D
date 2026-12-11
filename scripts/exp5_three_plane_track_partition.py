"""Isolate loss of measured grain identity after three-section orientation transport."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_chord_exchange import long_range_scores
from exp5_section_reach import off_axis_errors
from exp5_three_plane_field_of_view_reconstruction import observe, partition
from exp5_three_plane_field_of_view_transfer import load
from exp7_frozen_4x_grain_geometry import components, contact_pairs, instance_matches, score_geometry, shapes
from exp8_linked_resources import strict_faces


OUT=Path("results/exp5/three_plane_track_partition.json")
REFERENCE=Path("results/exp5/three_plane_field_of_view_rails.json")
REGISTRATION=Path("results/exp5/three_plane_field_of_view_registration.json")


def split_regions(labels, seed, positions, tracks, *, same_plane_only):
    output=labels.copy()
    offset=int(labels.max())
    conflict=0
    applied=0
    for label,box in enumerate(ndi.find_objects(labels),start=1):
        if box is None:
            continue
        region=labels[box]==label
        evidence=region & (seed[box]>0)
        if len(np.unique(seed[box][evidence]))<2:
            continue
        conflict+=1
        if same_plane_only:
            joint=False
            for axis,pos in enumerate(positions):
                if not box[axis].start <= pos < box[axis].stop:
                    continue
                in_plane=region.take(pos-box[axis].start,axis=axis)
                cropped=tuple(s for a,s in enumerate(box) if a!=axis)
                ids=tracks[axis][cropped]
                if len(np.unique(ids[in_plane & (ids>0)]))>=2:
                    joint=True
                    break
            if not joint:
                continue
        near=ndi.distance_transform_edt(~evidence,return_distances=False,return_indices=True)
        mapped=seed[box][tuple(near)]
        output[box][region]=offset+mapped[region]
        # Keep newly assigned grain identities distinct between different source regions.
        offset+=int(mapped.max())
        applied+=1
    return components(output,connectivity=1), {"multi_track_regions":conflict,"split_regions":applied}


def contact_contrast(field, lab, common, hidden):
    low,total=0,0
    for axis in range(3):
        left,right=[slice(None)]*3,[slice(None)]*3
        left[axis],right[axis]=slice(None,-1),slice(1,None)
        a,b=tuple(left),tuple(right)
        use=common[a]&common[b]&(hidden[a]|hidden[b])&(lab[a]!=lab[b])
        total+=int(use.sum())
        low+=int(np.count_nonzero(cr.misorientation_angle(field[a][use],field[b][use])<=5.))
    return {"predicted_faces":total,"predicted_faces_at_most_5deg":low}


def evaluate(q, valid, ref, positions, archive):
    observed={}
    for mode in ("core","spread","spread_rails"):
        observed[mode]=observe(q,valid,positions,mode)
    sections,masks=observed["spread_rails"]
    field,baseline,seen,_,assignment,tracks=partition(q,sections,masks,positions,return_tracks=True)
    seed=np.where(seen,assignment,0)
    hidden=np.ones(valid.shape,dtype=bool)
    for _,m in observed.values():
        for axis,(pos,mask) in enumerate(zip(positions,m)):
            np.moveaxis(hidden,axis,0)[pos][mask]=False
    common=valid & (ref>0) & (baseline>0)
    shared=common & hidden
    assert int(shared.sum())==archive["paired_hidden_voxels"]
    strict=strict_faces(baseline,ref,common,hidden)
    assert strict==archive["metrics"]["spread_rails"]["strict_face_f1"]
    angle=float(cr.misorientation_angle(field[shared],q[shared]).mean())
    assert np.isclose(angle,archive["metrics"]["spread_rails"]["hidden_mean_deg"],atol=1e-6,rtol=0.)
    candidates={"res_segmented":(baseline,{}),"track_transport":(assignment,{})}
    candidates["split_all_tracks"]=split_regions(baseline,seed,positions,tracks,same_plane_only=False)
    candidates["split_same_plane"]=split_regions(baseline,seed,positions,tracks,same_plane_only=True)
    truth=components(np.where(common,ref,0),connectivity=1)
    geometry=(contact_pairs(truth,hidden),shapes(truth,hidden,(1.,1.,1.)))
    ref_anchors=np.unique(truth[common & seen])
    result={}
    for name,(labels,audit) in candidates.items():
        assert np.all(labels[common]>0)
        part=components(np.where(common,labels,0),connectivity=1)
        recovered,_=instance_matches(part,truth,shared)
        known=int(np.count_nonzero((recovered>0)&np.isin(recovered,ref_anchors)))
        result[name]={**audit,**contact_contrast(field,labels,common,hidden),
                      "strict_face_f1":strict_faces(labels,ref,common,hidden),
                      "axial_13_24_rmse":long_range_scores(labels,ref,common,hidden),
                      "off_axis_rmse":off_axis_errors(labels,ref,common,hidden),
                      "matched_iou50_with_anchors":known,
                      **score_geometry(labels,truth,common,hidden,(1.,1.,1.),*geometry)}
    assert result["res_segmented"]["matched_iou_gt_half"]==archive["metrics"]["spread_rails"]["matched_iou_gt_half"]
    return {"hidden_voxels":int(shared.sum()),"identical_orientation_error_deg":angle,
            "arms":result,"positions_zyx":positions}


def save(rows,complete):
    tmp=OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"complete":complete,"rows":rows},indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(OUT)


def main():
    archive=json.loads(REFERENCE.read_text(encoding="utf-8"))
    registration=json.loads(REGISTRATION.read_text(encoding="utf-8"))
    assert archive["complete"]
    rows=[]
    for w,g in zip(archive["specimens"],registration["specimens"]):
        r=w["rows"][0]
        solved=g["rows"][1]["spread_rails"]
        assert g["specimen"]==w["specimen"] and solved["tied_best_positions"]==1
        assert solved["estimated"]==r["positions_zyx"]
        name=w["specimen"]
        origin,arrays=load(name)
        assert list(origin)==w["origin_zyx"]
        assert [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]==w["source_sha256"]
        with threadpool_limits(limits=2):
            metrics=evaluate(*arrays,solved["estimated"],r)
        rows.append({"specimen":name,"origin_zyx":origin,**metrics})
        save(rows,False)
        print(name,[round(x["strict_face_f1"],5) for x in metrics["arms"].values()],flush=True)
    assert len(rows)==5
    save(rows,True)


if __name__=="__main__":
    main()
