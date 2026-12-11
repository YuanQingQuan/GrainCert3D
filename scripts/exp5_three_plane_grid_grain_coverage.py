"""Use full-width, evenly spread scan lines to observe more grains at fixed pixel dose."""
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
from exp5_three_plane_field_of_view_registration import infer
from exp5_three_plane_field_of_view_transfer import load, SIZE
from exp7_frozen_4x_grain_geometry import components, contact_pairs, score_geometry, shapes
from exp8_linked_resources import strict_faces


OUT=Path("results/exp5/three_plane_grid_grain_coverage.json")
ARCHIVE=Path("results/exp5/three_plane_field_of_view_rails.json")
ARMS=("spread_rails","grid")


def grid_mask(shape, cross, budget):
    n,m=shape
    lines=[np.zeros(n,dtype=bool),np.zeros(m,dtype=bool)]
    lines[0][cross[0]]=True
    lines[1][cross[1]]=True
    def mask(): return lines[0][:,None] | lines[1][None,:]
    used=int(mask().sum())
    if not used<=budget<=n*m:
        raise ValueError("Incompatible scan budget")
    order=0
    while True:
        added=False
        for axis in (order%2,1-order%2):
            normal=lines[axis]
            cost=len(lines[1-axis])-int(lines[1-axis].sum())
            if normal.all() or used+cost>budget:
                continue
            blank=np.flatnonzero(~normal)
            sampled=np.flatnonzero(normal)
            length=len(normal)
            dist=np.abs(blank[:,None]-sampled[None,:]).min(axis=1)
            score=np.minimum(2*dist,np.minimum(2*blank+1,2*(length-blank)-1))
            normal[blank[np.argmax(score)]]=True
            used+=cost
            order=1-axis
            added=True
            break
        if not added:
            break
    sampled=mask()
    missing=budget-int(sampled.sum())
    if missing:
        distances=ndi.distance_transform_edt(~sampled)
        ids=np.flatnonzero(~sampled)
        take=ids[np.argsort(-distances.ravel()[ids],kind="stable")[:missing]]
        sampled.ravel()[take]=True
    assert int(sampled.sum())==budget
    assert sampled[cross[0],:].all() and sampled[:,cross[1]].all()
    return sampled


def grid_observations(q,valid,positions):
    planes,masks=[],[]
    for a,z in enumerate(positions):
        q_a, m = q.take(z,axis=a), valid.take(z,axis=a)
        cross=[p for i,p in enumerate(positions) if i!=a]
        mask=grid_mask(m.shape,cross,SIZE**2)&m
        q_a[~mask]=(1,0,0,0)
        planes.append(q_a)
        masks.append(mask)
    return planes,masks


def evaluate(q,valid,ref,positions):
    arms={}
    registrations={}
    for name in ARMS:
        sections,masks=grid_observations(q,valid,positions) if name=="grid" else observe(q,valid,positions,name)
        registration=infer(sections,masks,positions)
        registrations[name]=registration
        # A separate known-placement control keeps uneven registration errors from entering this comparison.
        arms[name]=partition(q,sections,masks,positions)
    hidden=~(arms["grid"][2] | arms["spread_rails"][2])
    common=valid & (ref>0)
    for field,lab,seen,_ in arms.values():
        common &= lab>0
        np.testing.assert_array_equal(field[seen],q[seen])
    use=common & hidden
    truth=components(np.where(common,ref,0),connectivity=1)
    ids=np.unique(truth[use])
    edges=contact_pairs(truth,hidden)
    spacing=(1.,1.,1.)
    reference_shapes=shapes(truth,hidden,spacing)
    result={}
    for n,(field,lab,seen,audit) in arms.items():
        anchors=np.unique(truth[common & seen])
        result[n]={**audit,"registration":registrations[n],
                   "reference_instances_touching_measurement":int(np.isin(ids,anchors).sum()),
                   "reference_contacts_with_two_observed_grains":int(np.isin(edges,anchors).all(axis=1).sum()),
                   "anchored_scoring_voxels":int(np.isin(truth[use],anchors).sum()),
                   "strict_face_f1":strict_faces(lab,ref,common,hidden),
                   "hidden_deg":float(cr.misorientation_angle(field[use],q[use]).mean()),
                   "axial_c2_rmse":long_range_scores(lab,ref,common,hidden),
                   "off_axis_c2_rmse":off_axis_errors(lab,ref,common,hidden),
                   **score_geometry(lab,truth,common,hidden,spacing,edges,reference_shapes)}
    return {"positions_zyx":positions,"scored_hidden_voxels":int(use.sum()),"metrics":result}


def save(rows,complete):
    temp=OUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete":complete,"rows":rows},indent=2,allow_nan=False),encoding="utf8")
    temp.replace(OUT)


def main():
    data=json.loads(ARCHIVE.read_text(encoding="utf8"))
    assert data["complete"]
    rows=[]
    for w in data["specimens"]:
        name=w["specimen"]
        origin,arrays=load(name)
        assert list(origin)==w["origin_zyx"]
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==w["source_sha256"]
        with threadpool_limits(limits=2):
            row=evaluate(*arrays,w["rows"][0]["positions_zyx"])
        rows.append({"specimen":name,"origin_zyx":origin,"source_sha256":w["source_sha256"],**row})
        save(rows,False)
        print(name,[(round(v["strict_face_f1"],5),v["reference_instances_touching_measurement"]) for v in row["metrics"].values()],flush=True)
    assert len(rows)==5
    save(rows,True)


if __name__=="__main__":
    main()
