"""Count reference instances and contacts reachable from measured identities."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_three_plane_field_of_view_reconstruction import observe
from exp5_three_plane_field_of_view_transfer import load
from exp7_frozen_4x_grain_geometry import components, contact_pairs


SOURCE=Path("results/exp5/three_plane_field_of_view_rails.json")
OUT=Path("results/exp5/three_plane_anchored_capacity.json")


def evaluate(q, valid, labels, pos, expected_hidden):
    measured={}
    for mode in ("core","spread","spread_rails"):
        _, masks=observe(q,valid,pos,mode)
        seen=np.zeros(valid.shape,dtype=bool)
        for axis,(z,m) in enumerate(zip(pos,masks)):
            np.moveaxis(seen,axis,0)[z] |= m
        measured[mode]=seen
    common=valid & (labels>0)
    hidden=~np.logical_or.reduce(list(measured.values()))
    use=common & hidden
    assert int(use.sum())==expected_hidden
    partition=components(np.where(common,labels,0),connectivity=1)
    ids=np.unique(partition[use])
    pairs=contact_pairs(partition,hidden)
    faces = 0
    for axis in range(3):
        lab, valid_support, missing = (np.moveaxis(x, axis, 0) for x in (partition, common, hidden))
        faces += int(np.count_nonzero((lab[:-1] != lab[1:]) & valid_support[:-1] & valid_support[1:] &
                                     (missing[:-1] | missing[1:])))
    arms={}
    for mode,seen in measured.items():
        anchors=np.unique(partition[seen & common])
        hits=np.isin(partition[use],anchors)
        arms[mode]={"reference_hidden_instances":len(ids),
                    "instances_touching_measurement":int(np.isin(ids,anchors).sum()),
                    "hidden_voxels":int(use.sum()),"anchored_hidden_voxels":int(hits.sum()),
                    "reference_contacts":len(pairs), "reference_hidden_faces":faces,
                    "contacts_with_two_observed_endpoints":int(np.isin(pairs,anchors).all(axis=1).sum())}
    return arms


def main():
    prior=json.loads(SOURCE.read_text(encoding="utf-8"))
    assert prior["complete"]
    rows=[]
    for w in prior["specimens"]:
        origin,raw=load(w["specimen"])
        r=w["rows"][0]
        m=evaluate(*raw,r["positions_zyx"],r["paired_hidden_voxels"])
        rows.append({"specimen":w["specimen"],"origin_zyx":origin,"positions_zyx":r["positions_zyx"],
                     "metrics":m})
    temp=OUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"rows":rows},indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(OUT)


if __name__=="__main__":
    main()
