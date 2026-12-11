"""Validate both endpoint identities on distance-tolerant hidden grain boundaries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_linked_sections import reconstruct
from exp4_observed import track_sections
from exp7_4x_boundary_distance import matching
from exp7_frozen_4x_grain_geometry import archives, components, instance_matches
from linked_sections import linked_sections
from section_flow import reconstruct_bounded


OUT = Path("results/exp4/frozen_4x_identity_boundary_distance.json")
POSITION = Path("results/exp4/frozen_4x_boundary_distance.json")
INSTANCES = Path("results/exp4/frozen_4x_grain_geometry.json")


def pair_codes(left, right, base):
    return (np.minimum(left, right).astype(np.int64) * base +
            np.maximum(left, right))


def pair_count_cap(p, r):
    ids, count = np.unique(p, return_counts=True)
    truths, truth_count = np.unique(r, return_counts=True)
    _, a, b = np.intersect1d(ids, truths, return_indices=True)
    return int(np.minimum(count[a], truth_count[b]).sum())


def score(labels, truth, common, hidden, spacing, position_old, instances_old):
    pred = components(np.where(common,labels,0),connectivity=1)
    identities, inst = instance_matches(pred, truth, common & hidden)
    for key,value in inst.items():
        assert value == instances_old[key]
    mapped = identities[pred]
    matched_reference_ids = np.zeros(int(truth.max())+1, dtype=bool)
    matched_reference_ids[identities[identities>0]] = True
    base = len(matched_reference_ids)
    totals = np.zeros(9, dtype=float)
    details = []
    for axis in range(3):
        left,right = [slice(None)]*3,[slice(None)]*3
        left[axis],right[axis] = slice(None,-1),slice(1,None)
        a,b = tuple(left),tuple(right)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        raw = use & (pred[a] != pred[b])
        real = use & (truth[a] != truth[b])
        keyed = raw & (mapped[a]>0) & (mapped[b]>0)
        eligible = real & matched_reference_ids[truth[a]] & matched_reference_ids[truth[b]]
        codes = (pair_codes(mapped[a],mapped[b],base),pair_codes(truth[a],truth[b],base))
        p,r = int(raw.sum()),int(real.sum())
        assert (p,r)==tuple(position_old["axes"][axis][k] for k in ("predicted","reference"))
        exact = int((keyed & eligible & (codes[0]==codes[1])).sum())
        cap = pair_count_cap(codes[0][keyed],codes[1][eligible])
        n = [matching(keyed,eligible,spacing,tol,pair_ids=codes)
             for tol in position_old["physical_tolerance_um"]]
        assert exact <= n[0] <= n[1] <= cap
        assert all(x<=y for x,y in zip(n,position_old["axes"][axis]["one_to_one_matches"]))
        v=(p,r,int(keyed.sum()),int(eligible.sum()),cap,exact,*n,int((raw&real).sum()))
        area=float(np.prod(np.delete(spacing,axis)))
        totals += area*np.asarray(v)
        details.append({"normal":"zyx"[axis],"predicted_faces":p,"reference_faces":r,
                        "identified_predicted_faces":v[2],"identified_reference_faces":v[3],
                        "identity_and_count_cap":cap,"identified_exact":exact,
                        "identified_tolerant":n})
    p,r,kp,kr,cap,exact,t1,t2,previous = totals
    assert np.isclose(2*previous/(p+r),position_old["area_weighted_exact_f1"],atol=1e-13,rtol=0)
    f=lambda n:float(2*n/(p+r))
    return {"axes":details,"prediction_area_with_two_matched_identities":float(kp/p),
            "reference_area_with_two_matched_identities":float(kr/r),
            "identity_availability_f1_cap":f(min(kp,kr)),
            "pair_area_f1_cap":f(cap),
            "identified_exact_f1":f(exact),
            "identified_tolerant_f1":[f(t1),f(t2)],
            "position_only_tolerant_f1":position_old["area_weighted_one_to_one_f1"],
            "physical_tolerance_um":position_old["physical_tolerance_um"]}


def evaluate(q, valid, ref, keep, old, spacing, position, inst):
    measured=q[keep].copy()
    measured[~valid[keep]]=(1,0,0,0)
    tracks=track_sections(measured,valid[keep])
    linked=linked_sections(measured,tracks,keep,valid.shape)
    _, bounded=reconstruct_bounded(measured,tracks,keep,valid.shape,move=True)
    nearest=np.abs(np.arange(len(valid))[:,None]-keep).argmin(axis=1)
    arms={"nearest":tracks[nearest],"bounded_flow":bounded,"linked_centroid":linked}
    hidden=np.ones(valid.shape,dtype=bool)
    hidden[keep]=False
    common=valid & (ref>0)
    for labels in arms.values():
        common &= labels>0
    if int((common & hidden).sum())!=old["paired_hidden_voxels"]:
        for _, labels, _ in reconstruct(measured,valid[keep],keep,valid.shape).values():
            common &= labels>0
    assert int((common & hidden).sum())==old["paired_hidden_voxels"]
    truth=components(np.where(common,ref,0),connectivity=1)
    return {name:score(labels,truth,common,hidden,np.asarray(spacing),position[name],inst[name])
            for name,labels in arms.items()}


def save(rows,complete):
    tmp=OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"complete":complete,"rows":rows},indent=2,allow_nan=False),
                   encoding="utf-8")
    tmp.replace(OUT)


def main():
    pos=json.loads(POSITION.read_text(encoding="utf-8"))
    assert pos["complete"]
    raw=json.loads(INSTANCES.read_text(encoding="utf-8"))
    key=lambda r:(r["specimen"],tuple(r["origin_zyx"]))
    by_position={key(r):r for r in pos["rows"]}
    by_instance={key(r):r for r in raw["rows"]}
    rows=[]
    for name, archive, old, arrays, spacing in archives():
        k=name,tuple(old["origin_zyx"])
        prepared=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        p,i=by_position[k],by_instance[k]
        assert p["source_sha256"]==i["source_sha256"]==prepared
        with threadpool_limits(limits=2):
            arms=evaluate(*arrays,np.asarray(old["keep"]),old,spacing,p["metrics"],i["metrics"])
        rows.append({"specimen":name,"origin_zyx":old["origin_zyx"],"archive":archive.name,
                     "source_sha256":prepared,"metrics":arms})
        save(rows,False)
        print(name,old["origin_zyx"],[round(a["identified_tolerant_f1"][0],5) for a in arms.values()],flush=True)
    assert len(rows)==51
    save(rows,True)


if __name__=="__main__":
    main()
