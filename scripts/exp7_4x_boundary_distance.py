"""Audit distance-tolerant, one-to-one grain-interface localization on three specimens."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, maximum_flow
from threadpoolctl import threadpool_limits

from exp4_linked_sections import reconstruct
from exp4_observed import cr, track_sections
from exp7_frozen_4x_grain_geometry import archives
from linked_sections import linked_sections
from section_flow import orientations_from_sections, reconstruct_bounded


OUT = Path("results/exp4/frozen_4x_boundary_distance.json")
TOLERANCES = (1, 2)
USE_FLOW = "--augmenting" not in sys.argv


def matching(pred, target, spacing, radius, *, pair_ids=None):
    """Match parallel face centres injectively within the physical distance radius."""
    if not pred.any() or not target.any():
        return 0
    p = np.argwhere(pred)
    target_index = np.full(target.shape, -1, dtype=np.int32)
    target_index[target] = np.arange(target.sum(), dtype=np.int32)
    bounds = np.floor(radius / spacing + 1e-10).astype(int)
    rows, cols = [], []
    for delta in product(*(range(-m, m+1) for m in bounds)):
        if np.linalg.norm(np.asarray(delta) * spacing) > radius + 1e-10:
            continue
        to = p + delta
        within = ((to >= 0) & (to < target.shape)).all(axis=1)
        if pair_ids is not None:
            pred_ids, target_ids = pair_ids
            in_range = np.flatnonzero(within)
            within[in_range] &= (pred_ids[tuple(p[within].T)] == target_ids[tuple(to[within].T)])
        indices = np.flatnonzero(within)
        candidate = target_index[tuple(to[within].T)]
        good = candidate >= 0
        rows.append(indices[good])
        cols.append(candidate[good])
    i, j = np.concatenate(rows), np.concatenate(cols)
    if USE_FLOW:
        n, m = len(p), int(target.sum())
        source, sink = n + m, n + m + 1
        tail = np.r_[i, np.full(n, source), np.arange(n, n+m)]
        head = np.r_[n+j, np.arange(n), np.full(m, sink)]
        capacity = csr_matrix((np.ones(len(tail), dtype=np.int32), (tail, head)),
                              shape=(sink+1, sink+1))
        return int(maximum_flow(capacity, source, sink).flow_value)
    graph = csr_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(len(p), int(target.sum())))
    return int(np.count_nonzero(maximum_bipartite_matching(graph) >= 0))


def score_faces(part, ref, common, hidden, spacing):
    axes, pred_dist, truth_dist = [], [], []
    tol = np.asarray(TOLERANCES) * min(spacing)
    physical = defaultdict(float)
    face_voxels = np.zeros(common.shape, dtype=bool)
    for axis in range(3):
        a,b = [slice(None)]*3,[slice(None)]*3
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        a,b = tuple(a),tuple(b)
        support = common[a] & common[b] & (hidden[a] | hidden[b])
        real = support & (ref[a]!=ref[b])
        pred = support & (part[a]!=part[b])
        face_voxels[a] |= real
        face_voxels[b] |= real
        p,r = int(pred.sum()), int(real.sum())
        exact = int((pred & real).sum())
        area = float(np.prod(np.delete(spacing,axis)))
        physical["p"] += p*area
        physical["r"] += r*area
        physical["exact"] += exact*area
        match, cover_p, cover_r = [], [], []
        if p and r:
            dp = ndi.distance_transform_edt(~real,sampling=spacing)[pred]
            dr = ndi.distance_transform_edt(~pred,sampling=spacing)[real]
            pred_dist.append(dp)
            truth_dist.append(dr)
        else:
            dp,dr = np.full(p,np.inf),np.full(r,np.inf)
        for j, radius in enumerate(tol):
            n = matching(pred,real,spacing,radius)
            match.append(n)
            cp,ct = int((dp<=radius+1e-10).sum()),int((dr<=radius+1e-10).sum())
            assert exact<=n<=min(cp,ct)
            cover_p.append(cp);cover_r.append(ct)
            physical[f"match{j}"] += n*area
            physical[f"p{j}"] += cp*area
            physical[f"r{j}"] += ct*area
        axes.append({"normal":"zyx"[axis],"predicted":p,"reference":r,"exact":exact,
                     "one_to_one_matches":match,"independent_pred_hits":cover_p,"independent_ref_hits":cover_r})
    exact_score = 2*sum(a["exact"] for a in axes)/sum(a["predicted"]+a["reference"] for a in axes)
    denom = physical["p"]+physical["r"]
    symmetric = None
    if pred_dist and all(bool(a["predicted"])==bool(a["reference"]) for a in axes):
        dp,dr = np.concatenate(pred_dist),np.concatenate(truth_dist)
        symmetric = {"pred_to_ref_mean":float(dp.mean()),"ref_to_pred_mean":float(dr.mean()),
                     "pred_to_ref_p90":float(np.percentile(dp,90)),"ref_to_pred_p90":float(np.percentile(dr,90))}
    def balanced(p,r):
        return 2*p*r/(p+r) if p+r else 0.
    return {"exact_f1":exact_score,"axes":axes,"physical_tolerance_um":tol.tolist(),
            "area_weighted_exact_f1":2*physical["exact"]/denom,
            "area_weighted_one_to_one_f1":[2*physical[f"match{j}"]/denom for j in range(len(tol))],
            "area_weighted_independent_f1":[balanced(physical[f"p{j}"]/physical["p"],physical[f"r{j}"]/physical["r"])
                                           for j in range(len(tol))],
            "same_normal_distance_um":symmetric},face_voxels


def evaluate(q, valid, ref, keep, spacing, archived):
    measured=q[keep].copy()
    measured[~valid[keep]]=(1,0,0,0)
    tracks=track_sections(measured,valid[keep])
    linked=linked_sections(measured,tracks,keep,valid.shape)
    bounded_q,bounded=reconstruct_bounded(measured,tracks,keep,valid.shape,move=True)
    nearest=np.abs(np.arange(len(valid))[:,None]-keep).argmin(axis=1)
    arms={"nearest":(measured[nearest],tracks[nearest]),"bounded_flow":(bounded_q,bounded),
          "linked_centroid":(orientations_from_sections(measured,tracks,keep,linked),linked)}
    hidden=np.ones(valid.shape,dtype=bool)
    hidden[keep]=False
    common=valid & (ref>0)
    for _, labels in arms.values():
        common &= labels>0
    if int((common & hidden).sum())!=archived["paired_hidden_voxels"]:
        for _, labels, _ in reconstruct(measured,valid[keep],keep,valid.shape).values():
            common &= labels>0
    assert int((common & hidden).sum())==archived["paired_hidden_voxels"]
    result={}
    for tag,(field, labels) in arms.items():
        assert np.array_equal(field[keep],measured)
        result[tag],near=score_faces(labels,ref,common,hidden,np.asarray(spacing))
        assert result[tag]["exact_f1"]==archived["metrics"][tag]["face_f1"]
        use=common & hidden
        error=cr.misorientation_angle(field[use],q[use])
        near=near[use]
        result[tag]["orientation"]={"hidden_mean_deg":float(error.mean()),
          "near_reference_face_mean_deg":float(error[near].mean()) if near.any() else None,
          "away_from_reference_face_mean_deg":float(error[~near].mean()) if (~near).any() else None,
          "near_scored_voxels":int(near.sum())}
        assert np.isclose(error.mean(),archived["metrics"][tag]["hidden_deg"],atol=1e-6,rtol=0)
    return result


def save(rows,complete):
    tmp=OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"complete":complete,"rows":rows},indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(OUT)


def main():
    global OUT
    rows=[]
    if "--resume-flow" in sys.argv:
        rows=json.loads(OUT.read_text(encoding="utf-8"))["rows"]
        OUT=OUT.with_name("frozen_4x_boundary_distance_flow.json")
    done={(r["specimen"],tuple(r["origin_zyx"])) for r in rows}
    for material, path, old, arrays, spacing in archives():
        if (material,tuple(old["origin_zyx"])) in done:
            continue
        with threadpool_limits(limits=2):
            arms=evaluate(*arrays,np.asarray(old["keep"]),spacing,old)
        rows.append({"specimen":material,"archive":path.name,"origin_zyx":old["origin_zyx"],
                     "source_sha256":[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],"metrics":arms})
        save(rows,False)
        print(material,old["origin_zyx"],[(k,round(m["area_weighted_one_to_one_f1"][0],5)) for k,m in arms.items()],flush=True)
    assert len(rows)==51
    save(rows,True)


if __name__=="__main__":
    main()
