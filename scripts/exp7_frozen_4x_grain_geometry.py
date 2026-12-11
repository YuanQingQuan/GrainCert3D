"""Audit 4× grain geometry and contacts on frozen independent replays."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance
from skimage.measure import label as components
from threadpoolctl import threadpool_limits

from exp4_linked_sections import reconstruct
from exp4_observed import cr, mx
from exp7_al1050_labdct import al6016_data, cube, source_data
from exp7_beladi_axis_replay import DATA as BELADI, AUDIT as BELADI_AUDIT
from grains import grain_table


ROOT = Path("results/exp4")
OUTPUT = ROOT / "frozen_4x_grain_geometry.json"
MIN_SIZE = 16


def contact_pairs(labels, hidden):
    pairs = []
    for axis in range(3):
        left = [slice(None)]*3
        right = left.copy()
        left[axis], right[axis] = slice(None,-1), slice(1,None)
        left, right = tuple(left), tuple(right)
        a, b = labels[left], labels[right]
        use = (a > 0) & (b > 0) & (a != b) & (hidden[left] | hidden[right])
        pairs.append(np.sort(np.column_stack((a[use], b[use])), axis=1))
    return np.unique(np.concatenate(pairs), axis=0)


def instance_matches(pred, real, use):
    a, b = pred[use], real[use]
    count_a = np.bincount(a, minlength=int(pred.max())+1)
    count_b = np.bincount(b, minlength=int(real.max())+1)
    pairs, shared = np.unique(np.column_stack((a,b)), axis=0, return_counts=True)
    pa, pb = pairs.T
    # Strictly more than half guarantees one-to-one matches in two partitions.
    select = 3*shared > count_a[pa]+count_b[pb]
    pa, pb = pa[select], pb[select]
    np.testing.assert_equal(len(pa), len(np.unique(pa)))
    np.testing.assert_equal(len(pb), len(np.unique(pb)))
    mapping = np.zeros(len(count_a), dtype=np.intp)
    mapping[pa] = pb
    return mapping, {"predicted_instances": int(np.count_nonzero(count_a[1:])),
                     "reference_instances": int(np.count_nonzero(count_b[1:])),
                     "matched_iou_gt_half": len(pa)}


def shapes(labels, hidden, spacing):
    t = grain_table(labels, spacing)
    on_edge = np.unique(np.concatenate([labels.take(k, axis=a).ravel()
                                        for a in range(3) for k in (0,-1)]))
    selected = ((t["count"] >= MIN_SIZE) & np.isin(t["id"], np.unique(labels[hidden]))
                & ~np.isin(t["id"], on_edge))
    valid_aspect = selected & (np.linalg.eigvalsh(t["inertia"])[:,0] > 1e-8)
    return np.log(t["volume"][selected]), np.log(t["aspect"][valid_aspect])


def score_geometry(part, truth, support, hidden, spacing, ref_edges, ref_shapes):
    field = np.where(support, part, 0)
    labeled = components(field, connectivity=1)
    mapping, counts = instance_matches(labeled, truth, support & hidden)
    predicted = contact_pairs(labeled, hidden)
    converted = mapping[predicted]
    real_set = set(map(tuple,ref_edges))
    known = (converted > 0).all(axis=1)
    hits = sum(tuple(sorted(pair)) in real_set for pair in converted[known])
    p, r = len(predicted), len(ref_edges)
    n, m = counts["predicted_instances"], counts["reference_instances"]
    volume, ratio = shapes(labeled, hidden, spacing)
    return {**counts, "instance_f1": 2*counts["matched_iou_gt_half"]/(n+m) if n+m else None,
            "predicted_hidden_contacts":p,"reference_hidden_contacts":r,"known_identity_contacts":int(known.sum()),
            "matched_contacts": hits, "contact_f1": 2*hits/(p+r) if p+r else None,
            "disconnected_extra_components":int(labeled.max())-int(np.unique(field[field>0]).size),
            "interior_size_records":len(volume), "interior_aspect_records":len(ratio),
            "reference_interior_size_records": len(ref_shapes[0]),
            "reference_interior_aspect_records": len(ref_shapes[1]),
            "log_volume_w1":float(wasserstein_distance(volume,ref_shapes[0])) if len(volume) and len(ref_shapes[0]) else None,
            "log_aspect_w1":float(wasserstein_distance(ratio,ref_shapes[1])) if len(ratio) and len(ref_shapes[1]) else None}


def evaluate(q, valid, ref, keep, spacing, recorded):
    measured=q[keep].copy()
    measured[~valid[keep]]=(1,0,0,0)
    results=reconstruct(measured,valid[keep],keep,valid.shape)
    common=valid & (ref>0)
    hidden=np.ones(valid.shape,bool)
    hidden[keep]=False
    for field, lab, _ in results.values():
        np.testing.assert_array_equal(field[keep],measured)
        common &= lab>0
    assert int((common&hidden).sum())==recorded["paired_hidden_voxels"]
    truth=components(np.where(common,ref,0),connectivity=1)
    target_edges=contact_pairs(truth,hidden)
    target_shapes=shapes(truth,hidden,spacing)
    output={}
    for name in ("nearest","bounded_flow","linked_centroid"):
        field, lab, _=results[name]
        original=recorded["metrics"][name]
        f1=mx.interface_face_scores(lab,ref,common,hidden)["exact_f1_micro"]
        assert f1==original["face_f1"]
        angle=float(cr.misorientation_angle(field[common&hidden],q[common&hidden]).mean())
        assert np.isclose(angle,original["hidden_deg"],rtol=0,atol=1e-6)
        output[name]={"face_f1":f1,"hidden_deg":angle,**score_geometry(
            lab,truth,common,hidden,spacing,target_edges,target_shapes)}
    return output


def archives():
    for specimen, filename, loader in (
            ("Al1050","al1050_labdct_sparse.json",source_data),
            ("Al6016-T4","al6016_labdct_sparse.json",al6016_data)):
        arrays, meta=loader()
        file=ROOT/filename
        data=json.loads(file.read_text(encoding="utf-8"))
        spacing=tuple(meta["voxel_size_xyz_um"])[::-1]
        for row in data["rows"]:
            if row["side"]==32 and row["rate"]==4:
                yield specimen,file,row,cube(arrays,row["origin_zyx"],32),spacing
    with np.load(BELADI) as data:
        arrays=tuple(data[key] for key in ("quat","mask","lab"))
    file=ROOT/"beladi_ferrite_axis_replay.json"
    audit=json.loads(BELADI_AUDIT.read_text(encoding="utf-8"))
    for row in json.loads(file.read_text(encoding="utf-8"))["rows"]:
        if row["slice_normal"]=="z" and row["native_stride"]==4:
            yield "BeladiFerrite",file,row,cube(arrays,row["origin_zyx"],64),audit["spacing_um_zyx"]


def main():
    rows=[]
    for specimen, path, datum, arrays, sp in archives():
        with threadpool_limits(limits=2):
            scores=evaluate(*arrays,np.asarray(datum["keep"]),sp,datum)
        rows.append({"specimen":specimen,"archive":path.name,"origin_zyx":datum["origin_zyx"],
                     "shape":list(arrays[1].shape),"spacing":list(sp),
                     "source_sha256":[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],"metrics":scores})
        print(specimen, datum["origin_zyx"],
              {name: tuple(round(value, 4) if value is not None else None
                           for value in (metrics["instance_f1"], metrics["contact_f1"]))
               for name, metrics in scores.items()}, flush=True)
    output={"minimum_interior_shape_voxels":MIN_SIZE,"rows":rows}
    temporary=OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(OUTPUT)


if __name__=="__main__":
    main()
