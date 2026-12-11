"""Reduce EDT work while preserving every frozen linked-centroid prediction."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_observed import cr, rc, track_sections
from exp8_linked_streaming import score
from exp8_observed import peak_working_set
from advected import signed_section_distance
from linked_sections import linked_sections
from section_flow import average_compatible, orientations_from_sections


OUT = Path("results/exp8/linked_cropped_distances.json")
CASES = {"nist_64_native_4x": ("NIST_IN718", (32,32,32), (64,64,64)),
         "beladi_64_native_4x": ("BeladiFerrite_full", (2,69,85), (64,64,64)),
         "nist_128_native_4x": ("NIST_IN718", (0,0,0), (128,128,128))}


def capped_distance(inside, gap):
    y, x = np.nonzero(inside)
    box = tuple(slice(max(0, int(a.min())-gap), min(n, int(a.max())+gap+1))
                for a,n in zip((y,x),inside.shape))
    out = np.full(inside.shape, gap, dtype=np.float32)
    out[box] = np.clip(signed_section_distance(inside[box]), -gap, gap)
    return out


def geometry(sections, keep, shape):
    labels = np.zeros(shape, dtype=sections.dtype)
    labels[keep] = sections
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi-lo
        if gap < 2:
            continue
        left, right = sections[i:i+2]
        hidden = labels[lo+1:hi]
        costs = np.full(hidden.shape, np.inf)
        present_a, present_b = left>0, right>0
        supported = present_a | present_b
        fractions = np.arange(1,gap)/gap
        weights = [((1-t)*present_a,t*present_b) for t in fractions]
        absent = np.full(left.shape, gap, dtype=np.float32)
        for grain in np.union1d(left[present_a], right[present_b]):
            a,b = left==grain,right==grain
            paired = a.any() and b.any()
            if paired:
                da,db = map(signed_section_distance,(a,b))
                shift = np.asarray(ndi.center_of_mass(b))-ndi.center_of_mass(a)
            elif a.any():
                da,db = capped_distance(a,gap),absent
            else:
                da,db = absent,capped_distance(b,gap)
            for j,t in enumerate(fractions):
                aa,bb = da,db
                if paired:
                    aa = ndi.shift(da,t*shift,order=1,mode="nearest")
                    bb = ndi.shift(db,(t-1)*shift,order=1,mode="nearest")
                wa,wb = weights[j]
                cost = wa*aa+wb*bb
                change = (cost < costs[j]) & supported
                hidden[j,change] = grain
                costs[j,change] = cost[change]
    return labels


def orientation(measured, tracks, keep, labels):
    q = np.zeros((*labels.shape,4),dtype=measured.dtype)
    q[...,0] = 1
    q[keep] = measured
    boundaries = [ndi.find_objects(plane) for plane in tracks]
    for i,(lo,hi) in enumerate(zip(keep[:-1],keep[1:])):
        hidden = labels[lo+1:hi]
        if not len(hidden):
            continue
        for g, targets in enumerate(ndi.find_objects(hidden),start=1):
            if targets is None:
                continue
            sources = [b[g-1] if g <= len(b) else None for b in boundaries[i:i+2]]
            relevant = [targets[1:], *(b for b in sources if b is not None)]
            box = tuple(slice(min(b[a].start for b in relevant), max(b[a].stop for b in relevant)) for a in (0,1))
            fields = []
            for j,source in enumerate(sources):
                if source is None:
                    fields.append(None)
                    continue
                inside = tracks[i+j][box] == g
                nearest = ndi.distance_transform_edt(~inside,return_distances=False,return_indices=True)
                fields.append(measured[i+j][box][tuple(nearest)])
            left,right = fields
            for k in range(targets[0].start,targets[0].stop):
                z=lo+1+k
                target=hidden[k][box]==g
                t=(z-lo)/(hi-lo)
                if left is None or right is None:
                    available=right if left is None else left
                    if available is not None:
                        q[z][box][target]=available[target]
                else:
                    first,second=left[target],right[target]
                    fit=cr.misorientation_angle(first,second)<=5
                    chosen=(first if t<=.5 else second).copy()
                    chosen[fit]=average_compatible(first[fit],second[fit],t)
                    q[z][box][target]=chosen
    return q


def one_ended_envelope(section, ids, boxes, gap):
    distances = np.full(section.shape, gap, dtype=np.float32)
    winner = np.full(section.shape, ids[0], dtype=section.dtype)
    for grain in ids:
        extent = boxes[grain - 1]
        box = tuple(slice(max(0, part.start - gap), min(n, part.stop + gap))
                    for part, n in zip(extent, section.shape))
        local = np.clip(signed_section_distance(section[box] == grain), -gap, gap)
        selected = local < distances[box]
        distances[box][selected] = local[selected]
        winner[box][selected] = grain
    return distances, winner


def envelope_geometry(tracks, keep, shape):
    """Reduce either one-ended family into one signed-distance comparison per layer."""
    labels = np.zeros(shape, dtype=tracks.dtype)
    labels[keep] = tracks
    boxes = [ndi.find_objects(section) for section in tracks]
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap <= 1:
            continue
        left, right = tracks[i:i+2]
        a, b = left > 0, right > 0
        supported = a | b
        first, second = np.unique(left[a]), np.unique(right[b])
        fractions = np.arange(1, gap) / gap
        weights = [((1-t)*a, t*b) for t in fractions]
        field = labels[lo+1:hi]
        cost = np.full(field.shape, np.inf)

        def update(j, distance, identity):
            best, grain = cost[j], field[j]
            take = supported & ((distance < best) | ((distance == best) & (identity < grain)))
            best[take] = distance[take]
            grain[take] = identity if np.isscalar(identity) else identity[take]

        for side, section, available, ids in (
            (0, left, a, np.setdiff1d(first, second)),
            (1, right, b, np.setdiff1d(second, first)),
        ):
            if not len(ids):
                continue
            distance, winner = one_ended_envelope(section, ids, boxes[i+side], gap)
            winner[~available] = ids[0]
            for j, w in enumerate(weights):
                terms = (distance, gap) if side == 0 else (gap, distance)
                update(j, w[0]*terms[0]+w[1]*terms[1], winner)

        for grain in np.intersect1d(first, second):
            va, vb = left == grain, right == grain
            da, db = map(signed_section_distance, (va, vb))
            shift = np.asarray(ndi.center_of_mass(vb)) - ndi.center_of_mass(va)
            for j, t in enumerate(fractions):
                aa = ndi.shift(da, t*shift, order=1, mode="nearest")
                bb = ndi.shift(db, (t-1)*shift, order=1, mode="nearest")
                wa, wb = weights[j]
                update(j, wa*aa + wb*bb, grain)
    return labels


def worker(root,method):
    q,mask,ref,measured,available,keep = (np.load(root/f"{n}.npy",mmap_mode="r")
                                          for n in ("q","mask","ref","measured","available","keep"))
    with threadpool_limits(limits=2):
        t=perf_counter()
        tracks=track_sections(measured,available)
        tracking=perf_counter()-t
        t=perf_counter()
        if method=="frozen":
            labels=linked_sections(measured,tracks,keep,mask.shape)
        elif method=="envelope":
            labels=envelope_geometry(tracks,keep,mask.shape)
        else:
            labels=geometry(tracks,keep,mask.shape)
        geo=perf_counter()-t
        if method == "envelope":
            return {"tracking_seconds": tracking, "geometry_seconds": geo,
                    "orientation_seconds": 0.,
                    "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
                    "peak_working_set_bytes": peak_working_set()}
        t=perf_counter()
        if method=="frozen":
            pred=orientations_from_sections(measured,tracks,keep,labels)
        else:
            pred=orientation(measured,tracks,keep,labels)
        orient=perf_counter()-t
        t=perf_counter()
        result=score(zip(pred,labels),q,ref,mask,keep,1)
        score_seconds=perf_counter()-t
    return {"tracking_seconds":tracking,"geometry_seconds":geo,"orientation_seconds":orient,
            "score_seconds":score_seconds,"peak_working_set_bytes":peak_working_set(),"metrics":result}


def write(data, output):
    tmp=output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(output)


def main():
    envelope_only = sys.argv[1:] == ["--envelope"]
    if len(sys.argv)>1 and not envelope_only:
        print(json.dumps(worker(Path(sys.argv[1]),sys.argv[2]),allow_nan=False))
        return
    output = OUT.with_name("linked_distance_envelope.json") if envelope_only else OUT
    methods = ("envelope",) if envelope_only else ("frozen", "cropped")
    result={"complete":False,"rate":4,"cases":{}}
    with TemporaryDirectory(prefix="grain-edt-") as path:
        root=Path(path)
        for name,(source,origin,shape) in CASES.items():
            box=tuple(slice(o,o+s) for o,s in zip(origin,shape))
            with np.load(f"data/processed/{source}.npz") as raw:
                q,mask,ref=(raw[key][box].copy() for key in ("quat","mask","lab"))
            keep=rc.known_slices(q.shape[0],4)
            observed=q[keep].copy()
            observed[~mask[keep]]=(1,0,0,0)
            for key,a in zip(("q","mask","ref","measured","available","keep"),(q,mask,ref,observed,mask[keep],keep)):
                np.save(root/f"{key}.npy",a)
            arms={}
            for method in methods:
                log=subprocess.check_output([sys.executable,__file__,path,method],text=True)
                arms[method]=json.loads(log)
                print(name,method,round(arms[method]["geometry_seconds"]+arms[method]["orientation_seconds"],2),flush=True)
            if not envelope_only:
                assert arms["frozen"]["metrics"]==arms["cropped"]["metrics"], name
            result["cases"][name]={"source":source,"origin":origin,"shape":shape,"arms":arms}
            write(result, output)
    result["complete"]=True
    write(result, output)


if __name__=="__main__":
    main()
