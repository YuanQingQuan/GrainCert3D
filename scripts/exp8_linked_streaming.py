"""Replay frozen reconstruction with slab streaming and exact scored outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import deque
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_observed import cr, rc, track_sections
from exp8_linked_resources import CASES, LAGS_NATIVE, peak_working_set
from linked_sections import linked_sections
from section_flow import orientations_from_sections


OUT = Path("results/exp8/linked_streaming.json")
RUNS = ("nist_32_native", "nist_64_native", "nist_128_same_view")


def stripes(q, tracks, keep, shape, *, mode):
    """Yield each z plane once, with exactly the dense track IDs and arithmetic."""
    if mode == "dense":
        labels = linked_sections(q, tracks, keep, shape)
        yield from zip(orientations_from_sections(q, tracks, keep, labels), labels)
        return
    if keep[0] != 0 or keep[-1] != shape[0] - 1:
        raise ValueError("Streaming requires observed first and last sections")
    yield q[0], tracks[0]
    for i, gap in enumerate(np.diff(keep)):
        if gap == 1:
            yield q[i+1], tracks[i+1]
            continue
        slab = (int(gap)+1, *shape[1:])
        local = np.array([0, gap])
        labels = linked_sections(q[i:i+2], tracks[i:i+2], local, slab)
        orientations = orientations_from_sections(q[i:i+2], tracks[i:i+2], local, labels)
        yield from zip(orientations[1:], labels[1:])


def score(predicted, q, ref, valid, keep, step):
    hidden = np.ones(valid.shape[0], dtype=bool)
    hidden[keep] = False
    lags = tuple(k // step for k in LAGS_NATIVE)
    buffer = deque(maxlen=max(lags))
    c2 = np.zeros((3, len(lags), 3), dtype=np.int64)
    faces = np.zeros(3, dtype=np.int64)
    angle_sum, angle_n = 0., 0
    q_hash, label_hash = hashlib.sha256(), hashlib.sha256()

    def compare(p, r, use, face, c):
        if face:
            t = (p[0] != p[1]) & use
            s = (r[0] != r[1]) & use
            c[:] += (np.count_nonzero(t&s), np.count_nonzero(t), np.count_nonzero(s))
        else:
            c[:] += (np.count_nonzero((p[0] == p[1]) & use),
                     np.count_nonzero((r[0] == r[1]) & use), np.count_nonzero(use))

    for z, (orientation, lab) in enumerate(predicted):
        q_hash.update(orientation.tobytes())
        label_hash.update(lab.tobytes())
        use = valid[z] & (ref[z] > 0)
        assert np.all(lab[use] > 0)
        if hidden[z]:
            angle_sum += float(cr.misorientation_angle(orientation[use], q[z][use]).sum(dtype=np.float64))
            angle_n += int(use.sum())
        else:
            np.testing.assert_array_equal(orientation[use], q[z][use])
        current = (lab.copy(), ref[z], use)
        if z:
            earlier = buffer[-1]
            compare((earlier[0],lab), (earlier[1],ref[z]),
                    earlier[2] & use & (hidden[z-1] or hidden[z]), True,faces)
        for j, lag in enumerate(lags):
            if z >= lag:
                earlier = buffer[-lag]
                compare((earlier[0],lab),(earlier[1],ref[z]),
                        earlier[2] & use & (hidden[z-lag] or hidden[z]),False,c2[0,j])
        if hidden[z]:
            for axis in (0,1):
                for j, lag in enumerate((1,*lags)):
                    sl, sr = [slice(None)]*2,[slice(None)]*2
                    sl[axis],sr[axis]=slice(None,-lag),slice(lag,None)
                    a,b=tuple(sl),tuple(sr)
                    compare((lab[a],lab[b]),(ref[z][a],ref[z][b]),use[a] & use[b],
                            j==0,faces if not j else c2[axis+1,j-1])
        buffer.append(current)
    assert z+1 == len(valid)
    return {"orientation_sha256":q_hash.hexdigest(), "labels_sha256":label_hash.hexdigest(),
            "hidden_voxels":angle_n, "hidden_angle_deg":angle_sum/angle_n,
            "face_counts":faces.tolist(), "face_f1":2*int(faces[0])/int(faces[1:].sum()),
            "c2_counts":c2.tolist(), "native_lags": LAGS_NATIVE}


def worker(root, mode):
    q, valid, ref, measured, indexed, keep = (np.load(root/f"{n}.npy", mmap_mode="r")
                                               for n in ("q","valid","ref","measured","indexed","keep"))
    step = int((root/"step").read_text())
    with threadpool_limits(limits=2):
        t=perf_counter()
        tracks=track_sections(measured,indexed)
        tracking=perf_counter()-t
        t=perf_counter()
        row=score(stripes(measured,tracks,keep,valid.shape,mode=mode),q,ref,valid,keep,step)
    return {"shape":valid.shape,"tracking_seconds":tracking,
            "reconstruction_and_scoring_seconds":perf_counter()-t,
            "peak_working_set_bytes":peak_working_set(),"gpu_allocated_bytes":0,"metrics":row}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=Path)
    p.add_argument("--mode",choices=("dense","streamed"))
    a=p.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker,a.mode),allow_nan=False))
        return
    results={"complete":False,"cases":{}}
    with TemporaryDirectory(prefix="grain-stream-") as directory:
        root=Path(directory)
        with np.load("data/processed/NIST_IN718.npz") as data:
            fields=[data[key] for key in ("quat","mask","lab")]
        for name in RUNS:
            origin, extent, step, stride=CASES[name]
            box=tuple(slice(a,a+b,step) for a,b in zip(origin,extent))
            q,valid,ref=(x[box] for x in fields)
            keep=rc.known_slices(len(valid),stride)
            observed=q[keep].copy()
            observed[~valid[keep]]=(1,0,0,0)
            for tag,array in zip(("q","valid","ref","measured","indexed","keep"),(q,valid,ref,observed,valid[keep],keep)):
                np.save(root/f"{tag}.npy",array)
            (root/"step").write_text(str(step))
            modes={}
            for mode in ("dense","streamed"):
                result=subprocess.check_output([sys.executable,__file__,"--worker",directory,"--mode",mode],text=True)
                modes[mode]=json.loads(result)
                print(name,mode,modes[mode]["peak_working_set_bytes"],flush=True)
            assert modes["dense"]["metrics"] == modes["streamed"]["metrics"]
            archive=Path(f"results/exp8/linked_resources_{name}.json")
            old=json.loads(archive.read_text(encoding="utf-8"))["methods"]["linked_centroid"]
            metrics=modes["dense"]["metrics"]
            assert metrics["face_f1"]==old["strict_face_f1"] and metrics["hidden_voxels"]==old["hidden_count"]
            assert np.isclose(metrics["hidden_angle_deg"],old["hidden_mean_angle_deg"],atol=3e-6,rtol=0)
            counts=np.array(metrics["c2_counts"])
            c2=np.divide(counts[...,0]-counts[...,1],counts[...,2],out=np.zeros(counts.shape[:2]),where=counts[...,2]>0)
            for idx in np.ndindex(c2.shape):
                x=old["hidden_c2_delta_zyx"][idx[0]][idx[1]]
                assert (x is None and counts[idx][2]==0) or np.isclose(c2[idx],x,atol=1e-14,rtol=0)
            results["cases"][name]=modes
            save(results)
    results["complete"]=True
    save(results)


def save(data):
    tmp=OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(OUT)


if __name__=="__main__":
    main()
