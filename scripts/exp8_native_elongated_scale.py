"""Extend measured field-of-view checks and exercise the 256-cube resource ceiling."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from exp8_cuda_directional_compatibility import evaluate

OUT=Path('results/exp8/native_elongated_scale_and_256_resources.json')
SOURCES=('BeladiFerrite_full','AA6014_IA_interior','AA6014_NoIA_remote')
EXTENTS=(64,128,256)
PHYSICAL_LAGS=(16,20,24)


def central(A,length,axis,stride=1):
    first=(A.shape[axis]-length)//2
    selector=tuple(slice(first,first+length,stride) if i==axis else slice(None) for i in range(3))
    return A[selector]


def physical_curve(field, valid, axis, stride):
    p=np.moveaxis(field,axis,0)
    m=np.moveaxis(valid & (field>0),axis,0)
    line_center=np.zeros(p.shape[1:],bool)
    line_center[p.shape[1]//2,:]=True
    line_center[:,p.shape[2]//2]=True
    rows=[]
    for physical_lag in PHYSICAL_LAGS:
        lag=physical_lag//stride
        allowed=m[:-lag]&m[lag:]
        same=allowed & (p[:-lag]==p[lag:])
        full_count=int(allowed.sum()); sample_count=int(allowed[:,line_center].sum())
        full_same=int(same.sum()); sample_same=int(same[:,line_center].sum())
        if full_count==0 or sample_count==0:
            raise ValueError('Reference and central sections must support all physical lags')
        volume=full_same/full_count
        central_plane=sample_same/sample_count
        rows.append(dict(separation_in_native_steps=physical_lag, volume_c2=volume,
                         central_planes_c2=central_plane, central_minus_volume=central_plane-volume,
                         volume_pairs=full_count, central_pairs=sample_count))
    return rows


def save(d,complete):
    t=OUT.with_suffix('.tmp'); d['complete']=complete
    t.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8'); t.replace(OUT)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('The benchmark uses one CUDA device')
    torch.ones(1,device='cuda').sum().cpu()
    result=dict(device=torch.cuda.get_device_name(),device_bytes=torch.cuda.get_device_properties(0).total_memory,
                cuda=torch.version.cuda,torch=torch.__version__,native=[],resource_only=[])
    for name in SOURCES:
        source=Path('data/processed')/f'{name}.npz'
        with np.load(source) as data:
            field,valid=data['lab'],data['mask']
        axis=int(np.argmax(field.shape))
        payload=hashlib.sha256(source.read_bytes()).hexdigest()
        for mode,extents in (('enlarge_native_view',[(e,1) for e in EXTENTS]),
                             ('change_sampling_at_fixed_view',[(256,s) for s in (4,2,1)])):
            for native_extent,stride in extents:
                p=central(field,native_extent,axis,stride); m=central(valid,native_extent,axis,stride)
                timing=evaluate(p,m)
                row=dict(specimen=name,source_sha256=payload,mode=mode,axis='zyx'[axis],native_extent=native_extent,
                         native_sampling_stride=stride,physical_curve=physical_curve(p,m,axis,stride),**timing)
                result['native'].append(row)
                save(result,False)
                print(name,mode,native_extent,stride,row['gpu_median_seconds'],flush=True)
    with np.load('data/processed/NIST_IN718.npz') as data:
        field,valid=data['lab'],data['mask']
    tiled=np.empty((256,)*3,dtype=np.int32)
    mask=np.tile(valid,(2,)*3)
    size=int(field.max())+1
    for i,origin in enumerate(np.ndindex(2,2,2)):
        box=tuple(slice(128*n,128*(n+1)) for n in origin)
        tiled[box]=np.where(field>0,field+size*i,0)
    row=evaluate(tiled,mask)
    result['resource_only'].append(dict(construction='NIST IN718 repeated on eight tiles with disjoint positive labels; resource benchmark only',**row))
    print('resource cube',row['shape_zyx'],row['gpu_median_seconds'],row['gpu_peak_allocated_bytes'],flush=True)
    assert len(result['native'])==18 and len(result['resource_only'])==1
    save(result,True)


if __name__=='__main__':
    main()
