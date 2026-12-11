"""Replay the published PolyMicros sampler on archived Beladi inputs with a local checkpoint."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from exp4_external import sha256
from exp4_observed import cr, mx, track_sections
from exp4_section_flow import sampled_c2
from exp7_al1050_labdct import cube
from exp7_beladi_axis_replay import DATA, OUTPUT as WINDOWS
from exp7_polymicros_orientation_audit import COMMIT, RELEASE, euler, from_euler
from grains import segment_grains
from section_flow import reconstruct_bounded

CONFIG = RELEASE/'official_release_config.json'
PREFLIGHT = Path('results/exp4/polymicros_beladi_preflight.json')
CAPACITY = Path('results/exp4/polymicros_beladi_capacity.json')
OUT = Path('results/exp4/polymicros_beladi_author_weights.json')
STEPS = 50


def representations():
    source = RELEASE/'ROGSHUtils.py'
    spec = importlib.util.spec_from_file_location('polymicros_replay_codec',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.ROGSH432.__new__(module.ROGSH432)
    ea = np.load(RELEASE/'GSHTrees/euler_432.npy',allow_pickle=False)
    table = np.load(RELEASE/'GSHTrees/rogsh_432.npy',allow_pickle=False)
    return encoder,ea,table,cKDTree(table)


def tensor(code, device):
    """Archive (z,y,x,c) to the released Conv3d convention (batch,c,x,y,z)."""
    return torch.as_tensor(np.ascontiguousarray(code.transpose(3,2,1,0)[None]),device=device)


def encoded_input(measured, observed, keep, shape, codec, table, tree, device):
    code = np.full((*shape,3),np.nan,dtype=np.float32)
    points = codec.ROGSH(euler(measured[observed]))
    _, index = tree.query(points)
    front = np.full((*observed.shape,3),np.nan,dtype=np.float32)
    front[observed] = table[index]
    code[keep] = front
    values = tensor(code,device)
    mask = values.isfinite()

    def clamp(sample):
        return torch.where(mask,values,sample)

    return code,clamp


def author_model(config, side, checkpoint, folder, device, *, smoke=False):
    sys.path.insert(0,str(RELEASE.resolve()))
    from diffusion import Diffusion
    from Unet import UnetND

    channels, base = ((1,2),8) if smoke else (tuple(config['channels']),config['udim'])
    unet = UnetND(base,dim_mults=channels,channels=config['in_channels'])
    unet.sample_size,unet.in_channels,unet.dims = side,config['in_channels'],config['dims']
    model = Diffusion(model=unet,bins_max=config['sample_steps'],samples_path=folder)
    if checkpoint is not None:
        state = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)['state_dict']
        ema = {k.removeprefix('model_ema.'):v for k,v in state.items() if k.startswith('model_ema.')}
        model.model_ema.load_state_dict(ema,strict=True)
    # Inference uses the EMA network. Keeping a second copy on the GPU serves no inference purpose.
    del model.model
    return model.to(device).eval()


def read_windows():
    archive = json.loads(WINDOWS.read_text(encoding='utf-8'))
    assert sha256(DATA)==archive['source_sha256']
    with np.load(DATA,allow_pickle=False) as data:
        arrays = data['quat'],data['mask'],data['lab']
    for row in archive['rows']:
        if row['native_stride']==4 and row['slice_normal']=='z':
            yield row,cube(arrays,row['origin_zyx'],64)


def physical_scores(prediction, q, truth, common, hidden, measured, keep):
    prediction[keep] = measured
    labels,_ = segment_grains(prediction,common,threshold=5.,min_voxels=16)
    assert np.array_equal(labels>0,common)
    delta = sampled_c2(labels,common,hidden)-sampled_c2(truth,common,hidden)
    use = common & hidden
    return dict(mean_deg=float(cr.misorientation_angle(prediction[use],q[use]).mean()),
                strict_f1=mx.interface_face_scores(labels,truth,common,hidden)['exact_f1_micro'],
                c2_rmse=np.sqrt(np.mean(delta**2,axis=1)).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--capacity',action='store_true')
    parser.add_argument('--half',action='store_true')
    args = parser.parse_args()
    if not (args.preflight or args.capacity) and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error('Provide a local author checkpoint, or explicitly use --preflight or --capacity.')
    if (args.preflight or args.capacity) and args.checkpoint is not None or (args.preflight and args.capacity):
        parser.error('Choose one run mode.')
    assert torch.cuda.is_available()
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    assert config['dims']==3 and config['in_channels']==3 and not config['periodic']
    codec,ea,table,tree = representations()
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        model = author_model(config,8 if args.preflight else 64,args.checkpoint,temp,'cuda',smoke=args.preflight)
        if args.preflight:
            small = np.full((8,8,8,3),np.nan,dtype=np.float32)
            small[0] = 0.25
            fixed = tensor(small,'cuda')
            dummy = model.sample(steps=4,generator=torch.Generator(device='cuda').manual_seed(17),
                                 cond_fn=lambda x:torch.where(fixed.isfinite(),fixed,x))
            assert dummy.shape==fixed.shape and torch.isfinite(dummy).all()
            assert torch.equal(dummy[fixed.isfinite()],fixed[fixed.isfinite()])
        if args.capacity:
            record,(q,valid,_) = next(read_windows())
            keep = np.asarray(record['keep'])
            code,clamp = encoded_input(q[keep],valid[keep],keep,valid.shape,codec,table,tree,'cuda')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            observed = np.isfinite(code).all(axis=-1)
            with torch.autocast(device_type='cuda',enabled=args.half,dtype=torch.float16):
                value = model.sample(steps=2,generator=torch.Generator(device='cuda').manual_seed(17),cond_fn=clamp)
            projected = clamp(value)[0].float().cpu().numpy().transpose(3,2,1,0)
            assert np.isfinite(projected).all()
            np.testing.assert_array_equal(projected[observed],code[observed])
            result = dict(complete=True,kind='random weights, published network, one native 64-cube sampler step',
                          observed=int(observed.sum()),precision='FP16 autocast' if args.half else 'FP32',
                          seconds=perf_counter()-start,device=torch.cuda.get_device_name(),commit=COMMIT,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                          config_sha256=sha256(CONFIG),checkpoint_sha256=None)
            CAPACITY.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            print(result,flush=True)
            return
        for i,(record,(q,valid,truth)) in enumerate(read_windows()):
            keep = np.asarray(record['keep'])
            measured = q[keep].copy()
            code,clamp = encoded_input(measured,valid[keep],keep,valid.shape,codec,table,tree,'cuda')
            observed = np.isfinite(code).all(axis=-1)
            assert np.count_nonzero(observed)==valid[keep].sum()
            assert np.array_equal(np.where(observed.any(axis=(1,2)))[0],keep)
            row = dict(origin_zyx=record['origin_zyx'],keep=keep.tolist(),observed=int(observed.sum()))
            if args.preflight:
                probe = clamp(torch.full((1,3,64,64,64),-3.,device='cuda'))
                restored = probe[0].cpu().numpy().transpose(3,2,1,0)
                np.testing.assert_array_equal(restored[observed],code[observed])
                assert np.all(restored[~observed]==-3.)
                row['maximum_condition_magnitude'] = float(np.abs(code[observed]).max())
            else:
                with torch.no_grad(),torch.autocast(device_type='cuda',enabled=args.half,dtype=torch.float16):
                    sample = model.sample(steps=STEPS,generator=torch.Generator(device='cuda').manual_seed(50341+i),cond_fn=clamp)
                prediction = clamp(sample)[0].float().cpu().numpy().transpose(3,2,1,0)
                assert np.isfinite(prediction).all() and np.array_equal(prediction[observed],code[observed])
                near = keep[np.argmin(np.abs(np.arange(len(q))[:,None]-keep),axis=1)]
                label = track_sections(measured,valid[keep])
                base, partition_map = reconstruct_bounded(measured,label,keep,valid.shape,move=True)
                common = valid & (truth>0) & (partition_map>0)
                hidden = np.ones(valid.shape,dtype=bool); hidden[keep] = False
                _, index = tree.query(prediction.reshape(-1,3))
                decoded = from_euler(ea[index]).reshape(q.shape).astype(q.dtype)
                # Report the raw released lookup separately from sample-frame recovery using only visible layers.
                rz = cr.euler_to_quat(np.arange(4)*90.,0.,0.)
                orbit = np.concatenate((rz,cr.quat_mul(rz,cr.euler_to_quat(0.,180.,0.))))
                anchor = q[near]
                recovered, best = decoded.copy(),np.full(valid.shape,np.inf)
                for rotation in orbit:
                    choice = cr.quat_mul(rotation,decoded)
                    error = cr.misorientation_angle(choice,anchor)
                    update = error<best
                    recovered[update],best[update] = choice[update],error[update]
                row['scores'] = {k:physical_scores(p,q,truth,common,hidden,measured,keep)
                                 for k,p in dict(bounded_flow=base,nearest=anchor,
                                                 released_lookup=decoded,anchored_lookup=recovered).items()}
                row['rogsh_mae'] = float(np.abs(prediction[common&hidden]-codec.ROGSH(euler(q[common&hidden]))).mean())
            rows.append(row)
    assert len(rows)==12
    result = dict(complete=True, kind='random 8-cube sampler and Beladi mask preflight' if args.preflight
                  else 'published checkpoint replay on new Beladi windows',commit=COMMIT,source_sha256=sha256(DATA),
                  config_sha256=sha256(CONFIG),checkpoint_sha256=None if args.preflight else sha256(args.checkpoint),
                  device=torch.cuda.get_device_name(),precision='FP16 autocast' if args.half else 'FP32',rows=rows)
    (PREFLIGHT if args.preflight else OUT).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(result['kind'],len(rows),sum(r['observed'] for r in rows),flush=True)


if __name__=='__main__':
    main()
