"""Score the frozen orthogonal EBSD replay against independently acquired LabDCT."""
from __future__ import annotations

import io
import json
import zlib
from pathlib import Path

import h5py
import numpy as np
from threadpoolctl import threadpool_limits

from exp4_external import sha256
from exp4_observed import cr, load_reference
from exp5_three_plane_cubic_orientation_filter import filter_section
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_fixed_directional_dose_replay import DOSE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve
from exp7_pure_iron_cross_score import REGISTRATION
from exp7_pure_iron_dct import CRC32, MEMBER, SHA, UNCOMPRESSED_SIZE, get_member

OUT = Path('results/exp5/three_plane_pure_iron_cross_modality.json')
SHAPE = (48, 64, 64)
SEED = 97128


def sample_dct(fields, origin, rotation, shift, signs):
    index = np.moveaxis(np.indices(SHAPE), 0, -1) + origin
    target = np.rint(index @ rotation.T + shift).astype(int)
    lo, hi = target.min(axis=(0,1,2)), target.max(axis=(0,1,2)) + 1
    if np.any(lo < 0) or np.any(hi > fields['GrainID'].shape):
        raise ValueError('Scoring region lies outside the LabDCT field')
    box = tuple(slice(a,b) for a,b in zip(lo,hi))
    local = tuple(np.moveaxis(target-lo, -1, 0))
    labels = fields['GrainID'][box][local]
    phase = fields['Phases'][box][local]
    mask = fields['Mask'][box][local]
    q = fields['Quats'][box][local][..., [3,0,1,2]] * signs
    norm = np.linalg.norm(q, axis=-1)
    valid = (labels > 0) & (phase == 1) & (mask > 0) & (norm > 0)
    q[valid] /= norm[valid, None]
    return q, valid, labels


def score_frozen(hidden, prediction_hidden, references):
    def experiment(pred, cuts, sections, seen, position, truth, common, _):
        base, split, order, blocked, plans, _ = build_partition_family(pred,cuts,sections,seen,position,prediction_hidden)
        count = round(DOSE * min(map(len,plans.values())))
        candidates = dict(base=base,split=split)
        for k in ('observed_votes','axial_to_diagonal_cost'):
            labels, accepted = merge(split,base,order[k],blocked,count)
            assert len(accepted) == count
            candidates[k] = labels
        common &= np.logical_and.reduce([valid for _,valid,_ in references.values()])
        scores = {name:{k:metrics(labels, ref, common, hidden) for k,labels in candidates.items()}
                  for name,(_,_,ref) in references.items()}
        scores['ebsd'] = {k:metrics(labels, truth, common, hidden) for k,labels in candidates.items()}
        agreement = {name:metrics(truth, ref, common, hidden) for name,(_,_,ref) in references.items()}
        return dict(scores=scores, measured_ebsd_vs_dct=agreement, scored_hidden=int((common & hidden).sum()), accepted=count)
    return experiment


def replay(q, valid, truth, refs, frame, offset, seed):
    planned = [n//2 for n in valid.shape]
    actual = [p+d for p,d in zip(planned,offset)]
    guarded = [guard(mask,tuple(p for j,p in enumerate(planned) if j!=i))[0]
               for i,mask in enumerate(masks(valid.shape,'grid',planned))]
    sections, read = perturb(q,valid,REGIMES['clean'],guarded,actual,np.random.default_rng(seed))
    train, heldout = reserve(read,planned)
    inputs = [np.where(m[...,None],s,(1,0,0,0)).astype(s.dtype) for s,m in zip(sections,train)]
    filtered = [filter_section(a,m) for a,m in zip(inputs,train)]
    observed = footprint(train,actual,valid.shape)
    assert not (observed & footprint(heldout,actual,valid.shape)).any()
    fits = [fit_positions(a,train,planned) for a in (inputs,filtered)]
    positions = [x[0] if x[0] is not None else planned for x in fits]
    hidden = ~(footprint(read,actual,valid.shape) | footprint(read,positions[0],valid.shape)
               | footprint(read,positions[1],valid.shape))
    rows, orientation, cache = {}, {}, {}
    conditions = (('raw', positions[0], inputs), ('cubic_filter_only', positions[0], filtered),
                  ('cubic_filter', positions[1], filtered))
    for name, pos, data in conditions:
        shared = ~footprint(read,pos,valid.shape)
        key = (tuple(pos), data is filtered)
        if key not in cache:
            _, report = evaluate(q,valid,truth,data,train,pos,True,score_frozen(hidden,shared,refs),score_controls=False)
            cache[key] = report['split_merge']
        rows[name] = cache[key]
        per_ref = {}
        for key,(oq, ref_valid, _) in refs.items():
            angle = []
            for i,(sampled,mask,p) in enumerate(zip(data,train,actual)):
                use = mask & ref_valid.take(p,axis=i)
                angle.append(cr.misorientation_angle(cr.quat_mul(frame,sampled[use]), oq.take(p,axis=i)[use]))
            values = np.concatenate(angle)
            per_ref[key] = dict(count=len(values), mean_deg=float(values.mean()))
        orientation[name] = per_ref
    assert rows['raw']['scored_hidden'] == rows['cubic_filter']['scored_hidden']
    return dict(actual=actual, positions=positions, registration_ties=[x[1] for x in fits],
                acquired_counts=[int(m.sum()) for m in read], fit_counts=[int(m.sum()) for m in train],
                read_agreement=orientation, arms=rows)


def run():
    if not MEMBER.is_file():
        raise FileNotFoundError('The existing local LabDCT member is required for this replay')
    reg = json.loads(REGISTRATION.read_text())
    ref_sha = sha256(REGISTRATION)
    assert reg['calibration_z_stop']==40 and reg['reversed_ebsd_acquisition_order']
    q_sha = sha256(Path('data/raw/datasetA/PureIron.h5ebsd'))
    assert reg['ebsd_source_sha256']==q_sha and reg['dct_compressed_sha256']==SHA
    sensitivity = {'original':np.zeros(3,dtype=int)}
    for radius, suffix in ((4,''),(8,'_radius8')):
        archive = json.loads(REGISTRATION.with_name(f'pure_iron_residual_shift_4x{suffix}.json').read_text())
        assert archive['registration_sha256']==ref_sha and archive['ebsd_source_sha256']==q_sha
        assert archive['calibration_z_half_open']==[8,40]
        shifts = {tuple(r['variants']['global']['offset_native_dct_zyx']) for r in archive['rows']}
        shift, = shifts
        sensitivity[f'calibration_radius_{radius}'] = np.asarray(shift)
    fit = reg['end_restricted_geometry_holdout']
    rotation = np.asarray(fit['chosen_spatial_zyx']); translation = np.asarray(fit['chosen_translation_zyx'])
    frame = np.asarray(fit['chosen_orientation_rotation_wxyz']); signs=np.asarray(reg['dct_quaternion_signs'])
    arrays = tuple(a[::-1] for a in load_reference('PureIron'))
    z, y, x = arrays[1].shape
    assert z >= 40 + SHAPE[0]
    y0, x0 = (y-128)//2, (x-128)//2
    windows = [(40,y0+u,x0+v) for u in (0,64) for v in (0,64)]
    raw = zlib.decompress(get_member(), -zlib.MAX_WBITS)
    if len(raw) != UNCOMPRESSED_SIZE or zlib.crc32(raw) != CRC32:
        raise ValueError('LabDCT source failed the decompressed integrity check')
    results = []
    with h5py.File(io.BytesIO(raw),'r') as data:
        fields = data['DataContainers/PureIron/CellData']
        for i,origin in enumerate(windows):
            window = tuple(slice(o,o+n) for o,n in zip(origin,SHAPE))
            refs = {k:sample_dct(fields, origin, rotation, translation+delta, signs) for k,delta in sensitivity.items()}
            offset = (5,-7,4) if i%2==0 else (-5,7,-4)
            with threadpool_limits(limits=2):
                r = replay(*(a[window].copy() for a in arrays), refs, frame, offset, SEED+i)
            results.append(dict(origin_zyx_reversed_ebsd=origin,shape_zyx=SHAPE,offset=offset,seed=SEED+i,
                                references={k:v.tolist() for k,v in sensitivity.items()},
                                registration_sha256=ref_sha,ebsd_source_sha256=q_sha,dct_compressed_sha256=SHA,**r))
            save(results,False,OUT)
            print(origin,r['positions'],r['arms']['raw']['scored_hidden'],flush=True)
    assert len(results)==4
    save(results,True,OUT)


if __name__ == '__main__':
    run()
