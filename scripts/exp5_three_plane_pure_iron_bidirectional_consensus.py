"""Test both instrument directions and score only boundary decisions shared by the references."""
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
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_fixed_directional_dose_replay import DOSE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import endpoints, evaluate, save
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_pure_iron_cross_modality import OUT as PREVIOUS, SHAPE, sample_dct
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve
from exp7_pure_iron_cross_score import REGISTRATION
from exp7_pure_iron_dct import CRC32, MEMBER, SHA, UNCOMPRESSED_SIZE, get_member

OUT = Path('results/exp5/three_plane_pure_iron_bidirectional_consensus.json')


def agreed_faces(labels, references, common, hidden):
    counts = dict(eligible=0, agreed=0, agreed_boundary=0, prediction=0, hits=0,
                  predicted_disputed=0)
    for direction in range(3):
        a,b = endpoints(3,direction)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        faces = [r[a] != r[b] for r in references]
        stable = use & np.logical_and.reduce([f == faces[0] for f in faces[1:]])
        predicted = labels[a] != labels[b]
        target = stable & faces[0]
        counts['eligible'] += int(use.sum())
        counts['agreed'] += int(stable.sum())
        counts['agreed_boundary'] += int(target.sum())
        counts['prediction'] += int((predicted & stable).sum())
        counts['hits'] += int((predicted & target).sum())
        counts['predicted_disputed'] += int((predicted & use & ~stable).sum())
    denom = counts['prediction'] + counts['agreed_boundary']
    counts['strict_face_f1'] = 2*counts['hits']/denom if denom else None
    return counts


def experiment(references, shared, hidden, predictor_hidden, face_experiment=None):
    def run(pred, cuts, sections, seen, positions, _truth, _common, _hidden):
        base, split, order, denied, plans, _ = build_partition_family(pred,cuts,sections,seen,positions,predictor_hidden)
        cap = round(DOSE * min(map(len,plans.values())))
        parts = dict(base=base,split=split)
        for k in ('observed_votes','axial_to_diagonal_cost'):
            labels, accepted = merge(split,base,order[k],denied,cap)
            assert len(accepted)==cap
            parts[k] = labels
        common = shared & np.logical_and.reduce([lab>0 for lab in parts.values()])
        separate = {k:{name:metrics(lab,ref,common,hidden) for name,lab in parts.items()}
                    for k,ref in references.items()}
        agreed = {}
        for k in references:
            if k=='ebsd':
                continue
            pair = (references['ebsd'], references[k])
            agreed[k] = {name:agreed_faces(lab,pair,common,hidden) for name,lab in parts.items()}
        agreed['all_transforms'] = {name:agreed_faces(lab,list(references.values()),common,hidden)
                                   for name,lab in parts.items()}
        result = dict(per_reference=separate, agreed_reference=agreed,
                      scored_hidden=int((common & hidden).sum()), accepted=cap)
        if face_experiment is not None:
            result['tolerant_reference'] = face_experiment(parts, references, common, hidden, agreed)
        return result
    return run


def observations(q, valid, planned, actual, seed):
    guarded = [guard(m,tuple(p for j,p in enumerate(planned) if j!=i))[0]
               for i,m in enumerate(masks(valid.shape,'grid',planned))]
    sections, read = perturb(q,valid,REGIMES['clean'],guarded,actual,np.random.default_rng(seed))
    train,_ = reserve(read,planned)
    inputs = [np.where(m[...,None],s,(1,0,0,0)).astype(s.dtype) for s,m in zip(sections,train)]
    inferred, ties = fit_positions(inputs,train,planned)
    use = planned if inferred is None else inferred
    return (inputs,read,train,use,ties)


def replay(arrays, refs, frame, prior, face_experiment=None):
    eq, ev, elab = arrays
    dq, dv, dlab = refs['original']
    dq = cr.quat_mul(cr.quat_conj(frame),dq).astype(eq.dtype)
    dq[~dv] = (1,0,0,0)
    dictionaries = {'ebsd':(eq,ev,elab),'labdct':(dq,dv,dlab)}
    planned = [n//2 for n in SHAPE]
    actual = prior['actual']
    sources = {name:observations(q,valid,planned,actual,prior['seed']) for name,(q,valid,_) in dictionaries.items()}
    assert sources['ebsd'][3] == prior['positions'][0]
    hidden = np.ones(SHAPE,dtype=bool)
    for _,read,_,position,_ in sources.values():
        hidden &= ~(footprint(read,position,SHAPE) | footprint(read,actual,SHAPE))
    shared = ev & (elab > 0)
    for _, valid, labels in refs.values():
        shared &= valid & (labels > 0)
    references = dict(ebsd=elab, **{name:v[2] for name,v in refs.items()})
    results = {}
    for name,(q,valid,truth) in dictionaries.items():
        s, read, train, pos, ties = sources[name]
        predictor_hidden = ~footprint(read,pos,SHAPE)
        _, out = evaluate(q,valid,truth,s,train,pos,True,experiment(references,shared,hidden,predictor_hidden,
                                                                   face_experiment),
                          score_controls=False)
        results[name] = dict(position=pos,ties=ties,fit_pixels=[int(m.sum()) for m in train],**out['split_merge'])
    assert len({x['scored_hidden'] for x in results.values()})==1
    return results


def main(face_experiment=None, output=OUT):
    prior = json.loads(PREVIOUS.read_text(encoding='utf-8'))
    assert prior['complete'] and MEMBER.is_file()
    reg = json.loads(REGISTRATION.read_text(encoding='utf-8'))
    sha = sha256(REGISTRATION)
    fit = reg['end_restricted_geometry_holdout']
    rotation = np.asarray(fit['chosen_spatial_zyx']); shift = np.asarray(fit['chosen_translation_zyx'])
    frame = np.asarray(fit['chosen_orientation_rotation_wxyz']); signs = np.asarray(reg['dct_quaternion_signs'])
    assert sha256(Path('data/raw/datasetA/PureIron.h5ebsd'))==reg['ebsd_source_sha256']
    arrays = tuple(a[::-1] for a in load_reference('PureIron'))
    raw = zlib.decompress(get_member(),-zlib.MAX_WBITS)
    if len(raw)!=UNCOMPRESSED_SIZE or zlib.crc32(raw)!=CRC32:
        raise ValueError('LabDCT integrity check failed')
    rows = []
    with h5py.File(io.BytesIO(raw),'r') as data:
        fields = data['DataContainers/PureIron/CellData']
        for prior_row in prior['rows']:
            assert prior_row['registration_sha256']==sha and prior_row['dct_compressed_sha256']==SHA
            origin = prior_row['origin_zyx_reversed_ebsd']
            box = tuple(slice(o,o+n) for o,n in zip(origin,SHAPE))
            refs = {k:sample_dct(fields,origin,rotation,shift+np.asarray(delta),signs)
                    for k, delta in prior_row['references'].items()}
            with threadpool_limits(limits=2):
                result = replay(tuple(a[box].copy() for a in arrays),refs,frame,prior_row,face_experiment)
            rows.append(dict(origin_zyx=origin,actual=prior_row['actual'],registration_sha256=sha,
                             references=prior_row['references'],inputs=result))
            save(rows,False,output)
            print(origin,[r['position'] for r in result.values()],flush=True)
    assert len(rows)==4
    save(rows,True,output)


if __name__=='__main__':
    main()
