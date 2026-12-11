"""Test whether exposed-layer validation selects useful 4× interface edits."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_linked_sections import cr, linked_sections, track_sections
from exp5_three_plane_connected_relaxation import moves
from exp7_4x_connected_boundary_transfer import proposals
from exp7_4x_connected_boundary_transfer_external import ZIRCALOY_SURVEY, source_cases, write
from exp7_4x_local_contact_transfer import OUT as PREVIOUS, contact_support
from section_flow import orientations_from_sections, reconstruct_bounded

OUT = Path('results/exp4/observed_contact_selection_4x.json')
BASE = 'bounded_flow'
METHODS = (BASE,'two_sided','one_contact','both_contacts')


def boundary_samples(orientations, common):
    samples = []
    for axis in (1,2):
        a,b = [slice(None)]*3,[slice(None)]*3
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        a,b = tuple(a),tuple(b)
        paired = common[a] & common[b]
        angle = cr.misorientation_angle(orientations[a][paired],orientations[b][paired])
        samples.append((a,b,paired,angle>=5.))
    return samples


def validation(measured,indexed,keep,shape):
    scores = []
    for parity in (0,1):
        test = np.arange(1,len(keep)-1)[parity::2]
        fit = np.ones(len(keep),dtype=bool)
        fit[test] = False
        source,read,where = measured[fit],indexed[fit],keep[fit]
        tracks = track_sections(source,read)
        base_q,base = reconstruct_bounded(source,tracks,where,shape,move=True)
        guide = linked_sections(source,tracks,where,shape,local_transport=False)
        guide_q = orientations_from_sections(source,tracks,where,guide)
        proposal,two_sided,priority = proposals(base,guide,where)
        both,one = contact_support(base,proposal,two_sided,where)
        domains = {'two_sided':two_sided,'one_contact':one,'both_contacts':both}
        targets = keep[test]
        common = indexed[test] & (base[targets]>0) & (guide[targets]>0)
        q = measured[test]
        edges = boundary_samples(q,common)
        labels = {BASE:base}
        for key,domain in domains.items():
            labels[key],_,_ = moves(base,np.where(domain,proposal,base),priority,1)
        row = {}
        for name,lab in labels.items():
            out = lab[targets]
            changed = out != base[targets]
            np.testing.assert_array_equal(out[changed],guide[targets][changed])
            predicted_q = np.where(changed[...,None],guide_q[targets],base_q[targets])
            angles = cr.misorientation_angle(predicted_q[common],q[common])
            predicted,reference,hit = 0,0,0
            for a,b,valid,target in edges:
                boundary = (out[a]!=out[b])[valid]
                predicted += int(boundary.sum())
                reference += int(target.sum())
                hit += int((boundary & target).sum())
            row[name] = dict(face=2.*hit/(predicted+reference) if predicted+reference else 0.,
                             angle=float(angles.mean()),count=int(common.sum()),
                             moves=int((changed&common).sum()))
        scores.append(row)
    return scores


def choice(pairs):
    face = {m:np.asarray([s[m]['face']-s[BASE]['face'] for s in pairs]) for m in METHODS}
    angle = {m:np.asarray([s[BASE]['angle']-s[m]['angle'] for s in pairs]) for m in METHODS}
    pooled = max(METHODS,key=lambda m:face[m].mean())
    joint = [m for m in METHODS[1:] if np.all(face[m]>0) and np.all(angle[m]>0)]
    consensus = max(joint,key=lambda m:face[m].mean()) if joint else BASE
    return dict(pooled_face=pooled, joint_consensus=consensus)


def run_one(item):
    row,arrays,keep = item
    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
    q,mask,_ = arrays
    observed = q[keep].copy()
    observed[~mask[keep]] = (1,0,0,0)
    with threadpool_limits(limits=2):
        folds = validation(observed,mask[keep],keep,mask.shape)
    return dict(**row,visible=folds,indexed_fraction=float(mask[keep].mean()),selected=choice(folds))


def features(row,name):
    vectors = np.array([(f[name]['face']-f[BASE]['face'],f[BASE]['angle']-f[name]['angle'],
                         f[name]['moves']/max(f[name]['count'],1)) for f in row['visible']])
    return np.r_[vectors.mean(axis=0),np.abs(vectors[0]-vectors[1]),row['indexed_fraction']]


def fit_and_select(rows,primary):
    for target in rows:
        training = [r for r in rows if r['specimen'] in primary and r['specimen']!=target['specimen']]
        counts = {s:sum(r['specimen']==s for r in training) for s in primary}
        x,y,weight = [],[],[]
        for r in training:
            base = r['metrics'][BASE]
            for name in METHODS[1:]:
                m = r['metrics'][name]
                x.append(features(r,name))
                y.append([m['face_f1']-base['face_f1'],base['hidden_deg']-m['hidden_deg']])
                weight.append(1/counts[r['specimen']])
        x,y,w = np.asarray(x),np.asarray(y),np.asarray(weight)
        offset = np.average(x,axis=0,weights=w)
        scale = np.sqrt(np.average((x-offset)**2,axis=0,weights=w))
        scale[scale<1.e-12] = 1
        centered = (x-offset)/scale
        y0 = np.average(y,axis=0,weights=w)
        coef = np.linalg.solve(centered.T@(centered*w[:,None])+np.eye(x.shape[1]),
                               centered.T@((y-y0)*w[:,None]))
        estimates = {m:y0+((features(target,m)-offset)/scale)@coef for m in METHODS[1:]}
        admissible = [m for m,p in estimates.items() if np.all(p>0)]
        target['selected']['specimen_held_out_ridge'] = max(admissible,key=lambda m:estimates[m][0]) if admissible else BASE
        target['ridge_prediction'] = {m:p.tolist() for m,p in estimates.items()}
        target['ridge_training_specimens'] = [s for s,count in counts.items() if count]


def main():
    archive = json.loads(PREVIOUS.read_text(encoding='utf-8'))
    assert archive['complete'] and len(archive['rows'])==25
    work = []
    for specimen in (*archive['primary'],*archive['auxiliary']):
        prior = [r for r in archive['rows'] if r['specimen']==specimen]
        suffix = '_visible_survey_189' if specimen=='Zircaloy4Nb_beta' else ''
        name = f'linked_sections_{specimen}{suffix}_4x.json'
        catalog = json.loads((Path('results/exp4')/name).read_text(encoding='utf-8'))
        keep = json.loads(ZIRCALOY_SURVEY.read_text(encoding='utf-8'))['keep'] if suffix else catalog['keep']
        for (origin,arrays),row in zip(source_cases(specimen,catalog),prior,strict=True):
            assert list(origin)==row['origin_zyx']
            work.append((row,arrays,np.asarray(keep)))
    result = dict(complete=False,primary=archive['primary'],auxiliary=archive['auxiliary'],rows=[])
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row in pool.map(run_one,work):
            result['rows'].append(row)
            write(OUT,result)
            print(row['specimen'],row['origin_zyx'],row['selected'],flush=True)
    assert len(result['rows'])==25
    fit_and_select(result['rows'],archive['primary'])
    result['complete'] = True
    write(OUT,result)


if __name__=='__main__':
    main()
