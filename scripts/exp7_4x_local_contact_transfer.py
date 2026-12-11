"""Require locally measured grain contacts before moving a predicted 4× interface."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from exp4_section_flow import sampled_c2
from exp5_three_plane_connected_relaxation import moves
from exp7_4x_connected_boundary_transfer import proposals
from exp7_4x_connected_boundary_transfer_external import OUT as ARCHIVED, ZIRCALOY_SURVEY, source_cases, write
from exp7_frozen_4x_grain_geometry import components, contact_pairs, cr, mx, reconstruct, score_geometry, shapes

OUT = Path('results/exp4/local_contact_transfer_4x.json')


def pair_code(a,b,width):
    return np.minimum(a,b).astype(np.int64)*width + np.maximum(a,b)


def slice_contacts(labels,width):
    keys,center = [],[]
    for axis in range(2):
        a,b = [slice(None)]*2,[slice(None)]*2
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        left,right = labels[tuple(a)],labels[tuple(b)]
        use = (left>0)&(right>0)&(left!=right)
        points = np.column_stack(np.nonzero(use)).astype(float)
        points[:,axis] += .5
        center.append(points)
        keys.append(pair_code(left[use],right[use],width))
    key = np.concatenate(keys)
    points = np.concatenate(center)
    order = np.argsort(key,kind='stable')
    labels, first = np.unique(key[order],return_index=True)
    return {int(k):cKDTree(points[order[a:b]]) for k,a,b in zip(labels,first,np.r_[first[1:],len(order)])}


def contact_support(base,target,two_sided,keep):
    width = int(base.max())+1
    indexes = [slice_contacts(base[z],width) for z in keep]
    doubled = np.zeros_like(two_sided)
    single = doubled.copy()
    for i,(lo,hi) in enumerate(zip(keep[:-1],keep[1:])):
        interior = slice(lo+1,hi)
        z,y,x = np.nonzero(two_sided[interior])
        addresses = (z+lo+1,y,x)
        key = pair_code(base[addresses],target[addresses],width)
        coords = np.column_stack((y,x))
        order = np.argsort(key,kind='stable')
        pairs, starts = np.unique(key[order],return_index=True)
        for code,a,b in zip(pairs,starts,np.r_[starts[1:],len(order)]):
            loc = order[a:b]
            seen = np.zeros(len(loc),dtype=np.int8)
            for side in (i,i+1):
                tree = indexes[side].get(int(code))
                if tree is not None:
                    seen += tree.query(coords[loc])[0] <= hi-lo
            where = tuple(k[loc] for k in addresses)
            doubled[where] = seen==2
            single[where] = seen>=1
    return doubled,single


def evaluate(arrays,keep,prior):
    q,valid,truth = arrays
    measured = q[keep].copy()
    measured[~valid[keep]] = (1,0,0,0)
    arms = reconstruct(measured,valid[keep],keep,valid.shape)
    base_q,base,_ = arms['bounded_flow']
    guide_q,guide,_ = arms['linked_centroid']
    assert np.array_equal(base[keep],guide[keep])
    proposed,two_sided,priority = proposals(base,guide,keep)
    doubles,singles = contact_support(base,proposed,two_sided,keep)
    original,rank,accepted = moves(base,np.where(two_sided,proposed,base),priority,1)
    candidates = {'two_sided':original}
    for code,mask in [('one_contact',singles),('both_contacts',doubles)]:
        labels,_,pick = moves(base,np.where(mask,proposed,base),priority,1)
        candidates[code] = labels
        prefix = rank[accepted][:pick.sum()]
        assert len(prefix)==pick.sum()
        matched = base.copy()
        matched.ravel()[prefix] = proposed.ravel()[prefix]
        candidates[f'{code}_matched'] = matched
    hidden = np.ones(valid.shape,dtype=bool)
    hidden[keep] = False
    common = valid & (truth>0)
    for _,labels,_ in arms.values():
        common &= labels>0
    use = hidden & common
    assert use.sum()==prior['audit']['hidden']
    reference = components(np.where(common,truth,0),connectivity=1)
    edges = contact_pairs(reference,hidden)
    ref_shapes = shapes(reference,hidden,(1.,1.,1.))
    ref_c2 = sampled_c2(truth,common,hidden)
    scores = {k:prior['metrics'][k] for k in ('bounded_flow','linked_centroid')}
    max_components = components(base,connectivity=1).max()
    for k,labels in candidates.items():
        changed = labels!=base
        assert not changed[keep].any() and np.array_equal(labels>0,base>0)
        assert components(labels,connectivity=1).max()<=max_components
        # On a transferred voxel the destination is the guide's tracked grain.
        np.testing.assert_array_equal(labels[changed],guide[changed])
        field = np.where(changed[...,None],guide_q,base_q)
        np.testing.assert_array_equal(field[keep],measured)
        angle = cr.misorientation_angle(field[use],q[use])
        diff = sampled_c2(labels,common,hidden)-ref_c2
        scores[k] = dict(face_f1=mx.interface_face_scores(labels,truth,common,hidden)['exact_f1_micro'],
                         hidden_deg=float(angle.mean()),p90_deg=float(np.percentile(angle,90)),
                         c2_rmse_zyx=np.sqrt(np.mean(diff**2,axis=1)).tolist(),moves=int(changed.sum()),
                         **score_geometry(labels,reference,common,hidden,(1.,1.,1.),edges,ref_shapes))
    assert scores['two_sided']==prior['metrics']['two_sided']
    return scores, dict(two_sided=int(two_sided.sum()),one_contact=int(singles.sum()),both_contacts=int(doubles.sum()))


def run_one(item):
    row,arrays,keep = item
    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
    with threadpool_limits(limits=2):
        scores,audit = evaluate(arrays,keep,row)
    return dict(specimen=row['specimen'],origin_zyx=row['origin_zyx'],sha256=row['sha256'],metrics=scores,audit=audit)


def main():
    previous = json.loads(ARCHIVED.read_text(encoding='utf-8'))
    assert previous['complete'] and len(previous['rows'])==25
    work = []
    order = ('Zircaloy4Nb_beta', *(v for v in previous['primary'] if v!='Zircaloy4Nb_beta'), *previous['auxiliary'])
    for specimen in order:
        old = [r for r in previous['rows'] if r['specimen']==specimen]
        source = Path('results/exp4')/old[0]['archive']
        data = json.loads(source.read_text(encoding='utf-8'))
        keep = json.loads(ZIRCALOY_SURVEY.read_text(encoding='utf-8'))['keep'] if specimen=='Zircaloy4Nb_beta' else data['keep']
        for (origin,arrays),row in zip(source_cases(specimen,data),old,strict=True):
            assert list(origin)==row['origin_zyx']
            work.append((row,arrays,np.asarray(keep)))
    results = dict(complete=False,primary=previous['primary'],auxiliary=previous['auxiliary'],rows=[])
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row in pool.map(run_one,work):
            results['rows'].append(row)
            write(OUT,results)
            print(row['specimen'],row['origin_zyx'],row['audit'],flush=True)
    assert len(results['rows'])==25
    results['complete'] = True
    write(OUT,results)


if __name__=='__main__':
    main()
