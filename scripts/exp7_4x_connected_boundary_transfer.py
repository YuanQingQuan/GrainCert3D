"""Transfer 4× boundary proposals without fragmenting the bounded-flow grains."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_section_flow import sampled_c2
from exp5_three_plane_connected_relaxation import moves
from exp7_frozen_4x_grain_geometry import (
    archives, components, contact_pairs, cr, mx, reconstruct, score_geometry, shapes,
)
from section_flow import orientations_from_sections

OUT = Path('results/exp4/connected_boundary_transfer_4x.json')


def proposals(base, guide, keep):
    """Prioritize target grains seen on both measured ends of an interval."""
    allowed = (base>0) & (guide>0) & (base!=guide)
    allowed[keep] = False
    two_sided = np.zeros_like(allowed)
    for lo,hi in zip(keep[:-1],keep[1:]):
        shared = np.intersect1d(base[lo],base[hi])
        two_sided[lo+1:hi] = np.isin(guide[lo+1:hi],shared)
    priority = two_sided.astype(np.float32)
    return np.where(allowed,guide,base), allowed & two_sided, priority


def evaluate(q, valid, truth, keep, spacing, reference):
    measured = q[keep].copy()
    measured[~valid[keep]] = (1,0,0,0)
    arms = reconstruct(measured,valid[keep],keep,valid.shape)
    common = valid & (truth>0)
    hidden = np.ones(valid.shape,dtype=bool)
    hidden[keep] = False
    for _,lab,_ in arms.values():
        common &= lab>0
    use = common & hidden
    assert use.sum()==reference['paired_hidden_voxels']
    _,base,_ = arms['bounded_flow']
    _,guide,_ = arms['linked_centroid']
    np.testing.assert_array_equal(base[keep],guide[keep])
    proposal, two_sided, priority = proposals(base,guide,keep)
    connected,rank,accepted = moves(base,proposal,priority,1)
    two_proposal = np.where(two_sided,proposal,base)
    anchored,_,_ = moves(base,two_proposal,priority,1)
    matched = base.copy()
    prefix = rank[:accepted.sum()]
    matched.ravel()[prefix] = proposal.ravel()[prefix]
    candidates = {k:arms[k][:2] for k in ('nearest','bounded_flow','linked_centroid')}
    original_field = arms['bounded_flow'][0]
    base_components = int(components(base,connectivity=1).max())
    for name,labels in dict(connected=connected,two_sided=anchored,matched=matched).items():
        changed = labels!=base
        assert not changed[keep].any()
        assert np.array_equal(labels>0,base>0)
        if name!='matched':
            assert int(components(labels,connectivity=1).max())<=base_components
            np.testing.assert_array_equal(np.unique(labels),np.unique(base))
        field = original_field.copy()
        if changed.any():
            transferred = orientations_from_sections(measured,base[keep],keep,labels)
            field[changed] = transferred[changed]
        candidates[name] = (field,labels)
    actual = components(np.where(common,truth,0),connectivity=1)
    ref_edges = contact_pairs(actual,hidden)
    ref_shapes = shapes(actual,hidden,spacing)
    c2 = sampled_c2(truth,common,hidden)
    output = {}
    for name,(field,labels) in candidates.items():
        np.testing.assert_array_equal(field[keep],measured)
        face = mx.interface_face_scores(labels,truth,common,hidden)['exact_f1_micro']
        angle = cr.misorientation_angle(field[use],q[use])
        if name in arms:
            assert face==reference['metrics'][name]['face_f1']
            assert np.isclose(float(angle.mean()),reference['metrics'][name]['hidden_deg'],atol=1e-6,rtol=0)
        diff = sampled_c2(labels,common,hidden)-c2
        output[name] = dict(face_f1=face,hidden_deg=float(angle.mean()),p90_deg=float(np.percentile(angle,90)),
                            c2_rmse_zyx=np.sqrt(np.mean(diff**2,axis=1)).tolist(),
                            moves=int(np.count_nonzero((labels!=base)&hidden)),
                            **score_geometry(labels,actual,common,hidden,spacing,ref_edges,ref_shapes))
    assert output['connected']['moves']==output['matched']['moves']
    return output, dict(proposed=len(rank),with_two_anchors=int(two_sided.sum()),hidden=int(use.sum()))


def main():
    rows = []
    for specimen, path, record, arrays, spacing in archives():
        with threadpool_limits(limits=2):
            scores,audit = evaluate(*arrays,np.asarray(record['keep']),spacing,record)
        rows.append(dict(specimen=specimen,archive=path.name,origin_zyx=record['origin_zyx'],
                         sha256=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays],
                         audit=audit,metrics=scores))
        save(rows,False)
        print(specimen,record['origin_zyx'],scores['connected']['moves'],flush=True)
    assert len(rows)==51
    save(rows,True)


def save(rows,complete):
    temporary = OUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(complete=complete,rows=rows),indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(OUT)


if __name__=='__main__':
    main()
