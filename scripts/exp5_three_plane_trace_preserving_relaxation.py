"""Preserve and extend measured grain interfaces during connected boundary moves."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from exp5_three_plane_boundary_relaxation import WIDTH, band_faces, geometric_seam, intercept_rates, relax
from exp5_three_plane_connected_relaxation import moves
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_exact_directional_budgets import main as replay_cohorts
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_hidden_boundary_ranking import endpoints, split_with_faces
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_split_merge_geometry_grid import CUTS

OUT = Path('results/exp5/three_plane_trace_preserving_relaxation.json')
COHORT_OUT = Path('results/exp5/three_plane_trace_preserving_relaxation_cohorts.json')
TRACE_AUDIT = Path('results/exp5/three_plane_visible_trace_audit.json')
REACH = 4


def traces(labels, sections, seen, positions):
    """Return anchored face endpoints and unambiguous one-voxel trace extensions."""
    flat = labels.ravel()
    strides = np.asarray(labels.strides)//labels.itemsize
    forced = np.zeros(labels.size,dtype=bool)
    addresses, targets = [],[]
    for normal,(q,mask,datum) in enumerate(zip(sections,seen,positions)):
        lab = labels.take(datum,axis=normal)
        depths = np.arange(max(0,datum-REACH),min(labels.shape[normal],datum+REACH+1))
        for direction in range(2):
            axis = direction + (direction>=normal)
            a,b = endpoints(2,direction)
            usable = mask[a] & mask[b] & (lab[a]>0) & (lab[b]>0) & (lab[a]!=lab[b])
            local = np.nonzero(usable)
            actual = cr.misorientation_angle(q[a][usable],q[b][usable])>=5.
            first,second = lab[a][usable][actual],lab[b][usable][actual]
            lateral = iter(k[actual,None] for k in local)
            coords = [depths[None,:] if k==normal else next(lateral) for k in range(3)]
            left = np.ravel_multi_index(coords,labels.shape)
            right = left+strides[axis]
            u,v = flat[left],flat[right]
            first,second = first[:,None],second[:,None]
            same_interface = ((u==first)&(v==second)) | ((u==second)&(v==first))
            forced[left[same_interface]] = True
            forced[right[same_interface]] = True
            left_missing = (u==second)&(v==second)
            right_missing = (u==first)&(v==first)
            addresses.extend((left[left_missing],right[right_missing]))
            targets.extend((np.broadcast_to(first,u.shape)[left_missing],
                            np.broadcast_to(second,u.shape)[right_missing]))
    plans, votes = labels.copy(), np.zeros(labels.shape,dtype=np.float32)
    witness, count = np.unique(np.column_stack((np.concatenate(addresses),np.concatenate(targets))),
                              axis=0,return_counts=True)
    positions, variety = np.unique(witness[:,0],return_counts=True)
    unambiguous = np.isin(witness[:,0],positions[variety==1]) & ~forced[witness[:,0]]
    choices = witness[unambiguous]
    plans.ravel()[choices[:,0]] = choices[:,1]
    votes.ravel()[choices[:,0]] = count[unambiguous]
    return forced.reshape(labels.shape),plans,votes


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, fixed_reference=None, **_):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        base,split,order,denied,plans,_ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        budget = round(.75*min(map(len,plans.values())))
        fixed,accepted = merge(split,base,order['axial_to_diagonal_cost'],denied,budget)
        assert len(accepted)==budget
        if prior is not None:
            assert metrics(base,truth,common,hidden)==prior['scores']['base']
        if fixed_reference is not None:
            assert metrics(fixed,truth,common,hidden)==fixed_reference
        rates = intercept_rates(sections,seen)
        widths = WIDTH/np.clip(rates/np.exp(np.log(rates).mean()),.6,1.67)
        editable = prediction_hidden & (base>0)
        proposed,margin = relax(base,editable,widths,return_margin=True)
        forced,extension,votes = traces(base,sections,seen,positions)
        movable = editable & ~forced
        connected,rank,applied = moves(base,proposed,margin,1)
        protected,_,kept = moves(base,np.where(movable,proposed,base),margin,1)
        prefix = rank[applied][:kept.sum()]
        assert len(prefix)==kept.sum()
        matched = base.copy()
        matched.ravel()[prefix] = proposed.ravel()[prefix]
        use_extension = movable & (votes>0)
        extension_only,_, extended = moves(base,np.where(use_extension,extension,base),votes,1)
        with_extensions,_, additional = moves(protected,np.where(use_extension,extension,protected),votes,1)
        variants = dict(base=base,fixed=fixed,connected=connected,protected=protected,matched=matched,
                        extend=extension_only,protected_extend=with_extensions)
        scores,faces = {},{}
        seam = geometric_seam(base.shape,positions)
        empty = [np.zeros_like(base[endpoints(3,d)[0]],dtype=bool) for d in range(3)]
        for name,labels in variants.items():
            if name!='fixed':
                np.testing.assert_array_equal(labels[~editable],base[~editable])
                np.testing.assert_array_equal(np.unique(labels),np.unique(base))
                assert np.unique(split_with_faces(labels,empty)).size==np.unique(base).size
            if name in ('protected','extend','protected_extend'):
                np.testing.assert_array_equal(labels[forced],base[forced])
            scores[name] = metrics(labels,truth,common,hidden)
            faces[name] = band_faces(labels,truth,common,hidden,seam)
        return dict(selected={'primary':'protected_extend'},scores=scores,faces_by_region=faces,
                    edits=dict(protected_voxels=int((forced & editable).sum()),
                               original=int(applied.sum()),protected=int(kept.sum()),matched=len(prefix),
                               extended=int(extended.sum()),post_relax_extension=int(additional.sum())),
                    scored_hidden=int((common & hidden).sum()))
    return execute


def trace_audit(_sampled, _heldout, _hidden, _prediction_hidden, _prior, **_):
    def execute(pred, _cuts, sections, seen, positions, truth, _common, _, *, cut_variants):
        counts = np.zeros((4,5),dtype=int)
        thresholds = (1.,2.,3.,5.)
        for normal,(q,mask,datum) in enumerate(zip(sections,seen,positions)):
            p,t = pred.take(datum,axis=normal),truth.take(datum,axis=normal)
            for direction in range(2):
                a,b = endpoints(2,direction)
                use = mask[a] & mask[b] & (p[a]>0) & (p[b]>0) & (t[a]>0) & (t[b]>0)
                angle = cr.misorientation_angle(q[a][use],q[b][use])
                predicted = p[a][use]!=p[b][use]
                reference = t[a][use]!=t[b][use]
                for i, threshold in enumerate(thresholds):
                    observed = angle>=threshold
                    counts[i] += [len(angle),reference.sum(),observed.sum(),(observed&predicted).sum(),
                                  (observed&reference).sum()]
        fields = ('paired','reference_crossing','orientation_crossing','also_in_partition','also_in_reference')
        return dict(selected={'primary':'trace_audit'},thresholds={str(k):dict(zip(fields,row.tolist()))
                                                                  for k,row in zip(thresholds,counts)})
    return execute


if __name__=='__main__':
    if '--trace-audit' in sys.argv[1:]:
        run(output=TRACE_AUDIT,builder=trace_audit)
    elif '--cohorts' in sys.argv[1:]:
        replay_cohorts(observation_experiment=experiment,output=COHORT_OUT,extra_cut_fractions=CUTS)
    else:
        run(output=OUT,builder=experiment)
