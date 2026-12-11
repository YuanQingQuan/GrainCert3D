"""Use exact change in directional same-grain pair counts to guard local boundary moves."""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

import numpy as np

from exp5_three_plane_boundary_relaxation import WIDTH, intercept_rates, relax
from exp5_three_plane_connected_relaxation import STEPS, moves, njit, safe_move
from exp5_three_plane_directional_merge_order import AXIAL, DIAGONAL
from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_exact_directional_budgets import main as replay_cohorts
from exp5_three_plane_hidden_boundary_ranking import endpoints, split_with_faces
from exp5_three_plane_observed_multicut import experiment
from exp5_three_plane_split_merge_geometry_grid import CUTS

OUT = Path('results/exp5/three_plane_pair_preserving_moves.json')
COHORT_OUT = Path('results/exp5/three_plane_pair_preserving_moves_cohorts.json')
SHIFTS = np.asarray(AXIAL+DIAGONAL,dtype=np.int64)
N_AXIAL = len(AXIAL)


def same_pairs(labels, support, hidden):
    count,total = [],[]
    for shift in SHIFTS:
        a = tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip(shift,labels.shape))
        b = tuple(slice(max(0,d),min(n,n+d)) for d,n in zip(shift,labels.shape))
        use = support[a] & support[b] & (hidden[a] | hidden[b])
        count.append(np.count_nonzero(use & (labels[a]==labels[b])))
        total.append(np.count_nonzero(use))
    return np.asarray(count),np.asarray(total)


@njit
def guarded_pass(working, addresses, coords, targets, offsets, steps, shape, hidden, residual, scale, joint):
    accepted = np.zeros(len(addresses),dtype=np.bool_)
    changes = np.empty(len(SHIFTS),dtype=np.int64)
    for index in range(len(addresses)):
        center,dest = addresses[index],targets[index]
        if not safe_move(working,center,dest,offsets):
            continue
        source = working[center]
        axial,diagonal = 0.,0.
        for k in range(len(steps)):
            shift = SHIFTS[k]
            diff = 0
            for sign in (-1,1):
                inside = True
                for i in range(3):
                    x = coords[i,index]+sign*shift[i]
                    if x<0 or x>=shape[i]:
                        inside = False
                        break
                if inside:
                    peer = center+sign*steps[k]
                    label = working[peer]
                    if label>0 and (hidden[center] or hidden[peer]):
                        diff += int(label==dest)-int(label==source)
            changes[k] = diff
            loss = diff*(2*residual[k]+diff)*scale[k]
            if k<N_AXIAL:
                axial += loss
            else:
                diagonal += loss
        if axial>1.e-16 or (joint and diagonal>1.e-16):
            continue
        residual += changes
        working[center] = dest
        accepted[index] = True
    return accepted


def exact_moves(labels, proposal, margin, hidden, initial, totals, *, joint):
    where = np.flatnonzero(labels!=proposal)
    where = where[np.argsort(-margin.ravel()[where],kind='stable')]
    coords = np.asarray(np.unravel_index(where,labels.shape))
    working = np.pad(labels,1)
    stride = np.asarray(working.strides)//working.itemsize
    residual = initial.copy()
    selected = guarded_pass(working.ravel(),stride@(coords+1),coords,proposal.ravel()[where],
                            STEPS@stride,SHIFTS@stride,np.asarray(labels.shape),np.pad(hidden,1).ravel(),
                            residual,1/np.maximum(totals,1).astype(float)**2,joint)
    return working[1:-1,1:-1,1:-1].copy(),residual,int(selected.sum())


def refine(base, cut, hidden, sections, seen):
    values,indices = np.unique(cut,return_inverse=True)
    dense = (indices.reshape(cut.shape)+(values[0]!=0)).astype(np.int32)
    support = base>0
    desired,totals = same_pairs(base,support,hidden)
    initial = same_pairs(dense,support,hidden)[0]-desired
    rates = intercept_rates(sections,seen)
    widths = WIDTH/np.clip(rates/np.exp(np.log(rates).mean()),.6,1.67)
    proposal,margin = relax(dense,hidden & support,widths,return_margin=True)
    plain,rank,changed = moves(dense,proposal,margin,1)
    candidates = {'local_relax':plain}
    audit = {'initial_displacement':initial.tolist(), 'prediction_pair_totals':totals.tolist(),
             'proposed':len(rank), 'local_relax':dict(accepted=int(changed.sum()))}
    empty = [np.zeros_like(dense[endpoints(3,d)[0]],dtype=bool) for d in range(3)]
    for name,joint in (('axial_guard',False),('joint_guard',True)):
        guarded,residual,accepted = exact_moves(dense,proposal,margin,hidden,initial,totals,joint=joint)
        measured = same_pairs(guarded,support,hidden)[0]-desired
        np.testing.assert_array_equal(residual,measured)
        baseline_loss = (initial/np.maximum(totals,1))**2
        final_loss = (residual/np.maximum(totals,1))**2
        assert final_loss[:N_AXIAL].sum() <= baseline_loss[:N_AXIAL].sum()+1.e-13
        if joint:
            assert final_loss[N_AXIAL:].sum() <= baseline_loss[N_AXIAL:].sum()+1.e-13
        candidates[name] = guarded
        audit[name] = dict(accepted=accepted,displacement=residual.tolist())
        prefix = rank[changed][:accepted]
        assert len(prefix)==accepted
        matched = dense.copy()
        matched.ravel()[prefix] = proposal.ravel()[prefix]
        candidates[f'{name}_matched'] = matched
    for name,labels in candidates.items():
        np.testing.assert_array_equal(labels[~hidden],dense[~hidden])
        np.testing.assert_array_equal(np.unique(labels),np.unique(dense))
        assert np.unique(split_with_faces(labels,empty)).size==len(values)
        observed = same_pairs(labels,support,hidden)[0]-desired
        audit.setdefault(name,{})['displacement'] = observed.tolist()
    return candidates,audit


if __name__=='__main__':
    builder = partial(experiment,localize=True,refine=refine)
    if '--cohorts' in sys.argv[1:]:
        replay_cohorts(observation_experiment=builder,output=COHORT_OUT,extra_cut_fractions=CUTS)
    else:
        run(output=OUT,builder=builder)
