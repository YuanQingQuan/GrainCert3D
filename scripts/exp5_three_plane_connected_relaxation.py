"""Certify that local boundary moves preserve every grain's six-connectivity."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(function):
        return function

from exp5_three_plane_boundary_relaxation import WIDTH, band_faces, geometric_seam, intercept_rates, relax
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_exact_directional_budgets import main as replay_cohorts
from exp5_three_plane_hidden_boundary_ranking import endpoints, split_with_faces
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_split_merge_geometry_grid import CUTS
from metrics import grain_scores

OUT = Path('results/exp5/three_plane_connected_relaxation.json')
COHORT_OUT = Path('results/exp5/three_plane_connected_relaxation_cohorts.json')
STEPS = np.asarray(tuple(product((-1,0,1),repeat=3)),dtype=np.int64)
ADJACENCY = np.sum((np.abs(STEPS[:,None,:]-STEPS[None,:,:]).sum(axis=-1)==1)*
                   (1<<np.arange(27)),axis=1,dtype=np.int64)
FACE_BITS = int(ADJACENCY[13])


@njit
def safe_move(working, center, destination, offsets):
    source = working[center]
    donor = 0
    receiver = 0
    for i in range(27):
        label = working[center+offsets[i]]
        if label==source and i!=13:
            donor |= 1<<i
        if label==destination:
            receiver |= 1<<i
    neighbors = donor & FACE_BITS
    if not neighbors or not (receiver & FACE_BITS):
        return False
    visited = neighbors & -neighbors
    while visited & neighbors != neighbors:
        reached = visited
        for i in range(27):
            if visited & (1<<i):
                reached |= ADJACENCY[i] & donor
        if reached==visited:
            return False
        visited = reached
    return True


@njit
def transfer(working, where, target, offsets, passes):
    moved = np.zeros(len(where),dtype=np.bool_)
    for _ in range(passes):
        count = 0
        for at in range(len(where)):
            if moved[at]:
                continue
            center,destination = where[at],target[at]
            if not safe_move(working,center,destination,offsets):
                continue
            working[center] = destination
            moved[at] = True
            count += 1
        if not count:
            break
    return moved


def moves(labels, proposal, margin, passes):
    addresses = np.flatnonzero(labels!=proposal)
    addresses = addresses[np.argsort(-margin.ravel()[addresses],kind='stable')]
    working = np.pad(labels,1)
    strides = np.asarray(working.strides)//working.itemsize
    coords = np.asarray(np.unravel_index(addresses,labels.shape))
    indices = strides @ (coords+1)
    done = transfer(working.ravel(),indices,proposal.ravel()[addresses],STEPS @ strides,passes)
    return working[1:-1,1:-1,1:-1].copy(),addresses,done


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, fixed_reference=None, **_):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        base,split,order,denied,plans,_ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        limit = round(.75*min(map(len,plans.values())))
        fixed,picked = merge(split,base,order['axial_to_diagonal_cost'],denied,limit)
        assert len(picked) == limit
        if prior is not None:
            assert metrics(base,truth,common,hidden)==prior['scores']['base']
        if fixed_reference is not None:
            assert metrics(fixed,truth,common,hidden)==fixed_reference
        rates = intercept_rates(sections,seen)
        directional = WIDTH/np.clip(rates/np.exp(np.log(rates).mean()),.6,1.67)
        editable = prediction_hidden & (base>0)
        proposal,margin = relax(base,editable,directional,return_margin=True)
        once,rank,first = moves(base,proposal,margin,1)
        thrice,_,last = moves(base,proposal,margin,3)
        matched = base.copy()
        matched.ravel()[rank[:first.sum()]] = proposal.ravel()[rank[:first.sum()]]
        variants = dict(base=base,fixed=fixed,unchecked=proposal,connected=once,
                        connected_retry=thrice,matched=matched)
        empty = [np.zeros_like(base[endpoints(3,d)[0]],dtype=bool) for d in range(3)]
        seam = geometric_seam(base.shape,positions)
        ids = np.unique(base)
        scores,faces = {},{}
        for name,raw in variants.items():
            if name!='fixed':
                np.testing.assert_array_equal(raw[~editable],base[~editable])
            connected = split_with_faces(raw,empty)
            count = np.unique(connected).size - np.unique(raw).size
            if name in ('connected','connected_retry'):
                np.testing.assert_array_equal(np.unique(raw),ids)
                assert count==0
            result = metrics(connected,truth,common,hidden)
            result['size_wasserstein'] = grain_scores(connected,truth,common & hidden).get('wasserstein')
            result['components_beyond_label_count'] = int(count)
            scores[name] = result
            faces[name] = band_faces(connected,truth,common,hidden,seam)
        return dict(selected={'primary':'connected'},scores=scores,faces_by_region=faces,
                    edits=dict(proposed=len(rank),accepted=int(first.sum()),accepted_retry=int(last.sum())),
                    scored_hidden=int((common & hidden).sum()))
    return execute


if __name__ == '__main__':
    if '--cohorts' in sys.argv[1:]:
        replay_cohorts(observation_experiment=experiment,output=COHORT_OUT,extra_cut_fractions=CUTS)
    else:
        run(output=OUT,builder=experiment)
