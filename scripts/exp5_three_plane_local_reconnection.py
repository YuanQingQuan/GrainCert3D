"""Test local hidden-boundary updates where measured edges support reconnection."""
from pathlib import Path
from functools import partial
import sys

import numpy as np
from scipy.spatial import cKDTree

from exp5_three_plane_boundary_confidence import measured_angle_volumes, solve, wall_candidates
from exp5_three_plane_boundary_relaxation import WIDTH, intercept_rates, relax
from exp5_three_plane_connected_relaxation import moves
from exp5_three_plane_cross_grain_repair import bridges
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import main as replay_cohorts
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_hidden_boundary_ranking import endpoints, split_with_faces
from exp5_three_plane_observed_multicut import measurement_agreement
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_pair_preserving_moves import CUTS, exact_moves, same_pairs

OUT = Path('results/exp5/three_plane_local_reconnection.json')
ENDPOINT_OUT = Path('results/exp5/three_plane_local_reconnection_endpoints.json')


def pair_code(a, b, width):
    return np.minimum(a, b).astype(np.int64)*width + np.maximum(a, b)


def witnesses(labels, positive, width):
    a, b, count = bridges(labels, positive)
    use = count >= 2
    a, b = a[use], b[use]
    point = (np.asarray(np.unravel_index(a, labels.shape)).T + np.asarray(np.unravel_index(b, labels.shape)).T)*.5
    code = pair_code(labels.ravel()[a], labels.ravel()[b], width)
    order = np.argsort(code, kind='stable')
    keys, start = np.unique(code[order], return_index=True)
    return {k:cKDTree(point[order[i:j]]) for k,i,j in zip(keys,start,np.r_[start[1:],len(order)])}


def pair_distances(a, b, coordinates, indexes, width):
    code = pair_code(a, b, width)
    distance = np.full(len(a), np.inf)
    order = np.argsort(code, kind='stable')
    keys, start = np.unique(code[order], return_index=True)
    for k,i,j in zip(keys,start,np.r_[start[1:],len(order)]):
        if k in indexes:
            subset = order[i:j]
            distance[subset] = indexes[k].query(coordinates[subset])[0]
    return distance


def anchored_front(labels, editable, anchor_count, indexes, width):
    """Erode the less observed fragment locally toward the better observed one."""
    proposal = labels.copy()
    distance = np.full(labels.shape, np.inf)
    ids = np.arange(labels.size).reshape(labels.shape)
    for axis in range(3):
        a, b = endpoints(3, axis)
        for seed, receiver in ((a,b),(b,a)):
            first, second = labels[seed],labels[receiver]
            use = editable[seed] & (second>0) & (first!=second) & (anchor_count[second]>anchor_count[first])
            index = ids[seed][use]
            coordinates = np.asarray(np.unravel_index(index,labels.shape)).T
            d = pair_distances(first[use],second[use],coordinates,indexes,width)
            accept = d < distance.ravel()[index]
            proposal.ravel()[index[accept]] = second[use][accept]
            distance.ravel()[index[accept]] = d[accept]
    return proposal, distance


def repair(whole, fixed, positive, sections, seen, prediction_hidden, measured, *, negative=None):
    values, inverse = np.unique(whole,return_inverse=True)
    labels = (inverse.reshape(whole.shape)+(values[0]!=0)).astype(np.int32)
    support = labels>0
    editable = support & prediction_hidden
    width = int(labels.max())+1
    indexes = witnesses(labels,positive,width)
    anchor_count = np.bincount(labels[measured],minlength=width)
    rates = intercept_rates(sections,seen)
    wins, margin = relax(labels,editable,WIDTH/np.clip(rates/np.exp(np.log(rates).mean()),.6,1.67),return_margin=True)
    a = np.nonzero(wins!=labels)
    site = np.column_stack(a)
    supported = pair_distances(labels[a],wins[a],site,indexes,width)
    distance_to_relax = np.full(labels.shape,np.inf)
    distance_to_relax[a] = supported
    push, distance_to_push = anchored_front(labels,editable,anchor_count,indexes,width)
    if negative is not None:
        left,right,count = bridges(labels,positive)
        endpoints_with_witness = np.zeros(labels.shape,dtype=bool)
        endpoints_with_witness.ravel()[np.r_[left[count>=2],right[count>=2]]] = True
        # Do not break a low-angle contact that is already satisfied or move a hard-wall endpoint.
        for axis,(same,wall) in enumerate(zip(positive,negative)):
            a,b = endpoints(3,axis)
            lock = wall | (same & (labels[a]==labels[b]))
            endpoints_with_witness[a] &= ~lock
            endpoints_with_witness[b] &= ~lock
        endpoint_editable = editable | (endpoints_with_witness & measured)
        endpoint_push, endpoint_distance = anchored_front(labels,endpoint_editable,anchor_count,indexes,width)
    generic,rank,stayed = moves(labels,wins,margin,1)
    fixed_counts, totals = same_pairs(fixed,support,prediction_hidden)
    initial, _ = same_pairs(labels,support,prediction_hidden)
    fields = {}
    audits = {}
    for radius in (2,4):
        local_proposal = np.where(distance_to_relax<=radius,wins,labels)
        local, _, _ = moves(labels,local_proposal,margin,1)
        budget = int(np.count_nonzero(local!=labels))
        generic_prefix = rank[stayed][:budget]
        matched = labels.copy()
        matched.ravel()[generic_prefix] = generic.ravel()[generic_prefix]
        assert np.count_nonzero(matched!=labels)==budget
        anchored_proposal = np.where(distance_to_push<=radius,push,labels)
        priority = np.where(np.isfinite(distance_to_push),1./(1+distance_to_push),0.)
        front,_,_ = moves(labels,anchored_proposal,priority,1)
        guarded, residual, moved = exact_moves(labels,anchored_proposal,priority,prediction_hidden,
                                               initial-fixed_counts,totals,joint=False)
        observed, _ = same_pairs(guarded,support,prediction_hidden)
        np.testing.assert_array_equal(observed-fixed_counts,residual)
        assert moved==np.count_nonzero(guarded!=labels)
        fields.update({f'relax_{radius}':local,f'generic_matched_{radius}':matched,
                       f'anchored_{radius}':front,f'axial_guard_{radius}':guarded})
        if negative is not None:
            proposal = np.where(endpoint_distance<=radius,endpoint_push,labels)
            priority = 1./(1.+endpoint_distance)
            # Witness endpoints are prioritized, then the hidden collar is repaired.
            priority += endpoints_with_witness & measured
            endpoint_field,_,_ = moves(labels,proposal,priority,2)
            fields[f'endpoint_{radius}'] = endpoint_field
    empty = [np.zeros_like(labels[endpoints(3,d)[0]],dtype=bool) for d in range(3)]
    base_count = np.unique(split_with_faces(labels,empty)).size
    for name,field in fields.items():
        allowed = endpoint_editable if name.startswith('endpoint_') else editable
        assert np.array_equal(field[~allowed],labels[~allowed])
        np.testing.assert_array_equal(np.unique(field),np.unique(labels))
        assert np.unique(split_with_faces(field,empty)).size == base_count
        audits[name] = int(np.count_nonzero(field!=labels))
    return fields, dict(witness_pairs=len(indexes), edits=audits,
                        measured_edits={k:int(np.count_nonzero((v!=labels)&measured)) for k,v in fields.items()})


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, allow_endpoints=False):
    def run(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        layout = np.broadcast_to(np.array((1,0,0,0),dtype=sections[0].dtype),(*pred.shape,4))
        field, check, measured, _ = partition(layout,sections,seen,positions)
        np.testing.assert_array_equal(check,pred)
        base, split, order, denied, plans, _ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        budget = round(.75*min(map(len,plans.values())))
        fixed, picked = merge(split,base,order['axial_to_diagonal_cost'],denied,budget)
        assert len(picked)==budget
        angles = measured_angle_volumes(fixed.shape,sections,seen,positions)
        positive, walls = wall_candidates(angles,fixed)
        candidates, _ = solve(fixed,field,positive,walls['high'])
        refined, audit = repair(candidates['split'],fixed,positive,sections,seen,prediction_hidden,measured,
                                negative=walls['high'] if allow_endpoints else None)
        fields = {'base':base,'fixed':fixed,'high_split':candidates['split'],'whole_join':candidates['join'],**refined}
        scores = {name:metrics(labels,truth,common,hidden) for name,labels in fields.items()}
        assert scores['base']==prior['scores']['base']
        measured_scores = {name:measurement_agreement(labels,positive,walls['high']) for name,labels in fields.items()}
        for k,v in measured_scores.items():
            if k.startswith('endpoint_'):
                assert v['negative_joined']==0
                assert v['positive_split'] <= measured_scores['high_split']['positive_split']
            elif k in refined:
                assert v==measured_scores['high_split']
        return dict(scores=scores,repair=audit,measured=measured_scores,scored_hidden=int(np.sum(common & hidden)))
    return run


if __name__=='__main__':
    allow = '--allow-proven-endpoints' in sys.argv
    replay_cohorts(observation_experiment=partial(experiment,allow_endpoints=allow),
                   output=ENDPOINT_OUT if allow else OUT,extra_cut_fractions=CUTS)
