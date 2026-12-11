"""Build connected grain regions without joining opposite sides of measured boundaries."""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp5_three_plane_boundary_relaxation import WIDTH, intercept_rates, relax
from exp5_three_plane_connected_relaxation import moves, njit
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_exact_directional_budgets import main as replay_cohorts
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_hidden_boundary_ranking import distance_on_edge_volume, endpoints, split_with_faces
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_split_merge_geometry_grid import CUTS
from metrics import grain_scores

OUT = Path('results/exp5/three_plane_observed_multicut.json')
COHORT_OUT = Path('results/exp5/three_plane_observed_multicut_cohorts.json')
COMBINED_OUT = Path('results/exp5/three_plane_observed_multicut_and_relaxation.json')
LOCAL_OUT = Path('results/exp5/three_plane_observed_local_multicut.json')


@njit
def root(parent, node):
    while parent[node]!=node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


@njit
def forest(size, first, second, ordering, incompatible):
    """Greedy ordered unions with an incidence list of incompatible endpoints per root."""
    parent = np.arange(size,dtype=np.int32)
    voxels = np.ones(size,dtype=np.int32)
    head = np.full(size,-1,dtype=np.int32)
    tail = head.copy()
    degree = np.zeros(size,dtype=np.int32)
    following = np.full(2*len(incompatible),-1,dtype=np.int32)
    opposite = np.empty(len(following),dtype=np.int32)
    for k in range(len(incompatible)):
        a,b = incompatible[k]
        for j in range(2):
            i = 2*k+j
            opposite[i] = b
            following[i] = head[a]
            head[a] = i
            if tail[a]<0:
                tail[a] = i
            degree[a] += 1
            a,b = b,a
    rejected = 0
    for edge in ordering:
        a,b = root(parent,first[edge]),root(parent,second[edge])
        if a==b:
            continue
        small,large = (a,b) if degree[a]<=degree[b] else (b,a)
        cursor = head[small]
        while cursor>=0 and root(parent,opposite[cursor])!=large:
            cursor = following[cursor]
        if cursor>=0:
            rejected += 1
            continue
        if voxels[a]<voxels[b]:
            a,b = b,a
        parent[b] = a
        voxels[a] += voxels[b]
        degree[a] += degree[b]
        if head[b]>=0:
            if tail[a]>=0:
                following[tail[a]] = head[b]
            else:
                head[a] = head[b]
            tail[a] = tail[b]
    for i in range(size):
        parent[i] = root(parent,i)
    return parent,rejected


def measured_faces(shape,sections,seen,positions):
    negative,positive,distance = [],[],[]
    for axis in range(3):
        face_shape = tuple(n-(axis==i) for i,n in enumerate(shape))
        crosses = np.zeros(face_shape,dtype=bool)
        within = np.zeros_like(crosses)
        nearest = np.full(face_shape,np.inf,dtype=np.float32)
        for normal,(q,mask,pos) in enumerate(zip(sections,seen,positions)):
            if axis==normal:
                continue
            p,r = endpoints(2,axis-(axis>normal))
            read = mask[p] & mask[r]
            wall = read.copy()
            wall[read] = cr.misorientation_angle(q[p][read],q[r][read])>=5.
            np.moveaxis(crosses,normal,0)[pos] |= wall
            np.moveaxis(within,normal,0)[pos] |= read & ~wall
            np.minimum(nearest,distance_on_edge_volume(wall,normal,pos,face_shape),out=nearest)
        negative.append(crosses)
        positive.append(within & ~crosses)
        distance.append(nearest)
    return negative,positive,distance


def graph(base,field,negative,positive,distance):
    ids = np.arange(base.size,dtype=np.int32).reshape(base.shape)
    left,right,ang,trace,bad = [],[],[],[],[]
    for axis in range(3):
        a,b = endpoints(3,axis)
        keep = (base[a]>0) & (base[a]==base[b])
        left.append(ids[a][keep])
        right.append(ids[b][keep])
        separation = cr.misorientation_angle(field[a][keep],field[b][keep])
        seam = separation+10*np.exp(-distance[axis][keep]/2)
        preferred = positive[axis][keep]
        separation[preferred] = -1
        seam[preferred] = -1
        ang.append(separation)
        trace.append(seam)
        bad.append(np.column_stack((ids[a][negative[axis]],ids[b][negative[axis]])))
    return (*map(np.concatenate,(left,right,ang,trace)), np.concatenate(bad))


def measurement_agreement(labels,positive,negative):
    counts = np.zeros(4,dtype=np.int64)
    for axis in range(3):
        a,b = endpoints(3,axis)
        use = (labels[a]>0)&(labels[b]>0)
        different = labels[a]!=labels[b]
        pos,neg = positive[axis]&use,negative[axis]&use
        counts += [pos.sum(),(pos&different).sum(),neg.sum(),(neg&~different).sum()]
    return dict(zip(('positive','positive_split','negative','negative_joined'),counts.tolist()))


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, fixed_reference=None,
               combine=False, localize=False, refine=None, **_):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        # The layout argument supplies the shape and dtype. Orientation comes from the three sections.
        layout = np.broadcast_to(np.array((1,0,0,0),dtype=sections[0].dtype),(*pred.shape,4))
        field,check,_,_ = partition(layout,sections,seen,positions)
        np.testing.assert_array_equal(check,pred)
        base,split,order,denied,plans,_ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        budget = round(.75*min(map(len,plans.values())))
        fixed,picked = merge(split,base,order['axial_to_diagonal_cost'],denied,budget)
        assert len(picked)==budget
        if prior is not None:
            assert metrics(base,truth,common,hidden)==prior['scores']['base']
        if fixed_reference is not None:
            assert metrics(fixed,truth,common,hidden)==fixed_reference
        negative,positive,distance = measured_faces(base.shape,sections,seen,positions)
        first,second,angles,traces,pairs = graph(base,field,negative,positive,distance)
        labels_at_pair = base.ravel()[pairs]
        same_parent = (labels_at_pair[:,0]>0)&(labels_at_pair[:,0]==labels_at_pair[:,1])
        incompatible = pairs[same_parent]
        fields = dict(base=base,fixed=fixed,delete_edge=split_with_faces(base,negative))
        tie = np.random.default_rng(60703).permutation(len(first))
        rejected = {}
        costs = {'orientation':angles,'trace':traces}
        if localize:
            constrained_voxels = np.zeros(base.shape,dtype=bool)
            constrained_voxels.flat[incompatible.ravel()] = True
            distance = distance_transform_edt(~constrained_voxels).ravel()
            edge_distance = np.minimum(distance[first],distance[second])
            for radius in (4,8):
                costs[f'local_{radius}'] = np.where(edge_distance>radius,-2,traces)
        for name,weights in costs.items():
            ordering = np.lexsort((tie,weights))
            component,count = forest(base.size,first,second,ordering,incompatible)
            labels = np.where(base>0,component.reshape(base.shape)+1,0)
            assert not np.any(component[incompatible[:,0]]==component[incompatible[:,1]])
            if name.startswith('local_'):
                outside = weights==-2
                assert np.array_equal(component[first[outside]],component[second[outside]])
            fields[name] = labels
            rejected[name] = count
        if combine:
            labels = fields['trace']
            values, indices = np.unique(labels,return_inverse=True)
            dense = (indices.reshape(labels.shape)+(values[0]!=0)).astype(np.int32)
            rates = intercept_rates(sections,seen)
            widths = WIDTH/np.clip(rates/np.exp(np.log(rates).mean()),.6,1.67)
            proposal,margin = relax(dense,prediction_hidden & (dense>0),widths,return_margin=True)
            moved,_,_ = moves(dense,proposal,margin,1)
            np.testing.assert_array_equal(moved[~prediction_hidden],dense[~prediction_hidden])
            np.testing.assert_array_equal(np.unique(moved),np.unique(dense))
            connectivity = split_with_faces(moved,[np.zeros_like(moved[endpoints(3,d)[0]],dtype=bool)
                                                    for d in range(3)])
            assert np.unique(connectivity).size == len(values)
            fields['trace_relax'] = moved
        refinement = {}
        if refine is not None:
            refined,refinement = refine(base,fields['local_4'],prediction_hidden,sections,seen)
            fields.update(refined)
        scores,observed = {},{}
        for name,labels in fields.items():
            observed[name] = measurement_agreement(labels,positive,negative)
            scores[name] = dict(metrics(labels,truth,common,hidden),
                                grains=int(np.unique(labels[labels>0]).size),
                                size_wasserstein=grain_scores(labels,truth,common&hidden).get('wasserstein'))
        assert all(observed[k]['negative_joined']==0 for k in costs)
        if combine:
            assert observed['trace_relax']==observed['trace']
        if refine is not None:
            assert all(observed[k]==observed['local_4'] for k in refined)
        primary = 'trace_relax' if combine else ('local_4' if localize else 'trace')
        return dict(selected={'primary':primary},scores=scores,measured=observed,rejected=rejected,
                    refinement=refinement,scored_hidden=int((common & hidden).sum()))
    return execute


if __name__=='__main__':
    if '--cohorts' in sys.argv[1:]:
        replay_cohorts(observation_experiment=experiment,output=COHORT_OUT,extra_cut_fractions=CUTS)
    elif '--combined' in sys.argv[1:]:
        run(output=COMBINED_OUT,builder=partial(experiment,combine=True))
    elif '--localized' in sys.argv[1:]:
        run(output=LOCAL_OUT,builder=partial(experiment,localize=True))
    else:
        run(output=OUT,builder=experiment)
