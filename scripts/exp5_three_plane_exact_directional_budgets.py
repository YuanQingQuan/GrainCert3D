"""Conserve exact directional pair budgets through successive grain unions."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_disjoint_window_transfer import OUT as WINDOWS
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_fixed_directional_dose_replay import DOSE
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save, split_with_faces
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_exact_directional_budgets.json')
SIGN_OUT = Path('results/exp5/three_plane_baseline_axial_signed_audit.json')
BANDS = [(axis, range(start,start+6)) for axis in range(3) for start in (13,19)]


def sections(axis, lag):
    return tuple(tuple((slice(None,-lag) if endpoint==0 else slice(lag,None)) if i==axis else slice(None)
                       for i in range(3)) for endpoint in range(2))


def band_counts(base, split, hidden, bands=BANDS):
    """Return exact pair additions available between every pair of original split components."""
    n = len(bands)
    width = int(split.max())+1
    graph = defaultdict(dict)
    available = np.zeros(n,dtype=np.int64)
    totals = np.zeros(n,dtype=np.int64)
    for idx,(axis,lags) in enumerate(bands):
        keys = []
        for lag in lags:
            a,b = sections(axis,lag)
            eligible = (split[a]>0) & (split[b]>0) & (hidden[a] | hidden[b])
            cross = (split[a]!=split[b]) & eligible
            totals[idx] += int(eligible.sum())
            available[idx] += np.count_nonzero(cross & (base[a]==base[b]))
            x,y = split[a][cross],split[b][cross]
            keys.append(np.minimum(x,y).astype(np.int64)*width + np.maximum(x,y))
        touched, count = np.unique(np.concatenate(keys),return_counts=True)
        for key,mass in zip(touched.tolist(),count.tolist()):
            i,j = divmod(key,width)
            if j not in graph[i]:
                graph[i][j] = graph[j][i] = np.zeros(n,dtype=np.int64)
            graph[i][j][idx] = mass
    return graph, available, totals


class PairBudget:
    def __init__(self, graph, cap):
        self.adjacent = defaultdict(dict,{k:v.copy() for k,v in graph.items()})
        self.limit = cap
        self.used = np.zeros_like(cap)
        self.zero = np.zeros_like(cap)
        self.rejected = 0

    def __call__(self, i, j):
        first, second = self.adjacent[i],self.adjacent[j]
        addition = first.get(j,self.zero)
        if not self.allows(self.used + addition):
            self.rejected += 1
            return False
        self.used += addition
        first.pop(j,None)
        second.pop(i,None)
        for other,v in second.items():
            opposite = self.adjacent[other]
            opposite.pop(j)
            merged = first.get(other,self.zero) + v
            first[other] = opposite[i] = merged
        del self.adjacent[j]
        return True

    def allows(self, total):
        return not np.any(total > self.limit)


def added_counts(before, after, hidden, bands=BANDS):
    result = []
    for axis,lags in bands:
        count = 0
        for lag in lags:
            a,b = sections(axis,lag)
            use = (before[a] > 0) & (before[b] > 0) & (hidden[a] | hidden[b])
            count += np.count_nonzero(use & (before[a]!=before[b]) & (after[a]==after[b]))
        result.append(int(count))
    return result


def experiment(hidden, prediction_hidden, prior):
    def execute(pred, cuts, sections, seen, positions, truth, common, _):
        base, split, order, forbidden, plans, _ = build_partition_family(
            pred,cuts,sections,seen,positions,prediction_hidden)
        graph, available, totals = band_counts(base,split,prediction_hidden)
        k = round(DOSE*min(map(len,plans.values())))
        candidates = {'base':base,'split':split}
        proposals = order['axial_to_diagonal_cost']
        candidates['directional_fixed'], _ = merge(split,base,proposals,forbidden,k)
        counters = {}
        for slack in (0.,.005):
            cap = available + np.floor(totals*slack).astype(np.int64)
            tracker = PairBudget(graph,cap)
            labels, accepted = merge(split,base,proposals,forbidden,k,accept=tracker)
            admitted = len(accepted)
            key = f'budget_{slack}'
            observed = added_counts(split,labels,prediction_hidden)
            assert observed==tracker.used.tolist()
            counters[key] = dict(accepted=admitted,rejected=tracker.rejected,added=observed,limit=cap.tolist())
            candidates[key] = labels
            candidates[f'matched_{slack}'], matched = merge(split,base,proposals,forbidden,admitted)
            assert len(matched)==admitted
        scores = {name:metrics(labels,truth,common,hidden) for name,labels in candidates.items()}
        assert scores['base']==prior['scores']['base'] and scores['split']==prior['scores']['0.0']
        return dict(scores=scores, caps=counters, directional_fixed=k, available=available.tolist(),
                    total_pairs=totals.tolist(), scored_hidden=int((common & hidden).sum()))
    return execute


def signed_counts(base, valid, truth, hidden):
    common = valid & (truth>0) & (base>0)
    pairs,bias = [],[]
    for axis,lags in BANDS:
        n, delta = 0,0
        for lag in lags:
            a,b = sections(axis,lag)
            use = common[a] & common[b] & (hidden[a] | hidden[b])
            n += int(use.sum())
            delta += int(((truth[a]==truth[b]) & use).sum()) - int(((base[a]==base[b]) & use).sum())
        pairs.append(n)
        bias.append(delta)
    return dict(pairs=pairs,true_minus_base_counts=bias)


def axial_sign(q, valid, truth, sections_read, masks_read, position, hidden):
    _, pred, _, _ = partition(q, sections_read, masks_read, position)
    base = split_with_faces(pred, [np.zeros_like(pred[sections(axis,1)[0]],dtype=bool) for axis in range(3)])
    return signed_counts(base, valid, truth, hidden)


def replay(arrays,row, *, signed=False, observation_experiment=None, extra_cut_fractions=(),
           query_volume=False):
    q,valid,truth = arrays
    planned, actual = row['planned'],row['actual']
    guarded = [guard(mask,tuple(p for j,p in enumerate(planned) if j!=i))[0]
               for i,mask in enumerate(masks(valid.shape,'grid',planned))]
    sampled,read = perturb(q,valid,REGIMES['clean'],guarded,actual,np.random.default_rng(row['seed']))
    train, heldout = reserve(read,planned)
    in_fit = [np.where(m[...,None],s,(1,0,0,0)).astype(s.dtype) for s,m in zip(sampled,train)]
    estimated,ties = fit_positions(in_fit,train,planned)
    assert estimated==row['inferred'] and ties==row['ties']
    fit = row['reconstruction_position']
    prediction_hidden = ~footprint(read,fit,valid.shape)
    hidden = prediction_hidden & ~footprint(read,actual,valid.shape)
    with threadpool_limits(limits=2):
        if signed:
            return axial_sign(q,valid,truth,in_fit,train,fit,hidden)
        if observation_experiment is None:
            callback = experiment(hidden,prediction_hidden,row['inferred_geometry'])
        else:
            query_data = {'volume_orientation': q} if query_volume else {}
            callback = observation_experiment(sampled,heldout,hidden,prediction_hidden,row['inferred_geometry'],
                                              **query_data)
        _, analysis = evaluate(q,valid,truth,in_fit,train,fit,True,
                               callback,score_controls=False,extra_cut_fractions=extra_cut_fractions)
    return analysis['split_merge']


def main(signed=False, observation_experiment=None, output=None, *, extra_cut_fractions=(), query_volume=False):
    result = []
    cohorts = [('other_specimens',SPECIMENS)]
    if not signed:
        cohorts.append(('disjoint_windows',WINDOWS))
    output = output if output is not None else (SIGN_OUT if signed else OUT)
    for cohort,path in cohorts:
        source=json.loads(path.read_text(encoding='utf-8'))
        assert source['complete']
        parent_cache = {}
        for row in source['rows']:
            name = row['specimen']
            if cohort=='other_specimens':
                arrays = load_center(name,row['origin_zyx'])
                assert [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]==row['sha256']
            else:
                if name not in parent_cache:
                    parent_cache.clear()
                    parent_cache[name] = load(name)
                    assert [hashlib.sha256(x.tobytes()).hexdigest() for x in parent_cache[name][1]]==row['parent_sha256']
                origin,parent = parent_cache[name]
                box = tuple(slice(a-o,b-o) for (a,b),o in zip(row['box_zyx'],origin))
                arrays = tuple(a[box].copy() for a in parent)
            result.append(dict(specimen=name,cohort=cohort,offset=row['offset'],**replay(
                arrays,row,signed=signed,observation_experiment=observation_experiment,
                extra_cut_fractions=extra_cut_fractions,query_volume=query_volume)))
            save(result,False,output)
            if signed:
                print(name, result[-1]['true_minus_base_counts'], flush=True)
            else:
                counts = result[-1].get('caps', result[-1].get('cap_audit', {}))
                print(name, {k:v['accepted'] for k,v in counts.items()}, flush=True)
    assert len(result)==(4 if signed else 14)
    save(result,True,output)


if __name__=='__main__':
    main('--signed-audit' in sys.argv[1:])
