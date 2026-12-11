"""Ablate the hardness of measured walls at fixed sampling and partition support."""
from pathlib import Path
from functools import partial
from collections import defaultdict, Counter
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp5_three_plane_cross_grain_repair import assemble, bridges
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import PairBudget, main as replay_cohorts
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_hidden_boundary_ranking import endpoints
from exp5_three_plane_observed_multicut import graph, measurement_agreement
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_pair_preserving_moves import CUTS, N_AXIAL, SHIFTS, same_pairs

OUT = Path('results/exp5/three_plane_boundary_confidence.json')
GUARDED_OUT = Path('results/exp5/three_plane_boundary_confidence_guarded.json')
RADIUS = 2
HIGH_ANGLE = 15.
SEED = 27901


class AxialBudget(PairBudget):
    """Keep each accepted union from increasing axial residual to the fixed partition."""
    def __init__(self, adjacency, residual, totals):
        super().__init__(adjacency, np.zeros_like(residual))
        self.residual = residual
        self.scale = 1. / np.maximum(totals[:N_AXIAL], 1)

    def allows(self, total):
        old = (self.residual + self.used)[:N_AXIAL] * self.scale
        new = (self.residual + total)[:N_AXIAL] * self.scale
        return np.dot(new, new) <= np.dot(old, old) + 1e-14


def exact_additions(labels, hidden):
    """Tabulate how many directional pairs each union of two original regions adds."""
    graph = defaultdict(dict)
    width = int(labels.max()) + 1
    for k, shift in enumerate(SHIFTS):
        a = tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip(shift,labels.shape))
        b = tuple(slice(max(0,d),min(n,n+d)) for d,n in zip(shift,labels.shape))
        use = (labels[a]>0) & (labels[b]>0) & (labels[a]!=labels[b]) & (hidden[a] | hidden[b])
        low = np.minimum(labels[a][use],labels[b][use]).astype(np.int64)
        high = np.maximum(labels[a][use],labels[b][use])
        keys, counts = np.unique(low*width+high, return_counts=True)
        for key, count in zip(keys.tolist(),counts.tolist()):
            i,j = divmod(key,width)
            if j not in graph[i]:
                graph[i][j] = graph[j][i] = np.zeros(len(SHIFTS),dtype=np.int64)
            graph[i][j][k] = count
    return graph


def guarded_fields(split, fixed, positive, negative, hidden):
    """Merge only physically adjacent components with repeated observed support."""
    votes, denied = Counter(), set()
    for axis, (same, different) in enumerate(zip(positive, negative)):
        a,b = endpoints(3,axis)
        la,lb = split[a],split[b]
        distinct = (la>0)&(lb>0)&(la!=lb)
        for mask, target in [(same,votes),(different,denied)]:
            union = distinct & mask
            pairs = np.sort(np.column_stack((la[union],lb[union])),axis=1)
            ids, counts = np.unique(pairs,axis=0,return_counts=True)
            if target is votes:
                votes.update({tuple(pair):int(count) for pair,count in zip(ids,counts)})
            else:
                denied.update(map(tuple,ids))
    assert measurement_agreement(split,positive,negative)['negative_joined']==0
    proposed = sorted((p for p,n in votes.items() if n>=2),key=lambda p:(-votes[p],p))
    support = fixed>0
    fixed_count, totals = same_pairs(fixed,support,hidden)
    split_count, _ = same_pairs(split,support,hidden)
    tracker = AxialBudget(exact_additions(split,hidden),split_count-fixed_count,totals)
    raw, all_joins = merge(split,fixed,proposed,denied)
    guarded, accepted = merge(split, fixed, proposed, denied, len(all_joins), accept=tracker)
    check, _ = same_pairs(guarded,support,hidden)
    np.testing.assert_array_equal(check-split_count,tracker.used)
    matched, counterpart = merge(split,fixed,proposed,denied,len(accepted))
    assert len(counterpart)==len(accepted)
    return {'guarded':guarded,'matched_count':matched,'unrestricted':raw}, dict(
        proposed=len(proposed), accepted=len(accepted), unrestricted=len(all_joins), rejected_budget=tracker.rejected,
        residual_before=(split_count-fixed_count).tolist(), residual_after=(check-fixed_count).tolist())


def measured_angle_volumes(shape, sections, seen, positions):
    """Keep the maximum observed disorientation if an edge appears in both planes."""
    volumes = []
    for axis in range(3):
        volume = np.full(tuple(n-(axis==i) for i,n in enumerate(shape)), -1., dtype=np.float32)
        for normal, (q, read, pos) in enumerate(zip(sections, seen, positions)):
            if axis == normal:
                continue
            a, b = endpoints(2, axis-(axis>normal))
            valid = read[a] & read[b]
            view = np.moveaxis(volume, normal, 0)[pos]
            angle = cr.misorientation_angle(q[a][valid], q[b][valid])
            view[valid] = np.maximum(view[valid], angle)
        volumes.append(volume)
    return volumes


def distances(walls):
    return [distance_transform_edt(~wall).astype(np.float32) if wall.any()
            else np.full(wall.shape, np.inf, dtype=np.float32) for wall in walls]


def wall_candidates(angles, fixed):
    all_walls = [a >= 5. for a in angles]
    high = [a >= HIGH_ANGLE for a in angles]
    nearby = [all_wall & (d <= RADIUS) for all_wall, d in zip(all_walls, distances(high))]
    rng = np.random.default_rng(SEED)
    matched = []
    for axis, (all_wall, certain) in enumerate(zip(all_walls, high)):
        a, b = endpoints(3, axis)
        live = (fixed[a]>0) & (fixed[b]>0)
        same = fixed[a] == fixed[b]
        picked = np.zeros(all_wall.shape, dtype=bool)
        for subset in (live & same, live & ~same, ~live):
            size = int(np.count_nonzero(certain & subset))
            locations = np.flatnonzero(all_wall & subset)
            picked.ravel()[rng.choice(locations, size=size, replace=False)] = True
        matched.append(picked)
    positive = [(a >= 0.) & (a < 5.) for a in angles]
    return positive, dict(high=high, corroborated=nearby, matched=matched)


def solve(fixed, field, positive, negative):
    a, b, _, trace, walls = graph(fixed, field, negative, positive, distances(negative))
    supported = fixed.ravel() > 0
    walls = walls[supported[walls].all(axis=1)]
    x, y, counts = bridges(fixed, positive)
    constrained = np.zeros(fixed.shape, dtype=bool)
    violated = walls[fixed.ravel()[walls[:, 0]] == fixed.ravel()[walls[:, 1]]]
    constrained.ravel()[violated.ravel()] = True
    distance = (distance_transform_edt(~constrained).ravel() if len(violated)
                else np.full(fixed.size, np.inf))
    internal = np.lexsort((trace, np.minimum(distance[a], distance[b]) <= RADIUS))
    modes = {'split': (np.zeros(len(counts), dtype=bool), 'late'), 'join': (counts >= 2, 'late')}
    return assemble(fixed, a, b, x, y, counts, internal, walls, modes)


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, guarded=False):
    def run(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        layout = np.broadcast_to(np.array((1, 0, 0, 0), dtype=sections[0].dtype), (*pred.shape, 4))
        field, check, _, _ = partition(layout, sections, seen, positions)
        np.testing.assert_array_equal(check, pred)
        base, split, order, denied, plans, _ = build_partition_family(pred, cuts, sections, seen, positions, prediction_hidden)
        budget = round(.75 * min(map(len, plans.values())))
        fixed, picked = merge(split, base, order['axial_to_diagonal_cost'], denied, budget)
        assert len(picked) == budget
        angles = measured_angle_volumes(fixed.shape, sections, seen, positions)
        positive, walls = wall_candidates(angles, fixed)
        fields = {'base': base, 'fixed': fixed}
        scores, audits = {}, {}
        if guarded:
            walls = {'high': walls['high']}
        for family, negative in walls.items():
            repaired, audit = solve(fixed, field, positive, negative)
            fixed_observed = measurement_agreement(fixed, positive, negative)
            for mode, labels in repaired.items():
                name = f'{family}_{mode}'
                fields[name] = labels
                row = measurement_agreement(labels, positive, negative)
                assert row['negative_joined'] == 0
                audits[name] = dict(audit[mode], hard_walls=row['negative'],
                                    hard_walls_joined_by_fixed=fixed_observed['negative_joined'])
            if guarded:
                candidates, detail = guarded_fields(repaired['split'], fixed,positive,negative,prediction_hidden)
                fields.update(candidates)
                assert all(measurement_agreement(v,positive,negative)['negative_joined']==0 for v in candidates.values())
                audits['pair_budget'] = detail
        full = [angle >= 5. for angle in angles]
        observed = {name: measurement_agreement(labels, positive, full) for name, labels in fields.items()}
        scores = {name: metrics(labels, truth, common, hidden) for name, labels in fields.items()}
        assert scores['base'] == prior['scores']['base']
        return dict(scores=scores, measured=observed, confidence=audits, scored_hidden=int(np.sum(common & hidden)))
    return run


if __name__ == '__main__':
    guarded = '--guarded' in sys.argv
    replay_cohorts(observation_experiment=partial(experiment,guarded=guarded),
                   output=GUARDED_OUT if guarded else OUT,extra_cut_fractions=CUTS)
