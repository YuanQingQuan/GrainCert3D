"""Compare equal-dose virtual boundary probes with candidates held fixed."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from exp5_three_plane_exact_directional_budgets import main
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_hidden_boundary_ranking import endpoints
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_split_merge_geometry_grid import CUTS, partitions

OUT = Path('results/exp5/three_plane_disagreement_probes.json')
DOSE = 32
CONTROL = '0.05/0.75'


def probe_choices(candidates, prediction_hidden, rng):
    grid = np.arange(prediction_hidden.size).reshape(prediction_hidden.shape)
    left, right = [], []
    for axis in range(3):
        a, b = endpoints(3, axis)
        eligible = prediction_hidden[a] & prediction_hidden[b]
        eligible &= (candidates[0][a] > 0) & (candidates[0][b] > 0)
        left.append(grid[a][eligible])
        right.append(grid[b][eligible])
    left, right = np.concatenate(left), np.concatenate(right)
    votes = np.array([p.ravel()[left] != p.ravel()[right] for p in candidates])
    count = votes.sum(axis=0)
    balance = np.minimum(count, len(votes) - count)
    permutation = rng.permutation(len(left))
    disputed = permutation[balance[permutation] > 0]
    agreed = permutation[balance[permutation] == 0]
    balanced = np.argsort(-balance[permutation], kind='stable')
    size = min(DOSE, len(left))
    choices = {'uniform': permutation[:size], 'balanced': permutation[balanced[:size]]}
    choices['disagreement'] = np.concatenate((disputed, agreed))[:size]
    choices['pair_coverage'] = cover_pairs(votes, disputed, agreed, size)
    return left, right, votes, choices


def cover_pairs(votes, disputed, agreed, size, pair_mask=None):
    """Use diminishing returns for repeatedly separating the same two recipes."""
    patterns, group = np.unique((votes[:,disputed] != votes[0,disputed]).T,
                                axis=0, return_inverse=True)
    first, second = np.triu_indices(len(votes), k=1)
    if pair_mask is not None:
        use = pair_mask[first,second]
        first,second = first[use],second[use]
    separates = (patterns[:,first] != patterns[:,second]).astype(float)
    order = np.argsort(group, kind='stable')
    counts = np.bincount(group, minlength=len(patterns))
    offset = np.cumsum(counts) - counts
    cursor = np.zeros_like(counts)
    hits = np.zeros(len(first))
    selected = []
    for _ in range(min(size, len(disputed))):
        gain = np.einsum('ij,j->i', separates, 1 / (1 + hits))
        gain[cursor == counts] = -1
        choice = int(np.argmax(gain))
        selected.append(disputed[order[offset[choice] + cursor[choice]]])
        cursor[choice] += 1
        hits += separates[choice]
    return np.asarray(selected + agreed[:size-len(selected)].tolist(), dtype=int)


def shifted_edges(a, b, shape, shift):
    ends = np.array(np.unravel_index(np.stack((a, b)), shape))
    ends += np.asarray(shift)[:, None, None]
    inside = ((ends >= 0) & (ends < np.asarray(shape)[:, None, None])).all(axis=(0, 1))
    return (*np.ravel_multi_index(ends[:, :, inside], shape), inside)


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, volume_orientation,
               shifts=(), fixed_reference=None, score_family=False, augment=None):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        family = {k:p for k,p,_,_ in partitions(pred,cuts,cut_variants,sections,seen,positions,prediction_hidden)}
        if prior is not None:
            assert metrics(family['base'],truth,common,hidden)==prior['scores']['base']
        if fixed_reference is not None:
            assert metrics(family[CONTROL],truth,common,hidden)==fixed_reference
        names = ['base', CONTROL, *(k for k in family if k not in ('base', CONTROL))]
        left, right, votes, choices = probe_choices(
            [family[k] for k in names], prediction_hidden, np.random.default_rng(60703))
        added, comparison = ({}, {}) if augment is None else augment(
            pred, cuts, cut_variants, sections, seen, positions, prediction_hidden)
        evaluation = common.copy()
        readable = common.ravel()
        labels = truth.ravel()
        selected, audits = {}, {}
        quats = volume_orientation.reshape(-1,4)
        probe_designs = [(method,take,(0,0,0)) for method,take in choices.items()]
        probe_designs.extend((f'pair_coverage_shift_{shift}', choices['pair_coverage'], shift)
                             for shift in shifts)
        for method, take, shift in probe_designs:
            a, b = left[take], right[take]
            a, b, inside = shifted_edges(a,b,prediction_hidden.shape,shift)
            evaluation.flat[np.concatenate((a,b))] = False
            use = readable[a] & readable[b]
            scored = take[inside][use]
            segmented = labels[a[use]] != labels[b[use]]
            measured = cr.misorientation_angle(quats[a[use]],quats[b[use]]) >= 5.
            audits[method] = dict(attempted=len(take), read=int(use.sum()),
                                  unique_voxels=len(np.unique(np.concatenate((a,b)))),
                                  disagreement=int(np.any(votes[:,take] != votes[0,take],axis=0).sum()),
                                  label_misorientation_disagreement=int((segmented != measured).sum()))
            for readout, observed in (('orientation',measured), ('grain_reference',segmented)):
                wrong = np.count_nonzero(votes[:,scored] != observed, axis=1)
                best = int(np.argmin(wrong))
                key = f'{method}_{readout}'
                selected[key] = names[best]
                audits[method][readout] = dict(reference_wrong=int(wrong[0]), selected_wrong=int(wrong[best]),
                                              ties=int((wrong==wrong[best]).sum()))
            if added and method == 'pair_coverage':
                readings = [p.ravel()[a[use]] != p.ravel()[b[use]] for p in added.values()]
                extra_wrong = np.count_nonzero(np.asarray(readings) != measured, axis=1)
                original_wrong = np.count_nonzero(votes[:,scored] != measured, axis=1)
                selected['augmented_pair_coverage'] = (names + list(added))[int(np.argmin(
                    np.concatenate((original_wrong,extra_wrong))))]
                for rule in ('constrained','matched'):
                    subgroup = [(key, error) for key,error in zip(added,extra_wrong) if key.startswith(rule)]
                    best, error = min(subgroup,key=lambda item:item[1])
                    selected[rule] = best if error < original_wrong[0] else 'base'
        family.update(added)
        scoring = family if score_family else dict.fromkeys(['base', CONTROL, *selected.values()])
        return dict(selected=selected, probes=audits, cap_audit=comparison,
                    scores={k:metrics(family[k],truth,evaluation,hidden) for k in scoring},
                    scored_hidden=int((evaluation & hidden).sum()))
    return execute


if __name__=='__main__':
    main(observation_experiment=experiment,output=OUT,extra_cut_fractions=CUTS,query_volume=True)
