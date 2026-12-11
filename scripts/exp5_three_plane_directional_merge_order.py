"""Reorder admissible merges by the directional pair mass their original regions add."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_disjoint_window_transfer import OUT as WINDOWS
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_heldout_chord_selection import FRACTIONS, LAGS, validation_error, validation_pairs
from exp5_three_plane_hidden_boundary_ranking import evaluate, save, split_with_faces
from exp5_three_plane_observed_split_merge import measured_evidence, merge, metrics
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_directional_merge_order.json')
AXIAL = tuple(tuple(lag if j == a else 0 for j in range(3)) for a in range(3) for lag in LAGS)
DIAGONAL = ((0,6,6),(6,0,6),(6,6,0),(6,6,6),(6,-6,6),(-6,6,6))
FAMILIES = ('observed_votes','axial_cost_per_vote','axial_to_diagonal_cost')


def pair_mass(labels, hidden, shifts):
    """Sum the normalized directed pair additions for every original region pair."""
    counts = Counter()
    width = int(labels.max()) + 1
    for shift in shifts:
        a = tuple(slice(max(0,-d), min(n,n-d)) for d,n in zip(shift,labels.shape))
        b = tuple(slice(max(0,d), min(n,n+d)) for d,n in zip(shift,labels.shape))
        eligible = (labels[a] > 0) & (labels[b] > 0) & (hidden[a] | hidden[b])
        cross = eligible & (labels[a] != labels[b])
        if not cross.any():
            continue
        lo = np.minimum(labels[a][cross], labels[b][cross]).astype(np.int64)
        hi = np.maximum(labels[a][cross], labels[b][cross])
        ids, numbers = np.unique(lo * width + hi, return_counts=True)
        scale = 1. / (len(shifts) * int(eligible.sum()))
        for key, n in zip(ids.tolist(), numbers.tolist()):
            counts[(key // width, key % width)] += n * scale
    return counts


def build_partition_family(pred, cuts, sections, seen, positions, prediction_hidden, *, sym_quats=None):
    base = split_with_faces(pred, [np.zeros_like(cut) for cut in cuts])
    split = split_with_faces(pred, cuts)
    evidence, forbidden = measured_evidence(split, sections, seen, positions, sym_quats=sym_quats)
    axial = pair_mass(split, prediction_hidden, AXIAL)
    diagonal = pair_mass(split, prediction_hidden, DIAGONAL)
    # An additive term corresponding to one normalized point pair prevents a zero denominator.
    floor = 1. / split.size
    order = {
        'observed_votes': sorted(evidence, key=lambda ab: (-evidence[ab], ab)),
        'axial_cost_per_vote': sorted(evidence, key=lambda ab: (axial[ab] / evidence[ab], -evidence[ab], ab)),
        'axial_to_diagonal_cost': sorted(evidence, key=lambda ab: (axial[ab] / (diagonal[ab]+floor),
                                                                  -diagonal[ab], -evidence[ab], ab)),
    }
    plans = {name: merge(split, base, proposals, forbidden)[1] for name,proposals in order.items()}
    count = min(map(len, plans.values()))
    budgets = sorted({round(f * count) for f in FRACTIONS if f > 0.} - {0})
    return base, split, order, forbidden, plans, budgets


def experiment(pairs, hidden, prediction_hidden, probe):
    def execute(pred, cuts, sections, seen, positions, truth, common, _):
        base, split, order, forbidden, plans, budget = build_partition_family(
            pred, cuts, sections, seen, positions, prediction_hidden)
        scores = {'base': metrics(base, truth, common, hidden), 'split': metrics(split, truth, common, hidden)}
        selection = {'base': validation_error(base, positions, pairs, compare_chords=True)[0],
                     'split': validation_error(split, positions, pairs, compare_chords=True)[0]}
        for name in FAMILIES:
            for amount in budget:
                field, accepted = merge(split, base, order[name], forbidden, amount)
                assert len(accepted) == amount == len(plans[name][:amount])
                key = f'{name}:{amount}'
                scores[key] = metrics(field, truth, common, hidden)
                selection[key] = validation_error(field, positions, pairs, compare_chords=True)[0]
        selected = {}
        for name in FAMILIES:
            names = ['base','split'] + [f'{name}:{n}' for n in budget]
            choices = [(selection[k], i,k) for i,k in enumerate(names) if selection[k] is not None]
            selected[name] = min(choices)[-1] if choices else 'base'
        assert all(scores[k] == probe['scores'][prior] for k, prior in (('base','base'), ('split','0.0')))
        return dict(scores=scores, chord_scores=selection, selected=selected, budgets=budget,
                    accepted_before_match={k:len(v) for k,v in plans.items()},
                    score_voxels=int((common & hidden).sum()))
    return execute


def replay(arrays, row):
    q, valid, truth = arrays
    planned, actual = row['planned'], row['actual']
    guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
               for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
    sections, read = perturb(q, valid, REGIMES['clean'], guarded, actual, np.random.default_rng(row['seed']))
    train, heldout = reserve(read, planned)
    a = [np.where(m[..., None], x, (1, 0, 0, 0)).astype(x.dtype) for x,m in zip(sections, train)]
    inferred, ties = fit_positions(a, train, planned)
    assert inferred == row['inferred'] and ties == row['ties']
    position = row['reconstruction_position']
    prediction_hidden = ~footprint(read, position, valid.shape)
    hidden = prediction_hidden & ~footprint(read, actual, valid.shape)
    pairs = validation_pairs(sections, heldout)
    with threadpool_limits(limits=2):
        _, report = evaluate(q, valid, truth, a, train, position, True,
                             experiment(pairs, hidden, prediction_hidden, row['inferred_geometry']),
                             score_controls=False)
    return report['split_merge']


def run():
    results = []
    for family, path in (('other_specimens', SPECIMENS), ('disjoint_windows', WINDOWS)):
        data = json.loads(path.read_text(encoding='utf-8'))
        assert data['complete']
        cache = {}
        for row in data['rows']:
            name = row['specimen']
            if family == 'other_specimens':
                arrays = load_center(name, row['origin_zyx'])
                assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == row['sha256']
            else:
                if name not in cache:
                    cache.clear()
                    cache[name] = load(name)
                    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in cache[name][1]] == row['parent_sha256']
                origin, parent = cache[name]
                window = tuple(slice(a-o,b-o) for (a,b),o in zip(row['box_zyx'],origin))
                arrays = tuple(a[window].copy() for a in parent)
            results.append(dict(specimen=name, split=family, offset=row['offset'], **replay(arrays, row)))
            save(results, False, OUT)
            print(name, results[-1]['selected'], flush=True)
    assert len(results) == 14
    save(results, True, OUT)


if __name__ == '__main__':
    run()
