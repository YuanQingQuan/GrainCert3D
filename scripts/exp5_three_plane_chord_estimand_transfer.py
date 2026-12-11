"""Audit the estimand mismatch between observed chord survival and predicted endpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_disjoint_window_transfer import OUT as WINDOWS
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_heldout_chord_selection import candidate_partitions, validation_error, validation_pairs
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve
from observed import _section_labels

OUT = Path('results/exp5/three_plane_chord_estimand_transfer.json')


def replace_targets(pairs, labels):
    observed = []
    for normal, axis, direction, lag, line, start, _ in pairs:
        plane = labels[normal] if axis == 1 else labels[normal].T
        first, last = plane[line, start], plane[line, start + lag]
        observed.append((normal, axis, direction, lag, line, start, (first > 0) & (first == last)))
    return observed


def selector(pairs, connected, reference_pairs, full_hidden, prior):
    def experiment(pred, cuts, sections, seen, positions, truth, common, _):
        arms, _ = candidate_partitions(pred, cuts, sections, seen, positions)
        val = {k: {} for k in ('mixed', 'matched_chord', 'observed_connected_endpoints', 'oracle_reference_endpoints')}
        for name, labels in arms.items():
            val['mixed'][name] = validation_error(labels, positions, pairs)[0]
            val['matched_chord'][name] = validation_error(labels, positions, pairs, compare_chords=True)[0]
            val['observed_connected_endpoints'][name] = validation_error(labels, positions, connected)[0]
            val['oracle_reference_endpoints'][name] = validation_error(labels, positions, reference_pairs)[0]
        selections = {}
        for protocol, mapping in val.items():
            choices = [(v, i, k) for i, (k, v) in enumerate(mapping.items()) if v is not None]
            selections[protocol] = min(choices)[-1] if choices else 'base'
        scores = {k: metrics(labels, truth, common, full_hidden) for k, labels in arms.items()}
        assert prior['selected'] == selections['mixed'] and prior['scores'] == scores
        return dict(validation=val, selections=selections, scores=scores,
                    scored_hidden=int((common & full_hidden).sum()))
    return experiment


def replay(arrays, row):
    q, valid, truth = arrays
    planned, actual = row['planned'], row['actual']
    guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
               for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
    sections, read = perturb(q, valid, REGIMES['clean'], guarded, actual, np.random.default_rng(row['seed']))
    train, heldout = reserve(read, planned)
    a = [np.where(m[..., None], x, (1, 0, 0, 0)).astype(x.dtype) for x,m in zip(sections, train)]
    guessed, ties = fit_positions(a, train, planned)
    assert guessed == row['inferred'] and ties == row['ties']
    position = row['reconstruction_position']
    hidden = ~(footprint(read, actual, valid.shape) | footprint(read, position, valid.shape))
    pairs = validation_pairs(sections, heldout)
    connected = [_section_labels(x, m, 5.) for x,m in zip(sections, heldout)]
    connected_pairs = replace_targets(pairs, connected)
    reference_pairs = replace_targets(pairs, [truth.take(p, axis=i) for i,p in enumerate(actual)])
    support = sum(len(x[-1]) for x in pairs)
    disagreement = {k: sum(int(np.count_nonzero(x[-1] != y[-1])) for x,y in zip(pairs, z, strict=True))
                    for k,z in (('observed_connected_endpoints', connected_pairs),
                                ('oracle_reference_endpoints', reference_pairs))}
    with threadpool_limits(limits=2):
        _, report = evaluate(q, valid, truth, a, train, position, True,
                             selector(pairs, connected_pairs, reference_pairs, hidden, row['inferred_geometry']),
                             score_controls=False)
    return dict(pair_observations=support, target_disagreement=disagreement, **report['split_merge'])


def run():
    results = []
    for split, input_path in (('other_specimens', SPECIMENS), ('disjoint_windows', WINDOWS)):
        data = json.loads(input_path.read_text(encoding='utf-8'))
        assert data['complete']
        cache = {}
        for row in data['rows']:
            name = row['specimen']
            if split == 'other_specimens':
                arrays = load_center(name, row['origin_zyx'])
                assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == row['sha256']
            else:
                if name not in cache:
                    cache.clear()
                    cache[name] = load(name)
                    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in cache[name][1]] == row['parent_sha256']
                origin, parent = cache[name]
                region = tuple(slice(a-o, b-o) for (a,b),o in zip(row['box_zyx'],origin))
                arrays = tuple(a[region].copy() for a in parent)
            results.append(dict(specimen=name, split=split, offset=row['offset'], **replay(arrays, row)))
            save(results, False, OUT)
            print(name, results[-1]['selections'], flush=True)
    assert len(results) == 14
    save(results, True, OUT)


if __name__ == '__main__':
    run()
