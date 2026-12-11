"""Isolate coordinate and orientation errors on the same indexed noisy acquisitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_fixed_directional_dose_replay import NOISE_OUT, score_frozen
from exp5_three_plane_frozen_specimen_transfer import load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_fixed_dose_noise_attribution.json')


def replay(q, valid, truth, row):
    planned = [n // 2 for n in valid.shape]
    actual = row['actual']
    guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
               for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
    noisy, read = perturb(q, valid, REGIMES[row['profile']], guarded, actual, np.random.default_rng(row['seed']))
    train, heldout = reserve(read, planned)
    noisy_fit = [np.where(m[..., None], s, (1,0,0,0)).astype(s.dtype) for s,m in zip(noisy,train)]
    clean_fit = [np.where(m[..., None], q.take(p, axis=i), (1,0,0,0)).astype(q.dtype)
                 for i,(m,p) in enumerate(zip(train,actual))]
    estimated, ties = fit_positions(noisy_fit, train, planned)
    assert estimated == row['estimated'] and ties == row['inferred_ties']
    assert [int(a.sum()) for a in train] == row['fit_pixels']
    assumed = planned if estimated is None else estimated
    assert not np.any(footprint(train, actual, valid.shape) & footprint(heldout, actual, valid.shape))
    footprints = [~footprint(read, pos, valid.shape) for pos in (assumed, actual)]
    common_hidden = footprints[0] & footprints[1]
    out = {}
    cache = {}
    for geometry, position, hidden in zip(('estimated','true'), (assumed, actual), footprints):
        for readings, sections in (('noisy',noisy_fit),('clean_on_noisy_support',clean_fit)):
            key = (tuple(position), readings)
            if key not in cache:
                _, d = evaluate(q, valid, truth, sections, train, position, True,
                                score_frozen(common_hidden, hidden), score_controls=False)
                cache[key] = d['split_merge']
            out[f'{geometry}_{readings}'] = cache[key]
    assert out['estimated_noisy']['scores'] == row['scores']
    assert len({r['scored_hidden'] for r in out.values()}) == 1
    return out


def run():
    previous = json.loads(NOISE_OUT.read_text(encoding='utf-8'))
    assert previous['complete']
    results = []
    cache = {}
    for row in previous['rows']:
        if row['profile'] != 'strong':
            continue
        name = row['specimen']
        key = (name, tuple(row['origin_zyx']))
        if key not in cache:
            cache.clear()
            cache[key] = load_center(name, row['origin_zyx'])
            assert [hashlib.sha256(a.tobytes()).hexdigest() for a in cache[key]] == row['sha256']
        with threadpool_limits(limits=2):
            outcome = replay(*cache[key], row)
        results.append({k:row[k] for k in ('specimen','cohort','origin_zyx','offset','sha256','seed','actual','estimated','max_position_error','fit_pixels')}
                       | dict(conditions=outcome))
        save(results, False, OUT)
        print(name, row['origin_zyx'], row['max_position_error'], flush=True)
    assert len(results) == 8
    save(results, True, OUT)


if __name__ == '__main__':
    run()
