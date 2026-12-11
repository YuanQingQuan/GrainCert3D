"""Validate one frozen directional ordering and dose at predeclared new acquisitions."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_directional_merge_order import OUT as DEVELOPMENT, build_partition_family
from exp5_three_plane_frozen_specimen_transfer import OUT as PREVIOUS, load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_fixed_directional_dose_replay.json')
NOISE_OUT = Path('results/exp5/three_plane_fixed_directional_dose_noisy_replay.json')
DOSE = .75
SIDE = 64
SEED = 726591
DESIGN = (
    ('PureIron', 'disjoint_volume', (12,66,0), (5,-7,4)),
    ('PureIron', 'disjoint_volume', (12,66,130), (-5,7,-4)),
    ('AA6014_IA_interior', 'disjoint_volume', (0,0,0), (5,-7,4)),
    ('AA6014_IA_interior', 'disjoint_volume', (0,0,320), (-5,7,-4)),
    ('AA6014_NoIA', 'disjoint_volume', (0,0,0), (5,-7,4)),
    ('AA6014_NoIA', 'disjoint_volume', (0,0,320), (-5,7,-4)),
    ('SmallIN100', 'same_volume_distinct_sections', (0,8,8), (-4,-5,6)),
    ('SmallIN100', 'same_volume_distinct_sections', (0,8,8), (4,5,-6)),
)


def score_frozen(hidden, prediction_hidden, *, sym_quats=None):
    def experiment(pred, cuts, sections, seen, position, truth, common, _):
        base, split, order, forbidden, plans, _ = build_partition_family(
            pred, cuts, sections, seen, position, prediction_hidden, sym_quats=sym_quats)
        count = round(DOSE * min(map(len, plans.values())))
        candidates = dict(base=base, split=split)
        for key in ('observed_votes', 'axial_to_diagonal_cost'):
            field, accepted = merge(split, base, order[key], forbidden, count)
            assert len(accepted) == count
            candidates[key] = field
        return dict(scores={k:metrics(labels, truth, common, hidden) for k,labels in candidates.items()},
                    accepted=count, max_accepted={k:len(v) for k,v in plans.items()},
                    scored_hidden=int((common & hidden).sum()))
    return experiment


def replay(q, valid, truth, offset, seed, profile='clean', *, experiment_builder=score_frozen,
           extra_cut_fractions=(), provide_read_masks=False):
    planned = [n // 2 for n in valid.shape]
    actual = [p + d for p,d in zip(planned, offset)]
    guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
               for i,mask in enumerate(masks(valid.shape, 'grid', planned))]
    sections, read = perturb(q, valid, REGIMES[profile], guarded, actual, np.random.default_rng(seed))
    train, withheld = reserve(read, planned)
    train_sections = [np.where(m[..., None], a, (1,0,0,0)).astype(a.dtype)
                      for a,m in zip(sections,train)]
    estimate, ties = fit_positions(train_sections, train, planned)
    position = planned if estimate is None else estimate
    prediction_hidden = ~footprint(read, position, valid.shape)
    hidden = prediction_hidden & ~footprint(read, actual, valid.shape)
    assert not (footprint(train, actual, valid.shape) & footprint(withheld, actual, valid.shape)).any()
    observed_masks = {'attempted_masks':guarded,'read_masks':read} if provide_read_masks else {}
    with threadpool_limits(limits=2):
        _, run = evaluate(q, valid, truth, train_sections, train, position, True,
                          experiment_builder(hidden, prediction_hidden, **observed_masks), score_controls=False,
                          extra_cut_fractions=extra_cut_fractions)
    return dict(actual=actual, estimated=estimate, inferred_ties=ties,
                max_position_error=max(abs(x-y) for x,y in zip(actual,position)),
                observed_pixels=[int(a.sum()) for a in read], fit_pixels=[int(a.sum()) for a in train],
                **run['split_merge'])


def disjoint(a, b):
    return any(o + SIDE <= p or p + SIDE <= o for o,p in zip(a,b))


def run(with_noise=False):
    previous, development = [json.loads(path.read_text(encoding='utf-8')) for path in (PREVIOUS, DEVELOPMENT)]
    assert previous['complete'] and development['complete']
    old = {row['specimen']:row for row in previous['rows']}
    profiles = ('mild','strong') if with_noise else ('clean',)
    output = NOISE_OUT if with_noise else OUT
    results = []
    windows = []
    for i,(name, cohort, origin, offset) in enumerate(DESIGN):
        prior = old[name]
        arrays = load_center(name, origin)
        assert arrays[1].shape == (SIDE,) * 3 and arrays[1].any()
        digest = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        if cohort == 'disjoint_volume':
            assert disjoint(origin, prior['origin_zyx'])
            assert all(disjoint(origin, row['origin_zyx']) for row in windows if row['specimen']==name)
        else:
            assert digest == prior['sha256']
            assert all(a != b for a,b in zip(offset, prior['offset']))
            assert all(all(a != b for a,b in zip(offset, row['offset'])) for row in windows if row['specimen']==name)
        window = dict(specimen=name, cohort=cohort, origin_zyx=origin, offset=offset, dose=DOSE, seed=SEED+i,
                      reference_indexed_fraction=float(arrays[1].mean()), sha256=digest)
        windows.append(window)
        for profile in profiles:
            result = replay(*arrays, offset, SEED+i, profile)
            results.append(dict(profile=profile, **window, **result))
            save(results, False, output)
            print(name, profile, origin, result['max_position_error'], result['accepted'], flush=True)
    assert len(results) == len(DESIGN) * len(profiles)
    save(results, True, output)


if __name__ == '__main__':
    run(with_noise='--noisy' in sys.argv[1:])
