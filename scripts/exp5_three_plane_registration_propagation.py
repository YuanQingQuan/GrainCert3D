"""Propagate measured registration errors through an unchanged three-plane transport."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_guard_common_support import OUT as REGISTRATION, evaluate
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_noisy_registration import OUT as PROTOCOL, REGIMES, cr, masks, perturb
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_field_of_view_transfer import load
from exp5_chord_exchange import long_range_scores
from exp5_section_reach import off_axis_errors
from exp8_linked_resources import strict_faces

OUT = Path('results/exp5/three_plane_registration_propagation.json')


def replay(q, valid, truth, trial, planned, guarded):
    actual = trial['actual']
    sections, seen = perturb(q, valid, REGIMES[trial['profile']], guarded, actual,
                             np.random.default_rng(trial['seed']))
    registration = evaluate(sections, seen, planned, actual)
    assert registration == trial['guarded']
    estimated = registration['estimated']
    if estimated is None:
        raise ValueError('Registration abstained in the frozen replay protocol')
    positions = dict(nominal=planned, estimated=estimated, true_geometry=actual)
    predictions = {}
    for place in positions.values():
        key = tuple(place)
        if key not in predictions:
            predictions[key] = partition(q, sections, seen, place)[:3]
    hidden = ~np.logical_or.reduce([result[2] for result in predictions.values()])
    common = valid & (truth > 0)
    for _, labels, _ in predictions.values():
        common &= labels > 0
    use = hidden & common
    assert np.any(use)
    scores = {}
    for key, (field, labels, _) in predictions.items():
        scores[key] = dict(
            strict_face_f1=strict_faces(labels, truth, common, hidden),
            hidden_deg=float(cr.misorientation_angle(field[use], q[use]).mean()),
            axial_c2_rmse=long_range_scores(labels, truth, common, hidden),
            off_axis_c2_rmse=off_axis_errors(labels, truth, common, hidden),
        )
    return dict(placement=positions, seed=trial['seed'], profile=trial['profile'],
                hidden_voxels=int(use.sum()), scores={k:scores[tuple(v)] for k, v in positions.items()})


def main():
    docs = [json.loads(p.read_text(encoding='utf-8')) for p in (REGISTRATION, PROTOCOL, REFERENCE)]
    assert all(d['complete'] for d in docs)
    rows = []
    for run, protocol, ref in zip(*(d['rows'] for d in docs), strict=True):
        name = run['specimen']
        assert name == protocol['specimen'] == ref['specimen']
        _, arrays = load(name)
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == ref['source_sha256']
        q, valid, truth = arrays
        planned = protocol['planned']
        plain = masks(valid.shape, 'grid', planned)
        guarded = [guard(a, tuple(p for j, p in enumerate(planned) if j != i))[0]
                   for i, a in enumerate(plain)]
        # Select by protocol order only: one draw per profile, irrespective of registration result.
        first = {}
        for t in run['runs']:
            if t['placement'] == 'off_nominal':
                first.setdefault(t['profile'], t)
        assert set(first) == set(REGIMES)
        with threadpool_limits(limits=2):
            results = [replay(q, valid, truth, t, planned, guarded) for t in first.values()]
        rows.append(dict(specimen=name, runs=results))
        save(rows, False)
        print(name, flush=True)
    assert len(rows) == 5
    save(rows, True)


def save(rows, complete):
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(complete=complete, rows=rows), indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(OUT)


if __name__ == '__main__':
    main()
