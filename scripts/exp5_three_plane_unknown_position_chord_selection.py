"""Evaluate unknown-position reconstruction with an independent scan-line selector."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import OUT as PROTOCOL, REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions, position_minimizers
from exp5_three_plane_heldout_chord_selection import experiment, validation_pairs
from exp5_three_plane_hidden_boundary_ranking import evaluate, save

OUT = Path('results/exp5/three_plane_unknown_position_chord_selection.json')
TIE_OUT = Path('results/exp5/three_plane_unknown_position_ties.json')


def reserve(read, planned):
    fit, heldout = [], []
    for normal, mask in enumerate(read):
        coords = [p for axis, p in enumerate(planned) if axis != normal]
        possible_crossings = [(np.abs(np.arange(n) - p) <= GUARD_RADIUS) for n, p in zip(mask.shape, coords)]
        guard_of_other_planes = possible_crossings[0][:, None] | possible_crossings[1][None, :]
        lines = np.zeros_like(mask)
        for direction in range(2):
            view = np.moveaxis(mask, direction, 0)
            eligible = (view.sum(axis=1) >= max(25, view.shape[1] // 2)) & ~possible_crossings[direction]
            np.moveaxis(lines, direction, 0)[np.flatnonzero(eligible)[1::4]] = True
        withheld = mask & lines & ~guard_of_other_planes
        fit.append(mask & ~withheld)
        heldout.append(withheld)
    return fit, heldout


def footprint(read, positions, shape):
    seen = np.zeros(shape, dtype=bool)
    for axis, (mask, pos) in enumerate(zip(read, positions)):
        np.moveaxis(seen, axis, 0)[pos] |= mask
    return seen


def reconstruct(q, valid, truth, sections, read, planned, actual):
    train, heldout = reserve(read, planned)
    training_sections = [np.where(m[..., None], a, (1, 0, 0, 0)).astype(a.dtype)
                         for a, m in zip(sections, train)]
    inferred, ties = fit_positions(training_sections, train, planned)
    predicted = inferred if inferred is not None else planned
    # Acquisition truth enters only the evaluator and the explicitly labelled geometry control.
    actual_read = footprint(read, actual, valid.shape)
    predicted_read = footprint(read, predicted, valid.shape)
    hidden = ~(actual_read | predicted_read)
    assert not (footprint(train, actual, valid.shape) & footprint(heldout, actual, valid.shape)).any()
    assert not (footprint(train, predicted, valid.shape) & footprint(heldout, predicted, valid.shape)).any()
    pairs = validation_pairs(sections, heldout)
    scored = {}
    for place in (predicted, actual):
        position = tuple(place)
        if position not in scored:
            _, report = evaluate(q, valid, truth, training_sections, train, place, True,
                                 experiment(pairs, hidden), score_controls=False)
            scored[position] = report['split_merge']
    return dict(inferred=inferred, reconstruction_position=predicted, actual=actual, ties=ties,
                max_position_error=max(abs(x - y) for x, y in zip(actual, predicted)),
                fit_pixels=[int(m.sum()) for m in train], heldout_pixels=[int(m.sum()) for m in heldout],
                inferred_geometry=scored[tuple(predicted)], true_geometry=scored[tuple(actual)])


def audit_ties(sections, read, planned, actual, previous):
    train, _ = reserve(read, planned)
    candidates = position_minimizers(sections, train, planned)
    assert len(candidates) == previous['ties']
    if not len(candidates):
        return dict(count=0, contains_true=False)
    assert candidates[0].tolist() == previous['inferred']
    errors = np.max(np.abs(candidates - actual), axis=1)
    nearest = np.argmin(np.sum((candidates - planned)**2, axis=1))
    return dict(count=len(candidates), span_zyx=np.ptp(candidates, axis=0).tolist(),
                contains_true=bool((errors == 0).any()), nearest_planned_candidate=candidates[nearest].tolist(),
                nearest_planned_error=int(errors[nearest]), first_error=int(errors[0]),
                max_candidate_error=int(errors.max()))


def run(ties_only=False):
    protocol, reference = [json.loads(p.read_text(encoding='utf-8')) for p in (PROTOCOL, REFERENCE)]
    assert protocol['complete'] and reference['complete']
    previous = json.loads(OUT.read_text(encoding='utf-8')) if ties_only else None
    if previous is not None:
        assert previous['complete']
    output = TIE_OUT if ties_only else OUT
    rows = []
    for plan, ref in zip(protocol['rows'], reference['rows'], strict=True):
        name = plan['specimen']
        assert name == ref['specimen']
        _, arrays = load(name)
        digest = [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]
        assert digest == ref['source_sha256']
        q, valid, truth = arrays
        planned = plan['planned']
        guarded = [guard(mask, tuple(p for j, p in enumerate(planned) if j != i))[0]
                   for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
        trial, = [t for t in plan['runs'] if t['placement'] == 'off_nominal' and t['profile'] == 'clean']
        actual = trial['actual']
        sections, read = perturb(q, valid, REGIMES['clean'], guarded, actual, np.random.default_rng(trial['seed']))
        if ties_only:
            prior = previous['rows'][len(rows)]
            assert prior['specimen'] == name and prior['sha256'] == digest and prior['actual'] == actual
            rows.append(dict(specimen=name, **audit_ties(sections, read, planned, actual, prior)))
            continue
        with threadpool_limits(limits=2):
            result = reconstruct(q, valid, truth, sections, read, planned, actual)
        rows.append(dict(specimen=name, sha256=digest, **result))
        save(rows, False, output)
        print(name, result['max_position_error'], result['inferred_geometry']['selected'], flush=True)
    assert len(rows) == 5
    save(rows, True, output)


if __name__ == '__main__':
    run(ties_only='--ties' in sys.argv[1:])
