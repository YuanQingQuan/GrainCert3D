"""Select the split-and-merge dose with long-lag pairs held out from all training planes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import OUT as PROTOCOL, REGIMES, cr, masks, perturb
from exp5_three_plane_hidden_boundary_ranking import evaluate, save, split_with_faces
from exp5_three_plane_observed_split_merge import merge, merge_evidence, metrics

OUT = Path('results/exp5/three_plane_heldout_chord_selection.json')
FRACTIONS = (0., .25, .50, .75, 1.)
LAGS = range(13, 25)


def holdout(read, positions, shape):
    hidden = np.zeros(shape, dtype=bool)
    full = np.zeros_like(hidden)
    for axis, (mask, pos) in enumerate(zip(read, positions)):
        grid = np.zeros_like(mask)
        for row_axis in range(2):
            view = np.moveaxis(mask, row_axis, 0)
            lines = np.flatnonzero(view.sum(axis=1) >= max(25, view.shape[1] // 2))
            np.moveaxis(grid, row_axis, 0)[lines[1::4]] = True
        np.moveaxis(hidden, axis, 0)[pos] |= grid & mask
        np.moveaxis(full, axis, 0)[pos] |= mask
    train, validation = [], []
    for axis, (mask, pos) in enumerate(zip(read, positions)):
        withheld = np.moveaxis(hidden, axis, 0)[pos]
        train.append(mask & ~withheld)
        validation.append(mask & withheld)
    assert all(t.any() and not np.any(t & v) for t, v in zip(train, validation))
    return train, validation, ~full


def validation_pairs(sections, validation):
    pairs = []
    for normal, (q, mask) in enumerate(zip(sections, validation)):
        for axis in range(2):
            oq, use = (q, mask) if axis == 1 else (q.transpose(1, 0, 2), mask.T)
            indexed = use[:, :-1] & use[:, 1:]
            boundary = np.zeros_like(indexed)
            boundary[indexed] = cr.misorientation_angle(oq[:, :-1][indexed], oq[:, 1:][indexed]) >= 5.
            invalid_prefix = np.pad(np.cumsum(~indexed, axis=1), ((0, 0), (1, 0)))
            boundary_prefix = np.pad(np.cumsum(boundary, axis=1), ((0, 0), (1, 0)))
            direction = axis + (axis >= normal)
            for lag in LAGS:
                eligible = invalid_prefix[:, lag:] == invalid_prefix[:, :-lag]
                line, start = np.where(eligible)
                if not len(line):
                    continue
                truth = boundary_prefix[line, start] == boundary_prefix[line, start + lag]
                pairs.append((normal, axis, direction, lag, line, start, truth))
    return pairs


def validation_error(labels, positions, pairs, *, compare_chords=False):
    counts = np.zeros((3, len(LAGS), 3), dtype=np.int64)
    planes = [labels.take(position, axis=normal) for normal, position in enumerate(positions)]
    boundaries = {}
    for normal, axis, direction, lag, line, start, truth in pairs:
        plane = planes[normal] if axis == 1 else planes[normal].T
        if compare_chords:
            key = (normal, axis)
            if key not in boundaries:
                values = np.cumsum(plane[:, :-1] != plane[:, 1:], axis=1)
                boundaries[key] = np.pad(values, ((0, 0), (1, 0)))
            changes = boundaries[key]
            same = changes[line, start] == changes[line, start + lag]
        else:
            same = plane[line, start] == plane[line, start + lag]
        counts[direction, lag - min(LAGS)] += int(same.sum()), int(truth.sum()), len(truth)
    scored = counts[..., 2] >= 8
    score = []
    for axis in range(3):
        r = counts[axis, scored[axis]]
        score.append(float(np.sqrt(np.mean(((r[:, 0] - r[:, 1]) / r[:, 2]) ** 2))) if r.size else None)
    usable = [value for value in score if value is not None]
    return (float(np.mean(usable)) if len(usable) >= 2 else None), score, counts[..., 2].sum(axis=1).tolist()


def candidate_partitions(pred, cuts, sections, seen, positions):
    baseline = split_with_faces(pred, [np.zeros_like(cut) for cut in cuts])
    split = split_with_faces(pred, cuts)
    ranking, negative, _ = merge_evidence(split, sections, seen, positions)
    _, accepted = merge(split, baseline, ranking, negative)
    budget = [round(fraction * len(accepted)) for fraction in FRACTIONS]
    arms = {'base': baseline}
    by_budget = {0: split}
    for count in set(budget) - {0}:
        by_budget[count], fitted = merge(split, baseline, ranking, negative, count)
        assert len(fitted) == count
    for fraction, count in zip(FRACTIONS, budget):
        arms[str(fraction)] = by_budget[count]
    return arms, budget


def experiment(pairs, full_hidden):
    def score_candidates(pred, cuts, sections, seen, positions, truth, common, _):
        arms, budget = candidate_partitions(pred, cuts, sections, seen, positions)
        validation = {name: validation_error(labels, positions, pairs) for name, labels in arms.items()}
        choices = [(values[0], list(arms).index(k), k) for k, values in validation.items() if values[0] is not None]
        selected = min(choices)[-1] if choices else 'base'
        # Do not use complete-volume values until the validation decision is frozen.
        scores = {name: metrics(labels, truth, common, full_hidden) for name, labels in arms.items()}
        return dict(validation=validation, selected=selected, scores=scores, budgets=budget,
                    hidden_voxels=int((common & full_hidden).sum()))
    return score_candidates


def run():
    protocol, reference = [json.loads(p.read_text(encoding='utf-8')) for p in (PROTOCOL, REFERENCE)]
    assert protocol['complete'] and reference['complete']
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
        pos = trial['actual']
        sections, read = perturb(q, valid, REGIMES['clean'], guarded, pos, np.random.default_rng(trial['seed']))
        train, withheld, hidden = holdout(read, pos, valid.shape)
        heldout_pairs = validation_pairs(sections, withheld)
        # Erase withheld quaternions from the images supplied to the fitter.
        training_sections = [np.where(m[..., None], a, (1, 0, 0, 0)).astype(a.dtype)
                             for a, m in zip(sections, train)]
        with threadpool_limits(limits=2):
            _, stats = evaluate(q, valid, truth, training_sections, train, pos, True,
                                experiment(heldout_pairs, hidden))
        rows.append(dict(specimen=name, actual=pos, sha256=digest, fit_pixels=[int(m.sum()) for m in train],
                         heldout_pixels=[int(m.sum()) for m in withheld], **stats['split_merge']))
        save(rows, False, OUT)
        print(name, rows[-1]['selected'], flush=True)
    assert len(rows) == 5
    save(rows, True, OUT)


if __name__ == '__main__':
    run()
