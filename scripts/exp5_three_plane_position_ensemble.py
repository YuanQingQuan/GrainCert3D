"""Keep diverse tied positions as distinct volumes and score candidate disagreement."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import OUT as PROTOCOL, REGIMES, masks, perturb
from exp5_three_plane_guard_common_support import position_minimizers
from exp5_three_plane_heldout_chord_selection import candidate_partitions, validation_error, validation_pairs
from exp5_three_plane_hidden_boundary_ranking import endpoints, evaluate, save
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_unknown_position_chord_selection import OUT as PRIOR, footprint, reserve

OUT = Path('results/exp5/three_plane_position_ensemble.json')
MAX_REPRESENTATIVES = 6


def representatives(candidates, planned):
    if len(candidates) <= MAX_REPRESENTATIVES:
        return candidates
    prior_distance = np.sum((candidates - planned) ** 2, axis=1)
    center_distance = np.sum((candidates - candidates.mean(axis=0)) ** 2, axis=1)
    chosen = list(dict.fromkeys([0, int(np.argmin(prior_distance)), int(np.argmin(center_distance))]))
    nearest = np.full(len(candidates), np.inf)
    while len(chosen) < MAX_REPRESENTATIVES:
        for offset in chosen:
            nearest = np.minimum(nearest, np.sum((candidates - candidates[offset]) ** 2, axis=1))
        chosen.append(int(np.argmax(nearest)))
    return candidates[chosen]


def select_partition(heldout):
    def experiment(pred, cuts, sections, seen, positions, _truth, _common, _hidden):
        arms, _ = candidate_partitions(pred, cuts, sections, seen, positions)
        choices = []
        for i, (name, labels) in enumerate(arms.items()):
            loss, _, counts = validation_error(labels, positions, heldout)
            if loss is not None:
                choices.append((loss, i, name, counts))
        if not choices:
            return 'base', None, arms['base']
        loss, _, name, _ = min(choices)
        return name, loss, arms[name]
    return experiment


def face_disagreement(parts, chosen, truth, common, hidden):
    result = dict(scored=0, disagree=0, errors_disagree=0, errors_agree=0,
                  true_boundary_disagree=0, scored_true_boundary=0)
    for direction in range(3):
        a, b = endpoints(3, direction)
        eligible = common[a] & common[b] & (hidden[a] | hidden[b])
        true = truth[a] != truth[b]
        selected = parts[chosen][a] != parts[chosen][b]
        discrepant = np.zeros_like(eligible)
        for labels in parts:
            discrepant |= (labels[a] != labels[b]) != selected
        disagreement = discrepant & eligible
        error = (true != selected) & eligible
        result['scored'] += int(eligible.sum())
        result['disagree'] += int(disagreement.sum())
        result['errors_disagree'] += int((error & disagreement).sum())
        result['errors_agree'] += int((error & ~disagreement).sum())
        result['true_boundary_disagree'] += int((true & disagreement).sum())
        result['scored_true_boundary'] += int((true & eligible).sum())
    return result


def reconstruct(q, valid, truth, sections, read, planned, actual, prior):
    train, heldout = reserve(read, planned)
    a = [np.where(m[..., None], x, (1, 0, 0, 0)).astype(x.dtype) for x, m in zip(sections, train)]
    complete = position_minimizers(a, train, planned)
    assert len(complete) == prior['ties'] and complete[0].tolist() == prior['inferred']
    hypotheses = representatives(complete, planned)
    holdout_pairs = validation_pairs(sections, heldout)
    selector = select_partition(holdout_pairs)
    partitions, summaries = [], []
    for hypothesis in hypotheses:
        position = hypothesis.tolist()
        _, results = evaluate(q, valid, truth, a, train, position, True, selector, score_controls=False)
        name, validation, labels = results['split_merge']
        partitions.append(labels)
        summaries.append(dict(position=position, dose=name, validation=validation))
    choices = [(row['validation'], i) for i, row in enumerate(summaries) if row['validation'] is not None]
    selected = min(choices)[1] if choices else 0
    # The reference never determines the representatives, fitted candidates, or selected index.
    hidden = ~footprint(read, actual, valid.shape)
    for hypoth in hypotheses:
        hidden &= ~footprint(read, hypoth, valid.shape)
    common = valid & (truth > 0)
    for labels in partitions:
        common &= labels > 0
    for row, labels in zip(summaries, partitions, strict=True):
        row['scores'] = metrics(labels, truth, common, hidden)
        row['position_error'] = int(np.max(np.abs(np.asarray(row['position']) - actual)))
    uncertainty = face_disagreement(partitions, selected, truth, common, hidden)
    return dict(actual=actual, selected=selected, all_ties=len(complete), candidates=summaries,
                hidden_voxels=int((common & hidden).sum()), disagreement=uncertainty), partitions


def run():
    protocol, reference, previous = [json.loads(p.read_text(encoding='utf-8'))
                                    for p in (PROTOCOL, REFERENCE, PRIOR)]
    assert all(d['complete'] for d in (protocol, reference, previous))
    rows = []
    for plan, ref, prior in zip(protocol['rows'], reference['rows'], previous['rows'], strict=True):
        name = plan['specimen']
        assert name == ref['specimen'] == prior['specimen']
        if prior['ties'] < 2:
            continue
        _, arrays = load(name)
        digest = [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]
        assert digest == ref['source_sha256'] == prior['sha256']
        q, valid, truth = arrays
        planned = plan['planned']
        guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
                   for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
        trial, = [t for t in plan['runs'] if t['placement'] == 'off_nominal' and t['profile'] == 'clean']
        actual = trial['actual']
        sections, read = perturb(q, valid, REGIMES['clean'], guarded, actual, np.random.default_rng(trial['seed']))
        with threadpool_limits(limits=2):
            row, partitions = reconstruct(q, valid, truth, sections, read, planned, actual, prior)
        artifact = OUT.with_name(f'{OUT.stem}_{name}.npz')
        temp = artifact.with_suffix('.tmp.npz')
        np.savez_compressed(temp, labels=np.stack(partitions),
                            positions=np.asarray([x['position'] for x in row['candidates']]))
        temp.replace(artifact)
        rows.append(dict(specimen=name, labels_path=str(artifact), sha256=digest, **row))
        save(rows, False, OUT)
        print(name, row['selected'], flush=True)
    assert len(rows) == sum(r['ties'] >= 2 for r in previous['rows'])
    save(rows, True, OUT)


if __name__ == '__main__':
    run()
