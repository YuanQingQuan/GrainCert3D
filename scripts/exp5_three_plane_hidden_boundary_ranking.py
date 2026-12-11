"""Test whether sparse observed traces rank the hidden interfaces missed by transport."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from exp5_chord_exchange import long_range_scores
from exp5_section_reach import off_axis_errors
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import OUT as PROTOCOL, REGIMES, cr, masks, perturb
from exp8_linked_resources import strict_faces

OUT = Path('results/exp5/three_plane_hidden_boundary_ranking.json')
LIFT_OUT = Path('results/exp5/three_plane_hidden_boundary_partition.json')
FRACTIONS = (.01, .05, .10)
SEED = 813727


def endpoints(ndim, axis):
    return tuple(tuple(slice(side, -1 if side == 0 else None) if i == axis else slice(None)
                       for i in range(ndim)) for side in (0, 1))


def distance_on_edge_volume(mask, normal_axis, normal_pos, shape):
    if not mask.any():
        return np.full(shape, np.inf, dtype=np.float32)
    in_plane = distance_transform_edt(~mask).astype(np.float32)
    offset = np.arange(shape[normal_axis], dtype=np.float32) - normal_pos
    axis_shape = tuple(-1 if i == normal_axis else 1 for i in range(3))
    return np.hypot(np.expand_dims(in_plane, normal_axis), offset.reshape(axis_shape))


def split_with_faces(pred, cuts):
    ids = np.arange(pred.size, dtype=np.int32).reshape(pred.shape)
    start, end = [], []
    for direction, cut in enumerate(cuts):
        a, b = endpoints(3, direction)
        keep = (pred[a] > 0) & (pred[a] == pred[b]) & ~cut
        start.append(ids[a][keep])
        end.append(ids[b][keep])
    rows, cols = np.concatenate(start), np.concatenate(end)
    graph = coo_matrix((np.ones(rows.size, dtype=np.uint8), (rows, cols)),
                       shape=(pred.size, pred.size)).tocsr()
    _, labels = connected_components(graph, directed=False)
    return np.where(pred > 0, labels.reshape(pred.shape) + 1, 0)


def evaluate(q, valid, truth, sections, seen, positions, lift, partition_experiment=None,
             *, score_controls=True, sym_quats=None, extra_cut_fractions=()):
    _, pred, measured, _ = partition(q, sections, seen, positions, sym_quats=sym_quats)
    common = valid & (truth > 0) & (pred > 0)
    hidden = ~measured
    rng = np.random.default_rng(SEED)
    result = []
    cuts = {tag: [] for tag in ('closest_read_pair', 'trace_vs_interior')}
    extra_cuts = {f: [] for f in extra_cut_fractions}
    if extra_cuts and (not lift or score_controls or partition_experiment is None
                       or any(not 0 < fraction <= max(FRACTIONS) for fraction in extra_cuts)):
        raise ValueError('Extra cut fractions require a partition experiment and must lie within the ranked budget')
    for direction in range(3):
        a, b = endpoints(3, direction)
        eligible = (pred[a] > 0) & (hidden[a] | hidden[b]) & (pred[a] == pred[b])
        # Build the ranking and dose on prediction support alone. Reference coverage is scoring-only.
        scored = (common[a] & common[b])[eligible]
        missed = ((truth[a] != truth[b])[eligible]) & scored
        pair_distance, positive_distance, contrast, counts = [], [], [], []
        for normal in range(3):
            if normal == direction:
                continue
            p, r = endpoints(2, direction - (direction > normal))
            read = seen[normal][p] & seen[normal][r]
            boundary = read.copy()
            boundary[read] = cr.misorientation_angle(sections[normal][p][read], sections[normal][r][read], sym_quats=sym_quats) >= 5.
            interior = read & ~boundary
            counts.append([int(boundary.sum()), int(interior.sum())])
            good = distance_on_edge_volume(boundary, normal, positions[normal], eligible.shape)[eligible]
            bad = distance_on_edge_volume(interior, normal, positions[normal], eligible.shape)[eligible]
            pair_distance.append(np.minimum(good, bad))
            positive_distance.append(good)
            balance = np.divide(bad - good, 1. + bad + good,
                                out=np.full_like(good, -1.), where=np.isfinite(good) & np.isfinite(bad))
            contrast.append(np.where(np.isfinite(good) & ~np.isfinite(bad), 1., balance))
        n = missed.size
        tie = rng.random(n, dtype=np.float32)
        scores = dict(closest_read_pair=-np.minimum(*pair_distance),
                      closest_trace=-np.minimum(*positive_distance),
                      two_trace_support=-np.maximum(*positive_distance),
                      trace_vs_interior=np.maximum(*contrast),
                      two_trace_vs_interior=np.minimum(*contrast))
        budgets = [max(1, round(n * fraction)) for fraction in FRACTIONS]
        arms, evaluated = {}, {}
        for k, score in scores.items():
            order = np.lexsort((tie, -score))[:max(budgets)]
            cumulative = np.cumsum(missed[order], dtype=np.int64)
            indexed = np.cumsum(scored[order], dtype=np.int64)
            arms[k] = [int(cumulative[size-1]) for size in budgets]
            evaluated[k] = [int(indexed[size-1]) for size in budgets]
            if lift and k in cuts:
                selected = np.flatnonzero(eligible)[order[:budgets[1]]]
                cut = np.zeros_like(eligible)
                cut.ravel()[selected] = True
                cuts[k].append(cut)
                if k == 'trace_vs_interior' and extra_cuts:
                    addresses = np.flatnonzero(eligible)[order]
                    for f, collection in extra_cuts.items():
                        mask = np.zeros_like(eligible)
                        mask.ravel()[addresses[:max(1, round(n * f))]] = True
                        collection.append(mask)
        result.append(dict(direction='zyx'[direction], eligible=int(n), scored=int(scored.sum()),
                           missed=int(missed.sum()), budget=budgets, observed_edge_counts=counts,
                           hits=arms, evaluated=evaluated,
                           random_expected_hits=[float(n_sel * missed.mean()) for n_sel in budgets]))
    if not lift:
        return result, None
    if not score_controls:
        if partition_experiment is None:
            raise ValueError('A partition experiment is required when skipping controls')
        extra = {'cut_variants': extra_cuts} if extra_cuts else {}
        return result, {'split_merge': partition_experiment(pred, cuts['trace_vs_interior'], sections,
                                                            seen, positions, truth, common, hidden, **extra)}
    retained = {}
    scores = {}
    for name, proposed in {'no_cut': [np.zeros_like(x) for x in cuts['closest_read_pair']], **cuts}.items():
        labels = split_with_faces(pred, proposed)
        added, kept = 0, 0
        for direction, cut in enumerate(proposed):
            a, b = endpoints(3, direction)
            new = (pred[a] == pred[b]) & (labels[a] != labels[b])
            assert not np.any(new & ~cut)
            added += int(new.sum())
            kept += int((new & common[a] & common[b] & (truth[a] != truth[b])).sum())
        retained[name] = dict(added=added, true=kept)
        scores[name] = dict(strict_face_f1=strict_faces(labels, truth, common, hidden),
                            axial_c2_rmse=long_range_scores(labels, truth, common, hidden),
                            off_axis_c2_rmse=off_axis_errors(labels, truth, common, hidden))
    summary = dict(retained=retained, scores=scores)
    if partition_experiment is not None:
        summary['split_merge'] = partition_experiment(pred, cuts['trace_vs_interior'], sections,
                                                      seen, positions, truth, common, hidden)
    return result, summary


def save(rows, complete, out):
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(complete=complete, fractions=FRACTIONS, rows=rows),
                              indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(out)


def main(partition_experiment=None, output=None):
    lift = partition_experiment is not None or '--partition' in sys.argv[1:]
    out = output if output is not None else (LIFT_OUT if lift else OUT)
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
        guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
                   for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
        trial, = [t for t in plan['runs'] if t['placement'] == 'off_nominal' and t['profile'] == 'clean']
        pos = trial['actual']
        sections, seen = perturb(q, valid, REGIMES['clean'], guarded, pos, np.random.default_rng(trial['seed']))
        with threadpool_limits(limits=2):
            result, partition_result = evaluate(q, valid, truth, sections, seen, pos, lift,
                                                 partition_experiment)
        rows.append(dict(specimen=name, actual=pos, sha256=digest, axes=result, partition=partition_result))
        save(rows, False, out)
        print(name, flush=True)
    assert len(rows) == 5
    save(rows, True, out)


if __name__ == '__main__':
    main()
