"""Test symmetry-aware angular denoising with fixed sample support and fixed reconstruction dose."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_fixed_directional_dose_replay import NOISE_OUT, score_frozen
from exp5_three_plane_frozen_specimen_transfer import load_center
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, cr, masks, perturb
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_cubic_orientation_filter.json')
ANGLE_LIMIT = 5.
NEIGHBORS = ((0, 1), (0, -1), (1, 0), (-1, 0), (0, 2), (0, -2), (2, 0), (-2, 0))


def align_variant(center, neighbor):
    variants = cr.quat_mul(neighbor[:, None, :], cr.CUBIC_SYM_QUATS[None, :, :])
    dots = (center[:, None, :] * variants).sum(axis=-1)
    choice = np.abs(dots).argmax(axis=1)
    index = np.arange(len(choice))
    aligned = variants[index, choice] * np.where(dots[index, choice] < 0, -1., 1.)[:, None]
    diff = cr.quat_mul(cr.quat_conj(center), aligned)
    angle = np.degrees(2. * np.arctan2(np.linalg.norm(diff[:, 1:], axis=1), np.abs(diff[:, 0])))
    return aligned, angle


def filter_section(section, seen):
    """Use only in-plane acquired neighbors and never fill missing data."""
    accum = section.astype(np.float64).copy()
    for delta in NEIGHBORS:
        a = tuple(slice(max(0,-d), min(n,n-d)) for d,n in zip(delta,seen.shape))
        b = tuple(slice(max(0,d), min(n,n+d)) for d,n in zip(delta,seen.shape))
        support = seen[a] & seen[b]
        center, neighbor = section[a][support], section[b][support]
        aligned, angles = align_variant(center, neighbor)
        keep = angles <= ANGLE_LIMIT
        weight = np.where(keep, np.exp(-.5 * (angles / ANGLE_LIMIT) ** 2) / sum(map(abs,delta)), 0.)
        accum[a][support] += aligned * weight[:, None]
    out = section.copy()
    out[seen] = accum[seen] / np.linalg.norm(accum[seen], axis=1, keepdims=True)
    return out


def read_error(sections, train, q, actual):
    error = [cr.misorientation_angle(s[m], q.take(p, axis=i)[m]) for i,(s,m,p) in enumerate(zip(sections,train,actual))]
    flips, total = 0, 0
    for axis,(section, mask, pos) in enumerate(zip(sections,train,actual)):
        ref = q.take(pos, axis=axis)
        for d in (0,1):
            a,b = ((slice(None,-1),slice(None)),(slice(1,None),slice(None))) if d==0 else ((slice(None),slice(None,-1)),(slice(None),slice(1,None)))
            m = mask[a] & mask[b]
            pred = cr.misorientation_angle(section[a][m], section[b][m]) >= ANGLE_LIMIT
            truth = cr.misorientation_angle(ref[a][m], ref[b][m]) >= ANGLE_LIMIT
            flips += int((pred!=truth).sum())
            total += len(truth)
    return dict(mean_angle=float(np.concatenate(error).mean()), threshold_disagreements=flips, indexed_edges=total)


def replay(q, valid, truth, row):
    planned = [n // 2 for n in valid.shape]
    actual = row['actual']
    guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
               for i,mask in enumerate(masks(valid.shape, 'grid', planned))]
    noisy, read = perturb(q, valid, REGIMES[row['profile']], guarded, actual, np.random.default_rng(row['seed']))
    train, heldout = reserve(read, planned)
    assert not np.any(footprint(train, actual, valid.shape) & footprint(heldout, actual, valid.shape))
    raw = [np.where(m[..., None], s, (1,0,0,0)).astype(s.dtype) for s,m in zip(noisy,train)]
    smooth = [filter_section(s,m) for s,m in zip(raw,train)]
    fitted, tied = fit_positions(raw, train, planned)
    filtered, filtered_ties = fit_positions(smooth, train, planned)
    assert fitted == row['estimated'] and tied == row['inferred_ties']
    raw_pos = planned if fitted is None else fitted
    smooth_pos = planned if filtered is None else filtered
    scored = ~(footprint(read, actual, valid.shape) | footprint(read, raw_pos, valid.shape)
               | footprint(read, smooth_pos, valid.shape))
    configurations = (('raw', raw_pos, raw), ('filter_reads_only', raw_pos, smooth),
                      ('filter_then_register', smooth_pos, smooth))
    results, cache = {}, {}
    with threadpool_limits(limits=2):
        for label, pos, sections in configurations:
            key = (tuple(pos), sections is raw)
            if key not in cache:
                prediction_hidden = ~footprint(read, pos, valid.shape)
                _, outcome = evaluate(q, valid, truth, sections, train, pos, True,
                                      score_frozen(scored, prediction_hidden), score_controls=False)
                cache[key] = outcome['split_merge']
            results[label] = cache[key]
    assert len({v['scored_hidden'] for v in results.values()}) == 1
    return dict(raw_position=raw_pos, filtered_position=smooth_pos, filtered_ties=filtered_ties,
                prefilter_read_error=read_error(raw,train,q,actual),
                postfilter_read_error=read_error(smooth,train,q,actual), arms=results)


def run():
    prior = json.loads(NOISE_OUT.read_text(encoding='utf-8'))
    assert prior['complete']
    rows = []
    for row in prior['rows']:
        if row['profile'] != 'strong':
            continue
        name = row['specimen']
        arrays = load_center(name, row['origin_zyx'])
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == row['sha256']
        result = replay(*arrays, row)
        rows.append({k:row[k] for k in ('specimen','cohort','origin_zyx','offset','sha256','seed','actual')} | result)
        save(rows, False, OUT)
        print(name, row['origin_zyx'], result['raw_position'], result['filtered_position'], flush=True)
    assert len(rows) == 8
    save(rows, True, OUT)


if __name__ == '__main__':
    run()
