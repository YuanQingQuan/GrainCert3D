"""Score candidate intersections on equal intended support inside the guard."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_grid_guarded_registration import guard, GUARD_RADIUS, OUT as PREVIOUS
from exp5_three_plane_grid_noisy_registration import cr, masks, perturb, REGIMES, OUT as SOURCE
from exp5_three_plane_field_of_view_transfer import load

OUT = Path('results/exp5/three_plane_guard_common_support.json')


def line_loss(a, b, ma, mb, *, sym_quats=None):
    joint = ma[:, None, :] & mb[None, :, :]
    i, j, k = np.nonzero(joint)
    n = joint.sum(axis=-1)
    angles = cr.misorientation_angle(a[i, k], b[j, k], sym_quats=sym_quats)
    total = np.bincount(i * len(b) + j, np.minimum(angles, 12.) ** 2, minlength=n.size).reshape(n.shape)
    return np.divide(total, n, out=np.full(n.shape, np.inf), where=n >= 5).T


def position_minimizers(sections, seen, planned, *, sym_quats=None):
    window = tuple(slice(p - GUARD_RADIUS, p + GUARD_RADIUS + 1) for p in planned)
    subsets = [tuple(s for j, s in enumerate(window) if j != i) for i in range(3)]
    z, y, x = [a[s] for a, s in zip(sections, subsets)]
    mz, my, mx = [a[s] for a, s in zip(seen, subsets)]
    lp = line_loss(z, y, mz, my, sym_quats=sym_quats)
    lq = line_loss(z.transpose(1, 0, 2), x, mz.T, mx, sym_quats=sym_quats)
    lr = line_loss(y.transpose(1, 0, 2), x.transpose(1, 0, 2), my.T, mx.T, sym_quats=sym_quats)
    loss = lp[:, :, None] + lq[:, None, :] + lr[None, :, :]
    if not np.isfinite(loss).any():
        return np.empty((0, 3), dtype=int)
    best = np.flatnonzero(np.isclose(loss, loss.min(), rtol=0., atol=1e-9))
    indices = np.column_stack(np.unravel_index(best, loss.shape))
    return indices + np.asarray(planned) - GUARD_RADIUS


def fit_positions(sections, seen, planned, *, sym_quats=None):
    candidates = position_minimizers(sections, seen, planned, sym_quats=sym_quats)
    return (candidates[0].tolist() if len(candidates) else None), len(candidates)


def evaluate(sections, seen, planned, actual):
    estimate, ties = fit_positions(sections, seen, planned)
    return dict(estimated=estimate, unique_exact=ties == 1 and estimate == actual,
                max_error=max(abs(x - y) for x, y in zip(estimate, actual)) if estimate is not None else None,
                ties=ties)


def main():
    archive = json.loads(SOURCE.read_text(encoding='utf-8'))
    prior = json.loads(PREVIOUS.read_text(encoding='utf-8'))
    assert archive['complete']
    rows = []
    for row, earlier in zip(archive['rows'], prior['rows'], strict=True):
        specimen, planned = row['specimen'], row['planned']
        assert specimen == earlier['specimen']
        _, (q, valid, _) = load(specimen)
        plain = masks(valid.shape, 'grid', planned)
        padded = [guard(a, tuple(p for j, p in enumerate(planned) if j != i))[0] for i, a in enumerate(plain)]
        runs = []
        for trial, prev in zip(row['runs'], earlier['runs'], strict=True):
            pos, profile, seed = (trial[k] for k in ('actual', 'profile', 'seed'))
            assert seed == prev['seed']
            out = {k: trial[k] for k in ('placement', 'profile', 'seed', 'actual')}
            with threadpool_limits(limits=2):
                for label, layout in (('grid', plain), ('guarded', padded)):
                    a, m = perturb(q, valid, REGIMES[profile], layout, pos, np.random.default_rng(seed))
                    out[label] = evaluate(a, m, planned, pos)
            runs.append(out)
        rows.append(dict(specimen=specimen, runs=runs))
    tmp = OUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(complete=True, rows=rows), indent=2), encoding='utf-8')
    tmp.replace(OUT)


if __name__ == '__main__':
    main()
