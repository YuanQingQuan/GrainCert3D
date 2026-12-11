"""Replay frozen unknown-position selection in paired, nonoverlapping half volumes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import REGIMES, masks, perturb
from exp5_three_plane_hidden_boundary_ranking import save
from exp5_three_plane_unknown_position_chord_selection import reconstruct

OUT = Path('results/exp5/three_plane_disjoint_window_transfer.json')
OFFSETS = ((5, -7, 4), (-5, 7, -4))
SEED = 364521


def paired_regions(shape):
    axis = int(np.argmax(shape))
    mid = shape[axis] // 2
    boxes = []
    for bounds in ((0, mid), (mid, shape[axis])):
        boxes.append(tuple(bounds if i == axis else (0, n) for i, n in enumerate(shape)))
    return boxes


def replay_window(q, valid, truth, offset, seed):
    planned = [n // 2 for n in valid.shape]
    actual = [p + shift for p, shift in zip(planned, offset)]
    guarded = [guard(mask, tuple(p for j,p in enumerate(planned) if j != i))[0]
               for i, mask in enumerate(masks(valid.shape, 'grid', planned))]
    sections, read = perturb(q, valid, REGIMES['clean'], guarded, actual, np.random.default_rng(seed))
    with threadpool_limits(limits=2):
        result = reconstruct(q, valid, truth, sections, read, planned, actual)
    return dict(planned=planned, offset=offset, seed=seed, **result)


def run():
    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    assert reference['complete']
    random = np.random.default_rng(SEED)
    rows = []
    for ref in reference['rows']:
        name = ref['specimen']
        origin, parent = load(name)
        digest = [hashlib.sha256(x.tobytes()).hexdigest() for x in parent]
        assert digest == ref['source_sha256']
        shape = parent[1].shape
        for box, offset in zip(paired_regions(shape), OFFSETS, strict=True):
            roi = tuple(slice(a,b) for a,b in box)
            q, valid, truth = [a[roi].copy() for a in parent]
            seed = int(random.integers(0, 2**32-1))
            result = replay_window(q, valid, truth, offset, seed)
            parent_box = [[a + o, b + o] for (a,b), o in zip(box, origin)]
            rows.append(dict(specimen=name, parent_sha256=digest, box_zyx=parent_box, **result))
            save(rows, False, OUT)
            print(name, offset, result['max_position_error'], result['inferred_geometry']['selected'], flush=True)
    assert len(rows) == 2 * len(reference['rows'])
    save(rows, True, OUT)


if __name__ == '__main__':
    run()
