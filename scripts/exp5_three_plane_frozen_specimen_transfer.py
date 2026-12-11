"""Replay the frozen three-plane pipeline on four other experimental specimens."""
from __future__ import annotations

import hashlib
from pathlib import Path

from exp4_observed import load_reference
from exp5_section_reach import sample
from exp5_three_plane_disjoint_window_transfer import OFFSETS, SEED, replay_window
from exp5_three_plane_hidden_boundary_ranking import save

OUT = Path('results/exp5/three_plane_frozen_specimen_transfer.json')
SPECS = (
    ('PureIron', 'BCC', (12, 66, 65)),
    ('SmallIN100', 'FCC', (0, 8, 8)),
    ('AA6014_IA_interior', 'FCC', (0, 0, 160)),
    ('AA6014_NoIA', 'FCC', (0, 0, 160)),
)
SIDE = 64


def load_center(name, origin):
    if name == 'SmallIN100':
        window = tuple(slice(o, o + SIDE) for o in origin)
        return tuple(a[window].copy() for a in load_reference(name))
    return sample(name, origin, SIDE)


def run():
    rows = []
    for i, (name, symmetry, origin) in enumerate(SPECS):
        arrays = load_center(name, origin)
        assert arrays[1].shape == (SIDE,) * 3 and arrays[1].any()
        sha256 = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        result = replay_window(*arrays, OFFSETS[i % 2], SEED + i)
        rows.append(dict(specimen=name, symmetry=symmetry, origin_zyx=origin, shape=arrays[1].shape,
                         reference_indexed_fraction=float(arrays[1].mean()), sha256=sha256, **result))
        save(rows, False, OUT)
        print(name, result['max_position_error'], result['inferred_geometry']['selected'], flush=True)
    assert len(rows) == len(SPECS)
    save(rows, True, OUT)


if __name__ == '__main__':
    run()
