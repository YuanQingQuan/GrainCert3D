"""Audit how much measured grain identity lies outside the three-section seed support."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_rooted_partition import SPECIMENS, topology
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import paired_slices


OUTPUT = Path("results/exp5/rooted_support_audit.json")


def audit_reference(valid, truth, positions):
    support = valid & (truth > 0)
    seeds = support & geometry_exposure(valid.shape, positions)
    hidden = support & ~seeds
    measured_grains = np.unique(truth[seeds])
    visible_id = np.isin(truth, measured_grains)
    grid = np.arange(valid.size, dtype=np.int32).reshape(valid.shape)
    edges = []
    for axis in range(3):
        a, b = paired_slices(axis)
        live = support[a] & support[b]
        edges.append((grid[a][live], grid[b][live]))
    left, right = (np.concatenate(values) for values in zip(*edges))
    rooted, counts = topology(support, seeds, truth, left, right)
    unseen = hidden & ~visible_id
    disconnected = hidden & visible_id & ~rooted
    assert not (unseen & rooted).any()
    return {"positions": positions, "hidden_voxels": int(hidden.sum()),
            "unseen_grain_voxels": int(unseen.sum()),
            "observed_grain_id_but_disconnected_voxels": int(disconnected.sum()),
            "visible_grains": int(measured_grains.size), "true_topology": counts}


def main():
    result = {}
    for name, _, (_, valid, truth) in cases():
        if name not in SPECIMENS:
            continue
        rows = result.setdefault(name, [])
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(valid.shape))
            rows.append(audit_reference(valid, truth, positions))
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
