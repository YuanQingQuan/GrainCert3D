"""Quantify same-grain islands when the 3D reference is cut into observed planes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp7_frozen_4x_grain_geometry import archives, components


OUTPUT = Path("results/exp4/frozen_4x_section_islands.json")


def summarize(ref, mask):
    plane = np.where(mask, ref, 0)
    pieces = components(plane, connectivity=1)
    use = plane > 0
    if not use.any():
        return 0, 0, 0
    sizes = np.bincount(pieces[use])
    labels = np.zeros(len(sizes), dtype=plane.dtype)
    labels[pieces[use]] = plane[use]
    largest = np.zeros(int(plane.max()) + 1, dtype=sizes.dtype)
    np.maximum.at(largest, labels, sizes)
    # Exact 2D boundaries and one connected prediction per visible identity
    # cannot assign the reference identity to both disjoint islands.
    return int(use.sum()), int(use.sum() - largest.sum()), int(pieces.max() - np.count_nonzero(largest))


def main():
    rows = []
    for specimen, _, old, (_, valid, ref), _ in archives():
        values = np.array([summarize(ref[z], valid[z]) for z in old["keep"]])
        keys = ("observed_voxels", "island_identity_error", "extra_same_id_islands")
        rows.append({"specimen": specimen, "origin_zyx": old["origin_zyx"],
                     **dict(zip(keys, map(int, values.sum(axis=0))))})
    assert len(rows) == 51
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    tmp.replace(OUTPUT)


if __name__ == "__main__":
    main()
