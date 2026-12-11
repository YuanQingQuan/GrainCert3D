"""Audit how much a same-grain function can change with fixed grain shapes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects

from exp3_equal_volume_swaps import pair_endpoints, read_window
from exp4_observed import BOXES
from exp5_stereology import CENTRAL


LAGS = (1, 2, 4, 8, 16, 24)


def shape_overlap(occupied, axis, lag):
    """Unnormalized covariogram of a single finite grain without wrapping."""
    along = np.moveaxis(occupied, axis, 0)
    return int((along[:-lag] & along[lag:]).sum())


def shape_totals(lab, shifts):
    """Sum independently translated grain covariograms, not a volume tiling."""
    totals = np.zeros((3, len(LAGS)), dtype=np.int64)
    for label, box in enumerate(find_objects(lab), start=1):
        if box is None:
            continue
        shape = lab[box] == label
        # Put each grain into its own ambient block with room for translation.
        # No assumptions about whether these independently translated blocks tile.
        before = np.asarray(shifts[label])
        after = 3 - before
        embedded = np.pad(shape, list(zip(before, after)))
        for axis in range(3):
            for i, lag in enumerate(LAGS):
                totals[axis, i] += shape_overlap(embedded, axis, lag)
    return totals


def volume_preserving_exchange(lab, rng):
    """A synthetic stress test of the deformation bound, not a physical model."""
    flat = lab.ravel()
    valid = np.flatnonzero(flat > 0)
    locations = rng.choice(valid, size=min(2048, len(valid) // 2), replace=False)
    half = len(locations) // 2
    a, b = locations[:half], locations[half:2 * half]
    out = flat.copy()
    out[a], out[b] = flat[b], flat[a]
    assert np.array_equal(np.bincount(out), np.bincount(flat))
    return out.reshape(lab.shape)


def audit(lab, seed):
    rng = np.random.default_rng(seed)
    direct, denominators = [], []
    altered = volume_preserving_exchange(lab, rng)
    symmetry_difference = 2 * int((lab != altered).sum())
    rows = {}
    for axis, name in enumerate("zyx"):
        original_counts, pair_counts, differences = [], [], []
        for lag in LAGS:
            a, b = pair_endpoints(lab, axis, lag)
            c, d = pair_endpoints(altered, axis, lag)
            original = int((a == b).sum())
            assert len(a) == len(c)
            change = abs(int((c == d).sum()) - original)
            assert change <= symmetry_difference
            differences.append(change)
            original_counts.append(original)
            pair_counts.append(len(a))
        direct.append(original_counts)
        denominators.append(pair_counts)
        rows[name] = {"pair_counts": pair_counts, "original_same_grain_counts": original_counts,
                      "stress_absolute_changes": differences}
    origins = rng.integers(0, 4, (int(lab.max()) + 1, 3))
    reconstructed = shape_totals(lab, origins)
    if not np.array_equal(reconstructed, direct):
        raise AssertionError("Translated grain autocorrelations disagree with voxel pair counts")
    return {"shape_zyx": list(lab.shape), "seed": seed, "lags_vox": list(LAGS), "axes": rows,
            "independent_grain_translation_identity_matches": len(LAGS) * 3,
            "stress_volume_preserving_not_material_validated": True,
            "sum_of_grain_symmetric_differences": symmetry_difference}


def main():
    out = Path("results/exp2/shape_covariogram.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = {}
    for i, material in enumerate((*BOXES, *CENTRAL)):
        _, lab, _ = read_window(material)
        runs[material] = audit(lab, 986281 + i)
        print(material, runs[material]["sum_of_grain_symmetric_differences"], flush=True)
    out.write_text(json.dumps(runs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
