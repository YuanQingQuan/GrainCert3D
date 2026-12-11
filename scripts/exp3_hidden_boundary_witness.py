"""Construct two hidden grain partitions with the same all-lag covariogram."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, signal


def faces(labels):
    return np.concatenate([np.diff(labels, axis=axis).ravel() != 0 for axis in range(3)])


def covariogram(labels):
    counts = np.zeros(tuple(2 * n - 1 for n in labels.shape), dtype=np.int64)
    max_rounding_error = 0.
    for label in np.unique(labels):
        value = (labels == label).astype(float)
        corr = signal.correlate(value, value, mode="full", method="fft")
        rounded = np.rint(corr)
        max_rounding_error = max(max_rounding_error, float(np.abs(corr - rounded).max()))
        counts += rounded.astype(np.int64)
    if max_rounding_error >= 1.e-6:
        raise ArithmeticError("Covariogram did not round reliably to integer pair counts")
    return counts, max_rounding_error


def f1(reference, selected):
    return 2 * np.count_nonzero(reference & selected) / (reference.sum() + selected.sum())


def run():
    side = 41
    first = np.zeros((side,) * 3, dtype=np.int8)
    first[21:24, 6:12, 5:11] = 1
    second = first[::-1, ::-1, ::-1]
    parallel = np.arange(0, side, 4)
    crossed = (20, 15, 25)
    np.testing.assert_array_equal(first[parallel], second[parallel])
    for axis, k in enumerate(crossed):
        np.testing.assert_array_equal(first.take(k, axis=axis), second.take(k, axis=axis))
    for field, label in itertools.product((first, second), (0, 1)):
        assert ndimage.label(field == label)[1] == 1
    a, ea = covariogram(first)
    b, eb = covariogram(second)
    np.testing.assert_array_equal(a, b)
    fa, fb = faces(first), faces(second)
    assert fa.sum() == fb.sum() and not (fa & fb).any()
    union = fa | fb
    equal_count = np.zeros_like(fa)
    for field in (fa, fb):
        selected = np.flatnonzero(field)[:int(fa.sum()) // 2]
        equal_count[selected] = True
    return {"synthetic": True, "shape": list(first.shape), "parallel_sections_z": parallel.tolist(),
            "crossed_sections_zyx": list(crossed), "grain_volumes": np.bincount(first.ravel()).tolist(),
            "identical_integer_vector_lags": int(a.size), "fft_integer_rounding_max": max(ea, eb),
            "true_faces_per_partition": int(fa.sum()), "common_faces": int((fa & fb).sum()),
            "sharp_worst_case_f1_with_true_face_count": min(f1(fa, equal_count), f1(fb, equal_count)),
            "sharp_worst_case_f1_for_unrestricted_face_sets": min(f1(fa, union), f1(fb, union))}


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "results" / "exp3" / "hidden_boundary_witness.json"
    path.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
