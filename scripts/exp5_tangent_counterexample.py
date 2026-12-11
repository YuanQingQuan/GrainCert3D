"""Equal orthogonal sections and line tangents with different hidden interfaces."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp4_observed import mx
from exp5_scout_planes import geometry_exposure


def witness():
    m = 16
    shape = (2 * m + 1,) * 3
    z, y, x = np.indices(shape) - m
    linear = x - .5 + .2 * y - .3 * z
    coefficient = .003
    mixed = coefficient * x * y * z
    first, second = (1 + (linear + sign * mixed > 0) for sign in (1, -1))
    exposure = geometry_exposure(shape, (m,) * 3)
    np.testing.assert_array_equal(first[exposure], second[exposure])
    common = np.ones(shape, dtype=bool)
    values = {"shape": shape, "positions": (m,) * 3, "coefficient": coefficient,
              "minimum_crossing_derivative": 1 - coefficient * m**2,
              "mismatched_hidden_voxels": int(np.count_nonzero(first != second)),
              "shared_observations": int(exposure.sum()),
              "hidden_voxels": int((~exposure).sum()),
              "hidden_exact_face_f1": mx.interface_face_scores(first, second, common, ~exposure)["exact_f1_micro"]}
    return values


if __name__ == "__main__":
    result = witness()
    output = Path("results/exp5/tangent_counterexample.json")
    output.write_text(json.dumps(result, indent=2) + chr(10), encoding="utf-8")
    print(result)
