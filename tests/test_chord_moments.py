from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp5_chord_moments import SHORT, LONG, bounds, chord_kernel, exact_short_moment_witness


def test_exact_moments_have_two_different_attainable_long_range_values():
    witness = exact_short_moment_witness()
    np.testing.assert_allclose(np.asarray(witness["long_lineal"])[:, -1], [0, 1 / 3], atol=1e-12)
    values = witness["short_equal"]
    result = bounds(48, SHORT, values, values, LONG)
    assert result[1]["lower"] <= 1e-12
    assert result[1]["upper"] >= 1 / 3 - 1e-12
    for record in result:
        for sign, distribution in enumerate(record["extremal_laws"]):
            length, weight = np.asarray(distribution).T
            np.testing.assert_allclose(chord_kernel(length, SHORT) @ weight, values, atol=1e-8)
            np.testing.assert_allclose(chord_kernel(length, [record["lag"]]) @ weight,
                                       record[("lower", "upper")[sign]], atol=1e-8)
