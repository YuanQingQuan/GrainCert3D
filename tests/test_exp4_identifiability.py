from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_identifiability import ambiguity_example, audit, cr


def test_identical_observations_allow_a_large_hidden_disagreement():
    result = ambiguity_example()
    assert result["swapped_voxels"] == 18032
    assert result["orientation_histogram_counts"][1:] == [9016, 9016]
    np.testing.assert_allclose(result["minimax_hidden_mean_angle_lower_deg"], 13.39844, atol=1e-5)


def test_certificate_matches_a_boundary_moving_one_pixel_per_layer():
    z, _, x = np.ogrid[:9, :16, :20]
    ref = np.broadcast_to(1 + (x >= 4 + z), (9, 16, 20))
    table = cr.euler_to_quat(np.array([0., 25.]), np.zeros(2), np.zeros(2))
    q = table[ref - 1]
    measured = np.ones_like(ref, dtype=bool)
    result = audit(q, measured, ref, np.array([0, 4, 8]))
    at_unit_speed = result["certificates"][1]
    assert 0 < at_unit_speed["accepted"] < result["eligible"]
    assert at_unit_speed["conflicts"] == 0
    assert at_unit_speed["same_grain"] == 1
