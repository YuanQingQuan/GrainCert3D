from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_observed import cr
from exp5_anchor_acquisition import crossing_disks, select_positions
from exp5_intersection_estimator import anova, line_bands, predictors
from exp5_intersection_reconstruction import score_upper, targets_from_planes
from exp5_scout_planes import geometry_exposure, scout_positions


def test_intersection_recovers_additive_field_at_every_location():
    field = np.array([2., 4., 0.])[:, None] + np.array([1., 3., 5., 9.])[None, :]
    mean, adjustment = predictors(field, field)
    np.testing.assert_allclose(mean + adjustment, field.mean())
    main_variance, interaction_variance = anova(field)
    np.testing.assert_allclose(np.var(mean), main_variance)
    np.testing.assert_allclose(interaction_variance, 0., atol=1e-12)


def test_scout_maximizes_hit_area_without_changing_budget():
    field = np.array([[1, 1, 2, 2, 0, 3],
                      [1, 1, 2, 2, 0, 3],
                      [4, 4, 5, 5, 0, 3],
                      [4, 4, 5, 5, 0, 3],
                      [4, 4, 5, 5, 0, 3],
                      [6, 6, 7, 7, 0, 3]])
    positions, fractions = scout_positions(field, 2)
    brute = []
    for y in range(1, 5):
        for x in range(1, 5):
            ids = np.union1d(field[y], field[:, x])
            brute.append(np.count_nonzero((field > 0) & np.isin(field, ids)) / np.count_nonzero(field))
    assert fractions["scout_cover"] == max(brute)
    assert len({geometry_exposure((8, 6, 6), pos).sum() for pos in positions.values()}) == 1


def test_anchor_scout_requires_two_indexed_flanks_and_matches_attempted_budget():
    scout = np.ones((16, 16), dtype=int)
    scout[8, 7] = 3
    assert not crossing_disks(scout, 0, 3).any()
    scout[5, 8:] = 2
    disks = crossing_disks(scout, 0, 3)
    assert disks[5, 5, 8]
    assert not disks[5, 5, 0]
    regions, utility = select_positions(scout, 7)
    assert utility["anchor"] >= utility["center"]
    assert len({geometry_exposure((16, 16, 16), p).sum() for p in regions.values()}) == 1


def test_robust_difference_is_the_worst_over_the_box():
    center = np.array([.65, .05, .8])
    radius = np.array([.11, .25, .28])
    baseline = np.array([.2, .3, .4])
    candidate = np.array([.5, .2, .4])
    corners = product(*zip(np.clip(center - radius, 0, 1), np.clip(center + radius, 0, 1)))
    brute = max(np.linalg.norm(candidate - p)**2 - np.linalg.norm(baseline - p)**2 for p in corners)
    np.testing.assert_allclose(score_upper(candidate, baseline, center, radius), brute)


def test_three_plane_targets_match_the_population_estimator_at_the_same_positions():
    shape = (28, 29, 30)
    z, y, x = np.indices(shape)
    field = 1 + (z + 2 * y + x >= 37) + (z + 2 * y + x >= 72)
    quaternions = cr.euler_to_quat(np.array([0., 18., 37.]), np.zeros(3), np.zeros(3))[field - 1]
    positions = (9, 14, 23)
    sections = [quaternions.take(pos, axis) for axis, pos in enumerate(positions)]
    masks = [np.ones(s.shape[:2], dtype=bool) for s in sections]
    target = targets_from_planes(sections, masks, positions, .2)
    for axis in range(3):
        first, second = [d for d in range(3) if d != axis]
        lines = line_bands(field, axis)
        base, delta = predictors(lines, lines)
        pair = positions[first], positions[second]
        np.testing.assert_allclose(target["plane_mean"][axis], base[pair])
        np.testing.assert_allclose(target["intersection"][axis], base[pair] + .2 * delta[pair])
