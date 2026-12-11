from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp5_observed import nearest_planes
from section_reach import axial_survival, directional_chord_scales, reach_projection, relative_chord_scales, section_reach


def test_section_taper_increases_from_boundary_toward_grain_interior():
    labels = np.zeros((7, 7), dtype=int)
    labels[1:-1, 1:-1] = 1
    labels[0, 0] = 3
    radius, taper = section_reach(labels)
    np.testing.assert_allclose(radius[labels == 1], np.sqrt(25 / np.pi))
    assert 0 < taper[0, 0] <= radius[0, 0]
    assert 0 < taper[1, 2] < taper[2, 2] < taper[3, 3] <= radius[3, 3]
    assert np.all(taper[labels == 0] == 0)


def test_reach_keeps_observed_planes_and_changes_only_available_projections():
    masks = [np.ones((5, 5), dtype=bool) for _ in range(3)]
    sections = [np.broadcast_to(v, (5, 5, 4)).copy() for v in np.eye(4)[:3]]
    offsets = (2, 2, 2)
    nearest = nearest_planes(sections, masks, offsets)
    reach = [np.full((5, 5), v) for v in (1., 2., 8.)]
    prediction, valid = reach_projection(sections, masks, offsets, nearest, reach)
    np.testing.assert_array_equal(valid, nearest[1])
    for axis in range(3):
        np.testing.assert_array_equal(prediction.take(2, axis), nearest[0].take(2, axis))
    assert np.array_equal(prediction[0, 0, 0], sections[2][0, 0])
    np.testing.assert_allclose(directional_chord_scales([m.astype(int) for m in masks]), np.ones(3))


def test_lineal_survival_normalizes_by_occupied_starts_and_excludes_returns():
    section = np.tile(np.array([1, 1, 0, 1, 1])[:, None], (1, 5))
    curves = axial_survival([section, section, section], (5, 5, 5))
    np.testing.assert_allclose(curves[0], [1, .5, 0, 0, 0])
    np.testing.assert_allclose(curves[2], [1, .8, .6, .4, .2])


def test_relative_axes_cancel_plane_specific_chord_scale():
    # In the three orientations the rectangular grain shapes have proportions
    # (4, 8), (1, 4), and (2, 4). Differing absolute scales cancel in ratios.
    sections = [np.ones((4, 8), dtype=int), np.ones((1, 4), dtype=int), np.ones((2, 4), dtype=int)]
    reach, agrees, cycle = relative_chord_scales(sections)
    assert agrees
    np.testing.assert_allclose(cycle, 0, atol=1e-12)
    np.testing.assert_allclose(reach[2] / reach[0], 8.)
