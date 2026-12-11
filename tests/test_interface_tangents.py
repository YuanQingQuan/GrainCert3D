from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp5_interface_tangents import correct, fit_normal
from exp5_scout_planes import geometry_exposure
from exp5_trace_continuation import continue_graphs, follow_trace


def test_two_crossing_tangents_determine_the_normal():
    t = np.arange(-4., 5.)
    zero = np.zeros_like(t)
    trace_z = np.column_stack((zero, t, -.4 * t))
    trace_y = np.column_stack((t, zero, .2 * t))
    expected = np.array([-.2, .4, 1.])
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(fit_normal(np.vstack([trace_z, trace_y]), 2), expected, atol=1e-12)
    assert fit_normal(trace_z, 2) is None


def test_patch_never_replaces_measured_voxels_or_a_third_grain():
    shape = (7, 7, 7)
    exposure = geometry_exposure(shape, (3, 3, 3))
    assignment = np.ones(shape, dtype=int)
    assignment[4, 4, 5] = 3
    base = np.zeros((*shape, 4))
    base[..., 0] = 1
    patch = (np.array([3., 3., 3.5]), np.array([1, 2]), np.array([[1., 0, 0, 0], [0., 1, 0, 0]]),
             np.array([0., 0., 1.]), np.array([0., 0., 1.]), 0.)
    output, covered = correct(base, assignment, exposure, [patch], paired=True, radius=3, margin=True)
    np.testing.assert_array_equal(output[exposure], base[exposure])
    np.testing.assert_array_equal(output[assignment == 3], base[assignment == 3])
    assert not covered[4, 4, 5]
    np.testing.assert_array_equal(output[4, 4, 4], [0, 1, 0, 0])


def test_trace_following_stops_at_gap_without_jumping_to_another_interface():
    boundary = [4, 3, 2, None, 3, 4]
    track = np.ones((len(boundary), 8), dtype=int)
    for row, edge in enumerate(boundary):
        if edge is not None:
            track[row, edge + 1:] = 2
    heights = follow_trace(track, normal=0, crossing=2, row0=1, height0=3.5, grains=(1, 2))
    np.testing.assert_allclose(heights, [4.5, 3.5, 2.5, np.nan, np.nan, np.nan])


def test_trace_graph_superposes_the_two_measured_displacements_and_clamps_the_sections():
    shape = (9, 9, 9)
    anchor = np.array([4., 4., 4.5])
    z, y, x = np.indices(shape)
    exposure = geometry_exposure(shape, (4, 4, 4))
    expected_boundary = 4.5 + (z >= 6) - (y >= 6)
    valid = np.ones(shape, dtype=bool)
    assignment = np.ones(shape, dtype=int)
    base = np.zeros((*shape, 4))
    base[..., 0] = 1
    patch = (anchor, np.array([1, 2]), np.array([[1., 0, 0, 0], [0., 1, 0, 0]]),
             np.array([0., 0., 1.]), np.array([0., 0., 1.]), 0.)
    axis = np.arange(9)
    charts = [(4.5 + (axis >= 6), 4.5 - (axis >= 6))]
    pred, accepted = continue_graphs(base, assignment, exposure, [patch], [(0, 1, 2)], charts, 10)
    np.testing.assert_array_equal(pred[exposure], base[exposure])
    np.testing.assert_array_equal(pred[..., 1][accepted & valid], (x > expected_boundary)[accepted & valid])
    assert accepted[6, 3, 7]
