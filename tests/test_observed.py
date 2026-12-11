from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_observed import cr, reconstruct, track_orientations
from exp5_observed import consensus_planes, nearest_planes


def test_reconstruction_preserves_measured_orientation_and_indexing():
    shape = (5, 6, 6)
    keep = np.array([0, 4])
    measured = np.zeros((2, *shape[1:], 4))
    measured[..., 0] = 1
    measured[:, :, 3:, 0] = np.sqrt(3) / 2
    measured[:, :, 3:, 3] = .5
    valid = np.ones(measured.shape[:-1], dtype=bool)
    valid[0, 0, 0] = False
    valid[1, -1, -1] = False
    outputs = reconstruct(measured, valid, keep, shape)
    for quat, labels in outputs.values():
        np.testing.assert_array_equal(labels[keep] > 0, valid)
        np.testing.assert_allclose(quat[keep][valid], measured[valid], atol=1e-12)
        assert np.all(np.isfinite(quat[labels > 0]))


def test_grouped_track_means_match_direct_selection():
    quaternion = cr.random_quaternions(18, np.random.default_rng(10)).reshape(2, 3, 3, 4)
    labels = np.arange(18).reshape(2, 3, 3) % 5 * 2
    grouped = track_orientations(quaternion, labels)
    for label in np.unique(labels[labels > 0]):
        np.testing.assert_array_equal(grouped[label], cr.symmetric_mean(quaternion[labels == label]))


def test_plane_consensus_changes_hidden_voxels_and_clamps_observations():
    q1 = np.array([1., 0., 0., 0.])
    q2 = np.array([np.sqrt(3) / 2, .5, 0., 0.])
    sections = [np.broadcast_to(q, (7, 7, 4)) for q in (q1, q2, q2)]
    masks = [np.ones((7, 7), dtype=bool)] * 3
    positions = (0, 0, 0)
    nearest = nearest_planes(sections, masks, positions)
    result, valid = consensus_planes(sections, masks, positions, nearest)
    assert valid.all()
    np.testing.assert_array_equal(nearest[0][2, 3, 3], q1)
    np.testing.assert_array_equal(result[2, 3, 3], q2)
    for axis in range(3):
        np.testing.assert_array_equal(result.take(0, axis), nearest[0].take(0, axis))
