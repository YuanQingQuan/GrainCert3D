from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp5_bounded_sections import projected_evidence, section_tracks, transported_planes
from exp5_observed import nearest_planes
from exp5_three_plane_field_of_view_reconstruction import partition


def test_two_grains_join_across_orthogonal_section_intersections():
    volume = np.zeros((8, 8, 8, 4))
    volume[..., 0] = 1
    volume[:, :, 4:] = (.9238795325, 0, 0, .3826834324)
    positions = (2, 3, 5)
    sections = [volume.take(i, axis) for axis, i in enumerate(positions)]
    masks = [np.ones(a.shape[:2], dtype=bool) for a in sections]
    tracks, _ = section_tracks(sections, masks, positions)
    assert tracks[0][0, 0] == tracks[1][0, 0]
    assert tracks[0][0, 5] == tracks[1][0, 5] == tracks[2][0, 0]
    assert tracks[0][0, 0] != tracks[0][0, 5]
    nearest = nearest_planes(sections, masks, positions)
    for cap in (False, True):
        q, valid = projected_evidence(sections, masks, positions, nearest, tracks, cap)
        assert valid.all()
        for axis, i in enumerate(positions):
            np.testing.assert_array_equal(q.take(i, axis), sections[axis])


def test_orthogonal_chords_improve_a_translating_boundary():
    z, _, x = np.ogrid[:12, :12, :12]
    grain = np.broadcast_to(x >= 3 + z // 3, (12, 12, 12))
    volume = np.where(grain[..., None], (.9238795325, 0, 0, .3826834324), (1, 0, 0, 0))
    positions = (4, 5, 9)
    sections = [volume.take(i, axis) for axis, i in enumerate(positions)]
    masks = [np.ones(q.shape[:2], dtype=bool) for q in sections]
    tracks, _ = section_tracks(sections, masks, positions)
    nearest = nearest_planes(sections, masks, positions)
    q, valid = transported_planes(sections, masks, positions, nearest, tracks)
    assert valid.all()
    assert np.count_nonzero(q[..., 0] != volume[..., 0]) < np.count_nonzero(
        nearest[0][..., 0] != volume[..., 0]
    )
    for axis, i in enumerate(positions):
        np.testing.assert_array_equal(q.take(i, axis), sections[axis])


def test_partition_preserves_first_indexed_reading_at_conflicting_intersections():
    volume = np.zeros((12, 12, 12, 4))
    volume[..., 0] = 1
    positions = (6, 6, 6)
    sections = [volume.take(i, axis) for axis, i in enumerate(positions)]
    sections[1][...] = (2**-.5, 2**-.5, 0, 0)
    masks = [np.ones(a.shape[:2], dtype=bool) for a in sections]
    masks[0][6, 5] = False

    field, _, _, audit = partition(volume, sections, masks, positions)

    np.testing.assert_array_equal(field[6, 6, 4], sections[0][6, 4])
    np.testing.assert_array_equal(field[6, 6, 5], sections[1][6, 5])
    assert audit["indexed_plane_pixels"] == sum(m.sum() for m in masks)
