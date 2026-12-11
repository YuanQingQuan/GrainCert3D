from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp5_bounded_sections import transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_independent_indexing import observed_planes, register
from exp5_indexing_repair import repair_section
from exp5_observed import nearest_planes
from exp7_face_agreement import match_by_direction_and_depth
from exp7_al1050_labdct import from_rodrigues
from exp7_native_indexing_repair import (audit_hidden_phase, frozen_track_fill, prepared_variants,
                                         strict_face_f1_with_abstentions)
from exp7_phase_volume_swap import budgeted_swaps
from exp8_crossed_budget import cross_id_map, evenly_spaced
from advected import interpolate_tracks
from face_projection import project_faces
from section_trajectory import interpolate_shape, trajectory_labels


def test_shape_interpolation_is_bounded_and_reduces_to_linear_for_equal_secants():
    a, b = np.array([0., -1., 4.]), np.array([4., 3., 0.])
    for t in (0., .25, .5, .75, 1.):
        exact = (1 - t) * a + t * b
        np.testing.assert_allclose(interpolate_shape(a, b, 2 * a - b, 2 * b - a, (4, 4, 4), t), exact)
        changed = interpolate_shape(a, b, -b, 2 * a + b, (4, 4, 4), t)
        assert np.all((np.minimum(a, b) <= changed) & (changed <= np.maximum(a, b)))


def test_trajectory_copy_reproduces_baseline_and_clamps_all_visible_sections():
    label = np.ones((4, 8, 9), dtype=np.int32)
    for i, left in enumerate((1, 2, 4, 5)):
        label[i, :, left:left + 2] = 2
    label[:, :2, :2] = 0
    keep = np.array([0, 4, 8, 11])
    shape = (12, 8, 9)
    candidates = trajectory_labels(label, keep, shape)
    baseline, _ = interpolate_tracks(label, keep, shape, transport=True, chords=False)
    np.testing.assert_array_equal(candidates["linear"], baseline)
    for value in candidates.values():
        np.testing.assert_array_equal(value[keep], label)


def test_cross_sampling_uses_no_more_raw_voxels_and_matches_reciprocal_track_ids():
    assert evenly_spaced(64, 12)[[0, -1]].tolist() == [0, 63]
    assert (12 + 6) * 64**2 - 12 * 6 * 64 <= 17 * 64**2
    z = np.array([1, 1, 2, 2])
    x = np.array([2, 2, 1, 1])
    means = np.broadcast_to([1., 0., 0., 0.], (3, 4))
    np.testing.assert_array_equal(cross_id_map(z, x, z, x, means, means)[x], z)


def test_grain_faces_are_matched_at_each_direction_and_depth():
    proposed = np.array([True, True, True, True, False, True, True])
    agreed = np.array([True, False, False, True, False, True, False])
    angles = np.array([2., 9., 8., 3., 12., 4., 100.])
    depths = np.array([1, 1, 2, 2, 2, 2, 1])
    axes = np.array([0, 0, 0, 0, 0, 1, 1])
    selected = match_by_direction_and_depth(proposed, agreed, angles, depths, axes)
    np.testing.assert_array_equal(np.flatnonzero(selected), [1, 2, 5])


def test_face_projection_reduces_disagreement_without_changing_measured_sites():
    proposal = np.array([[[1, 1, 2], [2, 2, 2], [1, 1, 2]],
                         [[1, 1, 2], [1, 2, 1], [1, 2, 1]],
                         [[1, 1, 2], [1, 1, 1], [2, 2, 2]]])
    measured = np.zeros(proposal.shape[1:], dtype=bool)
    measured[0] = True
    majority, projection = project_faces(proposal, measured)

    def disagreement(labels):
        edges = [np.count_nonzero((np.diff(labels, axis=a) != 0) != (np.diff(proposal, axis=a + 1) != 0))
                 for a in range(labels.ndim)]
        return np.count_nonzero(proposal != labels) + sum(edges)

    assert disagreement(projection) < disagreement(majority)
    np.testing.assert_array_equal(projection[measured], proposal[0, measured])
    assert (proposal == projection).any(axis=0).all()


def test_directional_transport_uses_scaled_plane_ownership_without_matched_chords():
    masks = [np.ones((5, 5), dtype=bool) for _ in range(3)]
    sections = [np.broadcast_to(q, (5, 5, 4)) for q in np.eye(4)[:3]]
    tracks = [np.zeros((5, 5), dtype=np.int32) for _ in range(3)]
    offsets = (2, 2, 2)
    scale = (5., 4., 1.)
    unscaled, _ = nearest_planes(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets, axis_scale=scale)
    transported, _ = transported_planes(sections, masks, offsets, nearest, tracks, scale)
    assert not np.array_equal(unscaled[1, 1, 0], nearest[0][1, 1, 0])
    np.testing.assert_array_equal(transported, nearest[0])


def test_shared_lattice_registration_keeps_missing_pairs_and_reports_ambiguity():
    shape = (5, 6, 7)
    pos = (1, 4, 3)
    rng = np.random.default_rng(49)
    q = rng.normal(size=(*shape, 4))
    mask = rng.random(shape) > .4
    sections = [q.take(p, i) for i, p in enumerate(pos)]
    masks = [mask.take(p, i) for i, p in enumerate(pos)]
    estimated, stats = shared_lattice_offsets(sections, masks)
    assert estimated == pos
    assert stats["contradictions"] == 0 and stats["compatible_offsets"] == 1
    _, stats = shared_lattice_offsets([np.ones_like(s) for s in sections], [np.ones_like(m) for m in masks])
    assert stats["tied_best_offsets"] == np.prod(shape)


def test_intersection_evidence_recovers_noisy_sections_and_reports_empty_overlap():
    rng = np.random.default_rng(323)
    q = rng.normal(size=(13, 14, 15, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    positions = (6, 7, 8)
    sections, masks = observed_planes(q, np.ones(q.shape[:-1], dtype=bool), positions, "strong", 324)
    result = register(sections, masks)["evidence"]
    assert result["offset"] == positions
    assert result["overlap"] < sum(q.shape[:-1])
    masks = [np.zeros_like(mask) for mask in masks]
    empty = register(sections, masks)["evidence"]
    assert empty["score"] == empty["overlap"] == empty["gap_to_distant"] == 0


def test_section_repair_fills_interior_holes_and_leaves_ambiguous_boundary_unindexed():
    q = np.zeros((7, 9, 4))
    q[..., 0] = 1.
    q[:, 5:, 0] = np.cos(np.deg2rad(12.5))
    q[:, 5:, 1] = np.sin(np.deg2rad(12.5))
    mask = np.ones(q.shape[:2], dtype=bool)
    mask[3, [2, 4]] = False
    variants = repair_section(q, mask)
    filled, new_mask = variants["smooth_fill"]
    assert new_mask[3, 2] and not new_mask[3, 4]
    np.testing.assert_allclose(filled[3, 2], q[3, 2])
    np.testing.assert_allclose(filled[mask], q[mask])


def test_native_repair_requires_visible_support_on_both_sides_and_respects_other_phase():
    q = np.broadcast_to([1., 0., 0., 0.], (4, 5, 7, 4)).copy()
    mask = np.ones(q.shape[:-1], dtype=bool)
    mask[1, 2, [1, 3, 5]] = False
    mask[2, 2, 5] = False
    eligible = np.ones_like(mask)
    eligible[1, 2, 3] = False
    variants, rejected = prepared_variants(q, mask, eligible)
    assert rejected == 1
    assert variants["fill"][1][1, 2, [1, 3, 5]].tolist() == [True, False, True]
    assert variants["bracketed_fill"][1][1, 2, [1, 3, 5]].tolist() == [True, False, False]


def test_hidden_phase_audit_counts_false_alpha_claims_and_separates_unknown_phase():
    raw = np.zeros((3, 1, 3), dtype=int)
    raw[1, 0, 1] = 1
    filled = np.ones_like(raw)
    result = audit_hidden_phase({"raw": (None, raw), "fill": (None, filled)}, [1], np.array([[[1, 2, 0]]]))
    assert result["raw"]["wrongly_claimed_alpha"] == 0
    assert result["fill"]["wrongly_claimed_alpha"] == 1
    assert result["fill"]["added_claims_by_phase"] == [1, 1, 0]


def test_frozen_tracks_extend_only_a_single_original_grain():
    labels = np.ones((1, 5, 7), dtype=np.int32)
    labels[..., 5:] = 2
    labels[0, 2, [2, 4]] = 0
    recovered = frozen_track_fill(labels, labels == 0)
    assert recovered[0, 2, 2] == 1
    assert recovered[0, 2, 4] == 0
    np.testing.assert_array_equal(recovered[labels > 0], labels[labels > 0])


def test_grain_face_abstention_counts_a_missed_measured_boundary():
    reference = np.array([1, 2, 2, 3])
    prediction = np.array([0, 2, 2, 3])
    valid = np.ones_like(reference, dtype=bool)
    assert strict_face_f1_with_abstentions(prediction, reference, valid, valid) == 2 / 3


def test_phase_swaps_keep_slice_mass_and_refuse_overlapping_cost_intervals():
    raw = np.array([[[1, 1, 0, 0]], [[1, 1, 0, 0]]])
    expanded = np.array([[[1, 1, 2, 3]], [[1, 1, 2, 3]]])
    lower = np.array([[[-1., 2., -2., -1.]], [[-1., 2., -2., -1.]]])
    upper = np.array([[[0., 3., 1., 2.]], [[0., 3., 1., 2.]]])
    result, added = budgeted_swaps(raw, expanded, lower, upper, np.array([0]))
    np.testing.assert_array_equal(result, [[[1, 1, 0, 0]], [[1, 0, 2, 0]]])
    assert int(added.sum()) == 1


def test_labdct_rodrigues_uses_the_publishers_active_rotation():
    from scipy.spatial.transform import Rotation

    vectors = np.array([[0., 0., 0.], [0.2, 0.3, -0.1]])
    norm = np.linalg.norm(vectors, axis=-1)
    rotation_vectors = vectors[1:] / norm[1:, None] * (2 * np.arctan(norm[1:]))[:, None]
    expected = Rotation.from_rotvec(rotation_vectors).as_quat(scalar_first=True)
    actual = from_rodrigues(vectors)
    np.testing.assert_array_equal(actual[0], [1., 0., 0., 0.])
    np.testing.assert_allclose(actual[1:], expected)
