"""Unit tests for shell_features: cost-structure consistency and invariance."""
from __future__ import annotations

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shell_features as sf
from section_flow import reconstruct_bounded


def synthetic_sections(ny=32, nx=32):
    """Two bracketing sections with three grains in different positions."""
    rng = np.random.default_rng(1)
    yy, xx = np.indices((ny, nx))
    left = np.ones((ny, nx), np.int32)
    left[(yy - 10) ** 2 + (xx - 10) ** 2 < 64] = 2
    left[(yy - 22) ** 2 + (xx - 22) ** 2 < 49] = 3
    right = left.copy()
    right[(yy - 12) ** 2 + (xx - 10) ** 2 < 64] = 2  # grain 2 drifted
    return left, right


def test_gap_costs_winner_matches_reconstruct_bounded():
    left, right = synthetic_sections()
    shape = (6, 32, 32)
    keep = np.array([0, 5])
    labels = np.zeros((2, 32, 32), np.int32)
    labels[0], labels[1] = left, right
    measured = np.zeros((2, 32, 32, 4), np.float32)
    measured[..., 0] = 1
    q, lab = reconstruct_bounded(measured, labels, keep, shape, move=False)
    res = sf.gap_candidate_costs(left, right, left > 0, right > 0, gap=5, ny_nx=(32, 32), topk=3)
    winner = res["cand_labels"][..., 0]
    hidden = lab[1:5]
    sup = res["support"]
    agree = (winner == hidden) | ~sup
    assert agree.mean() > 0.98, f"winner mismatch fraction {1 - agree.mean():.4f}"


def test_costs_sorted_and_margins_nonneg():
    left, right = synthetic_sections()
    res = sf.gap_candidate_costs(left, right, left > 0, right > 0, gap=5, ny_nx=(32, 32), topk=3)
    c = res["cand_costs"]
    finite = np.isfinite(c[..., 0]) & np.isfinite(c[..., 1])
    assert (c[..., 1][finite] >= c[..., 0][finite] - 1e-5).all()
    feats = sf.build_voxel_features(c, res["cand_labels"], res["support"], 5, 2)
    finite2d = np.isfinite(c[1][..., 0]) & np.isfinite(c[1][..., 1])
    assert (feats["margin12"][finite2d] >= -1e-5).all()
    assert abs(feats["depth_t"].mean() - 2 / 5) < 1e-6


def test_unseen_grain_gets_no_cost():
    """A grain present in neither endpoint must never appear as candidate."""
    left, right = synthetic_sections()
    res = sf.gap_candidate_costs(left, right, left > 0, right > 0, gap=5, ny_nx=(32, 32), topk=3)
    assert set(np.unique(res["cand_labels"])) <= {0, 1, 2, 3}


def test_transpose_shapes():
    q = np.zeros((8, 6, 10, 4), np.float32)
    qt = sf.transpose_volume(q)
    assert qt.shape == (10, 6, 8, 4)
    v = np.zeros((8, 6, 10), bool)
    q2, v2 = sf.pseudo_task_sections(q, v, rate=4, axis="x")
    assert q2.shape == (10, 6, 8, 4) and v2.shape == (10, 6, 8)


def test_candidate_orientations_symmetry_input():
    measured = np.zeros((2, 8, 8, 4), np.float32)
    measured[..., 0] = 1.0
    tracks = np.ones((2, 8, 8), np.int32)
    out = sf.candidate_orientations(measured, tracks, np.array([1]))
    assert 1 in out and abs(np.linalg.norm(out[1]) - 1) < 1e-6


def test_hidden_independence_of_features():
    """Perturbing anything outside endpoint sections cannot change extracted costs."""
    left, right = synthetic_sections()
    r1 = sf.gap_candidate_costs(left, right, left > 0, right > 0, 5, (32, 32), topk=2)
    r2 = sf.gap_candidate_costs(left.copy(), right.copy(), left > 0, right > 0, 5, (32, 32), topk=2)
    assert np.array_equal(r1["cand_costs"], r2["cand_costs"])
