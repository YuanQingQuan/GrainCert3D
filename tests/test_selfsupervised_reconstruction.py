import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_morph_energy import candidate_features, fit_conditional_logit, reconstruct_energy
from exp4_selfsupervised import slerp_pair
from exp4_icm import icm_slab
from exp4_hybrid import (axial_validation, choose_method, transposed_validation,
                         reconstruct_hybrid)


def test_candidate_features_constant_section():
    left = np.ones((5, 7), dtype=int)
    labels, features = candidate_features(left, left, 4)
    assert labels.shape == (3, 1, 5, 7)
    assert features.shape == (3, 1, 5, 7, 12)
    assert np.all(labels == 1)
    assert np.isfinite(features).all()


def test_conditional_logit_learns_candidate_ranking():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(1000, 2, 2))
    # The candidate with the smaller first feature is correct.
    y = x[:, :, 0].argmin(axis=1)
    x[:, :, 1] = 0.0
    w, mean, scale, result = fit_conditional_logit(x, y, np.ones(x.shape[:2], bool))
    scores = np.einsum("nkf,f->nk", (x - mean) / scale, w)
    assert result["success"]
    assert (scores.argmax(axis=1) == y).mean() > 0.95
    assert w[0] < 0


def test_energy_reconstruction_constant_volume():
    shape = (9, 8, 8)
    q = np.zeros((*shape, 4))
    q[..., 0] = 1
    valid = np.ones(shape, bool)
    keep = np.array([0, 4, 8])
    qr, lr, weights, diagnostics, optimization = reconstruct_energy(
        q[keep], valid[keep], keep, shape, 4)
    assert np.all(lr == 1)
    assert np.allclose(qr[..., 0], 1)
    assert diagnostics["candidate_coverage"] == 1


def test_axial_pair_validation_uses_actual_nonuniform_depths():
    keep = np.array([0, 4, 7, 12])
    q = np.zeros((4, 5, 6, 4))
    q[..., 0] = 1
    valid = np.ones(q.shape[:-1], bool)
    result = axial_validation(q, valid, keep)
    assert len(result) == 3
    assert result[0] is None and result[2] is None
    assert result[1]
    assert all(pair[0] == 0 for pair in result[1].values())


def test_transposed_validation_retracks_pseudo_volume():
    q = np.zeros((2, 5, 6, 4))
    q[..., 0] = 1
    valid = np.ones(q.shape[:-1], bool)
    result = transposed_validation(q, valid, 4)
    assert len(result) == 2
    for section in result:
        assert section
        assert all(pair[0] == 0 for pair in section.values())


def test_reconstruction_skips_observation_only_unit_gap():
    shape = (9, 4, 4)
    keep = np.array([0, 1, 5, 8])
    q = np.zeros((*shape, 4))
    q[..., 0] = 1
    valid = np.ones(shape, bool)
    qr, lr, selected, diagnostics = reconstruct_hybrid(q[keep], valid[keep], keep, shape, 4)
    assert np.all(lr == 1)
    assert np.allclose(qr[..., 0], 1)
    assert [d["gap"] for d in diagnostics] == [1, 2]


def test_terminal_gap_cannot_switch_on_transposed_only():
    combined = {"surface": (3.0, None, 1.0), "fixed_0.0": (0.0, None, 0.0)}
    assert choose_method(combined, has_axial=False) == "surface"
    assert choose_method(combined, has_axial=True) == "fixed_0.0"


def test_icm_preserves_constant_slab_and_endpoints():
    left = np.ones((5, 6), dtype=int)
    slab = icm_slab(left, left, 4, 2.0, iterations=2)
    assert slab.shape == (5, 5, 6)
    assert np.all(slab == 1)


def test_slerp_handles_cubic_symmetry_and_zero_angles():
    a = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    out = slerp_pair(a, a, 0.37)
    assert np.allclose(out, a)
    assert np.isfinite(out).all()
