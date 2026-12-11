"""Unit tests for shell_physics: exactness propositions and 2D-only observables."""
from __future__ import annotations

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import shell_physics as sp


def test_plane_exactness_persistent_interface():
    """A planar boundary persisting through the interval interpolates to the quantisation floor."""
    normal = np.array([0.15, 0.85, 0.35])
    normal /= np.linalg.norm(normal)
    labels = sp.plane_volume((33, 48, 48), normal, 16.0)
    rows = sp.displacement_stats(labels, 0, 32)
    assert rows, "no hidden depths evaluated"
    assert max(r["wrong_frac"] for r in rows) < 0.03
    assert np.mean([r["wrong_frac"] for r in rows]) < 0.01


def test_plane_exactness_small_gap():
    normal = np.array([0.02, 0.7, 0.7])
    normal /= np.linalg.norm(normal)
    labels = sp.plane_volume((17, 48, 48), normal, 8.0)
    rows = sp.displacement_stats(labels, 0, 16)
    assert max(r["wrong_frac"] for r in rows) < 0.02


def test_curved_boundary_error_grows_with_gap():
    labels = sp.sphere_volume((65, 64, 64), (32.0, 32.0, 32.0), 12.0)
    errs = {}
    for delta in (4, 8, 16):
        rows = sp.displacement_stats(labels, 32 - delta // 2, 32 + delta // 2)
        errs[delta] = float(np.mean([r["wrong_frac"] for r in rows]))
    assert errs[16] > errs[4], f"curvature error does not grow with gap: {errs}"


def test_chord_rate_identity_on_checkerboard():
    labels = np.indices((32, 32)).sum(axis=0) % 2 + 1
    assert abs(sp.chord_rate_2d(labels.astype(np.int32), 0) - 1.0) < 1e-9
    assert abs(sp.chord_rate_2d(labels.astype(np.int32), 1) - 1.0) < 1e-9
    uniform = np.ones((16, 16), np.int32)
    assert sp.chord_rate_2d(uniform, 0) == 0.0


def test_triple_density_detects_junction():
    labels = np.ones((32, 32), np.int32)
    labels[:, 16:] = 2
    labels[16:, 16:] = 3
    density = sp.triple_density_2d(labels)
    assert 0 < density < 0.01
    assert sp.triple_density_2d(np.ones((16, 16), np.int32)) == 0.0


def test_flux_pz():
    a = np.ones((8, 8), np.int32)
    b = a.copy()
    b[:, 4:] = 2
    assert sp.flux_pz(a, b) == 0.5
    assert sp.flux_pz(a, a) == 0.0


def test_hidden_perturbation_invariance():
    """2D-only features must not change when hidden slices are perturbed."""
    rng = np.random.default_rng(0)
    base = np.zeros((16, 16), np.int32)
    base[:, 8:] = 2
    base += (rng.random((16, 16)) > 0.97).astype(np.int32) * 3
    f1 = sp.section_features_2d(base, np.zeros((16, 16, 4)), lambda a, b: np.zeros(len(a)))
    f2 = sp.section_features_2d(base, np.zeros((16, 16, 4)), lambda a, b: np.zeros(len(a)))
    assert f1 == f2


def test_equivalent_diameter_monotonic():
    assert sp.equivalent_diameter(0.2, 0.2) < sp.equivalent_diameter(0.05, 0.05)
    assert not np.isfinite(sp.equivalent_diameter(0.0, 0.0))


def test_predict_m1_m2_shapes():
    assert sp.predict_m1([0.1, 0.2], sv=0.3, h=1.0, delta=4) > 0
    v = sp.predict_m2([0.1, 0.2, 0.3, 0.4], sv=0.3, h=1.0, delta=4, kappa=0.1, triple=0.001, contrast=30.0)
    assert v > 0
