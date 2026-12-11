"""Tests for the chord-budget constraint and the r=1 identity on reconstructions."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import chord_band as cb
import chord_constraint as cc


def blocky(shape=(12, 10, 10), periods=(4, 2, 3)):
    z, y, x = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    return ((z // periods[0]) + 7 * (y // periods[1]) + 31 * (x // periods[2]) + 1).astype(np.int32)


def test_column_view_roundtrip_and_runs():
    field = blocky()
    for axis in range(3):
        view = cc.column_view(field, axis)
        assert view.shape == (field.shape[axis], field.size // field.shape[axis])
        assert np.array_equal(cc.column_from_view(view, field.shape, axis), field)
        runs = cc.axial_runs(view)
        assert np.all(runs >= 1)


def test_budget_never_increases_runs_and_freezes_observed():
    field = blocky()
    observed = np.zeros(field.shape, dtype=bool)
    observed[[0, 4, 8, 11]] = True
    budget = np.zeros(field.size // field.shape[0], dtype=np.int64)  # aggressive merge
    out = cc.enforce_budget(field, observed, 0, budget=budget)
    assert np.all(out["after"] <= out["before"])
    assert out["observed_untouched"]
    assert np.array_equal(out["labels"][observed], field[observed])


def test_budget_is_met_when_possible():
    field = blocky()
    observed = np.zeros(field.shape, dtype=bool)
    observed[[0, 4, 8, 11]] = True
    budget = cc.observed_run_budget(field, observed, 0)
    out = cc.enforce_budget(field, observed, 0)
    assert out["observed_untouched"]
    assert np.all(out["after"] <= budget)


def test_merging_cannot_create_new_labels():
    field = blocky()
    observed = np.zeros(field.shape, dtype=bool)
    observed[[0, 6]] = True
    out = cc.enforce_budget(field, observed, 1,
                            budget=np.zeros(field.size // field.shape[1], dtype=np.int64))
    assert set(np.unique(out["labels"])) <= set(np.unique(field))


def test_r1_identity_holds_for_arbitrary_labellings():
    """C2(1) = L(1)/N(1) is an identity, so it must hold for random fields too."""
    rng = np.random.default_rng(3)
    for _ in range(3):
        field = rng.integers(0, 5, size=(16, 12, 10)).astype(np.int32)
        for axis in range(3):
            runs = cb.column_runs(field, axis)
            excess = cb.convexity_excess(runs, 4, runs["run_label"])
            assert excess["c2"][0] == pytest.approx(excess["floor"][0], abs=1e-12)


def test_r1_identity_survives_budget_projection():
    """The projection changes labels only, so the r=1 identity must still hold."""
    field = blocky()
    observed = np.zeros(field.shape, dtype=bool)
    observed[[0, 4, 8, 11]] = True
    out = cc.enforce_budget(field, observed, 0,
                            budget=np.ones(field.shape[1] * field.shape[2], dtype=np.int64))
    for axis in range(3):
        runs = cb.column_runs(out["labels"], axis)
        excess = cb.convexity_excess(runs, 4, runs["run_label"])
        assert excess["c2"][0] == pytest.approx(excess["floor"][0], abs=1e-12)


def test_budget_equals_visible_distinct_labels():
    field = blocky()
    observed = np.zeros(field.shape, dtype=bool)
    observed[[0, 4, 8, 11]] = True
    budget = cc.observed_run_budget(field, observed, 0)
    view = cc.column_view(field, 0)
    seen = cc.column_view(observed, 0)
    for k in range(view.shape[1]):
        assert budget[k] == len(np.unique(view[:, k][seen[:, k]]))
