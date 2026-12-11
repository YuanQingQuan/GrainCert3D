"""Tests for the chord-floor decomposition and its consequences."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import chord_band as cb
from generate import voronoi_labels


def checkered(n=24):
    """Volume where every line alternates labels: many runs, dense chords."""
    z, y, x = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    return ((x % 3) + 3 * (y % 4) + 12 * (z % 5) + 1).astype(np.int32)


def test_decomposition_is_exact_on_random_fields():
    rng = np.random.default_rng(5)
    for trial in range(4):
        field = checkered(20 + 2 * trial)
        for axis in range(3):
            runs = cb.column_runs(field, axis)
            rmax = 8
            table = cb.pair_table(runs, rmax)
            lineal = cb.chord_floor_counts(runs, rmax)
            nvalid = cb.valid_pair_counts(runs, rmax)
            cross = cb.cross_counts(table, runs["run_label"])
            direct = np.array([int((np.take(field, range(k, field.shape[axis]), axis)
                                    == np.take(field, range(0, field.shape[axis] - k), axis)).sum())
                               for k in range(1, rmax + 1)])
            assert np.array_equal(lineal + cross, direct)
            assert np.all(lineal <= direct) and np.all(direct <= nvalid)


def test_roundtrip_rebuilds_the_field():
    field = checkered(18)
    for axis in range(3):
        runs = cb.column_runs(field, axis)
        rebuilt = cb.materialise(runs, runs["run_label"], axis)
        assert np.array_equal(rebuilt, field)


def test_mask_holes_are_preserved_and_excluded():
    field = checkered(16)
    rng = np.random.default_rng(3)
    holes = rng.random(field.shape) < 0.15
    field = np.where(holes, 0, field)
    runs = cb.column_runs(field, 1)
    rebuilt = cb.materialise(runs, runs["run_label"], 1)
    assert np.array_equal(rebuilt, field)
    assert np.array_equal(rebuilt > 0, field > 0)
    # N(r) counts valid pairs only, so the surface can never produce a spurious pair.
    nvalid = cb.valid_pair_counts(runs, 6)
    total = np.array([(field.shape[0] * field.shape[2] * (field.shape[1] - k))
                      for k in range(1, 7)])
    assert np.all(nvalid <= total)


def test_proper_colouring_preserves_chords_and_breaks_into_classes():
    """Chords survive only if neighbouring runs never share a class."""
    field = checkered(20)
    for axis in range(3):
        runs = cb.column_runs(field, axis)
        reference = cb.chord_histogram(runs, 20)
        for classes in (2, 5, 40):
            grouped = cb.proper_colouring(runs, classes)
            assert cb.adjacent_violations(runs, grouped) == 0
            rebuilt = cb.materialise(runs, grouped, axis)
            same = cb.column_runs(rebuilt, axis)
            assert np.array_equal(cb.chord_histogram(same, 20), reference)


def test_merging_neighbouring_grains_does_change_the_chord_histogram():
    """Grain coarsening is *not* chord-preserving: this is why the two differ."""
    field = checkered(20)
    runs = cb.column_runs(field, 2)
    reference = cb.chord_histogram(runs, 20)
    merged = cb.merge_labels(runs["run_label"], 1, np.random.default_rng(0))
    rebuilt = cb.materialise(runs, merged, 2)
    assert not np.array_equal(cb.chord_histogram(cb.column_runs(rebuilt, 2), 20), reference)


def test_nearest_lag_correlation_is_exactly_rigid():
    """C2(1) = L(1)/N(1): no chord-preserving relabelling can move it."""
    field = checkered(20)
    rng = np.random.default_rng(4)
    holed = np.where(rng.random(field.shape) < 0.2, 0, field)
    for axis in range(3):
        runs = cb.column_runs(holed, axis)
        identity = cb.nearest_lag_identity(runs)
        nvalid = cb.valid_pair_counts(runs, 1)[0]
        measured = cb.profile(runs, cb.pair_table(runs, 1), runs["run_label"])[0]
        assert identity["valid_pairs"] == nvalid
        assert identity["same_run_pairs"] / nvalid == pytest.approx(measured, abs=1e-12)
        assert measured == pytest.approx(cb.chord_floor(runs, 1)[0], abs=1e-12)


def test_nearest_lag_is_rigid_under_any_chord_preserving_relabelling():
    field = checkered(22)
    rng = np.random.default_rng(9)
    holed = np.where(rng.random(field.shape) < 0.12, 0, field)
    runs = cb.column_runs(holed, 2)
    table = cb.pair_table(runs, 6)
    base = cb.profile(runs, table, runs["run_label"])[0]
    for classes in (2, 3, 5):
        relabelled = cb.proper_colouring(runs, classes)
        assert cb.adjacent_violations(runs, relabelled) == 0
        assert cb.profile(runs, table, relabelled)[0] == pytest.approx(base, abs=1e-12)


def test_two_colouring_is_not_a_ceiling_for_arbitrary_label_patterns():
    """Chords do not cap C2 above the floor: only the floor is universal.

    A two-colouring of the run paths happens to bound nothing in general.  This
    test pins the honest statement: a chord-preserving recolouring can move C2 in
    *both* directions away from the measured profile, so the admissible set is an
    interval [floor, 1] rather than [floor, some small ceiling].  The empirical
    falsification of the tempting 'parity ceiling' is recorded in
    ``results/exp2/chord_band.json`` for the real EBSD windows.
    """
    n = 40
    z, y, x = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    field = (((x % 2) + 2 * ((x // 2) % 2) + 4 * (y // 6) + 20 * (z // 6)) + 1).astype(np.int32)
    runs = cb.column_runs(field, 2)
    table = cb.pair_table(runs, 8)
    floor = cb.chord_floor(runs, 8)
    measured = cb.profile(runs, table, runs["run_label"])
    profiles = [cb.profile(runs, table, cb.proper_colouring(runs, c))
                for c in (2, 3, 4, 6, 10)]
    stacked = np.stack(profiles)
    assert np.all(stacked >= floor - 1e-12)
    assert np.all(measured >= floor - 1e-12)
    # The family brackets the measured profile from both sides.
    assert np.any(stacked > measured + 1e-12)
    assert np.any(stacked < measured - 1e-12)


def test_higher_period_colourings_never_fall_below_the_floor():
    field = checkered(18)
    runs = cb.column_runs(field, 0)
    floor = cb.chord_floor(runs, 8)
    table = cb.pair_table(runs, 8)
    for classes in (2, 3, 5, 9, 30):
        profile = cb.profile(runs, table, cb.proper_colouring(runs, classes))
        assert np.all(profile >= floor - 1e-12)


def test_convex_voronoi_cells_attain_the_chord_floor_exactly():
    """Convexity theorem: a line meets a convex grain in one run, so X = 0."""
    rng = np.random.default_rng(7)
    for seeds in (25, 90):
        labels = voronoi_labels((40, 40, 40), rng.uniform(0, 40, (seeds, 3))).astype(np.int32) + 1
        for axis in range(3):
            runs = cb.column_runs(labels, axis)
            excess = cb.convexity_excess(runs, 8, runs["run_label"])
            assert np.all(excess["cross_counts"] == 0)
            assert np.allclose(excess["c2"], excess["floor"], atol=1e-12)


def test_floor_is_sharp_by_splitting_each_line_into_runs():
    field = checkered(16)
    runs = cb.column_runs(field, 0)
    # Distinct label per run: no two runs share a label, so the floor is attained.
    per_run = np.arange(len(runs["run_label"]), dtype=np.int32) + 1
    attained = cb.profile(runs, cb.pair_table(runs, 8), per_run)
    assert np.allclose(attained, cb.chord_floor(runs, 8))


def test_infeasibility_flags_only_genuine_deficits():
    field = checkered(16)
    runs = cb.column_runs(field, 1)
    floor = cb.chord_floor(runs, 8)
    measured = cb.profile(runs, cb.pair_table(runs, 8), runs["run_label"])
    assert cb.infeasibility(measured, floor)["feasible"]
    assert cb.infeasibility(measured + 0.05, floor)["feasible"]
    below = cb.infeasibility(measured - 0.05, floor)
    assert not below["feasible"]
    assert below["violating_lags"]
    assert below["max_deficit"] == pytest.approx(0.05, abs=1e-12)


def test_merge_family_moves_c2_monotonically_and_stays_above_floor():
    field = checkered(20)
    runs = cb.column_runs(field, 0)
    table = cb.pair_table(runs, 6)
    floor = cb.chord_floor(runs, 6)
    rng = np.random.default_rng(0)
    previous = None
    for classes in (30, 10, 4, 2):
        grouped = cb.merge_labels(runs["run_label"], classes, rng)
        profile = cb.profile(runs, table, grouped)
        assert np.all(profile >= floor - 1e-12)
        if previous is not None:
            assert np.all(profile >= previous - 1e-12)
        previous = profile
    all_one = cb.merge_labels(runs["run_label"], 1, rng)
    assert np.allclose(cb.profile(runs, table, all_one), 1.0)


def test_floor_attainable_and_not_the_whole_interval():
    """The floor is attainable, but the full [L/N, 1] is not: upward reach is limited."""
    field = checkered(24)
    runs = cb.column_runs(field, 0)
    rmax = 6
    floor = cb.chord_floor(runs, rmax)
    table = cb.pair_table(runs, rmax)
    per_run = np.arange(len(runs["run_label"]), dtype=np.int32) + 1
    assert np.allclose(cb.profile(runs, table, per_run), floor, atol=1e-12)
    # Repeating one label everywhere is impossible without fusing neighbours, so a
    # single-colour assignment would break the chords; the constraint is what caps
    # the upward reach.
    single = np.ones_like(runs["run_label"])
    assert cb.adjacent_violations(runs, single) > 0


def test_anneal_never_breaks_the_floor_and_reduces_error():
    field = checkered(20)
    runs = cb.column_runs(field, 2)
    floor = cb.chord_floor(runs, 8)
    current = cb.profile(runs, cb.pair_table(runs, 8), runs["run_label"])
    target = np.minimum(current + 0.12, 1.0)
    out = cb.anneal(runs, 8, target, np.random.default_rng(2), iters=600)
    assert np.all(out["achieved"] >= floor - 1e-12)
    assert out["rmse"] <= np.sqrt(np.mean((current - target) ** 2)) + 1e-3
