from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from finite_window import correlation_envelope
from exp8_sampling_coupling import coupling


def test_masked_envelope_agrees_with_direct_line_counts():
    for line in product((0, 1, 2), repeat=5):
        labels = np.asarray(line).reshape(5, 1, 1)
        rows = correlation_envelope(labels, labels > 0, axis=0, max_lag=7)
        measured = {}
        for lag in range(1, len(line)):
            pairs = [(start, start + lag) for start in range(len(line) - lag)
                     if line[start] and line[start + lag]]
            if pairs:
                measured[lag] = (len(pairs), sum(line[a] == line[b] for a, b in pairs))
        assert {row["lag_vox"]: (row["pairs"], row["same_grain_count"])
                for row in rows} == measured


def test_hole_and_returning_grain_are_not_treated_as_endpoint_crossing():
    labels = np.array([1, 2, 1, 0, 1, 2])[:, None, None]
    by_lag = {r["lag_vox"]: r for r in correlation_envelope(labels, labels > 0, 0, 4)}
    assert by_lag[2]["same_grain_count"] == 2
    assert by_lag[2]["hole_paths"] == 1
    assert by_lag[2]["crossings"] == 2
    assert by_lag[2]["lineal_count"] == 0
    assert by_lag[2]["same_grain_return_count"] == 1
    assert by_lag[2]["same_grain_endpoint_pairs_with_hole"] == 1
    assert by_lag[4]["same_grain_count"] == 2
    assert by_lag[4]["upper_count"] == 2


def test_grain_connected_off_axis_can_leave_and_return_along_a_chord():
    labels = np.array([[[1, 2, 1], [1, 1, 1]]])
    by_lag = {r["lag_vox"]: r for r in correlation_envelope(labels, labels > 0, 2, 2)}
    assert by_lag[1]["lineal_count"] == 2
    assert by_lag[2]["lineal_count"] == 1
    assert by_lag[2]["same_grain_return_count"] == 1
    assert by_lag[2]["same_grain_count"] == 2


def test_sampling_bound_counts_reentry_separately_from_nearest_label_error():
    lab = np.array([1, 2, 1, 1, 1]).reshape(5, 1, 1)
    result = coupling(lab, lab > 0, 4)
    assert result["oracle_nearest_grain_mismatch"] == 1 / 3
    assert result["pathwise_upper"] == 2 / 3
    assert result["crossing_count_upper"] == 1
    assert json.loads(json.dumps(result))["lag_counts"]["2"]["paths_with_crossing"] == 1
