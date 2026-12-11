from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_observed import mx
from exp8_linked_resources import matched_c2, strict_faces


def test_strict_resource_score_agrees_with_existing_face_metric():
    rng = np.random.default_rng(142)
    a = rng.integers(1, 4, (8, 9, 10))
    b = rng.integers(1, 4, a.shape)
    mask = rng.random(a.shape) > .15
    hidden = np.ones(a.shape, dtype=bool)
    hidden[::4] = False
    assert strict_faces(a, b, mask, hidden) == mx.interface_face_scores(a, b, mask, hidden)["exact_f1_micro"]


def test_matched_native_lags_omit_pairs_outside_window():
    a = np.ones((8, 8, 8), dtype=int)
    ok = np.ones(a.shape, dtype=bool)
    for axis in matched_c2(a, a, ok, ok, step=4):
        assert axis == [0., 0., 0., 0., 0., None]
