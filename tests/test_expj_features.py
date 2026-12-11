"""expJ label-free pair features and the tolerance-aware boundary error (expG_core)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import expG_core as core
import crystal as cr

MISO = cr.misorientation_angle


def _rot30():
    a = np.deg2rad(30.0) / 2
    return np.array([np.cos(a), np.sin(a), 0.0, 0.0])


def _volume(q_special: dict[tuple[int, int, int], np.ndarray]):
    """8x8x8 volume, identity orientations except at the listed (z, y, x)."""
    q = np.zeros((8, 8, 8, 4), np.float32)
    q[..., 0] = 1.0
    for (z, y, x), quat in q_special.items():
        q[z, y, x] = quat
    return q, np.ones((8, 8, 8), bool)


def test_boundary_tolerance_error_accepts_a_matching_boundary_within_one_voxel():
    # pair (u, v) = ((4, 3, 3), (4, 4, 3)) along +y, predicted misorientation 30 deg about x
    mr = np.array([30.0], np.float32)
    args = dict(zu=np.array([4]), yu=np.array([3]), xu=np.array([3]), ax=np.array([0]))
    q, v = _volume({(4, 4, 3): _rot30()})                 # the pair itself is the true boundary
    assert not core.boundary_tolerance_error(m_recon=mr, qw=q, vw=v, miso_fn=MISO, **args).any()
    q, v = _volume({(4, 5, 3): _rot30()})                 # the true boundary is one voxel further: (4,4,3)-(4,5,3)
    assert not core.boundary_tolerance_error(m_recon=mr, qw=q, vw=v, miso_fn=MISO, **args).any()
    q, v = _volume({})                                    # no boundary anywhere near: a false boundary inside a grain
    assert core.boundary_tolerance_error(m_recon=mr, qw=q, vw=v, miso_fn=MISO, **args).all()
    q, v = _volume({(4, 6, 3): _rot30()})                 # nearest true boundary two voxels away
    assert core.boundary_tolerance_error(m_recon=mr, qw=q, vw=v, miso_fn=MISO, **args).all()
    q, v = _volume({(4, 5, 3): _rot30()})
    v[4, 5, 3] = False                                    # the only support is an invalid (unmeasured) voxel
    assert core.boundary_tolerance_error(m_recon=mr, qw=q, vw=v, miso_fn=MISO, **args).all()


def test_adjacency_counts_are_symmetric_and_per_section():
    tracks = np.array([[[1, 1, 2], [1, 3, 2], [0, 3, 3]], [[1, 2, 2], [1, 1, 2], [1, 1, 1]]], np.int32)
    total, per = core.adjacency_counts(tracks)
    assert per[0][(1, 2)] == 1 and per[0][(1, 3)] == 2 and per[0][(2, 3)] == 2 and per[1][(1, 2)] == 4
    assert total[(1, 2)] == 5 and total[(1, 3)] == 2 and total[(2, 3)] == 2 and (1, 1) not in total
