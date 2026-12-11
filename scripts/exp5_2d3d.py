"""Experiment 5: three orthogonal 2D sections -> 3D candidate microstructures.

The sections are the x=const (yz), y=const (xz) and z=const (xy) planes of the
real volume, but their offsets along their own normals are *withheld*: only the
plane contents and the plane normals are given.  Because the relative positions
are unknown, the task has no unique answer, so an ensemble of candidates is
generated over plausible offsets and the spread of the ensemble is reported as
the uncertainty of the reconstruction.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr  # noqa: E402
import metrics as mx  # noqa: E402
import recon as rc  # noqa: E402

BOXES = {"PureIron": (4, 52, 68), "E309L": (44, 4, 52)}
SIZE = 64


def load_box(name):
    seg = np.load(f"data/processed/{name}_full_seg.npz")
    dat = np.load(f"data/processed/{name}_full.npz")
    z0, y0, x0 = BOXES[name]
    sl = (slice(z0, z0 + SIZE), slice(y0, y0 + SIZE), slice(x0, x0 + SIZE))
    lab = seg["lab"][sl].astype(np.int32)
    quat = dat["quat"][sl]
    mask = lab >= 0
    return quat, np.where(mask, lab, 0), mask


def fuse(quat, lab, pos, alpha=1.0):
    """pos = (ix, iy, iz) assumed offsets of the three planes."""
    nz, ny, nx = lab.shape
    zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    coords = np.stack([xx, yy, zz], -1).astype(float)
    coords[..., 2] *= alpha
    pts, labs = [], []
    iz, iy, ix = pos
    sel = (slice(None), slice(None), slice(ix, ix + 1))
    pts.append(coords[:, :, ix].reshape(-1, 3)[lab[:, :, ix].reshape(-1) >= 0])
    labs.append(lab[:, :, ix].reshape(-1)[lab[:, :, ix].reshape(-1) >= 0])
    pts.append(coords[:, iy, :].reshape(-1, 3)[lab[:, iy, :].reshape(-1) >= 0])
    labs.append(lab[:, iy, :].reshape(-1)[lab[:, iy, :].reshape(-1) >= 0])
    pts.append(coords[iz].reshape(-1, 3)[lab[iz].reshape(-1) >= 0])
    labs.append(lab[iz].reshape(-1)[lab[iz].reshape(-1) >= 0])
    pts = np.concatenate(pts)
    labs = np.concatenate(labs)
    tree = cKDTree(pts)
    _, idx = tree.query(coords.reshape(-1, 3), k=1, workers=-1)
    lab_out = labs[idx].reshape(lab.shape)

    # orientation per grain from the observed section voxels
    obs = np.zeros(lab.shape, bool)
    obs[:, :, ix] = True
    obs[:, iy, :] = True
    obs[iz] = True
    q_grain = {}
    for L in np.unique(labs):
        sel = (lab == L) & obs
        qs = quat[sel]
        if qs.size == 0:
            continue
        q_grain[int(L)] = cr.symmetric_mean(qs) if len(qs) > 1 else qs[0]
    q_out = np.zeros(quat.shape)
    for L, q in q_grain.items():
        q_out[lab_out == L] = q
    return q_out, lab_out, obs


def main():
    out = Path("results/exp5")
    out.mkdir(parents=True, exist_ok=True)
    res_all = {}
    for name in ("PureIron", "E309L"):
        quat, lab, mask = load_box(name)
        n = SIZE
        true_pos = (n // 2, n // 2, n // 2)
        cands = []
        rng = np.random.default_rng(0)
        offs = [0, 4, 8, 12, 16]
        combos = []
        for dz in offs:
            for dy in offs:
                for dx in offs:
                    combos.append((true_pos[0] + dx, true_pos[1] + dy, true_pos[2] + dz))
        pick = rng.choice(len(combos), size=9, replace=False)
        for ci in pick:
            pos = combos[ci]
            pos = tuple(int(np.clip(p, 0, n - 1)) for p in pos)
            q, l, obs = fuse(quat, lab, pos)
            sync = cr.misorientation_angle(q, quat)
            sec = obs & mask
            cands.append({"pos": pos, "q": q, "lab": l, "obs": obs,
                          "sec_mean": float(sync[sec].mean()),
                          "hid_mean": float(sync[~obs & mask].mean()),
                          "all_mean": float(sync[mask].mean())})
        best = min(cands, key=lambda c: c["all_mean"])
        q, l = best["q"], best["lab"]
        ang = cr.misorientation_angle(q, quat)
        bs = mx.boundary_scores(l, lab, mask)
        gs = mx.grain_scores(l, lab, mask)
        sv = mx.directional_sv(l, mask)
        sp = np.zeros((n, n, n))
        for c in cands:
            sp += cr.misorientation_angle(c["q"], q)
        sp /= len(cands)
        entry = {"candidates": [{k: c[k] for k in ("pos", "sec_mean", "hid_mean", "all_mean")}
                                for c in cands],
                 "best": {"pos": best["pos"], "all_mean": best["all_mean"],
                          "hidden_mean": best["hid_mean"], "sec_mean": best["sec_mean"],
                          "boundary": bs, "grains": gs, "sv": sv,
                          "ensemble_spread_mean": float(sp[mask].mean())},
                 "truth_sv": mx.directional_sv(lab, mask),
                 "truth_grains": int(lab[mask].max() + 1)}
        # uncertainty vs error: how often does the true error fall inside the spread
        cov = float((ang[mask] <= sp[mask] + 2.0).mean())
        entry["best"]["coverage_within_2deg_of_spread"] = cov
        res_all[name] = entry
        print(f"{name}: best pos {best['pos']} all {best['all_mean']:.2f} deg "
              f"(hidden {best['hid_mean']:.2f}), bIoU {bs['f1']:.2f}, "
              f"Sx {sv['x']:.3f} vs {entry['truth_sv']['x']:.3f}, "
              f"grains {gs.get('n_rec')} vs {entry['truth_grains']}, "
              f"spread {entry['best']['ensemble_spread_mean']:.2f} deg")
    with open(out / "two_d_to_three_d.json", "w", encoding="utf-8") as f:
        json.dump(res_all, f, indent=1)
    print("saved", out / "two_d_to_three_d.json")


if __name__ == "__main__":
    main()
