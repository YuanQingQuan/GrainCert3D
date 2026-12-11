"""Experiment 8: scale and resource behaviour of the reconstruction.

Two different kinds of scaling are kept apart:
  * fixed field of view, finer sampling  -> 32^3 and 64^3 of the same 64^3 box
  * fixed voxel size, larger field       -> 128x128x64 cut from the same volume
Runtime and peak resident memory are recorded for each case.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr  # noqa: E402
import metrics as mx  # noqa: E402
import recon as rc  # noqa: E402

try:
    import psutil
    PROC = psutil.Process()
except Exception:  # pragma: no cover
    PROC = None

BOX = (4, 52, 68)


def peak_mb():
    return PROC.memory_info().rss / 2 ** 20 if PROC is not None else float("nan")


def run_case(quat, lab, mask, k=4):
    keep = rc.known_slices(quat.shape[0], k)
    t0 = time.time()
    m0 = peak_mb()
    lab_s = rc.morph_labels_sdf(lab, keep)
    q = rc.orient_by_grain(quat, lab, lab_s, keep)
    dt = time.time() - t0
    ang = cr.misorientation_angle(q, quat)[mask]
    bs = mx.boundary_scores(lab_s, lab, mask)
    gs = mx.grain_scores(lab_s, lab, mask)
    br = mx.boundary_voxels(lab_s, mask)
    bt = mx.boundary_voxels(lab, mask)
    iou = float((br & bt).sum() / max(1, (br | bt).sum()))
    return {"seconds": dt, "rss_mb": peak_mb(), "rss_delta_mb": peak_mb() - m0,
            "ori_mean": float(ang.mean()), "bF1_tol1": bs["f1"], "bIoU": iou,
            "ks_big": gs.get("ks_big", float("nan")),
            "sv_x": mx.directional_sv(lab_s, mask)["x"],
            "sv_x_true": mx.directional_sv(lab, mask)["x"],
            "n_grains": int(gs.get("n_rec", 0)), "shape": list(quat.shape)}


def main():
    out = Path("results/exp8")
    out.mkdir(parents=True, exist_ok=True)
    seg = np.load("data/processed/PureIron_full_seg.npz")
    dat = np.load("data/processed/PureIron_full.npz")
    res = {}
    z0, y0, x0 = BOX
    big = (slice(z0, z0 + 64), slice(y0, y0 + 128), slice(x0, x0 + 128))
    lab_b = seg["lab"][big].astype(np.int32)
    quat_b = dat["quat"][big]
    mask_b = lab_b >= 0
    lab_b = np.where(mask_b, lab_b, 0)
    print("128x128x64 grains", int(lab_b[mask_b].max() + 1))
    res["128x128x64"] = run_case(quat_b, lab_b, mask_b)
    print("128x128x64:", {k: (round(v, 3) if isinstance(v, float) else v)
                          for k, v in res["128x128x64"].items()})

    sl = (slice(z0, z0 + 64), slice(y0, y0 + 64), slice(x0, x0 + 64))
    lab64 = seg["lab"][sl].astype(np.int32)
    q64 = dat["quat"][sl]
    m64 = lab64 >= 0
    lab64 = np.where(m64, lab64, 0)
    res["64"] = run_case(q64, lab64, m64)
    print("64:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["64"].items()})

    # fixed field of view at half resolution: average 2x2x2 blocks, keep labels by mode
    def block2(a):
        s = a.shape
        a = a[: s[0] // 2 * 2, : s[1] // 2 * 2, : s[2] // 2 * 2]
        return a.reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).transpose(0, 2, 4, 1, 3, 5)

    blk = block2(lab64)
    lab32 = np.zeros(blk.shape[:3], np.int32)
    for i in range(2):
        for j in range(2):
            for k2 in range(2):
                lab32 = np.where(blk[..., i, j, k2] >= 0, blk[..., i, j, k2], lab32)
    m32 = lab32 >= 0
    s64 = q64.shape
    qb = q64[: s64[0] // 2 * 2, : s64[1] // 2 * 2, : s64[2] // 2 * 2].reshape(
        s64[0] // 2, 2, s64[1] // 2, 2, s64[2] // 2, 2, 4).mean(axis=(1, 3, 5))
    q32 = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
    res["32"] = run_case(q32, lab32, m32)
    print("32:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["32"].items()})
    with open(out / "scale_resources.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("saved", out / "scale_resources.json")


if __name__ == "__main__":
    main()
