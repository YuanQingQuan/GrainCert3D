"""Experiment 4: sparse-slice reconstruction of real 3D orientation fields.

Methods share no tuned parameter: everything is fixed a priori, and the hidden
slices are only used for scoring.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr  # noqa: E402
import metrics as mx  # noqa: E402
import recon as rc  # noqa: E402

BOXES = {"PureIron": (4, 52, 68), "E309L": (44, 4, 52)}
SIZE = 64


def load_box(name: str):
    seg = np.load(f"data/processed/{name}_full_seg.npz")
    dat = np.load(f"data/processed/{name}_full.npz")
    z0, y0, x0 = BOXES[name]
    sl = (slice(z0, z0 + SIZE), slice(y0, y0 + SIZE), slice(x0, x0 + SIZE))
    lab = seg["lab"][sl].astype(np.int32)
    quat = dat["quat"][sl]
    euler = dat["euler"][sl]
    mask = lab >= 0
    lab = np.where(mask, lab, 0)
    return quat, lab, mask, euler


def build(quat, lab, mask, euler, keep, names):
    recs = {}
    nn_lab, nn_src = rc.nn_labels(lab, keep)
    if "nn" in names:
        recs["nn"] = (quat[nn_src].copy(), nn_lab, mask.copy())
    if "euler" in names:
        recs["euler"] = rc.euler_interp(quat, lab, mask, keep, euler)
    if "slerp" in names:
        recs["slerp"] = rc.slerp(quat, lab, mask, keep)
    if "morph" in names:
        lab_m = rc.morph_labels(lab, keep)
        recs["morph"] = (rc.orient_by_grain(quat, lab, lab_m, keep), lab_m, mask.copy())
    if "nn_grain" in names:
        recs["nn_grain"] = (rc.orient_by_grain(quat, lab, nn_lab, keep), nn_lab, mask.copy())
    if "morph_sdf" in names:
        lab_s = rc.morph_labels_sdf(lab, keep)
        recs["morph_sdf"] = (rc.orient_by_grain(quat, lab, lab_s, keep), lab_s, mask.copy())
    if "morph_noaug" in names:
        lab_m = rc.morph_labels(lab, keep)
        recs["morph_noaug"] = (rc.orient_by_grain(quat, lab, lab_m, keep, hybrid=False),
                               lab_m, mask.copy())
    if "grow" in names:
        lab_g, _, _ = rc.grow_labels(lab, keep, alpha=1.0)
        recs["grow"] = (rc.orient_by_grain(quat, lab, lab_g, keep), lab_g, mask.copy())
    if "morph_merge" in names:
        lab_m = rc.merge_small(rc.morph_labels(lab, keep), 8)
        recs["morph_merge"] = (rc.orient_by_grain(quat, lab, lab_m, keep), lab_m, mask.copy())
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material", default="PureIron")
    ap.add_argument("--rates", default="2,4,8")
    args = ap.parse_args()
    out_dir = Path("results/exp4")
    out_dir.mkdir(parents=True, exist_ok=True)

    quat, lab, mask, euler = load_box(args.material)
    nz = quat.shape[0]
    bt = mx.boundary_voxels(lab, mask)
    truth = {"n_grains": int(lab[mask].max() + 1),
             "deq_mean": float(mx.grain_sizes(lab, mask).mean()),
             "sv": mx.directional_sv(lab, mask)}
    print(f"{args.material}: box {quat.shape}, grains {truth['n_grains']}, "
          f"deq {truth['deq_mean']:.1f}, Sx {truth['sv']['x']:.4f}")

    names = ["nn", "nn_grain", "euler", "slerp", "morph", "morph_sdf", "morph_noaug",
             "grow", "morph_merge"]
    path = out_dir / f"recon_{args.material}.json"
    all_res = {}
    if path.exists():
        all_res = json.loads(path.read_text(encoding="utf-8"))
    for k in [int(x) for x in args.rates.split(",")]:
        keep = rc.known_slices(nz, k)
        covered = len(keep) / nz
        print(f"\n--- keep every {k} slices: {len(keep)}/{nz} = {covered:.0%}")
        t0 = time.time()
        recs = build(quat, lab, mask, euler, keep, names)
        dt = time.time() - t0
        res = mx.aggregate(recs, quat, lab, mask, euler)
        hidden = np.setdiff1d(np.arange(nz), keep)
        for name, (q, l, m) in recs.items():
            ang = cr.misorientation_angle(q[hidden], quat[hidden])
            res[name]["hidden_mean_deg"] = float(ang.mean())
            res[name]["known_mean_deg"] = float(
                cr.misorientation_angle(q[keep], quat[keep]).mean())
            # boundary agreement restricted to hidden slices
            br = mx.boundary_voxels(l, m)
            bt_all = bt
            inter = (br & bt_all).sum()
            res[name]["boundary_iou"] = float(inter / max(1, (br | bt_all).sum()))
        res["_meta"] = {"k": k, "n_known": len(keep), "coverage": covered, "seconds": dt}
        all_res[f"{k}x"] = res
        print(f"{'method':12s} {'ori':>6s} {'hidden':>7s} {'known':>7s} {'bF1':>5s} "
              f"{'bIoU':>5s} {'cnt':>5s} {'deq':>5s} {'KS':>5s} {'KSbig':>5s} {'Sx':>6s} {'c2x':>6s}")
        for name in recs:
            r = res[name]
            print(f"{name:12s} {r['orientation']['mean_deg']:6.2f} {r['hidden_mean_deg']:7.2f} "
                  f"{r['known_mean_deg']:7.2f} {r['boundary']['f1']:5.2f} "
                  f"{r['boundary_iou']:5.2f} {r['boundary']['count_ratio']:5.2f} "
                  f"{r['grains'].get('deq_mean_rec', float('nan')):5.1f} "
                  f"{r['grains'].get('ks_stat', float('nan')):5.2f} "
                  f"{r['grains'].get('ks_big', float('nan')):5.2f} "
                  f"{r['sv']['x']:6.3f} {r['c2_x_rmse']:6.3f}")

    with open(out_dir / f"recon_{args.material}.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=1)
    print("saved", out_dir / f"recon_{args.material}.json")


if __name__ == "__main__":
    main()
