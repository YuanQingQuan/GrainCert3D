"""Error budget of bounded flow at 4x: label-oracle floor vs. wrong-grain assignment, by distance to true boundary.

Diagnostic only: uses hidden reference labels and orientations.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import SIZE, cr, rc, track_sections
from section_flow import reconstruct_bounded

rate = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rows = []
for material in ("PureIron", "E309L", "BeladiFerrite", "NIST_IN718", "SmallIN100"):
    q, valid, ref = load_volume(material)
    keep = rc.known_slices(SIZE, rate)
    for origin in window_grid(valid.shape):
        box = tuple(slice(i, i + SIZE) for i in origin)
        if valid[box].mean() < .8:
            continue
        qw, vw, rw = q[box], valid[box], ref[box]
        obs = qw[keep].copy()
        obs[~vw[keep]] = (1, 0, 0, 0)
        observed = track_sections(obs, vw[keep])
        qb, lab = reconstruct_bounded(obs, observed, keep, vw.shape, move=True)
        hidden = np.ones(vw.shape, bool)
        hidden[keep] = False
        use = hidden & vw & (rw > 0) & (lab > 0)
        # label oracle: same (y,x) on the nearest kept slice whose reference label equals the true label;
        # otherwise fall back to nearest kept voxel of that grain anywhere on kept slices.
        oracle = np.zeros_like(qw)
        have = np.zeros(vw.shape, bool)
        order = np.argsort(np.abs(np.arange(SIZE)[:, None] - keep), axis=1)
        for z in range(SIZE):
            for j in order[z]:
                k = keep[j]
                m = (~have[z]) & (rw[k] == rw[z]) & vw[k]
                oracle[z][m] = qw[k][m]
                have[z] |= m
        miss = use & ~have
        if miss.any():
            kv = np.zeros(vw.shape, bool); kv[keep] = vw[keep] & (rw[keep] > 0)
            idx = ndi.distance_transform_edt(~kv, return_distances=False, return_indices=True)
            # nearest kept voxel overall; accept only if same grain, else leave as floor-undefined
            nz, ny, nx = idx[0][miss], idx[1][miss], idx[2][miss]
            oracle[miss] = qw[nz, ny, nx]
        a_flow = cr.misorientation_angle(qb[use], qw[use])
        a_orc = cr.misorientation_angle(oracle[use], qw[use])
        # wrong grain: predicted orientation differs from oracle orientation by > 5 deg
        wrong = cr.misorientation_angle(qb[use], oracle[use]) > 5
        # distance to true boundary (voxels)
        bnd = np.zeros(vw.shape, bool)
        for ax in range(3):
            d = np.diff(rw, axis=ax) != 0
            sl0 = [slice(None)] * 3; sl0[ax] = slice(0, -1)
            sl1 = [slice(None)] * 3; sl1[ax] = slice(1, None)
            bnd[tuple(sl0)] |= d; bnd[tuple(sl1)] |= d
        dist = ndi.distance_transform_edt(~bnd)[use]
        bands = {}
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 1e9)):
            m = (dist >= lo) & (dist < hi)
            bands[f"{lo}-{hi}"] = dict(frac=float(m.mean()), flow=float(a_flow[m].mean()) if m.any() else None,
                                      floor=float(a_orc[m].mean()) if m.any() else None,
                                      wrong=float(wrong[m].mean()) if m.any() else None)
        tot = a_flow.sum()
        row = dict(material=material, rate=rate, origin=origin, flow=float(a_flow.mean()),
                   floor=float(a_orc.mean()), wrong_frac=float(wrong.mean()),
                   share_wrong=float(a_flow[wrong].sum() / tot), share_floor_on_right=float(a_flow[~wrong].sum() / tot),
                   floor_p50=float(np.median(a_orc)), bands=bands)
        rows.append(row)
        print(material, origin, f"flow={row['flow']:.2f} floor={row['floor']:.2f} wrong={row['wrong_frac']:.3f} "
              f"share_wrong={row['share_wrong']:.2f}", {k: (round(v['frac'], 2), v['flow'] and round(v['flow'], 1), v['wrong'] and round(v['wrong'], 2)) for k, v in bands.items()}, flush=True)
Path(f"_audit/diag_error_budget_{rate}x.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
