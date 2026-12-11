"""Decompose 4x hidden error into reference grains seen / unseen on kept sections (diagnostic, uses hidden truth)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import SIZE, cr, rc, track_sections
from section_flow import reconstruct_bounded

rows = []
for material in ("PureIron", "E309L", "BeladiFerrite", "NIST_IN718", "SmallIN100"):
    q, valid, ref = load_volume(material)
    for rate in (2, 4, 8):
        keep = rc.known_slices(SIZE, rate)
        for origin in window_grid(valid.shape):
            box = tuple(slice(i, i + SIZE) for i in origin)
            if valid[box].mean() < .8:
                continue
            qw, vw, rw = q[box], valid[box], ref[box]
            obs = qw[keep].copy()
            obs[~vw[keep]] = (1, 0, 0, 0)
            observed = track_sections(obs, vw[keep])
            source = np.abs(np.arange(SIZE)[:, None] - keep).argmin(axis=1)
            qb, lab = reconstruct_bounded(obs, observed, keep, vw.shape, move=True)
            hidden = np.ones(vw.shape, bool)
            hidden[keep] = False
            use = hidden & vw & (rw > 0) & (lab > 0)
            seen_ids = np.unique(rw[keep][vw[keep]])
            seen = np.isin(rw, seen_ids)
            ang_b = cr.misorientation_angle(qb[use], qw[use])
            ang_n = cr.misorientation_angle(obs[source][use], qw[use])
            s = seen[use]
            # axial caliper statistics of reference grains (in voxels) inside window
            ids, inv = np.unique(rw[vw & (rw > 0)], return_inverse=True)
            zz = np.nonzero(vw & (rw > 0))[0]
            zmin = np.full(len(ids), 10 ** 9); zmax = np.full(len(ids), -1)
            np.minimum.at(zmin, inv, zz); np.maximum.at(zmax, inv, zz)
            cal = zmax - zmin + 1
            vol = np.bincount(inv)
            rows.append(dict(material=material, rate=rate, origin=origin,
                             unseen_frac=float(1 - s.mean()),
                             mean_caliper_vox=float(np.average(cal, weights=vol)),
                             flow_deg=float(ang_b.mean()), nearest_deg=float(ang_n.mean()),
                             flow_seen=float(ang_b[s].mean()), flow_unseen=float(ang_b[~s].mean()) if (~s).any() else None,
                             contrib_unseen=float(ang_b[~s].sum() / ang_b.sum()) if (~s).any() else 0.0))
            r = rows[-1]
            print(material, rate, origin, f"unseen={r['unseen_frac']:.3f} flow={r['flow_deg']:.2f} seen={r['flow_seen']:.2f} unseen={r['flow_unseen']} share={r['contrib_unseen']:.2f}", flush=True)
Path("_audit/diag_unseen_mass.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
