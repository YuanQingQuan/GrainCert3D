"""No-truth uncertainty proxies for sparse reconstruction (improvement test).

The ensemble-spread score barely tracks error near grain boundaries (Spearman
0.004 / 0.146 in uncertainty.json).  Here we test two proxies computable without
any hidden truth:

  section_disagreement  misorientation between the nearest observed slice below
                        and above the hidden voxel, at the same (y,x) column.
                        Large where the two observations straddle a boundary,
                        i.e. exactly where the hidden label is ambiguous.
  axial_gap             distance to the nearest observed slice.

Truth is used only to score the realised error and to partition boundary /
interior regions for evaluation, never to build the proxies.  We compare their
Spearman correlation with actual error against the old ensemble spread.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from exp4_observed import BOXES, SIZE, cr, load_reference, mx, rc, reconstruct


def spearman(error, proxy):
    if error.size < 3 or np.ptp(proxy) == 0:
        return None
    rho = float(spearmanr(error, proxy).statistic)
    return rho if np.isfinite(rho) else None


def main():
    old = json.loads(Path("results/exp4/uncertainty.json").read_text(encoding="utf-8"))
    report = {}
    for material, origin in BOXES.items():
        q, mask, reference = load_reference(material)
        box = tuple(slice(i, i + SIZE) for i in origin)
        q, mask, reference = q[box], mask[box], reference[box]
        bt = mx.boundary_voxels(reference, mask)
        rows = {}
        for rate in (2, 4, 8):
            keep = rc.known_slices(SIZE, rate)
            measured = q[keep].copy()
            measured[~mask[keep]] = (1, 0, 0, 0)
            chosen, labels = reconstruct(measured, mask[keep], keep, mask.shape)["sdf"]
            disagree = np.zeros(mask.shape)
            gap = np.zeros(mask.shape)
            for i, (z0, z1) in enumerate(zip(keep[:-1], keep[1:])):
                d = cr.misorientation_angle(measured[i], measured[i + 1])
                for z in range(z0 + 1, z1):
                    disagree[z] = d
                    gap[z] = min(z - z0, z1 - z)
            joint = mask & (labels > 0)
            joint[keep] = False
            error = cr.misorientation_angle(chosen[joint], q[joint])
            dis = disagree[joint]
            gp = gap[joint]
            boundary = bt[joint]
            rows[str(rate)] = {
                "section_disagreement": {
                    "all_hidden": spearman(error, dis),
                    "boundary": spearman(error[boundary], dis[boundary]),
                    "interior": spearman(error[~boundary], dis[~boundary])},
                "axial_gap": {
                    "all_hidden": spearman(error, gp),
                    "boundary": spearman(error[boundary], gp[boundary]),
                    "interior": spearman(error[~boundary], gp[~boundary])},
                "old_ensemble_spread": old[material]["rates"][str(rate)]["boundary"]["spearman"],
            }
        report[material] = rows
        print(material, {k: v["section_disagreement"]["boundary"] for k, v in rows.items()}, flush=True)
    out = Path("results/exp4/uncertainty_v2.json")
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()