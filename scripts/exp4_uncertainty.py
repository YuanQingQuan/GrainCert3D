"""Check whether candidate disagreement tracks actual sparse reconstruction error."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from exp4_observed import BOXES, SIZE, cr, load_reference, mx, rc, reconstruct


def reliability(error, spread):
    if not error.size:
        return {"n_voxels": 0}
    rho = float(spearmanr(error, spread).statistic)
    return {
        "n_voxels": len(error), "mean_error_deg": float(error.mean()),
        "mean_spread_deg": float(spread.mean()),
        "spearman": rho if np.isfinite(rho) else None,
        "fraction_error_at_most_spread": float(np.mean(error <= spread + 1e-5)),
    }


def main():
    report = {}
    path = Path("results/exp4/uncertainty.json")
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
            candidates = reconstruct(measured, mask[keep], keep, mask.shape)
            alternatives = ("nearest", "surface", "budget")
            chosen, labels = candidates["sdf"]
            joint = mask & (labels > 0)
            for method in alternatives:
                joint &= candidates[method][1] > 0
            joint[keep] = False
            error = cr.misorientation_angle(chosen[joint], q[joint])
            spread = np.mean([cr.misorientation_angle(chosen[joint], candidates[m][0][joint])
                              for m in alternatives], axis=0)
            boundary = bt[joint]
            rows[str(rate)] = {"all_hidden": reliability(error, spread),
                               "boundary": reliability(error[boundary], spread[boundary]),
                               "interior": reliability(error[~boundary], spread[~boundary])}
        report[material] = {"origin_zyx": origin, "rates": rows}
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(material, {k: v["all_hidden"] for k, v in rows.items()}, flush=True)


if __name__ == "__main__":
    main()
