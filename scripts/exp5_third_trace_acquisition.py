"""Aim the third section at regions where it could identify mixed interface curvature."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks
from exp5_interface_tangents import fit_patches
from exp5_scout_planes import cases, SCOUT_FRACTIONS
from exp5_sequential_interface_acquisition import COVERAGE_LIMIT, depth_cost
from exp5_third_trace_curvature import (
    infer_mixed_terms, MIN_MOMENT_ARM, MIN_POINTS, RADIUS, SPECIMENS,
)
from exp5_third_trace_sign_intervals import sign_bounds
from exp5_trace_continuation import patch_charts


OUTPUT = Path("results/exp5/third_trace_acquisition.json")


def curvature_leverage(shape, patches, charts):
    """Prospective contour samples from two observed traces, before the third cut."""
    z, y = np.ogrid[:shape[0], :shape[1]]
    score = np.zeros(shape[2])
    possible = np.zeros(shape[2], dtype=int)
    for patch, (height_z, height_y) in zip(patches, charts):
        anchor = patch[0]
        dz, dy = z - anchor[0], y - anchor[1]
        product = np.abs(dz * dy)
        planar = dz**2 + dy**2
        height = height_z[:, None] + height_y[None, :] - anchor[2]
        for level in range(shape[2]):
            contour = ((np.abs(height - level) <= 1.)
                       & (planar + (level - anchor[2])**2 <= RADIUS**2)
                       & (product >= MIN_MOMENT_ARM))
            if contour.sum() >= MIN_POINTS:
                possible[level] += 1
                score[level] += float(np.mean(product[contour]**2))
    return score, possible


def audit(sections, masks, offsets):
    tracks, _ = section_tracks(sections, masks, offsets)
    patches, _, sources = fit_patches(sections, tracks, offsets, return_sources=True)
    charts = patch_charts(patches, sources, tracks, offsets)
    coefficients, diag = infer_mixed_terms(tracks, offsets, patches, sources, charts)
    selected = [(patch, axes, chart, c, d) for patch, axes, chart, c, d
                in zip(patches, sources, charts, coefficients, diag) if axes == (0, 1, 2)]
    bounds = [sign_bounds(patch[0], axes, patch[1], chart, tracks[2], offsets[2])
              for patch, axes, chart, _, _ in selected]
    return {
        "first_pair_patches": len(selected),
        "third_plane_edge_samples": int(sum(d["usable_faces"] for _, _, _, _, d in selected)),
        "first_pair_with_six_edge_samples": sum(d["usable_faces"] >= MIN_POINTS for _, _, _, _, d in selected),
        "accepted_curvatures": sum(bool(c) for _, _, _, c, _ in selected),
        "informative_sign_intervals": sum(d["consistent"] and d["range_fraction"] < 1 for d in bounds),
        "inconsistent_sign_intervals": sum(not d["consistent"] for d in bounds),
    }


def evaluate(q, valid, z):
    y, centre = valid.shape[1] // 2, valid.shape[2] // 2
    offsets = (z, y, centre)
    sections = [q[z], q[:, y, :], np.zeros_like(q[:, :, 0])]
    masks = [valid[z], valid[:, y, :], np.zeros_like(valid[:, :, 0])]
    tracks, _ = section_tracks(sections, masks, offsets)
    patches, _, sources = fit_patches(sections, tracks, offsets, return_sources=True)
    if any(axes != (0, 1, 2) for axes in sources):
        raise AssertionError("Third-plane information entered the prospective fit")
    charts = patch_charts(patches, sources, tracks, offsets)
    leverage, possible = curvature_leverage(valid.shape, patches, charts)
    costs = depth_cost(valid.shape, z)[y]
    options = [p for p in range(valid.shape[2] // 4, valid.shape[2] - valid.shape[2] // 4)
               if costs[p] <= COVERAGE_LIMIT * costs[centre]]
    chosen = min(options, key=lambda p: (-leverage[p], abs(p - centre), p))
    arms = {}
    for name, x in (("center", centre), ("curvature_target", chosen)):
        measured = [*sections[:2], q[:, :, x]]
        support = [*masks[:2], valid[:, :, x]]
        arms[name] = {"third_plane": x, "expected_charts": int(possible[x]),
                      "geometric_distance_cost": float(costs[x]), "predicted_leverage": float(leverage[x]),
                      **audit(measured, support, (z, y, x))}
    return {"first_plane": z, "second_plane": y, "allowed_third_planes": options, "arms": arms}


def main():
    result = {"windows": []}
    for name, origin, (q, valid, _) in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": []}
        result["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            row = evaluate(q, valid, valid.shape[0] * num // den)
            entry["rows"].append(row)
            print(name, row["first_plane"], {k: (v["third_plane"], v["third_plane_edge_samples"],
                                                   v["accepted_curvatures"]) for k, v in row["arms"].items()},
                  flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
