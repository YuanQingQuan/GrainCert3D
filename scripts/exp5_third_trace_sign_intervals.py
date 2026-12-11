"""Audit how much the third measured plane bounds a local mixed-curvature term."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import fit_patches
from exp5_scout_planes import cases, SCOUT_FRACTIONS
from exp5_third_trace_curvature import MAX_COEFFICIENT, MIN_MOMENT_ARM, RADIUS, SPECIMENS
from exp5_trace_continuation import patch_charts


OUTPUT = Path("results/exp5/third_trace_sign_intervals.json")
DIGITIZATION_ALLOWANCE = 1.5


def sign_bounds(anchor, axes, grains, chart, plane, plane_position):
    """Intersect one-dimensional inequalities from indexed grain votes."""
    a, b, c = axes
    # Plane axes are always stored in ZYX order with the section normal removed.
    values = plane if a < b else plane.T
    u, v = np.ogrid[:values.shape[0], :values.shape[1]]
    du, dv = u - anchor[a], v - anchor[b]
    height = chart[0][:, None] + chart[1][None, :] - anchor[c]
    z = plane_position - anchor[c]
    inside = ((du**2 + dv**2 + z*z <= RADIUS**2) & (np.abs(du * dv) >= MIN_MOMENT_ARM)
              & np.isfinite(height) & ((values == grains[0]) | (values == grains[1])))
    sign = np.where(values[inside] == grains[0], -1, 1)
    left = sign * (du * dv)[inside]
    right = sign * (plane_position - height[inside]) + DIGITIZATION_ALLOWANCE
    limits = right / left
    lower = max(-MAX_COEFFICIENT, float(limits[left < 0].max(initial=-np.inf)))
    upper = min(MAX_COEFFICIENT, float(limits[left > 0].min(initial=np.inf)))
    return {
        "votes": int(inside.sum()), "grain_0_votes": int((sign < 0).sum()), "grain_1_votes": int((sign > 0).sum()),
        "lower": lower, "upper": upper, "consistent": lower <= upper,
        "range_fraction": max(0., upper - lower) / (2 * MAX_COEFFICIENT) if lower <= upper else None,
    }


def main():
    result = {"curvature_limit": MAX_COEFFICIENT, "digitization_allowance_voxel": DIGITIZATION_ALLOWANCE,
              "windows": []}
    for name, origin, (q, valid, _) in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": []}
        result["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if axis == 0 else n // 2 for axis, n in enumerate(valid.shape))
            sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
            masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
            offsets, registration = shared_lattice_offsets(sections, masks)
            tracks, _ = section_tracks(sections, masks, offsets)
            patches, crossings, sources = fit_patches(sections, tracks, offsets, return_sources=True)
            charts = patch_charts(patches, sources, tracks, offsets)
            bounds = [sign_bounds(patch[0], source, patch[1], chart, tracks[source[2]], offsets[source[2]])
                      for patch, source, chart in zip(patches, sources, charts)]
            entry["rows"].append({"positions": positions, "offsets": offsets, "registration": registration,
                                  "crossings": crossings, "bounds": bounds})
            print(name, positions, len(bounds),
                  sum(b["votes"] > 0 for b in bounds), sum(b["consistent"] and b["range_fraction"] < 1 for b in bounds),
                  flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
