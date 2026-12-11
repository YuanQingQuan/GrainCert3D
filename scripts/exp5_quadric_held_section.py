"""Test whether two measured outlines predict the third outline of a tracked grain."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks
from exp5_directional_transport import shared_lattice_offsets
from exp5_scout_planes import cases, SCOUT_FRACTIONS
from exp5_visible_grain_quadrics import accepted_quadrics, outline_bank, radial, SPECIMENS


OUTPUT = Path("results/exp5/quadric_held_section.json")


def area_iou(a, b, support):
    intersection = int((a & b & support).sum())
    union = int(((a | b) & support).sum())
    return intersection / union if union else None


def evaluate(q, valid, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    outlines = outline_bank(tracks, offsets)
    rows = []
    for a in range(3):
        axes = [j for j in range(3) if j != a]
        b, c = axes
        holdout = {g: {i: faces for i, faces in p.items() if i != a} for g, p in outlines.items() if len(p) == 3}
        _, diagonal = accepted_quadrics(tracks, offsets, holdout, tilted=False)
        _, tilt = accepted_quadrics(tracks, offsets, holdout, tilted=True)
        plane = tracks[a]
        u, v = np.indices(plane.shape)
        projected = [tracks[b].take(offsets[a], axis=a - (a > b))[v],
                     tracks[c].take(offsets[a], axis=a - (a > c))[u]]
        first = (projected[0] > 0) & ((projected[1] == 0) | (np.abs(u-offsets[b]) <= np.abs(v-offsets[c])))
        closest = np.where(first, *projected)
        supports = (plane > 0) & (closest > 0) & (u != offsets[b]) & (v != offsets[c])
        grid = [offsets[a] if i == a else (u if i == b else v) for i in range(3)]
        for grain in sorted(holdout):
            reference = plane == grain
            if not (reference & supports).any():
                continue
            values = {"nearest": area_iou(closest == grain, reference, supports)}
            for name, fit in (("diagonal", diagonal), ("tilted", tilt)):
                if grain in fit:
                    center, quadratic, _ = fit[grain]
                    inside = radial([x - p for x, p in zip(grid, center)], quadratic) <= 1
                    values[name] = area_iou(inside, reference, supports)
            rows.append({"held_axis": a, "grain": int(grain), "ious": values})
    return {"positions": positions, "offsets": offsets, "registration": registration, "comparisons": rows}


def main():
    windows = {}
    for name, _, (q, valid, _) in cases():
        if name not in SPECIMENS:
            continue
        records = windows.setdefault(name, [])
        for m, n in SCOUT_FRACTIONS:
            position = tuple(k * m // n if a == 0 else k // 2 for a, k in enumerate(valid.shape))
            row = evaluate(q, valid, position)
            records.append(row)
            print(name, position, len(row["comparisons"]),
                  sum("tilted" in r["ious"] for r in row["comparisons"]), flush=True)
    OUTPUT.write_text(json.dumps(windows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
