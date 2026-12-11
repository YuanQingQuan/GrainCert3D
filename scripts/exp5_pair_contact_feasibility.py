"""Distinguish incompatible measured planar contacts from fitting failure."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exp5_bounded_sections import section_tracks
from exp5_directional_transport import shared_lattice_offsets
from exp5_pair_contact_planes import contacts_for_plane, fit_separator, MIN_CONTACTS, SPECIMENS
from exp5_scout_planes import cases, SCOUT_FRACTIONS


OUTPUT = Path("results/exp5/pair_contact_feasibility.json")


def maximum_margin(contacts, *, quadratic=False):
    """Maximize signed margin under an L1 bound on non-constant coefficients."""
    faces = np.concatenate(contacts)
    center = faces[:, 0].mean(axis=0)
    a = faces[:, 0] - center - .5 * faces[:, 1]
    b = faces[:, 0] - center + .5 * faces[:, 1]
    features = np.r_[a, b]
    if quadratic:
        p = features / max(1., float(np.linalg.norm(features, axis=1).max()))
        features = np.column_stack([p, p**2, p[:, 0]*p[:, 1], p[:, 0]*p[:, 2], p[:, 1]*p[:, 2]])
    signs = np.r_[np.ones(len(a)), -np.ones(len(b))]
    coordinates = features * signs[:, None]
    split = 2 * coordinates.shape[1]
    inequalities = np.column_stack([coordinates, -coordinates, signs, np.ones(len(signs))])
    rows = np.vstack([inequalities, np.r_[np.ones(split), 0, 0]])
    result = linprog(np.r_[np.zeros(split + 1), -1.], A_ub=rows,
                     b_ub=np.r_[np.zeros(len(signs)), 1.],
                     bounds=[(0., None)] * split + [(None, None), (0., None)], method="highs")
    if not result.success:
        raise RuntimeError(f"Contact feasibility optimization failed: {result.message}")
    return float(result.x[-1])


def evaluate(q, valid, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    sources = [contacts_for_plane(t, a, p) for a, (t, p) in enumerate(zip(tracks, offsets))]
    pairs = sorted({key for source in sources for key in source})
    records = []
    for pair in pairs:
        samples = [s[pair] for s in sources if pair in s and len(s[pair]) >= MIN_CONTACTS]
        if len(samples) < 2:
            continue
        records.append({"pair": list(map(int, pair)), "contacts": [len(x) for x in samples],
                        "strict_margin_voxel_l1": maximum_margin(samples),
                        "strict_quadratic_margin_scaled": maximum_margin(samples, quadratic=True),
                        "accepted_least_squares": fit_separator(samples) is not None})
    return {"positions": positions, "offsets": offsets, "registration": registration, "pairs": records}


def main():
    result = {}
    for name, _, (q, valid, _) in cases():
        if name not in SPECIMENS:
            continue
        records = result.setdefault(name, [])
        for m, n in SCOUT_FRACTIONS:
            position = tuple(k * m // n if a == 0 else k // 2 for a, k in enumerate(valid.shape))
            row = evaluate(q, valid, position)
            records.append(row)
            print(name, position, len(row["pairs"]),
                  sum(r["strict_margin_voxel_l1"] > 1e-7 for r in row["pairs"]), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
