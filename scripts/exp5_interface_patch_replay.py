"""Extend tangent patches only if observed annuli support the extrapolation."""
from __future__ import annotations

from itertools import chain
import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_edit_oracle import SPECIMENS
from exp5_interface_tangents import correct, fit_patches, MIN_SIGNAL, new_windows, PATCH_RADIUS, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains


OUTPUT = Path("results/exp5/interface_patch_replay.json")
BROAD_RADIUS = 2 * PATCH_RADIUS
MIN_PER_SECTION = 16
MIN_AGREEMENT = .95
METHODS = ("transport", "radius8", "radius16", "observed_gate")


def annulus_test(patches, sources, tracks, offsets):
    """Test both source planes outside the radius of the fitted correction."""
    measurements = []
    for (anchor, grain, _, normal, _, residual), axes in zip(patches, sources):
        tests = []
        for axis in axes[:2]:
            track = tracks[axis]
            centre = np.delete(anchor, axis)
            lo = np.maximum(0, np.ceil(centre - BROAD_RADIUS).astype(int))
            hi = np.minimum(track.shape, np.floor(centre + BROAD_RADIUS).astype(int) + 1)
            slices = tuple(slice(a, b) for a, b in zip(lo, hi))
            d = [grid - c for grid, c in zip(np.ogrid[slices], centre)]
            distance = sum(x**2 for x in d) + (offsets[axis] - anchor[axis])**2
            signed = sum(v * g for v, g in zip(d, np.delete(normal, axis)))
            signed += (offsets[axis] - anchor[axis]) * normal[axis]
            label = track[slices]
            present = ((distance > PATCH_RADIUS**2) & (distance <= BROAD_RADIUS**2)
                       & ((label == grain[0]) | (label == grain[1]))
                       & (np.abs(signed) >= MIN_SIGNAL + residual))
            agree = ((signed > 0) == (label == grain[1])) & present
            tests.append((int(present.sum()), int(agree.sum())))
        measurements.append(tests)
    radii = [BROAD_RADIUS if all(n >= MIN_PER_SECTION and hits >= MIN_AGREEMENT * n for n, hits in tests)
             else PATCH_RADIUS for tests in measurements]
    return radii, measurements


def evaluate(q, valid, truth, nominal):
    positions = tuple(round(p * (n - 1) / 63) for p, n in zip(nominal, valid.shape))
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    patches, _, sources = fit_patches(sections, tracks, offsets, return_sources=True)
    radii, measurements = annulus_test(patches, sources, tracks, offsets)
    exposure = geometry_exposure(valid.shape, offsets)
    hidden = ~geometry_exposure(valid.shape, positions)
    common = valid & (truth > 0)
    candidates = {"transport": (base, np.zeros_like(hidden))}
    for name, radius in zip(METHODS[1:], (PATCH_RADIUS, BROAD_RADIUS, radii)):
        candidates[name] = correct(base, assignment, exposure, patches, paired=True, radius=radius, margin=True)
    partitions = {}
    for name, (field, _) in candidates.items():
        np.testing.assert_array_equal(field[exposure & support], nearest[0][exposure & support])
        part, _ = segment_grains(field, support, threshold=5., min_voxels=16)
        partitions[name] = part
        common &= part > 0
    results = {}
    for name, (field, eligible) in candidates.items():
        changed = hidden & common & np.any(field != base, axis=-1)
        results[name] = {
            **score(field, partitions[name], q, truth, common, hidden),
            "changed_voxels": int(changed.sum()),
            "eligible_voxels": int((hidden & common & eligible).sum()),
        }
    return {
        "positions": positions, "estimated_positions": offsets, "registration": registration,
        "hidden_common_voxels": int((hidden & common).sum()), "patches": len(patches),
        "extended": int(np.count_nonzero(np.asarray(radii) == BROAD_RADIUS)),
        "measured_annuli": measurements, "methods": results,
    }


def main():
    entries = []
    groups = chain((("disjoint", case) for case in new_windows()),
                   (("main", case) for case in cases() if case[0] in SPECIMENS))
    for group, (name, origin, arrays) in groups:
        entry = {"specimen": name, "window": group, "origin": origin, "rows": []}
        entries.append(entry)
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            row = evaluate(*arrays, nominal)
            entry["rows"].append(row)
            print(name, group, row["positions"], row["extended"],
                  {k: round(v["face_f1"], 4) for k, v in row["methods"].items()}, flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps({"minimum_per_section": MIN_PER_SECTION,
                                             "minimum_agreement": MIN_AGREEMENT, "windows": entries},
                                            indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
