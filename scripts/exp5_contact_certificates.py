"""Test hidden-voxel sign certificates over feasible measured contact surfaces."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_pair_contact_curves import chart, classify, constraint_program, eligible_sites, features, fit
from exp5_pair_contact_planes import MIN_CONTACTS, SPECIMENS, contacts_for_plane
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import representatives
from grains import segment_grains


OUTPUT = Path("results/exp5/contact_certificates.json")
RETAINED_MARGIN = .5
TOLERANCE = 1e-7


def worst_scores(data, margin, points, signs):
    lhs, rhs, bounds = constraint_program(data, 2, True)
    bounds[-1] = (RETAINED_MARGIN * margin, RETAINED_MARGIN * margin)
    positive = features(points, 2) * signs[:, None]
    objectives = np.column_stack([positive, -positive, signs, np.zeros(len(points))])
    lower = []
    for cost in objectives:
        result = linprog(cost, A_ub=lhs, b_ub=rhs, bounds=bounds, method="highs")
        if not result.success:
            raise RuntimeError(f"Contact sign certificate failed: {result.message}")
        lower.append(float(result.fun))
    return np.array(lower)


def assignments(support, prior, locked, tracks, offsets):
    planes = [contacts_for_plane(t, a, p) for a, (t, p) in enumerate(zip(tracks, offsets))]
    pairs = sorted(set().union(*planes))
    target = np.zeros_like(prior)
    conflict = np.zeros_like(support)
    offers = []
    fitted = 0
    for pair in pairs:
        observations = [s[pair] for s in planes if pair in s and len(s[pair]) >= MIN_CONTACTS]
        if len(observations) < 2:
            continue
        data = chart(observations)
        if data is None:
            continue
        nominal = fit(data, 2, True)
        if nominal is None:
            continue
        fitted += 1
        region, eligible, normalized = eligible_sites(data, support, prior, locked, pair)
        owner, near = classify(normalized, data[-2], nominal, 2, pair)
        possible = near & (prior[region][eligible] != owner)
        xyz = np.argwhere(eligible)[possible] + np.array([s.start for s in region])
        index = tuple(xyz.T)
        suggested = owner[possible]
        existing = target[index]
        conflict[index] |= (existing > 0) & (existing != suggested)
        target[index] = suggested
        if len(xyz):
            offers.append((pair, data, nominal[-1], normalized[possible], xyz))
    target[conflict] = 0
    bounds = np.full(support.shape, np.nan)
    for pair, data, margin, normalized, xyz in offers:
        keep = ~conflict[tuple(xyz.T)]
        index = tuple(xyz[keep].T)
        if keep.any():
            signs = np.where(target[index] == pair[0], -1., 1.)
            bounds[index] = worst_scores(data, margin, normalized[keep], signs)
    assert np.array_equal(np.isfinite(bounds), target > 0)
    return target, bounds, fitted, int(conflict.sum())


def paired_angles(q, local, candidate_q, mask):
    before = cr.misorientation_angle(q[mask], local[mask])
    after = cr.misorientation_angle(q[mask], candidate_q[mask])
    improvement = before - after
    return {"voxels": int(mask.sum()), "improved": int((improvement > 1e-4).sum()),
            "deteriorated": int((improvement < -1e-4).sum()),
            "mean_angle_gain_deg": float(improvement.mean()) if len(improvement) else None}


def evaluate(q, valid, truth, positions):
    sections = [q.take(i, axis=a) for a, i in enumerate(positions)]
    masks = [valid.take(i, axis=a) for a, i in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposed = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    local, _ = correct(base, prior, exposed, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    locked = exposed | np.any(local != base, axis=-1)
    bank = representatives(sections, tracks)
    target, lower, fitted, conflicts = assignments(support, prior, locked, tracks, offsets)
    proposed = target > 0
    certified = lower > TOLERANCE
    fields = {"local": local}
    for name, mask in (("nominal", proposed), ("certified", certified)):
        field = local.copy()
        field[mask] = bank[target[mask]]
        fields[name] = field
    common = valid & (truth > 0)
    hidden = ~(exposed | geometry_exposure(valid.shape, positions))
    partitions = {}
    for name, field in fields.items():
        np.testing.assert_array_equal(field[locked], local[locked])
        same = next((part for k, part in partitions.items() if np.array_equal(field, fields[k])), None)
        part = same if same is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        partitions[name] = part
        common &= part > 0
    evaluated = common & hidden
    return {
        "positions": positions, "offsets": offsets, "registration": registration, "fitted_pairs": fitted,
        "proposed_voxels": int(proposed.sum()), "certified_voxels": int(certified.sum()),
        "can_reverse_voxels": int((lower < -TOLERANCE).sum()), "conflicts": conflicts,
        "hidden_common": int(evaluated.sum()),
        "paired_angles": {
            "certified": paired_angles(q, local, fields["nominal"], evaluated & certified),
            "uncertified": paired_angles(q, local, fields["nominal"], evaluated & proposed & ~certified),
        },
        "metrics": {name: score(field, partitions[name], q, truth, common, hidden)
                    for name, field in fields.items()},
    }


def main():
    result = {"retained_margin_fraction": RETAINED_MARGIN, "sign_tolerance": TOLERANCE, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for m, n in SCOUT_FRACTIONS:
            position = tuple(k * m // n if a == 0 else k // 2 for a, k in enumerate(arrays[1].shape))
            row = evaluate(*arrays, position)
            entry["rows"].append(row)
            print(name, position, row["certified_voxels"], row["proposed_voxels"],
                  {k: round(v["face_f1"], 4) for k, v in row["metrics"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
