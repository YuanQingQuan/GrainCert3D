"""Separate shape localization and orientation in unseen-grain oracle diagnostics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_edit_oracle import face_edit_scores
from exp5_interface_tangents import correct, fit_patches, PATCH_RADIUS
from exp5_observed import nearest_planes
from exp5_rooted_partition import SPECIMENS
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp5_screened_partition import representatives
from exp5_section_reach import off_axis_errors
from grains import segment_grains


OUTPUT = Path("results/exp5/unseen_grain_oracle.json")
SEED = 15723


def grain_moments(unseen, q):
    """Take complete-volume moments only for the explicitly privileged arms."""
    grains = {}
    for grain, patch in enumerate(find_objects(unseen), start=1):
        if patch is None:
            continue
        origin = np.array([region.start for region in patch])
        coords = np.argwhere(unseen[patch] == grain) + origin
        centre = coords.mean(axis=0)
        residual = coords - centre
        covariance = residual.T @ residual / len(coords)
        _, principal = np.linalg.eigh(covariance)
        variance = np.diag(principal.T @ covariance @ principal)
        radial = (3 * len(coords) / (4 * np.pi)) ** (1 / 3)
        axes = np.sqrt(5 * np.maximum(variance, 1 / 12))
        axes *= radial / np.cbrt(np.prod(axes))
        representative = q[tuple(coords[np.argmin(np.sum(residual**2, axis=1))])]
        grains[grain] = (centre, radial, axes, principal, representative)
    return grains


def fit_shapes(common_hidden, grains, *, anisotropic):
    shape = common_hidden.shape
    labels = np.zeros(shape, dtype=np.int32)
    best = np.ones(shape)
    for grain, (centre, radial, axes, principal, _) in grains.items():
        length = axes if anisotropic else np.repeat(radial, 3)
        transform = principal / length
        bound = np.sqrt((principal**2) @ (length**2))
        low = np.maximum(0, np.ceil(centre - bound).astype(int))
        high = np.minimum(shape, np.floor(centre + bound).astype(int) + 1)
        box = tuple(slice(a, b) for a, b in zip(low, high))
        displacement = [g - c for g, c in zip(np.ogrid[box], centre)]
        radius_squared = sum(sum(d * k for d, k in zip(displacement, direction))**2
                             for direction in transform.T)
        take = (radius_squared < best[box]) & common_hidden[box]
        best[box][take] = radius_squared[take]
        labels[box][take] = grain
    return labels


def orientation_errors(q, predicted, grains, sampled, base_angles, use):
    chosen = predicted[use]
    altered = chosen > 0
    if not altered.any():
        return {"oracle_angle_deg": float(base_angles.mean()), "sampled_orientation_deg": float(base_angles.mean())}
    oracle = np.zeros_like(sampled)
    for g, (_, _, _, _, rep) in grains.items():
        oracle[g] = rep
    observed = q[use][altered]
    output = {}
    for key, options in (("oracle_angle_deg", oracle), ("sampled_orientation_deg", sampled)):
        evaluate = base_angles.copy()
        evaluate[altered] = cr.misorientation_angle(observed, options[chosen[altered]])
        output[key] = float(evaluate.mean())
    return output


def evaluate(q, valid, truth, positions, rng):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    patches, _ = fit_patches(sections, tracks, offsets)
    base, _ = correct(base, assignment, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    partition, _ = segment_grains(base, support, threshold=5., min_voxels=16)
    common = valid & (truth > 0) & (partition > 0)
    use = common & hidden
    # Mark unseen IDs from true observed slices, then inject privileged shape data.
    available_truth = valid & ~hidden & (truth > 0)
    missing_ids = np.unique(truth[valid & (truth > 0) & ~np.isin(truth, truth[available_truth])])
    # Relabel only the missing grains densely to keep bounding-box memory bounded.
    index = np.searchsorted(missing_ids, truth)
    unseen = np.where(valid & np.isin(truth, missing_ids), index + 1, 0).astype(np.int32)
    grains = grain_moments(unseen, q)
    spherical = fit_shapes(use, grains, anisotropic=False)
    elliptical = fit_shapes(use, grains, anisotropic=True)
    real = np.where(use, unseen, 0)
    target = real > 0
    angles = cr.misorientation_angle(base[use], q[use])
    bank = representatives(sections, tracks)
    bank = bank[np.any(bank != 0, axis=1)]
    sampled = bank[rng.integers(0, len(bank), size=max(grains, default=0) + 1)]
    outcomes = {}
    for name, insertion in (("three_plane", np.zeros_like(unseen)), ("centroid_volume", spherical),
                            ("centroid_covariance_volume", elliptical), ("complete_support", real)):
        result = np.where(insertion > 0, int(partition.max()) + insertion, partition)
        np.testing.assert_array_equal(result[~use], partition[~use])
        estimate = insertion > 0
        intersection = estimate & target
        denominator = int(estimate.sum() + target.sum())
        outcomes[name] = {
            "face_f1": face_edit_scores(result, truth, common, hidden, {})["face_f1"],
            "axis_c2_rmse_zyx": long_range_scores(result, truth, common, hidden),
            "off_axis_c2_rmse": off_axis_errors(result, truth, common, hidden),
            "unseen_union_dice": 2 * int(intersection.sum()) / denominator if denominator else None,
            "unseen_union_recall": float(intersection.sum() / target.sum()) if target.any() else None,
            "unseen_identity_recall": float(np.count_nonzero(intersection & (insertion == real)) / target.sum())
            if target.any() else None,
            "inserted_voxels": int(estimate.sum()),
            **orientation_errors(q, insertion, grains, sampled, angles, use),
        }
    return {"positions": positions, "estimated": offsets, "registration": registration,
            "privileged_grains": len(grains), "hidden_common_voxels": int(use.sum()),
            "unseen_hidden_voxels": int(target.sum()), "outcomes": outcomes}


def main():
    rng = np.random.default_rng(SEED)
    output = {"seed": SEED, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "input_sha256": [hashlib.sha256(array.tobytes()).hexdigest() for array in arrays]}
        output["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions, rng)
            entry["rows"].append(row)
            print(name, positions, row["privileged_grains"],
                  {k: round(v["face_f1"], 4) for k, v in row["outcomes"].items()}, flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
