"""Audit conditional grain certificates and a constructive ambiguity example."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from exp4_external import load_input
from exp4_hybrid_indep import MATERIALS, load_volume, window_grid
from exp4_observed import SIZE, cr, rc, track_sections


SPEEDS = (.5, 1., 2., 4.)


def interior_depth(labels):
    """A disk of this radius lies in the observed component, excluding mask holes."""
    radius = np.zeros(labels.shape, dtype=np.float32)
    for label in np.unique(labels):
        if label <= 0:
            continue
        same = labels == label
        depth = ndi.distance_transform_edt(np.pad(same, 1))[1:-1, 1:-1]
        radius[same] = depth[same]
    return radius


def ambiguity_example():
    shape = (32, 32, 32)
    labels = np.ones(shape, dtype=int)
    sparse = rc.known_slices(shape[0], 4)
    families = [0]
    for lo, hi in zip(sparse[:-1], sparse[1:]):
        if hi - lo < 2:
            continue
        for y in (1, 17):
            for x in (1, 17):
                labels[lo + 1:hi, y:y + 14, x:x + 14] = len(families) + 1
                families.append(1 if y == 1 else 2)
    orientations = cr.euler_to_quat(np.array([0., 17.5, -17.5]), np.zeros(3), np.zeros(3))
    shifted = orientations[[0, 2, 1]]
    population = np.asarray(families)[labels - 1]
    first, second = orientations[population], shifted[population]
    a = np.broadcast_to(orientations[:, None], (3, 3, 4))
    b = np.broadcast_to(orientations[None, :], (3, 3, 4))
    r = np.broadcast_to(shifted[:, None], (3, 3, 4))
    t = np.broadcast_to(shifted[None, :], (3, 3, 4))
    np.testing.assert_allclose(cr.misorientation_angle(a, b), cr.misorientation_angle(r, t), atol=1e-7)
    counts = np.bincount(population.ravel())
    assert counts[1] == counts[2]
    triplet = (16, 16, 16)
    np.testing.assert_array_equal(first[sparse], second[sparse])
    for axis, index in enumerate(triplet):
        np.testing.assert_array_equal(first.take(index, axis), second.take(index, axis))
    hidden = np.ones(shape, bool)
    hidden[sparse] = False
    angle = cr.misorientation_angle(first[hidden], second[hidden])
    return {"source_type": "synthetic mathematical counterexample", "shape": shape,
            "keep_4x": sparse.tolist(), "orthogonal_positions": triplet,
            "grain_regions": len(families), "orientation_histogram_counts": counts.tolist(),
            "swapped_voxels": int(np.count_nonzero(labels > 1)),
            "swapped_disorientation_deg": float(angle.max()),
            "minimax_swapped_mean_angle_lower_deg": float(angle.max() / 2),
            "minimax_hidden_mean_angle_lower_deg": float(angle.mean() / 2)}


def audit(q, indexed, reference, keep):
    labels = track_sections(q[keep], indexed[keep])
    radii = np.stack([interior_depth(label) for label in labels])
    observations = {"endpoint_bound_px_per_layer": 0., "endpoint_disagreement_columns": 0}
    samples = []
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        la, lb = labels[i:i + 2]
        ra, rb = radii[i:i + 2]
        both = (la > 0) & (lb > 0)
        disagreement = both & (la != lb)
        if disagreement.any():
            needed = float(np.maximum(ra, rb)[disagreement].max() / gap)
            observations["endpoint_bound_px_per_layer"] = max(observations["endpoint_bound_px_per_layer"], needed)
            observations["endpoint_disagreement_columns"] += int(disagreement.sum())
        for z in range(lo + 1, hi):
            # Reference labels and orientations enter only the post-hoc score.
            use = indexed[z] & (reference[z] > 0) & both
            use &= (reference[lo] > 0) & (reference[hi] > 0)
            if not use.any():
                continue
            va, vb = ra[use] / (z - lo), rb[use] / (hi - z)
            a, b = la[use], lb[use]
            error_a = cr.misorientation_angle(q[lo][use], q[z][use])
            error_b = cr.misorientation_angle(q[hi][use], q[z][use])
            same_a = reference[lo][use] == reference[z][use]
            same_b = reference[hi][use] == reference[z][use]
            near_left = (z - lo) <= (hi - z)
            samples.append((va, vb, a == b, error_a, error_b, same_a, same_b,
                            np.full(a.shape, near_left)))
    (va, vb, agree, ea, eb, same_a, same_b, near_left) = map(np.concatenate, zip(*samples))
    rank_nearest = np.where(near_left, va, vb)
    nearest_error = np.where(near_left, ea, eb)
    nearest_same = np.where(near_left, same_a, same_b)
    order = np.argsort(-rank_nearest, kind="stable")
    rows = []
    for v in SPEEDS:
        pa, pb = va > v, vb > v
        conflict = pa & pb & ~agree
        accept = (pa | pb) & ~conflict
        source_a = pa & (~pb | near_left)
        e = np.where(source_a, ea, eb)
        same = np.where(source_a, same_a, same_b)
        n = int(accept.sum())
        base = order[:n]
        rows.append({"speed_px_per_layer": v, "accepted": n, "conflicts": int(conflict.sum()),
                     "mean_deg": float(e[accept].mean()) if n else None,
                     "same_grain": float(same[accept].mean()) if n else None,
                     "nearest_matched_coverage_deg": float(nearest_error[base].mean()) if n else None,
                     "nearest_matched_coverage_same_grain": float(nearest_same[base].mean()) if n else None})
    return {"eligible": len(va), "unselective_nearest_deg": float(nearest_error.mean()),
            **observations, "certificates": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*MATERIALS, "AA6014_NoIA"])
    args = parser.parse_args()
    if args.material is None:
        results = ambiguity_example()
        out = Path("results/exp4/conditional_ambiguity.json")
    else:
        if args.material == "AA6014_NoIA":
            q, valid, ref, *_ = load_input(Path("data/processed/AA6014_NoIA_remote.npz"),
                                            Path("_audit/aa6014_noia_external.json"))
        else:
            q, valid, ref = load_volume(args.material)
        keep = rc.known_slices(SIZE, 4)
        windows = []
        for origin in window_grid(valid.shape):
            cube = tuple(slice(i, i + SIZE) for i in origin)
            if valid[cube].mean() < .8:
                continue
            windows.append({"origin_zyx": origin, **audit(q[cube], valid[cube], ref[cube], keep)})
        results = {"material": args.material, "keep": keep.tolist(), "windows": windows}
        out = Path(f"results/exp4/conditional_identifiability_{args.material}.json")
    out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(out, len(results.get("windows", [])), flush=True)


if __name__ == "__main__":
    main()
