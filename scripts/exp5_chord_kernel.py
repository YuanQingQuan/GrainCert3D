"""Reconstruct three hidden-offset sections by combining grain-wise kernel votes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_interface_tangents import score
from exp5_intersection_estimator import LABDCT_TEST
from exp5_observed import nearest_planes, rank_offsets, texture_l1
from exp5_scout_planes import cases, geometry_exposure
from exp5_stereology import CHECK_POSITIONS, POSITIONS
from grains import segment_grains
from section_reach import axial_survival


OUTPUT = Path("results/exp5/chord_kernel.json")
SMOOTHING_FRACTION = 1 / 8


def grain_votes(sections, masks, tracks, offsets, nearest, curves, widths, consensus):
    """Compare summed evidence against single-section evidence with the same kernels."""
    base, support = nearest
    distances = [np.abs(np.arange(n) - offsets[a]) for a, n in enumerate(support.shape)]
    weights = [curve[d] for curve, d in zip(curves, distances)]
    # A half-voxel Laplace tail remains positive beyond the last observed chord.
    weights = [np.maximum(w, np.exp(-d / .5)) for w, d in zip(weights, distances)]
    normals = [np.expand_dims(w, tuple(b for b in range(3) if a != b)) for a, w in enumerate(weights)]
    normalizers = [gaussian_filter(mask.astype(float), np.delete(widths, a), mode="constant")
                   for a, mask in enumerate(masks)]
    grains = {int(g) for track in tracks for g in np.unique(track) if g > 0}
    q = base.copy()
    best = np.zeros(support.shape)
    locked = np.zeros(support.shape, dtype=bool)
    for a, pos in enumerate(offsets):
        np.moveaxis(locked, a, 0)[pos] |= masks[a]
    for grain in sorted(grains):
        views = []
        for a, track in enumerate(tracks):
            region = track == grain
            if not region.any():
                continue
            sigma = np.delete(widths, a)
            vote = gaussian_filter(region.astype(float), sigma, mode="constant")
            np.divide(vote, normalizers[a], where=normalizers[a] > 0, out=vote)
            vote_3d = np.expand_dims(vote, a) * normals[a]
            views.append((a, vote_3d, region))
        stack = np.stack([vote for _, vote, _ in views])
        total = stack.sum(axis=0) if consensus else stack.max(axis=0)
        change = support & ~locked & (total > best)
        if not change.any():
            continue
        best[change] = total[change]
        source_view = stack.argmax(axis=0)
        for i, (axis, _, region) in enumerate(views):
            chosen = change & (source_view == i)
            if not chosen.any():
                continue
            point = distance_transform_edt(~region, return_distances=False, return_indices=True)
            sample = sections[axis][tuple(point)]
            q[chosen] = np.broadcast_to(np.expand_dims(sample, axis), base.shape)[chosen]
    return q


def evaluate(q, valid, truth, nominal):
    positions = tuple(round(p * (n - 1) / 63) for p, n in zip(nominal, valid.shape))
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    estimated, offset_cost = rank_offsets(sections, masks, count=1)[0]
    nearest = nearest_planes(sections, masks, estimated)
    tracks, local = section_tracks(sections, masks, estimated)
    curves = axial_survival(local, valid.shape)
    widths = np.maximum(.5, SMOOTHING_FRACTION * np.array([1 + 2 * curve[1:].sum() for curve in curves]))
    pooled_curve = np.mean([np.pad(c, (0, max(map(len, curves)) - len(c))) for c in curves], axis=0)
    isotropic = np.repeat(float(np.exp(np.log(widths).mean())), 3)
    prediction, support = transported_planes(sections, masks, estimated, nearest, tracks)
    candidates = {"nearest": nearest[0], "transport": prediction}
    for label, length, kernel, consensus in (
        ("single_directional", curves, widths, False),
        ("sum_isotropic", [pooled_curve] * 3, isotropic, True),
        ("sum_directional", curves, widths, True),
    ):
        candidates[label] = grain_votes(sections, masks, tracks, estimated, nearest, length, kernel, consensus)
    hidden = ~geometry_exposure(valid.shape, positions)
    for axis, position in enumerate(estimated):
        locked = masks[axis] & support.take(position, axis)
        expected = nearest[0].take(position, axis)[locked]
        for field in candidates.values():
            np.testing.assert_array_equal(field.take(position, axis)[locked], expected)
    partitions = {name: segment_grains(field, support, threshold=5., min_voxels=16)[0]
                  for name, field in candidates.items()}
    common = valid & (truth > 0) & np.logical_and.reduce([part > 0 for part in partitions.values()])
    scores = {}
    for name, field in candidates.items():
        part = partitions[name]
        scores[name] = {
            **score(field, part, q, truth, common, hidden),
            "hidden_texture_l1": texture_l1(field, q, hidden & common),
            "hidden_indexed_coverage": float((part > 0)[hidden & valid & (truth > 0)].mean()),
        }
    return {
        "true_position_zyx": positions, "estimated_position_zyx": estimated,
        "offset_intersection_cost_deg": offset_cost, "widths_zyx": widths.tolist(),
        "common_hidden_voxels": int((common & hidden).sum()), "scores": scores,
    }


def main():
    data = {"smoothing_fraction": SMOOTHING_FRACTION, "specimens": []}
    for name, origin, arrays in cases():
        if name not in (*LABDCT_TEST, "BeladiFerrite"):
            continue
        entry = {"name": name, "origin_zyx": origin,
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "rows": []}
        data["specimens"].append(entry)
        for nominal in (*POSITIONS, *CHECK_POSITIONS):
            row = evaluate(*arrays, nominal)
            entry["rows"].append(row)
            print(name, row["true_position_zyx"], row["estimated_position_zyx"],
                  {m: round(s["face_f1"], 4) for m, s in row["scores"].items()}, flush=True)
            temporary = OUTPUT.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
