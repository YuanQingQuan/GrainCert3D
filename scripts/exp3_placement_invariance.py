"""Rigid equal-shape grain exchanges: geometric C2 invariant, texture C2 free.

This is the constructive placement witness that completes the covariogram
identity of ``exp2_shape_covariogram``.  That identity shows the same-grain
pair count at lag k equals the sum of independently translated grain
covariograms, so it depends only on the multiset of grain shapes, not on where
the grains sit.  Here we realise the contrapositive on real windows: exchange
the positions of two grains that have identical occupied shape (up to
translation) and lie far enough from the window edge.  Every grain shape, the
valid mask, and the geometric same-grain count at every lag are preserved
exactly; only the orientation-to-position assignment changes, so the
orientation two-point correlation is free to move.

Together with ``exp3_equal_volume_swaps`` (orientation assignment at fixed
geometry, gated by contacts) and the voxel-exchange stress test (shape change),
this separates the local->global map into three independent channels:
  shape change      -> geometric C2 moves (bounded by symmetric difference);
  orientation swap  -> texture C2 moves, geometric C2 fixed (contact-gated);
  placement swap    -> geometric C2 fixed, texture C2 moves (ungated).
No hidden truth is used to choose any exchange; the hidden field is only read
afterwards to report the realised band.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crystal as cr
from observed import track_orientations
from exp3_equal_volume_swaps import read_window, pair_endpoints


MATERIALS = ("PureIron", "E309L", "SmallIN100", "BeladiFerrite", "NIST_IN718")
LAGS = (1, 2, 4, 8, 16)
TEXTURE_LAG = 8
TRIALS = 64


def grain_shapes(labels):
    """Per-grain occupied shape and origin.

    No interior margin is required: the same-grain count #{x in S : x+k in S}
    depends only on the internal structure of the occupied set S and is exactly
    translation invariant, because the condition x+k in S already forces both
    endpoints inside S (hence inside the window).  Clipped edge grains are
    therefore exchangeable too, provided two grains share an identical occupied
    array (same bbox shape and same voxel pattern).
    """
    boxes = ndi.find_objects(labels)
    shapes = {}
    for index, box in enumerate(boxes):
        grain = index + 1
        if box is None:
            continue
        occupied = labels[box] == grain
        origin = np.array([s.start for s in box])
        key = (occupied.shape, occupied.tobytes())
        shapes[grain] = {"occupied": occupied, "origin": origin, "key": key}
    return shapes


def exchangeable_pairs(shapes):
    """Disjoint pairs of grains sharing an identical occupied shape."""
    groups = {}
    for grain, info in shapes.items():
        groups.setdefault(info["key"], []).append(grain)
    pairs = []
    for members in groups.values():
        for i in range(0, len(members) - 1, 2):
            pairs.append((members[i], members[i + 1]))
    return pairs


def swap_positions(labels, shapes, active_pairs):
    """Rigidly exchange the voxel positions of each active equal-shape pair."""
    out = labels.copy()
    for a, b in active_pairs:
        oa, ob = shapes[a]["origin"], shapes[b]["origin"]
        occ = shapes[a]["occupied"]
        box_a = tuple(slice(int(o), int(o + n)) for o, n in zip(oa, occ.shape))
        box_b = tuple(slice(int(o), int(o + n)) for o, n in zip(ob, occ.shape))
        out[box_a] = np.where(occ, b, out[box_a])
        out[box_b] = np.where(occ, a, out[box_b])
    return out


def geometric_counts(labels):
    return {(axis, lag): int(((left > 0) & (left == right)).sum())
            for axis in range(3) for lag in LAGS
            for left, right in [pair_endpoints(labels, axis, lag)]}


def texture_fraction(labels, q, axis, lag):
    left, right = pair_endpoints(labels, axis, lag)
    keep = (left > 0) & (right > 0)
    if not keep.any():
        return None
    angle = cr.misorientation_angle(q[left[keep]], q[right[keep]])
    return float((angle < 5.0).mean())


def main():
    rng = np.random.default_rng(827341)
    records = []
    for material in MATERIALS:
        quat, labels, _ = read_window(material)
        q = track_orientations(quat, labels)
        shapes = grain_shapes(labels)
        pairs = exchangeable_pairs(shapes)
        base_geom = geometric_counts(labels)
        base_tex = {(axis, TEXTURE_LAG): texture_fraction(labels, q, axis, TEXTURE_LAG)
                    for axis in range(3)}
        geom_band = {key: [val, val] for key, val in base_geom.items()}
        tex_band = {key: [val, val] for key, val in base_tex.items() if val is not None}
        invariant = True
        for _ in range(TRIALS):
            active = [pair for pair in pairs if rng.random() < 0.5]
            swapped = swap_positions(labels, shapes, active)
            geom = geometric_counts(swapped)
            for key, val in geom.items():
                invariant &= val == base_geom[key]
                geom_band[key] = [min(geom_band[key][0], val), max(geom_band[key][1], val)]
            for axis in range(3):
                val = texture_fraction(swapped, q, axis, TEXTURE_LAG)
                if val is None:
                    continue
                key = (axis, TEXTURE_LAG)
                tex_band[key] = [min(tex_band[key][0], val), max(tex_band[key][1], val)]
        rec = {
            "material": material,
            "grains": len(shapes),
            "exchangeable_pairs": len(pairs),
            "trials": TRIALS,
            "geometric_invariant_exact": bool(invariant),
            "geometric_band_lag8": {str(axis): geom_band[(axis, 8)] for axis in range(3)},
            "texture_band_lag8": {str(axis): tex_band.get((axis, TEXTURE_LAG)) for axis in range(3)},
            "texture_width_lag8": {str(axis): (tex_band[(axis, TEXTURE_LAG)][1] - tex_band[(axis, TEXTURE_LAG)][0])
                                   if (axis, TEXTURE_LAG) in tex_band else None for axis in range(3)},
        }
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    out = {"lags": list(LAGS), "texture_lag": TEXTURE_LAG, "trials": TRIALS, "materials": records}
    path = Path("results/exp3/placement_invariance.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()