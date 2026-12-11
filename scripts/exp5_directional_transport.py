"""Factor plane ownership and cross-plane transport on disjoint EBSD windows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr, mx
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_observed import nearest_planes, rank_offsets
from exp5_section_reach import off_axis_errors, sample
from exp5_stereology import CHECK_POSITIONS, POSITIONS, clamped_plane_mask, cut_probabilities
from grains import segment_grains
from section_reach import directional_chord_scales


WINDOWS = {
    "E309L": ("E309L", (44, 4, 52)),
    "AA6014_NoIA": ("AA6014_NoIA_remote", (0, 0, 256)),
    "AA6014_IA_interior": ("AA6014_IA_interior", (0, 0, 256)),
    "NIST_IN718": ("NIST_IN718", (0, 0, 0)),
    "BeladiFerrite": ("BeladiFerrite_full", (0, 128, 128)),
    "Zircaloy4Nb_beta": ("Zircaloy4Nb_beta_visible_301_264_8", (0, 0, 0)),
}


def shared_lattice_offsets(sections, masks):
    """Place ideal recuts whose overlapping pixels share a raster and indexing mask."""
    z, y, x = sections
    mz, my, mx_ = masks

    def pair(a, b, ma, mb):
        paired = ma[:, None] & mb[None, :]
        matching = np.all(a[:, None] == b[None, :], axis=-1)
        contradictions = ((ma[:, None] ^ mb[None, :]) | (paired & ~matching)).sum(axis=-1)
        return contradictions.T, (paired & matching).sum(axis=-1).T

    yz = pair(z, y, mz, my)
    xz = pair(z.transpose(1, 0, 2), x, mz.T, mx_)
    xy = pair(y.transpose(1, 0, 2), x.transpose(1, 0, 2), my.T, mx_.T)
    bad, matches = (a[:, :, None] + b[:, None, :] + c[None, :, :] for a, b, c in zip(yz, xz, xy))
    compatible = bad == bad.min()
    max_matches = int(matches[compatible].max())
    best = np.flatnonzero(compatible & (matches == max_matches))
    position = tuple(map(int, np.unravel_index(best[0], bad.shape)))
    return position, {"contradictions": int(bad[position]), "matching_pixels": max_matches,
                      "compatible_offsets": int(compatible.sum()), "tied_best_offsets": int(len(best))}


def evaluate(q, mask, reference, positions, *, strict_hidden=False, shared_lattice=False):
    sections = [q.take(position, axis) for axis, position in enumerate(positions)]
    masks = [mask.take(position, axis) for axis, position in enumerate(positions)]
    estimated, cost = (shared_lattice_offsets(sections, masks) if shared_lattice else
                       rank_offsets(sections, masks, count=1)[0])
    tracks, labels = section_tracks(sections, masks, estimated)
    directional = 1 / directional_chord_scales(labels)
    hazard = -np.log1p(-cut_probabilities(labels))
    metrics_by_scale = {"unit": (1., 1., 1.), "chord": directional, "crossing": hazard}
    predictions = {}
    for name, scale in metrics_by_scale.items():
        nearest = nearest_planes(sections, masks, estimated, axis_scale=scale)
        predictions[f"{name}_nearest"] = nearest
        predictions[f"{name}_transport"] = transported_planes(sections, masks, estimated, nearest, tracks, scale)
    fixed = clamped_plane_mask(mask.shape, masks, estimated)
    common = mask & (reference > 0)
    reconstructed = {}
    for name, (prediction, support) in predictions.items():
        np.testing.assert_array_equal(prediction[fixed], predictions["unit_nearest"][0][fixed])
        field, _ = segment_grains(prediction, support, threshold=5., min_voxels=16)
        common &= support & (field > 0)
        reconstructed[name] = prediction, field
    hidden = ~clamped_plane_mask(mask.shape, masks, positions)
    if strict_hidden:
        hidden &= ~fixed
    use = common & hidden
    metrics = {}
    for name, (prediction, field) in reconstructed.items():
        c2_by_axis = long_range_scores(field, reference, common, hidden)
        metrics[name] = {"hidden_deg": float(cr.misorientation_angle(prediction[use], q[use]).mean()),
                         "face_f1": mx.interface_face_scores(field, reference, common, hidden)["exact_f1_micro"],
                         "axial_c2_rmse_13_24": c2_by_axis,
                         "off_axis_c2_rmse": off_axis_errors(field, reference, common, hidden)}
    return {"positions": positions, "estimated_positions": estimated, "offset_cost": cost,
            "axis_scale_zyx": {name: list(scale) for name, scale in metrics_by_scale.items()},
            "shared_hidden_voxels": int(use.sum()), "metrics": metrics}


def window_data(specimen):
    source, origin = WINDOWS[specimen]
    if specimen == "E309L":
        arrays = sample(source, origin, 64)
    else:
        box = tuple(slice(i, i + 64) for i in origin)
        with np.load(f"data/processed/{source}.npz", allow_pickle=False) as archive:
            arrays = tuple(archive[key][box].copy() for key in ("quat", "mask", "lab"))
    assert arrays[0].shape == (64, 64, 64, 4)
    return source, origin, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specimen", choices=WINDOWS, required=True)
    parser.add_argument("--strict-hidden", action="store_true",
                        help="Exclude both actual and placed observation planes from hidden scoring")
    parser.add_argument("--shared-lattice", action="store_true",
                        help="Use exact agreement at intersections for recuts of one indexed lattice")
    args = parser.parse_args()
    specimen = args.specimen
    source, origin, arrays = window_data(specimen)
    result = {"specimen": specimen, "source": source, "origin_zyx": origin,
              "strict_hidden": args.strict_hidden, "shared_lattice_registration": args.shared_lattice,
              "inputs_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays], "runs": []}
    suffix = ("_shared_lattice" if args.shared_lattice else "") + ("_strict_hidden" if args.strict_hidden else "")
    output = Path(f"results/exp5/directional_transport_{specimen}{suffix}.json")
    for positions in (*POSITIONS, *CHECK_POSITIONS):
        row = evaluate(*arrays, positions, strict_hidden=args.strict_hidden, shared_lattice=args.shared_lattice)
        result["runs"].append(row)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(specimen, positions, {k: (round(v["hidden_deg"], 3), round(v["face_f1"], 4))
                                   for k, v in row["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main()
