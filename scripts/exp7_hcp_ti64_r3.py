"""Independent hexagonal Ti64 reconstruction on bounded measured CTF windows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp3_directional_pair_moments import axis_inputs, extrapolation_width
from exp4_external import sha256
from exp4_observed import mx, rc
from exp4_section_flow import sampled_c2
from advected import interpolate_tracks
from grains import merge_small_grains
from hexagonal import components, disorientation, register_hexagonal, section_tracks, transport_orientations
from linked_sections import linked_sections
from prep_hcp_ti64_r3 import CATALOG, X_RANGE, Y_RANGE


SIDE = 64
Y_CANDIDATES = (32, 48)
ORIGIN_X = 24
X_TILES = tuple(range(0, 384, SIDE))


def strip_origin(anchor):
    scores = {y: [float(anchor[y - Y_RANGE[0]:y - Y_RANGE[0] + SIDE,
                               ORIGIN_X - X_RANGE[0] + x:ORIGIN_X - X_RANGE[0] + x + SIDE].mean())
                  for x in X_TILES] for y in Y_CANDIDATES}
    return max(Y_CANDIDATES, key=lambda y: (sum(f >= .8 for f in scores[y]), sum(scores[y]))), scores


def evaluate(q, mask, truth, keep, *, spacing_zyx=(.1, .1, .1)):
    measured = q[keep].copy()
    tracks = section_tracks(measured, mask[keep])
    nearest = np.abs(np.arange(len(q))[:, None] - keep).argmin(axis=1)
    centroid, _ = interpolate_tracks(tracks, keep, mask.shape, transport=True, chords=False)
    linked = linked_sections(measured, tracks, keep, mask.shape)
    variants = {
        "nearest": (measured[nearest], tracks[nearest]),
        "centroid_local_q": (transport_orientations(measured, tracks, keep, centroid), centroid),
        "linked_centroid": (transport_orientations(measured, tracks, keep, linked), linked),
    }
    hidden = np.ones_like(mask)
    hidden[keep] = False
    common = mask & (truth > 0)
    for u, labels in variants.values():
        np.testing.assert_array_equal(u[keep], measured)
        common &= labels > 0
    use = common & hidden
    target = sampled_c2(truth, common, hidden)
    results = {}
    for name, (u, labels) in variants.items():
        angle = disorientation(u[use], q[use])
        c2 = sampled_c2(labels, common, hidden) - target
        faces = mx.interface_face_scores(labels, truth, common, hidden, spacing=spacing_zyx)
        results[name] = {"hidden_deg": float(angle.mean()), "face_f1": faces["exact_f1_micro"],
                         "above15": float(np.mean(angle > 15)),
                         "hidden_c2_rmse_zyx": np.sqrt(np.mean(c2**2, axis=1)).tolist(),
                         "coverage": float((labels[mask & hidden] > 0).mean())}
    return {"common_hidden_voxels": int(use.sum()), "metrics": results}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--rate", type=int, choices=(2, 4, 8), required=True)
    rate = cli.parse_args().rate
    source = json.loads(CATALOG.read_text(encoding="utf-8"))
    orientations, indexed = [], []
    for row in source["rows"]:
        path = Path(row["cache"])
        if sha256(path) != row["cache_sha256"]:
            raise ValueError(f"Changed CTF orientation strip: {path}")
        with np.load(path, allow_pickle=False) as f:
            orientations.append(f["quat"])
            indexed.append(f["mask"])
    keep = rc.known_slices(len(indexed), rate)
    if 32 not in keep or source["source_layers"][32] != 108:
        raise ValueError("Physical strip selection requires the declared exposed source layer")
    y, selection = strip_origin(indexed[32])
    q, mask, shifts = register_hexagonal(np.stack(orientations), np.stack(indexed), keep,
                                          y - Y_RANGE[0], ORIGIN_X - X_RANGE[0])
    report = {"source_catalog_sha256": sha256(CATALOG), "sample": "Ti-6Al-4V R3, indexed alpha only",
              "registered_steps_um_zyx": [.1, .1, .1], "origin_yx": [y, ORIGIN_X],
              "source_anchor_layer_108_window_indexing": selection, "registration_shifts_yx": shifts.tolist(),
              "keep": keep.tolist(), "rate": rate, "windows": [], "skipped": []}
    output = Path(f"results/exp4/linked_sections_Ti64R3_HCP_{rate}x.json")
    for x in X_TILES:
        p, m = q[:, :, x:x + SIDE], mask[:, :, x:x + SIDE]
        fraction = float(m.mean())
        result = {"origin_yx_on_nominal_raster": [y, ORIGIN_X + x], "indexed_fraction": fraction}
        if fraction < .8:
            report["skipped"].append(result)
        else:
            truth = merge_small_grains(components(p, m), m, min_voxels=16)
            result.update(evaluate(p, m, truth, keep))
            if rate == 4:
                envelopes = []
                for axis in range(3):
                    pairs, measured, lower, upper, columns = axis_inputs(truth, axis)
                    budgets = tuple(map(int, columns.sum(axis=(1, 2))))
                    weights = np.arange(1, len(pairs) + 1) ** 2
                    if budgets != (int(measured.sum()), int(measured @ weights)):
                        raise ValueError("HCP voxel-group and lag sums differ")
                    envelopes.append(extrapolation_width(pairs, measured, lower, upper, budgets))
                result["hcp_directional_envelopes_zyx"] = envelopes
            report["windows"].append(result)
        print(rate, result["origin_yx_on_nominal_raster"], round(fraction, 4),
              {k: (round(v["hidden_deg"], 3), round(v["face_f1"], 4)) for k, v in result.get("metrics", {}).items()},
              flush=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
