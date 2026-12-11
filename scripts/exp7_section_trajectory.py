"""Frozen multi-section trajectory and shape extrapolation blind replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp4_external import sha256
from exp4_linked_sections import sampled_c2
from exp4_observed import cr, mx, track_sections
from exp7_cap_selection import PRIMARY, ROOT, score_path
from exp7_endpoint_paths import cases
from exp7_ia_interior import verify_code
from advected import interpolate_tracks
from section_flow import orientations_from_sections
from linked_sections import linked_sections
from section_trajectory import trajectory_labels


def evaluate(q, valid, reference, keep, *, hcp=False):
    if hcp:
        from hexagonal import disorientation, section_tracks, transport_orientations
        tracker, orient, rotation_error = section_tracks, transport_orientations, disorientation
    else:
        tracker, orient, rotation_error = track_sections, orientations_from_sections, cr.misorientation_angle
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    tracks = tracker(measured, valid[keep])
    candidates = trajectory_labels(tracks, keep, valid.shape)
    centroid, _ = interpolate_tracks(tracks, keep, valid.shape, transport=True, chords=False)
    np.testing.assert_array_equal(candidates["linear"], centroid)
    candidates["linked_centroid"] = linked_sections(measured, tracks, keep, valid.shape)
    hidden = np.ones_like(valid)
    hidden[keep] = False
    common = valid & (reference > 0)
    for labels in candidates.values():
        np.testing.assert_array_equal(labels[keep], tracks)
        common &= labels > 0
    use = common & hidden
    target = sampled_c2(reference, common, hidden)
    metrics = {}
    for name, labels in candidates.items():
        prediction = orient(measured, tracks, keep, labels)
        err = rotation_error(prediction[use], q[use])
        faces = mx.interface_face_scores(labels, reference, common, hidden)
        c2 = sampled_c2(labels, common, hidden) - target
        metrics[name] = {"hidden_deg": float(err.mean()), "face_f1": faces["exact_f1_micro"],
                         "face_f1_zyx": [v["exact_f1"] for v in faces["axes"].values()],
                         "hidden_c2_rmse_zyx": np.sqrt(np.mean(c2**2, axis=1)).tolist(),
                         "coverage": float((labels[valid & hidden] > 0).mean()),
                         "label_changes_from_linear": int(np.count_nonzero(use & (labels != centroid)))}
    return {"shared_hidden_voxels": int(use.sum()), "metrics": metrics}


def hcp_cases():
    from exp7_hcp_ti64_r3 import CATALOG, X_RANGE, Y_RANGE
    from grains import merge_small_grains
    from hexagonal import components, register_hexagonal
    source = json.loads(CATALOG.read_text(encoding="utf-8"))
    report = json.loads((ROOT / "linked_sections_Ti64R3_HCP_4x.json").read_text(encoding="utf-8"))
    if report["source_catalog_sha256"] != sha256(CATALOG):
        raise ValueError("Frozen HCP input changed")
    raw_q, raw_mask = [], []
    for row in source["rows"]:
        path = Path(row["cache"])
        if sha256(path) != row["cache_sha256"]:
            raise ValueError(f"HCP layer changed: {path}")
        with np.load(path, allow_pickle=False) as file:
            raw_q.append(file["quat"])
            raw_mask.append(file["mask"])
    y, x0 = report["origin_yx"]
    q, m, shifts = register_hexagonal(np.stack(raw_q), np.stack(raw_mask), np.asarray(report["keep"]),
                                       y - Y_RANGE[0], x0 - X_RANGE[0])
    np.testing.assert_array_equal(shifts, report["registration_shifts_yx"])
    for row in report["windows"]:
        origin = row["origin_yx_on_nominal_raster"]
        x = origin[1] - x0
        orientations, mask = q[:, :, x:x + 64], m[:, :, x:x + 64]
        labels = merge_small_grains(components(orientations, mask), mask, min_voxels=16)
        yield (0, *origin), (orientations, mask, labels)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--specimen", choices=(*PRIMARY, "Ti64R3_HCP"), required=True)
    args = cli.parse_args()
    specimen = args.specimen
    keep = verify_code()
    hcp = specimen == "Ti64R3_HCP"
    source = score_path(specimen)
    data = json.loads(source.read_text(encoding="utf-8"))
    if "keep" in data:
        np.testing.assert_array_equal(keep, data["keep"])
    result = {"specimen": specimen, "window_source_sha256": sha256(source), "keep": keep.tolist(), "windows": []}
    output = ROOT / f"section_trajectory_{specimen}_4x.json"
    samples = hcp_cases() if hcp else cases(specimen, data)
    for origin, arrays in samples:
        row = {"origin_zyx": origin, **evaluate(*arrays, keep, hcp=hcp)}
        result["windows"].append(row)
        print(specimen, origin, {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 4))
                                for k, v in row["metrics"].items()}, flush=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
