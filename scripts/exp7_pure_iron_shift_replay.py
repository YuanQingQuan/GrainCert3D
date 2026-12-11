"""Fit bounded LabDCT shifts on calibration interfaces and replay on held-out EBSD."""
from __future__ import annotations

import argparse
import io
from itertools import product
import json
from pathlib import Path
import zlib

import h5py
import numpy as np
from scipy.ndimage import minimum_filter

from exp4_external import sha256
from exp4_linked_sections import reconstruct
from exp4_observed import cr, load_reference, rc
from exp7_pure_iron_cross_score import REGISTRATION, SIDE, SPACING, score
from exp7_pure_iron_dct import CRC32, SHA, UNCOMPRESSED_SIZE, get_member


OUTPUT_DIR = Path("results/exp4")
PAIRS = tuple((tuple(slice(None, -1) if dim == axis else slice(None) for dim in range(3)),
               tuple(slice(1, None) if dim == axis else slice(None) for dim in range(3)))
              for axis in range(3))


class ReferenceWindow:
    def __init__(self, fields, origin, rotation, shift, radius):
        index = np.moveaxis(np.indices((SIDE,) * 3), 0, -1) + origin
        target = np.rint(index @ rotation.T + shift).astype(int)
        lo = target.min(axis=(0, 1, 2)) - radius
        hi = target.max(axis=(0, 1, 2)) + radius + 1
        if np.any(lo < 0) or np.any(hi > fields["GrainID"].shape):
            raise ValueError("Translation search would leave the LabDCT volume")
        region = tuple(slice(a, b) for a, b in zip(lo, hi))
        self.labels, phase, mask, self.raw = (
            fields[name][region] for name in ("GrainID", "Phases", "Mask", "Quats"))
        indexed = (self.labels > 0) & (phase == 1) & (mask > 0) & np.any(self.raw != 0, axis=-1)
        self.index = np.moveaxis(target - lo, -1, 0)
        self.valid_all = minimum_filter(indexed, 2 * radius + 1, mode="constant")[tuple(self.index)]

    def partition(self, offset):
        return self.labels[tuple(self.index + offset[:, None, None, None])]

    def orientations(self, offset, signs):
        q = self.raw[tuple(self.index + offset[:, None, None, None])][..., [3, 0, 1, 2]] * signs
        q[self.valid_all] /= np.linalg.norm(q[self.valid_all], axis=-1)[:, None]
        return q


def tile(volume, origin):
    return volume[tuple(slice(i, i + SIDE) for i in origin)]


def face_counts(labels, orientations, common, reference, offsets):
    eligible = [(common[a] & common[b]) for a, b in PAIRS]
    if orientations is None:
        measured = [(labels[a] != labels[b])[use] for (a, b), use in zip(PAIRS, eligible)]
    else:
        measured = [cr.misorientation_angle(orientations[a][use], orientations[b][use]) > 5
                    for (a, b), use in zip(PAIRS, eligible)]
    eb_count = sum(int(faces.sum()) for faces in measured)
    table = []
    for offset in offsets:
        dct = reference.partition(offset)
        faces = [(dct[a] != dct[b])[use] for (a, b), use in zip(PAIRS, eligible)]
        matches = sum(int((a & b).sum()) for a, b in zip(measured, faces))
        table.append((2 * matches, eb_count + sum(int(b.sum()) for b in faces)))
    return np.array(table)


def best_index(counts):
    if np.any(counts[:, 1] == 0):
        raise ValueError("Calibration window has no scoreable interfaces")
    return int(np.argmax(counts[:, 0] / counts[:, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=int, choices=(4, 8), default=4)
    parser.add_argument("--ebsd-angle", action="store_true", help="Fit using calibrated raw EBSD jumps >5 degrees")
    args = parser.parse_args()
    radius = args.radius
    offsets = np.array(sorted(product(range(-radius, radius + 1), repeat=3),
                              key=lambda v: sum(x * x for x in v)))
    suffix = "" if radius == 4 else f"_radius{radius}"
    stem = "pure_iron_residual_shift_4x_angle" if args.ebsd_angle else "pure_iron_residual_shift_4x"
    output = OUTPUT_DIR / f"{stem}{suffix}.json"
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    ebsd_sha = sha256(Path("data/raw/datasetA/PureIron.h5ebsd"))
    if (not registration["reversed_ebsd_acquisition_order"]
            or registration["calibration_z_stop"] != 40
            or registration["ebsd_source_sha256"] != ebsd_sha
            or registration["dct_compressed_sha256"] != SHA):
        raise ValueError("Unexpected registration or source")
    fit = registration["end_restricted_geometry_holdout"]
    rotation = np.array(fit["chosen_spatial_zyx"])
    shift = np.array(fit["chosen_translation_zyx"])
    frame = np.array(fit["chosen_orientation_rotation_wxyz"])
    signs = np.array(registration["dct_quaternion_signs"])
    registration_sha = sha256(REGISTRATION)
    smaller_shift_index = None
    if radius == 8:
        smaller = json.loads((OUTPUT_DIR / f"{stem}.json").read_text(encoding="utf-8"))
        if (smaller["registration_sha256"] != registration_sha
                or smaller["ebsd_source_sha256"] != ebsd_sha
                or smaller["dct_compressed_sha256"] != SHA
                or smaller["radius_voxels"] != 4):
            raise ValueError("Smaller-radius result uses a different calibration protocol")
        offset = smaller["rows"][0]["variants"]["global"]["offset_native_dct_zyx"]
        smaller_shift_index = int(np.flatnonzero(np.all(offsets == offset, axis=1)).item())
    q, valid, lab = (volume[::-1] for volume in load_reference("PureIron"))
    centre = ((valid.shape[1] - 2 * SIDE) // 2, (valid.shape[2] - 2 * SIDE) // 2)
    lateral = [(centre[0] + y, centre[1] + x) for y, x in product((0, SIDE), repeat=2)]
    keep = rc.known_slices(SIDE, 4)
    hidden = np.ones((SIDE,) * 3, dtype=bool)
    hidden[keep] = False
    raw = zlib.decompress(get_member(), -zlib.MAX_WBITS)
    if len(raw) != UNCOMPRESSED_SIZE or zlib.crc32(raw) != CRC32:
        raise ValueError("Unexpected decompressed LabDCT member")
    rows = []
    with h5py.File(io.BytesIO(raw), "r") as h5:
        fields = h5["DataContainers/PureIron/CellData"]
        calibration = []
        for yx in lateral:
            origin = (8, *yx)
            reference = ReferenceWindow(fields, origin, rotation, shift, radius)
            labels = tile(lab, origin)
            common = tile(valid, origin) & reference.valid_all
            orientations = tile(q, origin) if args.ebsd_angle else None
            if orientations is None:
                common &= labels > 0
            calibration.append(face_counts(labels, orientations, common, reference, offsets))
        pooled = np.sum(calibration, axis=0)
        global_best = best_index(pooled)
        print("Calibration translation:", offsets[global_best], flush=True)
        for yx, counts in zip(lateral, calibration):
            local_best = best_index(counts)
            origin = (40, *yx)
            reference = ReferenceWindow(fields, origin, rotation, shift, radius)
            labels = tile(lab, origin)
            ebsd_valid = tile(valid, origin)
            ebsd_q = tile(q, origin)
            measured = ebsd_q[keep].copy()
            measured[~ebsd_valid[keep]] = (1, 0, 0, 0)
            common = ebsd_valid & (labels > 0) & reference.valid_all
            candidates = reconstruct(measured, ebsd_valid[keep], keep, common.shape)
            for pred, pred_labels, _ in candidates.values():
                np.testing.assert_array_equal(pred[keep], measured)
                common &= pred_labels > 0
            predictions = {"complete_ebsd": (cr.quat_mul(frame, ebsd_q), labels)}
            predictions.update({name: (cr.quat_mul(frame, pred), pred_labels)
                                for name, (pred, pred_labels, _) in candidates.items()})
            variants = {}
            choices = [("original", 0), ("global", global_best), ("local", local_best)]
            if smaller_shift_index is not None:
                choices.append(("global_from_radius4", smaller_shift_index))
            for name, index in choices:
                offset = offsets[index]
                dct_q = reference.orientations(offset, signs)
                dct_labels = reference.partition(offset)
                variants[name] = {
                    "offset_native_dct_zyx": offset.tolist(),
                    "calibration_face_f1": float(counts[index, 0] / counts[index, 1]),
                    "holdout": {method: score(pred, pred_labels, dct_q, dct_labels, common, hidden)
                                for method, (pred, pred_labels) in predictions.items()},
                }
            rows.append({"holdout_origin_zyx": origin,
                         "paired_hidden_voxels": int((common & hidden).sum()), "variants": variants})
            print(origin, {name: round(row["holdout"]["complete_ebsd"]["exact_face_f1"], 4)
                           for name, row in variants.items()}, flush=True)
    result = {"registration_sha256": registration_sha, "ebsd_source_sha256": ebsd_sha,
              "dct_compressed_sha256": SHA, "spacing_um": SPACING, "radius_voxels": radius,
              "calibration_target": "local_ebsd_jump_gt_5deg" if args.ebsd_angle else "ebsd_partition",
              "calibration_z_half_open": [8, 40], "holdout_z_half_open": [40, 72],
              "calibration_pooled_f1_zero": float(pooled[0, 0] / pooled[0, 1]),
              "calibration_pooled_f1_global": float(pooled[global_best, 0] / pooled[global_best, 1]),
              "rows": rows}
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
