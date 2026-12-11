"""Score sparse EBSD reconstruction against independently measured LabDCT."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zlib

import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt

from exp4_external import sha256
from exp4_linked_sections import reconstruct
from exp4_observed import cr, load_reference, mx, rc
from exp4_section_flow import sampled_c2
from exp7_pure_iron_dct import CRC32, SHA, UNCOMPRESSED_SIZE, get_member


REGISTRATION = Path("results/exp4/pure_iron_cross_modality_registration_reverse.json")
OUTPUT = Path("results/exp4/pure_iron_cross_modality_4x.json")
SIDE = 32
SPACING = (3.5,) * 3


def sample_reference(fields, origin, rotation, shift, signs):
    indices = np.indices((SIDE,) * 3).reshape(3, -1).T + origin
    mapped = np.rint(indices @ rotation.T + shift).astype(int)
    lo, hi = mapped.min(axis=0), mapped.max(axis=0) + 1
    if np.any(lo < 0) or np.any(hi > fields["GrainID"].shape):
        raise ValueError("Frozen window falls outside the LabDCT volume")
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    local = tuple((mapped - lo).reshape((SIDE,) * 3 + (3,)).transpose(3, 0, 1, 2))
    labels = fields["GrainID"][crop][local]
    phase = fields["Phases"][crop][local]
    mask = fields["Mask"][crop][local]
    raw = fields["Quats"][crop][local][..., [3, 0, 1, 2]] * signs
    norm = np.linalg.norm(raw, axis=-1)
    valid = (labels > 0) & (mask > 0) & (phase == 1) & (norm > 0)
    raw[valid] /= norm[valid, None]
    return raw, valid, labels


def score(pred, labels, reference_q, reference_labels, common, hidden):
    use = common & hidden
    angle = cr.misorientation_angle(pred[use], reference_q[use])
    faces = mx.interface_face_scores(labels, reference_labels, common, hidden, spacing=SPACING)
    tolerance = [row["tolerant_f1"] for row in faces["axes"].values() if "tolerant_f1" in row]
    delta = sampled_c2(labels, common, hidden) - sampled_c2(reference_labels, common, hidden)
    return {
        "mean_deg": float(angle.mean()),
        "median_deg": float(np.median(angle)),
        "within_5deg": float(np.mean(angle <= 5)),
        "exact_face_f1": faces["exact_f1_micro"],
        "tolerant_face_f1_axis_mean": float(np.mean(tolerance)) if tolerance else None,
        "c2_rmse": float(np.sqrt(np.mean(delta**2))),
    }


def measured_agreement_by_distance(ebsd_q, ebsd_labels, dct_q, dct_labels, common, hidden):
    """Stratify by distance from the union of measured interfaces."""
    boundary = np.zeros_like(common)
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        face = common[a] & common[b] & (
            (ebsd_labels[a] != ebsd_labels[b]) | (dct_labels[a] != dct_labels[b])
        )
        boundary[a] |= face
        boundary[b] |= face
    use = common & hidden
    angle = cr.misorientation_angle(ebsd_q[use], dct_q[use])
    distance = distance_transform_edt(~boundary, sampling=SPACING)[use] if boundary.any() else np.full(
        angle.shape, np.inf)
    return {
        name: {"count": int(band.sum()), "above_5deg_count": int((angle[band] > 5).sum())}
        for name, band in (
            ("up_to_3p5_um", distance <= 3.5),
            ("over_3p5_up_to_7_um", (distance > 3.5) & (distance <= 7)),
            ("over_7_um", distance > 7),
        )
    }


def main():
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    ebsd_sha = sha256(Path("data/raw/datasetA/PureIron.h5ebsd"))
    if (not registration["reversed_ebsd_acquisition_order"]
            or registration["calibration_z_stop"] != 40
            or registration["ebsd_source_sha256"] != ebsd_sha
            or registration["dct_compressed_sha256"] != SHA):
        raise ValueError("Unexpected frozen registration or source")
    fit = registration["end_restricted_geometry_holdout"]
    rotation = np.array(fit["chosen_spatial_zyx"])
    shift = np.array(fit["chosen_translation_zyx"])
    frame = np.array(fit["chosen_orientation_rotation_wxyz"])
    signs = np.array(registration["dct_quaternion_signs"])
    q, valid, labels = (field[::-1] for field in load_reference("PureIron"))
    centre = ((valid.shape[1] - 2 * SIDE) // 2, (valid.shape[2] - 2 * SIDE) // 2)
    keep = rc.known_slices(SIDE, 4)
    hidden = np.ones((SIDE,) * 3, dtype=bool)
    hidden[keep] = False
    raw = zlib.decompress(get_member(), -zlib.MAX_WBITS)
    if len(raw) != UNCOMPRESSED_SIZE or zlib.crc32(raw) != CRC32:
        raise ValueError("Unexpected decompressed LabDCT member")
    rows = []
    with h5py.File(io.BytesIO(raw), "r") as h5:
        fields = h5["DataContainers/PureIron/CellData"]
        for dy, dx in ((0, 0), (0, SIDE), (SIDE, 0), (SIDE, SIDE)):
            origin = (40, centre[0] + dy, centre[1] + dx)
            tile = tuple(slice(i, i + SIDE) for i in origin)
            ebsd_q, ebsd_valid, ebsd_labels = q[tile], valid[tile], labels[tile]
            observed_valid = ebsd_valid[keep]
            row = {"origin_zyx_reversed_ebsd": origin,
                   "observed_indexed_fraction": float(observed_valid.mean())}
            rows.append(row)
            if observed_valid.mean() < .8:
                row["skipped"] = "observed EBSD indexing below 0.8"
                continue
            measured = ebsd_q[keep].copy()
            measured[~observed_valid] = (1, 0, 0, 0)
            candidates = reconstruct(measured, observed_valid, keep, ebsd_valid.shape)
            dct_q, dct_valid, dct_labels = sample_reference(fields, origin, rotation, shift, signs)
            common = ebsd_valid & (ebsd_labels > 0) & dct_valid
            row["eligible_hidden_voxels"] = int((common & hidden).sum())
            for pred, pred_labels, _ in candidates.values():
                np.testing.assert_array_equal(pred[keep], measured)
                common &= pred_labels > 0
            row["paired_hidden_voxels"] = int((common & hidden).sum())
            if not row["paired_hidden_voxels"]:
                row["skipped"] = "no common hidden support"
                continue
            ebsd_q_in_dct = cr.quat_mul(frame, ebsd_q)
            row["measured_ebsd_vs_dct"] = score(
                ebsd_q_in_dct, ebsd_labels, dct_q, dct_labels, common, hidden)
            row["measured_agreement_by_distance"] = measured_agreement_by_distance(
                ebsd_q_in_dct, ebsd_labels, dct_q, dct_labels, common, hidden)
            row["reconstruction"] = {
                name: {
                    "vs_dct": score(cr.quat_mul(frame, pred), lab, dct_q, dct_labels, common, hidden),
                    "vs_ebsd": score(pred, lab, ebsd_q, ebsd_labels, common, hidden),
                    "seconds": elapsed,
                }
                for name, (pred, lab, elapsed) in candidates.items()
            }
            print(f"{origin}: {row['paired_hidden_voxels']} paired hidden voxels", flush=True)
    result = {"registration_sha256": sha256(REGISTRATION), "registration": fit,
              "ebsd_source_sha256": ebsd_sha, "dct_compressed_sha256": SHA,
              "nominal_spacing_um_zyx": SPACING, "window_side": SIDE,
              "observed_local_z": keep.tolist(), "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
