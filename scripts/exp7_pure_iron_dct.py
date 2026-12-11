"""Run the frozen 4× reconstruction on the paired pure-iron LabDCT measurement."""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import struct
import sys
import zlib

import h5py
import numpy as np
import requests

from exp4_linked_sections import evaluate
from exp4_observed import cr, rc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_audit"))
from remote_zip import get_range


SOURCE = "https://data.mendeley.com/public-api/zip/5vg72jgbcs/download/2"
MEMBER = Path("data/raw/datasetA/DCT-PureIron-InputForD3d.deflate")
SHA = "ca96ca88abf2868196a30e627422c14d7dcdfeebdae16022c82a887e5a971bf3"
START = 544_330_889
COMPRESSED_SIZE = 25_297_426
UNCOMPRESSED_SIZE = 1_239_427_693
CRC32 = 1_124_920_974
OUTPUT = Path("results/exp4/pure_iron_labdct_4x.json")
AUDIT = Path("_audit/mendeley_pure_iron_labdct.json")


def get_member():
    if MEMBER.is_file():
        compressed = MEMBER.read_bytes()
    else:
        with requests.Session() as session:
            head = get_range(SOURCE, 544_330_762, 544_330_791, session)
            if (head[:4] != b"PK\x03\x04"
                    or 544_330_792 + sum(struct.unpack_from("<HH", head, 26)) != START):
                raise ValueError("Published LabDCT ZIP member header changed")
            compressed = get_range(SOURCE, START, START + COMPRESSED_SIZE - 1, session)
    if len(compressed) != COMPRESSED_SIZE or hashlib.sha256(compressed).hexdigest() != SHA:
        raise ValueError("Unexpected compressed LabDCT member")
    return compressed


def convert_orientation(angles, raw):
    """Check vector-first storage and convention against sampled source Euler values."""
    q_euler = cr.euler_to_quat(*np.degrees(angles).T)
    q = raw[:, [3, 0, 1, 2]].astype(np.float64)
    q /= np.linalg.norm(q, axis=1)[:, None]
    signs = np.array([[1, 1, 1, 1], [1, -1, -1, -1]])
    agreement = np.min(np.abs(np.einsum("vi,vi,ki->vk", q_euler, q, signs)), axis=0)
    choice = int(agreement.argmax())
    if agreement[choice] < .999:
        raise ValueError(f"Published Euler and quaternion orientations disagree: {agreement}")
    return signs[choice], float(agreement[choice])


def read_window(fields, origin, side):
    tile = tuple(slice(i, i + side) for i in origin)
    labels, phase, mask = (fields[name][tile] for name in ("GrainID", "Phases", "Mask"))
    raw = fields["Quats"][tile]
    norm = np.linalg.norm(raw, axis=-1)
    support = (labels > 0) & (phase == 1) & (mask > 0) & (norm > 0)
    return raw, support, np.where(support, labels, 0), tile


def main():
    cli = argparse.ArgumentParser()
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--inspect", action="store_true")
    modes.add_argument("--orthogonal", action="store_true")
    args = cli.parse_args()
    destination = OUTPUT.with_name("pure_iron_labdct_orthogonal.json") if args.orthogonal else OUTPUT
    if args.orthogonal:
        from exp5_anchor_acquisition import evaluate as three_sections
    payload = get_member()
    data = zlib.decompress(payload, -15)
    if len(data) != UNCOMPRESSED_SIZE or zlib.crc32(data) != CRC32:
        raise ValueError("LabDCT compressed member failed complete integrity check")
    if not MEMBER.is_file():
        MEMBER.write_bytes(payload)
    with h5py.File(io.BytesIO(data), "r") as h5:
        source = h5["DataContainers/PureIron"]
        fields = source["CellData"]
        shape = fields["GrainID"].shape
        if source["CellEnsembleData/CrystalStructures"][1] != 1:
            raise ValueError("Iron map is not indexed with cubic symmetry")
        spacing_xyz = (source["_SIMPL_GEOMETRY/SPACING"][:] * 1000).tolist()
        centers = tuple(((shape[0] * part // 4) - 32, (shape[1] - 64) // 2, (shape[2] - 64) // 2)
                        for part in (1, 2, 3))
        detail = {"doi": "10.17632/5vg72jgbcs.2", "archive": SOURCE, "compressed_range": [START, START+COMPRESSED_SIZE-1],
                  "compressed_sha256": SHA, "raw_crc32": CRC32, "native_shape_zyx": shape,
                  "spacing_xyz_um": spacing_xyz, "specimen_relationship": "paired with published PureIron 3D-EBSD",
                  "predetermined_64_centers": centers, "windows": []}
        report = {"source": detail, "rows": [], "skipped": []}
        for side, block_start in ((64, c) for c in centers):
            relative = [(side, (0, 0, 0))]
            if not args.inspect and not args.orthogonal:
                relative.extend((32, d) for d in itertools.product((0, 32), repeat=3))
            for length, offset in relative:
                origin = tuple(i+j for i,j in zip(block_start, offset))
                raw, mask, labels, tile = read_window(fields, origin, length)
                row = {"origin_zyx": origin, "side": length, "indexed_fraction": float(mask.mean()),
                       "raw_reference_grain_count": len(np.unique(labels[mask]))}
                if not mask.any():
                    report["skipped"].append(row)
                    continue
                if length == side:
                    angle = fields["EulerAngles"][tile]
                    sign, consistency = convert_orientation(angle[mask][::101], raw[mask][::101])
                    detail["windows"].append({**row, "orientation_sign_multiplier_wxyz": sign.tolist(),
                                              "euler_check_absolute_dot_min": consistency})
                    print("source", origin, row["indexed_fraction"], row["raw_reference_grain_count"],
                          sign, consistency, flush=True)
                if args.inspect:
                    continue
                keep = rc.known_slices(length, 4)
                row["visible_indexed_fraction"] = float(mask[keep].mean())
                if row["visible_indexed_fraction"] < .8:
                    report["skipped"].append(row)
                    continue
                raw = raw[..., [3, 0, 1, 2]] * sign.astype(np.float32)
                raw[mask] /= np.linalg.norm(raw[mask], axis=1)[:, None]
                raw[~mask] = (1, 0, 0, 0)
                if args.orthogonal:
                    row.update(three_sections(raw, mask, labels, length // 2))
                    report["rows"].append(row)
                    print("orthogonal", origin, {k: v["metrics"]["combined"]["face_f1"]
                                                  for k, v in row["placements"].items()}, flush=True)
                    continue
                row.update(evaluate(raw, mask, labels, keep))
                report["rows"].append(row)
                print("replay", origin, length,
                      {k: (round(v["hidden_deg"], 5), round(v["face_f1"], 5)) for k, v in row["metrics"].items()},
                      flush=True)
                destination.write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
    if not args.orthogonal:
        AUDIT.write_text(json.dumps(detail, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
    if not args.inspect:
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
