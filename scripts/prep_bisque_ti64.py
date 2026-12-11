"""Acquire only the array ranges of a fixed native EBSD cube from BisQue."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import requests

from exp4_observed import cr


SOURCE = "https://bisque2.ece.ucsb.edu/blob_service/00-oiu4R8ixJjcEYe7k5dKvt3"
DATASET = "https://bisque2.ece.ucsb.edu/data_service/00-JLL6nPPamosxg8VQWdqrJ4"
FILE_BYTES = 1_189_862_542
SHAPE = (121, 377, 318)
SIDE = 64
ORIGIN = tuple((n - SIDE) // 2 for n in SHAPE)
# Offsets verified through h5py against the remote HDF5 metadata.
FIELDS = {
    "lab": (406_250_712, np.dtype("<i4"), 1),
    "valid": (667_364_468, np.dtype("u1"), 1),
    "phase": (725_391_340, np.dtype("<i4"), 1),
    "quat_xyzw": (783_416_164, np.dtype("<f4"), 4),
}


def read_range(start, count):
    end = start + count - 1
    for attempt in range(3):
        try:
            with requests.get(SOURCE, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                              stream=True, timeout=18) as response:
                if response.status_code != 206 or response.headers.get("Content-Range") != (
                    f"bytes {start}-{end}/{FILE_BYTES}"
                ):
                    raise OSError(f"Unexpected range response {response.status_code} for {start}-{end}")
                raw = response.raw.read(count + 1)
                if len(raw) != count:
                    raise OSError(f"Incomplete range {start}-{end}")
                return raw, {"start": start, "end": end, "sha256": hashlib.sha256(raw).hexdigest()}
        except (OSError, requests.RequestException):
            if attempt == 2:
                raise


def request_field_plane(key, z):
    offset, dtype, components = FIELDS[key]
    _, height, width = SHAPE
    _, y, x = ORIGIN
    voxel_start = (z * height + y) * width + x
    footprint = (SIDE - 1) * width + SIDE
    raw, record = read_range(offset + voxel_start * components * dtype.itemsize,
                             footprint * components * dtype.itemsize)
    view = np.frombuffer(raw, dtype=dtype)
    rows = np.arange(SIDE)[:, None] * width + np.arange(SIDE)[None, :]
    return view.reshape(footprint, components)[rows], record


def orientation_verification(q, phase):
    z, y, x = ORIGIN
    _, height, width = SHAPE
    offset = 232_174_192 + ((z * height + y) * width + x) * 12
    raw, record = read_range(offset, SIDE * 12)
    euler = np.degrees(np.frombuffer(raw, dtype="<f4").reshape(SIDE, 3))
    expected = cr.euler_to_quat(*euler.T)
    dot = float(np.min(np.abs(np.sum(q[0, 0] * expected, axis=1))))
    if dot < .99999:
        raise ValueError("Published Euler-angle and quaternion representations disagree")
    return {"field": "EulerAngles", "range": [record["start"], record["end"]], "sha256": record["sha256"],
            "phase_ids_on_checked_row": np.unique(phase[0, 0]).tolist(), "minimum_absolute_quaternion_dot": dot}


def main():
    header, header_range = read_range(0, 4096)
    if header[:9] != b"\x89HDF\r\n\x1a\n\x00" or struct.unpack_from("<Q", header, 40)[0] != FILE_BYTES:
        raise ValueError("Unexpected published Ti64 HDF5 header")
    footprint = (SIDE - 1) * SHAPE[2] + SIDE
    expected = 4096 + SIDE * footprint * sum(dtype.itemsize * n for _, dtype, n in FIELDS.values())
    if expected > 40 * 1024**2:
        raise ValueError("Requested ROI exceeds the transfer budget")
    ranges = {"header": header_range}
    data = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for field in ("phase", "lab", "valid", "quat_xyzw"):
            planes = list(pool.map(lambda z: request_field_plane(field, z), range(ORIGIN[0], ORIGIN[0]+SIDE)))
            data[field] = np.stack([a for a, _ in planes])
            ranges[field] = [record for _, record in planes]
            print(field, data[field].shape, flush=True)
    phase, labels, mask = (data[k][..., 0] for k in ("phase", "lab", "valid"))
    q = data["quat_xyzw"][..., [3, 0, 1, 2]]
    # The published vector-first quaternion is conjugate to our Euler convention.
    q[..., 1:] *= -1
    norm = np.linalg.norm(q, axis=-1)
    indexed = (mask > 0) & (phase > 0) & (labels > 0) & (norm > 0)
    q[indexed] /= norm[indexed, None]
    q[~indexed] = (1., 0., 0., 0.)
    orientation = orientation_verification(q, phase)
    target = Path("data/processed/Ti64BisQue_center64.npz")
    np.savez_compressed(target, quat=q, phase=phase, lab=labels, mask=indexed)
    details = {"dataset": DATASET, "source": SOURCE, "source_bytes": FILE_BYTES,
               "origin_zyx": ORIGIN, "shape_zyx": [SIDE] * 3, "axis_spacing_zyx_um": [1., .6, .6],
               "total_selected_range_bytes": expected, "orientation": "published xyzw conjugated and stored wxyz",
               "orientation_verification": orientation,
               "fields": {
                   key: {"offset": offset, "dtype": dtype.str, "components": n}
                   for key, (offset, dtype, n) in FIELDS.items()},
               "indexed_phase_counts": {str(i): int(np.sum(indexed & (phase == i))) for i in (1, 2)},
               "positive_ids_by_indexed_phase": {str(i): len(np.unique(labels[indexed & (phase == i)]))
                                                  for i in (1, 2)},
               "ranges": ranges, "processed_sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    Path("_audit/ti64_bisque_center64.json").write_text(json.dumps(details, indent=2) + chr(10), encoding="utf-8")
    print(details["indexed_phase_counts"], details["positive_ids_by_indexed_phase"], expected, flush=True)


if __name__ == "__main__":
    main()
