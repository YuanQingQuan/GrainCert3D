"""Fetch bounded CTF raster strips for an independent HCP EBSD check."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
import sys

import inflate64
import numpy as np
import requests

from exp7_zircaloy_visible_survey import bounded_range
from exp4_observed import cr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_audit"))
from remote_zip import read_central_directory


SOURCE = Path("_audit/ti64_r3_archive_phase_probe.json")
CATALOG = Path("_audit/ti64_r3_ctf_catalog.json")
CACHE = Path("data/raw/ti64_r3_hcp")
LAYERS = range(76, 140)
PREFIX = 1_300_000
Y_RANGE = np.arange(16, 128)
X_RANGE = np.arange(16, 432)
STEP_UM = .1


def ctf_strip(entry, url, session):
    first = entry["offset"]
    count = min(entry["csize"], PREFIX)
    raw = bounded_range(session, url, first, first + count + 511)
    if raw[:4] != b"PK\x03\x04" or entry["method"] != 9:
        raise ValueError("The Ti64 protocol requires a verified Deflate64 ZIP member")
    payload = 30 + sum(struct.unpack("<HH", raw[26:30]))
    compressed = raw[payload:payload + count]
    data = inflate64.Inflater().inflate(compressed)
    if len(data) > entry["usize"]:
        raise ValueError("Decoded CTF prefix exceeds its declared member size")
    marker = re.search(rb"(?m)^Phase[ \t]+X[ \t]+Y[^\r\n]*\r*\n", data)
    if marker is None or marker[0].split() != b"Phase X Y Bands Error Euler1 Euler2 Euler3 MAD BC BS".split():
        raise ValueError("Unexpected CTF header or row format")
    head = data[:marker.start()]
    if not re.search(rb"(?m)^Phases[ \t]+1\s*$", head) or b"Ti-Hex\t9" not in head:
        raise ValueError("The published CTF layer does not declare the expected HCP phase")
    nx, ny = [int(re.search(rb"(?m)^" + a + rb"Cells[ \t]+(\d+)", head)[1]) for a in (b"X", b"Y")]
    dx, dy = [float(re.search(rb"(?m)^" + a + rb"Step[ \t]+([\d.]+)", head)[1]) for a in (b"X", b"Y")]
    xx = np.rint(X_RANGE * STEP_UM / dx).astype(int)
    yy = np.rint(Y_RANGE * STEP_UM / dy).astype(int)
    if xx[-1] >= nx or yy[-1] >= ny:
        raise ValueError("Fixed HCP crop exceeds native scan extent")
    n = (yy[-1] + 1) * nx
    lines = data[marker.end():].split(b"\n", n)
    if len(lines) <= n:
        raise ValueError(f"Prefix did not reach the fixed crop in {entry['name']}")
    points = np.fromstring(b"\n".join(lines[:n]), sep=" ").reshape(yy[-1] + 1, nx, 11)
    np.testing.assert_allclose(np.diff(points[0, :, 1]), dx, atol=.00015, rtol=0)
    np.testing.assert_allclose(np.diff(points[:, 0, 2]), dy, atol=.00015, rtol=0)
    points = points[np.ix_(yy, xx)]
    mask = (points[..., 0] == 1) & (points[..., 4] == 0)
    quat = cr.euler_to_quat(*(points[..., j] for j in (5, 6, 7))).astype(np.float32)
    quat[~mask] = (1, 0, 0, 0)
    provenance = {"member": entry["name"], "zip_crc32": entry["crc"], "read_bytes": len(raw),
                  "fixed_prefix_sha256": hashlib.sha256(compressed).hexdigest(), "native_step_xy_um": [dx, dy],
                  "native_grid_xy": [nx, ny], "HCP_indexed_fraction": float(mask.mean())}
    return quat, mask, provenance


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    url = source["archive_metadata"]["download_url"]
    CACHE.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        entries, size = read_central_directory(url, session)
        members = {int(num[1]): entry for entry in entries
                   if (num := re.search(r"(\d+)\.ctf$", entry["name"], re.I))}
        selected = [members[n] for n in LAYERS]
        if len({entry["crc"] for entry in selected}) != len(selected):
            raise ValueError("Selected 64 CTF members must be unique")
        # Read a prespecified exposed central layer first to check the fixed byte aperture.
        order = (108, *[n for n in LAYERS if n != 108])
        records = {}
        for i, n in enumerate(order):
            path = CACHE / f"layer_{n}_{members[n]['crc']:08x}.npz"
            if not path.is_file():
                quat, mask, info = ctf_strip(members[n], url, session)
                stage = path.with_suffix(".partial.npz")
                np.savez_compressed(stage, quat=quat, mask=mask, meta=json.dumps(info))
                stage.replace(path)
            with np.load(path, allow_pickle=False) as archive, path.open("rb") as handle:
                records[n] = {**json.loads(str(archive["meta"])), "cache": str(path),
                              "cache_sha256": hashlib.file_digest(handle, "sha256").hexdigest()}
            if i == 0 or (i + 1) % 8 == 0:
                print("Cached", i + 1, "of", len(selected), "layers; last", n, flush=True)
    audit = {"source_doi": source["source_doi"], "archive_bytes": size, "fixed_rows": Y_RANGE[[0, -1]].tolist(),
             "fixed_columns": X_RANGE[[0, -1]].tolist(), "nominal_step_xy_um": STEP_UM,
             "source_layers": list(LAYERS), "data_member_range_bytes": sum(r["read_bytes"] for r in records.values()),
             "rows": [records[n] for n in LAYERS]}
    CATALOG.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
