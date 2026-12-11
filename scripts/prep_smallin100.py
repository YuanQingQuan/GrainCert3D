"""Prepare a central SmallIN100 tutorial crop using only the needed ZIP members."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "_audit")]
from crystal import euler_to_quat
from grains import segment_grains
from remote_zip import get_range

URL = "https://dream3d.bluequartz.net/Data/SmallIN100.zip"
SLICES = range(20, 84)
SECTION = (slice(60, 140), slice(54, 134))
MAX_COMPRESSED_BYTES = 55_000_000


def read_section(entry):
    with requests.Session() as session:
        offset = entry["offset"]
        header = get_range(URL, offset, offset + 29, session)
        if not header.startswith(b"PK\x03\x04"):
            raise ValueError(f"Invalid ZIP member {entry['name']}")
        n, m = struct.unpack("<HH", header[26:30])
        start = offset + 30 + n + m
        blob = get_range(URL, start, start + entry["csize"] - 1, session)
    raw = zlib.decompress(blob, -zlib.MAX_WBITS)
    if len(raw) != entry["usize"] or zlib.crc32(raw) != entry["crc"]:
        raise ValueError(f"Checksum mismatch for {entry['name']}")
    header = raw.splitlines()[:32]
    for token in (b"# XSTEP: 0.250000", b"# YSTEP: 0.250000", b"# GRID: SqrGrid"):
        if token not in header:
            raise ValueError(f"Unexpected grid for {entry['name']}")
    data = np.loadtxt(io.BytesIO(raw), usecols=(0, 1, 2, 3, 4, 6, 7)).reshape(201, 189, 7)
    if not (np.allclose(data[..., 3], np.arange(189) * .25) and
            np.allclose(data[..., 4], np.arange(201)[:, None] * .25)):
        raise ValueError(f"Unexpected coordinate order for {entry['name']}")
    data = data[SECTION]
    # This single-phase ANG export uses phase code 0 both for indexed Ni
    # and for unindexed points. Negative CI marks the latter.
    valid = data[..., 5] >= 0
    if np.any(data[..., 6][valid] != 0):
        raise ValueError(f"Unexpected indexed phase code in {entry['name']}")
    phase = valid.astype(np.uint8)
    angles = np.where(valid[..., None], data[..., :3], 0)
    quat = euler_to_quat(*(np.degrees(angles[..., i]) for i in range(3)))
    return quat.astype(np.float32), valid, phase, hashlib.sha256(raw).hexdigest()


def main():
    listing = json.loads((ROOT / "_audit/smallin100_zip_listing.json").read_text())
    members = {entry["name"]: entry for entry in listing["entries"]}
    entries = [members[f"SmallIN100/Slice_{i}.ang"] for i in SLICES]
    size = sum(entry["csize"] for entry in entries)
    if size > MAX_COMPRESSED_BYTES:
        raise ValueError(f"Selected members exceed transfer limit: {size} bytes")
    with ThreadPoolExecutor(max_workers=6) as pool:
        slices = list(pool.map(read_section, entries))
    q, mask, phase, checksums = (np.stack(items) for items in zip(*slices))
    lab, count = segment_grains(q, mask, threshold=5.0, min_voxels=16)
    if not count:
        raise ValueError("No indexed grains found in the tutorial crop")
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    volume_path = out / "SmallIN100_tutorial.npz"
    np.savez_compressed(volume_path, quat=q, mask=mask, phase=phase, lab=lab)
    record = {
        "source": URL,
        "tutorial": "https://dream3d.bluequartz.net/Help/2_Tutorials/EBSDReconstruction/",
        "use": "public AFRL teaching sample distributed by DREAM.3D; archival files are not redistributed here",
        "material": "Ni-based IN100, indexed cubic Ni phase",
        "format": "TSL ANG Bunge Euler radians converted to unit quaternions (w,x,y,z)",
        "indexing_rule": "ANG phase code 0 with nonnegative confidence is indexed single-phase Ni",
        "raw_shape_zyx": [117, 201, 189],
        "represented_shape_zyx": list(lab.shape),
        "spacing_um_zyx": [None, 0.25, 0.25],
        "section_numbers_inclusive": [SLICES.start, SLICES.stop - 1],
        "crop_yx": [[s.start, s.stop] for s in SECTION],
        "additional_alignment": None,
        "invalid_fraction": float(1 - mask.mean()),
        "derived_grains": count,
        "compressed_payload_bytes": size,
        "archive_bytes": listing["total_bytes"],
        "processed_size_bytes": volume_path.stat().st_size,
        "processed_sha256": hashlib.sha256(volume_path.read_bytes()).hexdigest(),
        "members": [{"name": e["name"], "zip_crc32": f"{e['crc']:08x}", "sha256": str(h)}
                    for e, h in zip(entries, checksums)],
    }
    (ROOT / "_audit/smallin100_audit.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(lab.shape, "grains", count, "valid fraction", mask.mean(), "transferred", size, flush=True)


if __name__ == "__main__":
    main()
