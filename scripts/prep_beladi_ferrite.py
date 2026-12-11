"""Prepare an unregistered central EBSD crop from the Beladi–Rohrer archive."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "_audit")]
from crystal import euler_to_quat
from grains import segment_grains
from remote_zip import content_length, get_range


ARCHIVE = ROOT / "data/raw/BeladiFerrite/3D_Ferrite.zip"
PUBLISHED = "http://mimp.materials.cmu.edu/~gr20/Grain_Boundary_Data_Archive/Ferrite/"
WIDTH = 80
MEMBERS = [f"3D_Ferrite/Slice_{i:02d}.ang" for i in range(68)]


def download_archive():
    if ARCHIVE.exists():
        return
    url = PUBLISHED + "3D_Ferrite.zip"
    with requests.Session() as session:
        size = content_length(url, session)
        if size > 50_000_000:
            raise ValueError("Archive exceeds the 50 MB limit of this preparation")
        payload = get_range(url, 0, size - 1, session)
    with ZipFile(io.BytesIO(payload)) as archive:
        if not set(MEMBERS).issubset(archive.namelist()):
            raise ValueError("Downloaded archive does not contain all 68 ANG slices")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    temp = ARCHIVE.with_suffix(".zip.part")
    temp.write_bytes(payload)
    temp.replace(ARCHIVE)


def read_slice(buffer, width=None, height=None, origin_yx=None):
    header = {}
    for line in buffer.splitlines():
        if not line.startswith(b"#"):
            break
        match = re.match(rb"#\s*([A-Z_]+):\s*(.*)", line)
        if match:
            header[match[1].decode()] = match[2].decode().strip()
    if header["GRID"] != "SqrGrid" or header["NCOLS_ODD"] != header["NCOLS_EVEN"]:
        raise ValueError("This preparation assumes a uniform square TSL scan")
    rows, cols = int(header["NROWS"]), int(header["NCOLS_ODD"])
    dy, dx = float(header["YSTEP"]), float(header["XSTEP"])
    data = np.loadtxt(io.BytesIO(buffer), usecols=(0, 1, 2, 3, 4, 6, 7)).reshape(rows, cols, 7)
    origin = data[0, 0, [4, 3]]
    if not (np.allclose(data[..., 3], origin[1] + np.arange(cols) * dx, atol=1e-4) and
            np.allclose(data[..., 4], origin[0] + np.arange(rows)[:, None] * dy, atol=1e-4)):
        raise ValueError("Inconsistent coordinate order in TSL data")
    width = WIDTH if width is None else int(width)
    height = width if height is None else int(height)
    if origin_yx is None:
        if min(rows, cols) < width or rows < height:
            raise ValueError("Central evaluation crop does not fit")
        y, x = (rows - height) // 2, (cols - width) // 2
    else:
        y, x = (int(v) for v in origin_yx)
    if y < 0 or x < 0 or y + height > rows or x + width > cols:
        raise ValueError("Requested crop outside the ANG grid")
    data = data[y:y + height, x:x + width]
    valid = (data[..., 5] >= 0) & np.isfinite(data[..., :3]).all(axis=-1)
    angle = data[valid, :3]
    if np.any((angle < -1e-4) | (angle > np.array([2 * np.pi, np.pi, 2 * np.pi]) + 1e-4)):
        raise ValueError("Indexed ANG angles outside the expected Bunge range")
    q = euler_to_quat(*np.moveaxis(np.degrees(np.where(valid[..., None], data[..., :3], 0)), -1, 0))
    return q.astype(np.float32), valid, (rows, cols, dy, dx, y, x, *origin), np.unique(data[..., 6][valid])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Fetch the archive only if absent")
    parser.add_argument("--width", type=int, default=WIDTH, help="Crop width along x")
    parser.add_argument("--height", type=int, default=None, help="Crop height along y (default: width)")
    parser.add_argument("--origin-y", type=int, default=None, help="Crop origin along y; omit for centring")
    parser.add_argument("--origin-x", type=int, default=0, help="Crop origin along x")
    parser.add_argument("--output", default="data/processed/BeladiFerrite.npz")
    parser.add_argument("--audit", default="_audit/beladi_ferrite_audit.json")
    args = parser.parse_args()
    if args.download:
        download_archive()
    origin_yx = None if args.origin_y is None else (args.origin_y, args.origin_x)
    geometries, phase_codes, quats, masks, entries = set(), set(), [], [], []
    with ZipFile(ARCHIVE) as archive:
        for name in MEMBERS:
            payload = archive.read(name)
            q, valid, geom, phases = read_slice(payload, args.width, args.height, origin_yx)
            quats.append(q)
            masks.append(valid)
            geometries.add(geom)
            phase_codes.update(map(int, phases))
            entries.append({"name": name, "sha256": hashlib.sha256(payload).hexdigest(),
                            "zip_crc32": f"{archive.getinfo(name).CRC:08x}"})
    if len(geometries) != 1 or len(phase_codes) != 1:
        raise ValueError(f"Slice geometry or indexed phase changed: {geometries}, {phase_codes}")
    rows, cols, dy, dx, y, x, y0, x0 = geometries.pop()
    quats, masks = np.stack(quats), np.stack(masks)
    labels, count = segment_grains(quats, masks, threshold=5.0, min_voxels=16)
    if not count:
        raise ValueError("The crop does not contain segmented ferrite grains")
    target = ROOT / args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    spacing = [0.2, dy, dx]
    np.savez_compressed(target, quat=quats, lab=labels, mask=masks, spacing_um=spacing)
    audit = {
        "source": PUBLISHED + "3D_Ferrite.zip", "archive_page": PUBLISHED + "Ferrite.html",
        "paper_doi": "10.1016/j.actamat.2012.11.017", "microstructure": "ferritic steel, BCC Fe",
        "raw_shape_zyx": [len(MEMBERS), rows, cols], "represented_shape_zyx": list(masks.shape),
        "indexing_rule": "nonnegative confidence index with finite Bunge Euler radians",
        "indexed_phase_codes": sorted(phase_codes),
        "crop_origin_yx_vox": [y, x], "raw_origin_yx_um": [y0, x0],
        "spacing_um_zyx": spacing, "spacing_provenance": "nominal z from paper section 2.2, xy from ANG headers",
        "additional_alignment": None,
        "reference_labels": "independent 5 degree cubic segmentation with 16 voxel minimum",
        "indexed_fraction": float(masks.mean()), "derived_grains": count,
        "archive_size_bytes": ARCHIVE.stat().st_size, "processed_size_bytes": target.stat().st_size,
        "benchmark_scope": "same published experiment; exact PolyMicros processed CS1 volume unavailable",
        "members": entries,
    }
    for name, path in (("archive", ARCHIVE), ("processed", target)):
        with path.open("rb") as f:
            audit[name + "_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (ROOT / args.audit).write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(audit["raw_shape_zyx"], audit["represented_shape_zyx"], audit["indexed_fraction"], count, flush=True)


if __name__ == "__main__":
    main()
