"""Read only selected fields from an open LabDCT HDF5 file under a byte cap."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct

import h5py
import numpy as np
import requests

from exp7_al1050_labdct import from_rodrigues


URL = ("https://data.materialsdatafacility.org/mdf_open/0989ee07-e015-494d-8805-8e2703e76763/1.0/"
       "sample_S_undeformed_6_grain_center_slice.h5")
PREFIX = Path("data/raw/al6016_labdct_0989ee07.partial")
PREFIX_SIZE = 35_995_648
PREFIX_SHA256 = "0c5f0c2bef9b681f1cc680e0141d3854d30e5bb9895f8db353952b23055ff83c"
CHUNK_SIZE = 1 << 20
MAX_ADDITIONAL_BYTES = 24 * CHUNK_SIZE
DATASETS = ("LabDCT/Data/GrainId", "LabDCT/Data/PhaseId", "LabDCT/Data/Mask", "LabDCT/Data/Rodrigues")


def download_prefix(session):
    if PREFIX.is_file():
        if PREFIX.stat().st_size != PREFIX_SIZE:
            raise ValueError("Unexpected size for the existing LabDCT prefix")
        return
    staged = PREFIX.with_suffix(".download")
    with session.get(URL, headers={"Range": f"bytes=0-{PREFIX_SIZE - 1}", "Accept-Encoding": "identity"},
                     stream=True, timeout=25) as response:
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes 0-{PREFIX_SIZE - 1}/"
        ):
            raise OSError("Server did not confirm the bounded LabDCT prefix request")
        received = 0
        with staged.open("wb") as dest:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                received += len(chunk)
                if received > PREFIX_SIZE:
                    raise OSError("Server exceeded the requested LabDCT prefix")
                dest.write(chunk)
        if received != PREFIX_SIZE:
            raise OSError("Server returned an incomplete LabDCT prefix")
    staged.replace(PREFIX)


class BoundedHDFSource(io.RawIOBase):
    """Serve HDF5 reads from an existing prefix, then bounded HTTP ranges."""

    def __init__(self, prefix, session):
        self.prefix = prefix
        self.session = session
        self.prefix_size = prefix.seek(0, io.SEEK_END)
        prefix.seek(0)
        header = prefix.read(48)
        if header[:9] != b"\x89HDF\r\n\x1a\n\x00" or header[13:15] != b"\x08\x08":
            raise ValueError("Unexpected LabDCT HDF5 superblock layout")
        self.length = struct.unpack_from("<Q", header, 40)[0]
        self.position = 0
        self.cache = {}
        self.ranges = []
        self.transferred = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        if origin + offset < 0:
            raise ValueError("Negative HDF5 byte offset")
        self.position = origin + offset
        return self.position

    def block(self, offset):
        start = max(self.prefix_size, (offset // CHUNK_SIZE) * CHUNK_SIZE)
        end = min(((offset // CHUNK_SIZE) + 1) * CHUNK_SIZE, self.length) - 1
        if start not in self.cache:
            count = end - start + 1
            if self.transferred + count > MAX_ADDITIONAL_BYTES:
                raise OSError("Requested LabDCT ranges exceed the transfer cap")
            with self.session.get(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                                  timeout=25, stream=True) as response:
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                    raise OSError(f"Server did not confirm the requested file range {start}-{end}")
                data = response.raw.read(count + 1)
            if len(data) != count:
                raise OSError("Remote HDF5 returned an incomplete range")
            self.transferred += count
            self.ranges.append({"start": start, "end": end, "sha256": hashlib.sha256(data).hexdigest()})
            self.cache[start] = data
        return start, self.cache[start]

    def readinto(self, target):
        view = memoryview(target).cast("B")
        count = min(len(view), max(0, self.length - self.position))
        written = 0
        if self.position < self.prefix_size:
            self.prefix.seek(self.position)
            amount = min(count, self.prefix_size - self.position)
            written = self.prefix.readinto(view[:amount])
            self.position += written
        while written < count:
            start, data = self.block(self.position)
            first = self.position - start
            amount = min(count - written, len(data) - first)
            view[written:written + amount] = data[first:first + amount]
            written += amount
            self.position += amount
        return written


def inspect(file):
    info = {}
    for name in DATASETS:
        ds = file[name]
        info[name] = {"shape": list(ds.shape), "dtype": str(ds.dtype), "chunks": ds.chunks,
                      "storage_bytes": ds.id.get_storage_size(), "contiguous_offset": ds.id.get_offset()}
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    with requests.Session() as session:
        download_prefix(session)
        prepare(session, args.inspect)


def prepare(session, inspection_only):
    with PREFIX.open("rb") as prefix, BoundedHDFSource(prefix, session) as source:
        prefix.seek(0)
        prefix_digest = hashlib.file_digest(prefix, "sha256").hexdigest()
        if prefix_digest != PREFIX_SHA256:
            raise ValueError("Range prefix differs from the audited Al6016 file")
        with h5py.File(source, "r") as file:
            info = inspect(file)
            print(json.dumps(info), flush=True)
            if inspection_only:
                return
            spacing = (file["LabDCT/Spacing"][:] * 1000).tolist()
            space_group = int(file["PhaseInfo/Phase01/SpaceGroup"][0])
            print(spacing, space_group, source.transferred, flush=True)
            if space_group != 225:
                raise ValueError("Expected an FCC aluminum LabDCT map")
            label, phase, valid, rod = (file[name][:] for name in DATASETS)
            mask = (label > 0) & (phase == 1) & (valid > 0)
            if not np.isfinite(rod[mask]).all():
                raise ValueError("Non-finite measured Rodrigues vectors")
            q = np.zeros((*label.shape, 4), dtype=np.float32)
            q[..., 0] = 1
            q[mask] = from_rodrigues(rod[mask])
            label = np.where(mask, label, 0).astype(np.int32)
            dest = Path("data/processed/Al6016_labdct.npz")
            np.savez_compressed(dest, quat=q, mask=mask, lab=label)
        result = {"doi": "10.18126/yc1m-nk41", "paper_doi": "10.1016/j.ijplas.2024.104146",
                  "source": URL, "license": "CC BY 4.0", "specimen": "LabDCT Al6016 T4",
                  "source_bytes": source.length, "datasets": info, "space_group": space_group,
                  "voxel_size_xyz_um": spacing, "shape_zyx": list(label.shape), "indexed_fraction": float(mask.mean()),
                  "represented_grain_ids": int(len(np.unique(label[mask]))), "prefix_bytes": source.prefix_size,
                  "prefix_sha256": prefix_digest,
                  "additional_bytes": source.transferred, "additional_ranges": source.ranges,
                  "processed_sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    Path("_audit/al6016_labdct_source.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
