"""Read a bounded strip from each of 64 public AA6014 CTF layers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import struct
import sys
from time import sleep
import zlib

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "_audit"), str(ROOT / "src")]
from remote_zip import get_range, read_central_directory
from section_flow import cubic_features, put_shape_at_shift
from grains import segment_grains
import crystal as cr

DOI = "10.5281/zenodo.19226606"
URL = "https://zenodo.org/api/records/19226606/files/ctf%20files%20NoIA%20alloy.zip/content"
IA_URL = "https://zenodo.org/api/records/19226606/files/cft%20files%20IA%20alloy.zip/content"
IA_STEP = .7546
RAW_Y = slice(16, 144)
RAW_X = slice(256, 724)
CROP_Y = slice(40, 104)
CROP_X = slice(42, 426)
Z0, Z1 = 230, 294
PREFIX = 2_800_000


def read_layer(entry, *, url=URL, prefix=PREFIX, nominal_step=None):
    cached = None
    if nominal_step is not None:
        cache = ROOT / "data/raw/aa6014_ia_prefetch"
        cache.mkdir(parents=True, exist_ok=True)
        cached = cache / f"{entry['crc']:08x}_{prefix}_{nominal_step:.4f}.npz"
        if cached.is_file():
            with np.load(cached, allow_pickle=False) as saved:
                return saved["quat"], saved["mask"], json.loads(str(saved["record"]))
    for attempt in range(2):
        try:
            with requests.Session() as s:
                start = entry["offset"]
                header = get_range(url, start, start + 29, s)
                name, extra = struct.unpack("<HH", header[26:30])
                start += 30 + name + extra
                count = min(entry["csize"], prefix)
                compressed = get_range(url, start, start + count - 1, s)
            break
        except (OSError, RuntimeError):
            if attempt:
                raise
            sleep(2)
    data = zlib.decompressobj(-15).decompress(compressed)
    marker = re.search(rb"(?m)^Phase[ \t]+X[ \t]+Y[^\r\n]*\r*\n", data)
    if marker is None or marker[0].split() != b"Phase X Y Bands Error Euler1 Euler2 Euler3 MAD BC BS".split():
        raise ValueError(f"Unexpected grid or CTF schema for {entry['name']}")
    header, body = data[:marker.start()], data[marker.end():]
    nx, ny = [int(re.search(rb"(?m)^" + axis + rb"Cells[ \t]+(\d+)", header)[1]) for axis in (b"X", b"Y")]
    dx, dy = [float(re.search(rb"(?m)^" + axis + rb"Step[ \t]+([\d.]+)", header)[1]) for axis in (b"X", b"Y")]
    yy = np.arange(RAW_Y.start, RAW_Y.stop)
    xx = np.arange(RAW_X.start, RAW_X.stop)
    if nominal_step is not None:
        yy = np.rint(yy * nominal_step / dy).astype(int)
        xx = np.rint(xx * nominal_step / dx).astype(int)
    row_count = int(yy[-1]) + 1
    if nx <= xx[-1] or ny < row_count:
        raise ValueError(f"Fixed crop exceeds the grid for {entry['name']}")
    n = row_count * nx
    rows = body.split(b"\n", n)
    if len(rows) <= n:
        raise ValueError(f"Prefix does not reach the fixed crop in {entry['name']}")
    values = np.fromstring(b"\n".join(rows[:n]), sep=" ").reshape(row_count, nx, 11)
    np.testing.assert_allclose(np.diff(values[0, :, 1]), dx, atol=.00015, rtol=0)
    np.testing.assert_allclose(np.diff(values[:, 0, 2]), dy, atol=.00015, rtol=0)
    values = values[np.ix_(yy, xx)]
    indexed = (values[..., 0] == 1) & (values[..., 4] == 0)
    q = cr.euler_to_quat(*(values[..., k] for k in (5, 6, 7))).astype(np.float32)
    q[~indexed] = (1, 0, 0, 0)
    record = {"member": entry["name"], "prefix_bytes": count, "source_grid_xy": [nx, ny],
              "source_step_xy": [dx, dy], "zip_crc32": entry["crc"],
              "prefix_sha256": sha256(compressed).hexdigest()}
    if cached is not None:
        temp = cached.with_suffix(".partial.npz")
        np.savez_compressed(temp, quat=q, mask=indexed, record=json.dumps(record))
        temp.replace(cached)
    return q, indexed, record


def register(orientations, indexed, *, observed=None, crop_y=CROP_Y):
    """Register raw orientation strips, optionally isolating the visible-plane offsets."""
    features = [cubic_features(q) for q in orientations]
    offsets = np.zeros((len(indexed), 2), dtype=int)
    improvements = np.zeros(len(indexed))

    def align(i, j):
        a, b = features[i], features[j]
        ma, mb = indexed[i], indexed[j]
        radius = 4 if observed is None else min(2 + abs(j - i), 6)
        shifts = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
        scores = []
        for dy, dx in shifts:
            ia, ib = put_shape_at_shift(ma.shape, dy, dx)
            use = (ma[ia] & mb[ib])[::3, ::3]
            delta = (a[ia][::3, ::3] - b[ib][::3, ::3])[use]
            score = (.01 if not len(delta) else np.mean(delta ** 2)) + .01 * (1 - use.mean())
            scores.append(score + .00004 * (dy * dy + dx * dx))
        index = int(np.argmin(scores))
        offsets[j] = offsets[i] + shifts[index]
        improvements[j] = scores[shifts.index((0, 0))] - scores[index]

    anchors = np.arange(len(indexed)) if observed is None else observed
    for i, j in zip(anchors[:-1], anchors[1:]):
        align(i, j)
    for j in np.setdiff1d(np.arange(len(indexed)), anchors):
        align(anchors[np.abs(anchors - j).argmin()], j)
    offsets -= offsets[anchors[len(anchors) // 2]]
    grid = np.indices((64, 384))
    result, masks = [], []
    for q, mask, shift in zip(orientations, indexed, offsets):
        y, x = grid + np.array([crop_y.start, CROP_X.start])[:, None, None] + shift[:, None, None]
        fy = np.clip(y, 0, mask.shape[0] - 1)
        fx = np.clip(x, 0, mask.shape[1] - 1)
        inside = (fy == y) & (fx == x) & mask[fy, fx]
        out = q[fy, fx].copy()
        out[~inside] = (1, 0, 0, 0)
        result.append(out)
        masks.append(inside)
    return np.stack(result), np.stack(masks), offsets, (improvements[1:] if observed is None else improvements).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ia", action="store_true", help="use the intermediate-anneal specimen")
    args = parser.parse_args()
    url, name = (IA_URL, "IA") if args.ia else (URL, "NoIA")
    prefix = 3_450_000 if args.ia else PREFIX
    start = 220 if args.ia else Z0
    stop = start + Z1 - Z0
    with requests.Session() as s:
        entries, total = read_central_directory(url, s)
    members = {int(re.search(r"(\d+)\.ctf$", row["name"])[1]): row for row in entries
               if re.search(r"(\d+)\.ctf$", row["name"])}
    chosen = [members[i] for i in range(start, stop)]
    if len({m["crc"] for m in chosen}) != len(chosen):
        raise ValueError("The fixed slice sequence contains duplicate archive checksums")
    layers = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for layer in pool.map(partial(read_layer, url=url, prefix=prefix,
                                      nominal_step=IA_STEP if args.ia else None), chosen):
            layers.append(layer)
            if len(layers) == 1 or len(layers) % 8 == 0:
                print(f"Read {len(layers)}/{len(chosen)} slices", flush=True)
    if not args.ia and len({tuple(row[2]["source_step_xy"]) for row in layers}) != 1:
        raise ValueError("The fixed slice sequence mixes raster spacings")
    raw_q = np.stack([t[0] for t in layers])
    raw_valid = np.stack([t[1] for t in layers])
    observed = np.r_[np.arange(0, 64, 4), 63] if args.ia else None
    crop_y = CROP_Y
    if args.ia:
        starts = (16, 32, 48)
        first = raw_valid[observed]
        y = max(starts, key=lambda r: first[:, r:r + 64, CROP_X].mean())
        crop_y = slice(y, y + 64)
    q, valid, shifts, improvements = register(raw_q, raw_valid, observed=observed, crop_y=crop_y)
    lab, _ = segment_grains(q, valid, threshold=5., min_voxels=16)
    path = ROOT / f"data/processed/AA6014_{name}_remote.npz"
    np.savez_compressed(path, quat=q, mask=valid, lab=lab)
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    audit = {"doi": DOI, "source": url, "role": "external raw-derived specimen",
             "sample": f"AA6014 rolled aluminium, {'with' if args.ia else 'without'} intermediate annealing",
             "crystal_structure": "FCC", "license": "CC BY 4.0",
             "source_archive_bytes": total, "source_grid_xy": layers[0][2]["source_grid_xy"],
             "source_step_xy": layers[0][2]["source_step_xy"], "source_axes": "raw serial order, raster y, raster x",
             "source_slice_indices": [start, stop - 1],
             "registration": ("visible-to-visible; each hidden frame aligns to its nearest visible frame"
                              if args.ia else "integer translation from adjacent orientation strips"),
             "raw_prefetch_yx": [[RAW_Y.start, RAW_Y.stop], [RAW_X.start, RAW_X.stop]],
             "registered_crop_yx": [[crop_y.start, crop_y.stop], [CROP_X.start, CROP_X.stop]],
             "shifts_yx": shifts.tolist(), "registration_score_improvements": improvements,
             "segmentation": "Project segmentation at 5 degrees and minimum size 16",
             "indexed_fraction": float(valid.mean()), "processed_shape_zyx": list(valid.shape),
             "processed_sha256": digest, "layers": [t[2] for t in layers]}
    if args.ia:
        audit["observed_registration_layers"] = observed.tolist()
        audit["nominal_step_xy_before_registration"] = [IA_STEP, IA_STEP]
        audit["raster_reconciliation"] = "nearest measured pixel on each source raster"
    (ROOT / f"_audit/aa6014_{name.lower()}_external.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(path, valid.shape, round(float(valid.mean()), 4), shifts.min(axis=0), shifts.max(axis=0))


if __name__ == "__main__":
    main()
