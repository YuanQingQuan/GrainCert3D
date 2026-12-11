"""Fetch DISJOINT in-plane regions of the published Ti64 R3 volume as HCP calibration windows.

Same public BisQue file the blind window came from (prep_bisque_ti64.py): native cube (z, y, x) = (121, 377, 318);
the blind window occupies z 28-91, y 156-219, x 127-190.  The windows fetched here share the z-range but are
shifted by >= 64 voxels in y and/or x, so they share NO voxel with the blind window.  Purpose: labelled
hexagonal (HCP) calibration data for the voxel certificate -- the protocol has none, and the frozen model has
never seen any HCP data, so its outputs on these windows are out-of-sample.

Range requests are served through curl (TLS 1.2 / HTTP 1.1; the default TLS 1.3 renegotiation fails on this host).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")

SOURCE = "https://bisque2.ece.ucsb.edu/blob_service/00-oiu4R8ixJjcEYe7k5dKvt3"
DATASET = "https://bisque2.ece.ucsb.edu/data_service/00-JLL6nPPamosxg8VQWdqrJ4"
FILE_BYTES = 1_189_862_542
SHAPE = (121, 377, 318)
SIDE = 64
BLIND_ORIGIN = (28, 156, 127)
# (z, y, x) starts; every window is disjoint from the blind window in y and/or x
TARGETS = {"x37": (28, 156, 37), "y40": (28, 40, 127), "y285": (28, 285, 127), "x237": (28, 156, 237), "y285x37": (28, 285, 37)}
FIELDS = {
    "lab": (406_250_712, np.dtype("<i4"), 1),
    "valid": (667_364_468, np.dtype("u1"), 1),
    "phase": (725_391_340, np.dtype("<i4"), 1),
    "quat_xyzw": (783_416_164, np.dtype("<f4"), 4),
}
RAW = Path("data/raw/ti64_r3_hcp_cal")
PROC = Path("data/processed/ti64_cal")
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)


def read_range(start: int, count: int) -> tuple[bytes, dict]:
    end = start + count - 1
    for attempt in range(4):
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        try:
            out = subprocess.run(["curl", "-s", "-m", "120", "--http1.1", "--tlsv1.2", "-r", f"{start}-{end}",
                                  "-o", tmp_path, "-w", "%{http_code}", SOURCE], capture_output=True, text=True)
            data = Path(tmp_path).read_bytes() if Path(tmp_path).exists() else b""
            if out.stdout.strip() == "206" and len(data) == count:
                return data, {"start": start, "end": end, "sha256": hashlib.sha256(data).hexdigest()}
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    raise OSError(f"range {start}-{end} failed after 4 attempts (status {out.stdout.strip()!r}, got {len(data)} of {count} bytes)")


def request_field_plane(key: str, z: int, origin: tuple[int, int, int]):
    offset, dtype, components = FIELDS[key]
    _, height, width = SHAPE
    _, y, x = origin
    voxel_start = (z * height + y) * width + x
    footprint = (SIDE - 1) * width + SIDE
    raw, record = read_range(offset + voxel_start * components * dtype.itemsize, footprint * components * dtype.itemsize)
    view = np.frombuffer(raw, dtype=dtype)
    rows = np.arange(SIDE)[:, None] * width + np.arange(SIDE)[None, :]
    return view.reshape(footprint, components)[rows].copy(), record


def fetch_window(tag: str, origin: tuple[int, int, int]) -> dict:
    z0, y0, x0 = origin
    disjoint = abs(y0 - BLIND_ORIGIN[1]) >= SIDE or abs(x0 - BLIND_ORIGIN[2]) >= SIDE
    if not disjoint:
        raise ValueError(f"{tag}: overlaps the blind window")
    data, records = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for field in ("phase", "lab", "valid", "quat_xyzw"):
            planes = list(pool.map(lambda z: request_field_plane(field, z, origin), range(z0, z0 + SIDE)))
            data[field] = np.stack([a for a, _ in planes])
            records[field] = [r for _, r in planes]
    phase, labels, mask = (data[k][..., 0] for k in ("phase", "lab", "valid"))
    q = data["quat_xyzw"][..., [3, 0, 1, 2]]
    q[..., 1:] *= -1                      # published vector-first quaternion is conjugate to our convention
    norm = np.linalg.norm(q, axis=-1)
    indexed = (mask > 0) & (phase > 0) & (labels > 0) & (norm > 0)
    q[indexed] /= norm[indexed, None]
    q[~indexed] = (1.0, 0.0, 0.0, 0.0)
    q = q.astype(np.float32)
    target = PROC / f"Ti64Cal_{tag}.npz"
    np.savez_compressed(target, quat=q, phase=phase.astype(np.int32), lab=labels.astype(np.int32), mask=indexed)
    details = {
        "dataset": DATASET, "source": SOURCE, "origin_zyx": list(origin), "shape_zyx": [SIDE] * 3,
        "disjoint_from_blind_window": True, "blind_origin_zyx": list(BLIND_ORIGIN),
        "indexed_fraction": float(indexed.mean()),
        "positive_ids": int(len(np.unique(labels[indexed]))),
        "indexed_phase_counts": {str(i): int(np.sum(indexed & (phase == i))) for i in np.unique(phase[indexed]).tolist()},
        "processed_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "ranges": records,
    }
    return details


def main():
    audit = {}
    for tag, origin in TARGETS.items():
        target = PROC / f"Ti64Cal_{tag}.npz"
        if target.exists():
            with np.load(target) as z:
                audit[tag] = {"origin_zyx": list(origin), "indexed_fraction": float(z["mask"].mean()), "cached": True}
            print(tag, audit[tag], flush=True)
            continue
        info = fetch_window(tag, origin)
        audit[tag] = {k: v for k, v in info.items() if k != "ranges"}
        print(tag, {k: audit[tag][k] for k in ("origin_zyx", "indexed_fraction", "positive_ids", "indexed_phase_counts")}, flush=True)
    Path("_audit/ti64_calibration_windows.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
