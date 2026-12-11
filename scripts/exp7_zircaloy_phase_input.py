"""Retrieve phase labels for the exposed CTF layers only and replay their registration."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import requests

from exp4_external import sha256
from exp7_ia_interior import verify_code
from exp7_zircaloy_beta import MANIFEST, beta_mask, parse_ctf
from exp7_zircaloy_visible_survey import SIZE, STARTS, bounded_range, indexed_members


PHASE_CACHE = Path("data/raw/zircaloy_exposed_phase")
MIDPOINT_CACHE = Path("data/raw/zircaloy_midpoint_phase_reference")


def load_phase_layers(numbers, manifest, cache):
    members = indexed_members(manifest)
    cache.mkdir(parents=True, exist_ok=True)
    transferred = 0
    phases = []
    with requests.Session() as session:
        for number in numbers:
            member = members[number]
            path = cache / f"{number}_{member['crc']:08x}.npz"
            if not path.is_file():
                first, size = member["offset"], member["csize"]
                if transferred + size + 512 > 45_000_000:
                    raise ValueError("Phase acquisition exceeds 45 MB cap for a serial block")
                blob = bounded_range(session, manifest["url"], first, first + size + 511)
                transferred += len(blob)
                if blob[:4] != b"PK\x03\x04":
                    raise ValueError(f"Invalid ZIP header for CTF layer {number}")
                payload = 30 + sum(struct.unpack("<HH", blob[26:30]))
                values = parse_ctf(member, blob[payload:payload + size])
                phase = np.zeros(values.shape[:-1], dtype=np.uint8)
                phase[beta_mask(values)] = 2
                phase[(values[..., 0] == 1) & (values[..., 4] == 0)] = 1
                stage = path.with_suffix(".partial.npz")
                np.savez_compressed(stage, phase=phase)
                stage.replace(path)
                print("Read phase layer", number, transferred, flush=True)
            with np.load(path, allow_pickle=False) as saved:
                phases.append(saved["phase"])
    return phases, transferred


def apply_observed_registration(maps, shifts, origin):
    """Reapply the archived visible offsets, matching the fixed 64-square crop."""
    y, x = origin
    y0, x0 = max(0, y - 12), max(0, x - 12)
    gy, gx = np.indices((SIZE, SIZE)) + np.array([y - y0, x - x0])[:, None, None]
    output = []
    for phase, (dy, dx) in zip(maps, shifts, strict=True):
        strip = phase[y0:y + SIZE + 12, x0:x + SIZE + 12]
        sy, sx = gy + dy, gx + dx
        fy, fx = np.clip(sy, 0, strip.shape[0] - 1), np.clip(sx, 0, strip.shape[1] - 1)
        output.append(np.where((fy == sy) & (fx == sx), strip[fy, fx], 0).astype(np.uint8))
    return np.stack(output)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--start", type=int, choices=STARTS, required=True)
    cli.add_argument("--score-centers", action="store_true",
                     help="Separate reference-only acquisition of 15 hidden slab centers")
    args = cli.parse_args()
    start = args.start
    keep = verify_code()
    path = Path(f"_audit/zircaloy_beta_visible_survey_{start}.json")
    survey = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256(MANIFEST) != survey["source_manifest_sha256"]:
        raise ValueError("Archived source manifest changed")
    np.testing.assert_array_equal(keep, survey["keep"])
    indices = (keep[:-1][np.diff(keep) == 4] + 2) if args.score_centers else keep
    role = "hidden_midpoint" if args.score_centers else "visible"
    numbers = [start + int(offset) for offset in indices]
    phases, transferred = load_phase_layers(numbers, manifest, MIDPOINT_CACHE if args.score_centers else PHASE_CACHE)
    outputs = []
    for row in survey["processed_windows"]:
        origin = row["origin_yx"]
        y, x = origin
        registered = apply_observed_registration(phases, np.asarray(row["registration_shifts_yx"])[indices], origin)
        source = Path(row["volume"])
        if sha256(source) != row["processed_sha256"]:
            raise ValueError("Archived volume digest changed")
        with np.load(source, allow_pickle=False) as volume:
            np.testing.assert_array_equal(registered == 2, volume["mask"][indices])
        destination = Path(f"data/processed/Zircaloy4Nb_phase_{role}_{start}_{y}_{x}.npz")
        np.savez_compressed(destination, phase=registered, keep=indices)
        counts = np.bincount(registered.ravel(), minlength=3).tolist()
        outputs.append({"origin_yx": origin, "phase_volume": str(destination),
                        "phase_volume_sha256": sha256(destination), "orientation_volume": str(source),
                        "orientation_volume_sha256": row["processed_sha256"], "counts_0_1_2": counts})
        print(start, origin, counts, flush=True)
    output = {"source_doi": "10.5281/zenodo.3785085", "survey_sha256": sha256(path), "keep": indices.tolist(),
              "raw_ctf_layers": numbers, "phase_ids": {"unknown": 0, "alpha": 1, "beta": 2},
              "range_bytes_in_this_run": transferred, "role": role, "windows": outputs}
    Path(f"_audit/zircaloy_registered_{role}_phase_{start}.json").write_text(
        json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
