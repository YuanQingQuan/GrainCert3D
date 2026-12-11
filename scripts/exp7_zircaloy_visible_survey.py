"""Choose independent BCC evaluation windows using only exposed EBSD layers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
from time import sleep

import numpy as np
import requests

from exp4_external import sha256
from exp4_linked_sections import evaluate
from exp7_ia_interior import verify_code
from exp7_zircaloy_beta import GRID, MANIFEST, MIN_PHASE_FRACTION, beta_mask, parse_ctf
import prep_external_al6014 as prep


STARTS = (189, 301)
SIZE = 64
CACHE = Path("data/raw/zircaloy_visible")


def indexed_members(manifest):
    return {int(match[1]): entry for entry in manifest["entries"]
            if (match := re.fullmatch(r"ctf/Slice \d+/ebsd maps (\d+)\.ctf", entry["name"]))}


def bounded_range(session, url, first, last):
    """Fetch one body, respecting Retry-After for temporary archive throttling."""
    count = last - first + 1
    for attempt in range(3):
        with session.get(url, headers={"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"},
                         timeout=45, stream=True) as response:
            if response.status_code == 429 and attempt < 2:
                delay_text = response.headers.get("Retry-After", "30")
                if not delay_text.isdecimal() or int(delay_text) > 60:
                    response.raise_for_status()
                delay = max(10, int(delay_text))
            else:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
                        f"bytes {first}-{last}/"):
                    raise OSError("Archive did not honor exact bounded range")
                payload = response.raw.read(count)
                if len(payload) != count:
                    raise OSError("Archive range ended before requested byte count")
                return payload
        print(f"Archive rate limit, waiting {delay} seconds", flush=True)
        sleep(delay)


def batched_layers(numbers, members, url):
    """Read uncached contiguous layers in bounded batches and cache completed work."""
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = {n: CACHE / f"{n}_{members[n]['crc']:08x}.npz" for n in numbers}
    batches = []
    for n in numbers:
        if paths[n].is_file():
            continue
        if not batches or n != batches[-1][-1] + 1 or len(batches[-1]) == 8:
            batches.append([])
        batches[-1].append(n)
    transferred = 0
    with requests.Session() as session:
        for batch in batches:
            first = members[batch[0]]["offset"]
            end = members[batch[-1]]["offset"] + members[batch[-1]]["csize"] + 511
            if transferred + end - first + 1 > 150_000_000:
                raise ValueError("Batched archive reads exceed transfer cap")
            blob = bounded_range(session, url, first, end)
            transferred += len(blob)
            for n in batch:
                entry = members[n]
                off = entry["offset"] - first
                if blob[off:off + 4] != b"PK\x03\x04":
                    raise ValueError(f"Wrong local ZIP header at layer {n}")
                payload = off + 30 + sum(struct.unpack("<HH", blob[off + 26:off + 30]))
                values = parse_ctf(entry, blob[payload:payload + entry["csize"]])
                mask = beta_mask(values)
                quat = prep.cr.euler_to_quat(*(values[..., k] for k in (5, 6, 7))).astype(np.float32)
                quat[~mask] = (1, 0, 0, 0)
                tmp = paths[n].with_suffix(".partial.npz")
                np.savez_compressed(tmp, quat=quat, mask=mask)
                tmp.replace(paths[n])
            print("Archive layers cached", batch[0], batch[-1], "range bytes", transferred, flush=True)
    layers = []
    for n in numbers:
        with np.load(paths[n], allow_pickle=False) as archive:
            layers.append((archive["quat"], archive["mask"]))
    return layers, transferred


def register_candidate(layers, mask, keep, origin):
    y, x = origin
    y0, x0 = max(0, y - 12), max(0, x - 12)
    strips = (slice(None), slice(y0, y + SIZE + 12), slice(x0, x + SIZE + 12))
    prep.CROP_X = slice(x - x0, x - x0 + SIZE)
    q, valid, shift, residual = prep.register(layers[strips], mask[strips], observed=keep,
                                             crop_y=slice(y - y0, y - y0 + SIZE))
    return q[:, :, :SIZE].copy(), valid[:, :, :SIZE].copy(), shift, residual


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--start", type=int, choices=STARTS, default=STARTS[0])
    cli.add_argument("--score-only", action="store_true")
    args = cli.parse_args()
    start = args.start
    keep = verify_code()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    members = indexed_members(manifest)
    numbers = range(start, start + SIZE)
    visibility_bytes = sum(members[start + int(i)]["csize"] for i in keep)
    if sum(members[n]["csize"] for n in numbers) > 150_000_000:
        raise ValueError("Predeclared serial block exceeds transfer cap")

    survey_path = Path(f"_audit/zircaloy_beta_visible_survey_{start}.json")
    output = Path(f"results/exp4/linked_sections_Zircaloy4Nb_beta_visible_survey_{start}_4x.json")
    if not args.score_only:
        visible, visible_transferred = batched_layers([start + int(i) for i in keep], members, manifest["url"])
        observed_mask = np.stack([row[1] for row in visible])
        windows = [{"origin_yx": [y, x], "visible_beta_fraction": float(observed_mask[:, y:y + SIZE, x:x + SIZE].mean())}
                   for y in GRID for x in GRID]
        eligible = [row for row in windows if row["visible_beta_fraction"] >= MIN_PHASE_FRACTION]
        survey = {"source_manifest_sha256": sha256(MANIFEST), "driver_sha256": sha256(Path(__file__)),
                  "start_layer": start, "keep": keep.tolist(), "visible_layer_member_bytes": visibility_bytes,
                  "visible_range_bytes_in_this_run": visible_transferred,
                  "full_block_member_bytes_if_scored": sum(members[n]["csize"] for n in numbers),
                  "eligibility": "all disjoint 64-cubes with raw visible mean beta indexing at least 0.80",
                  "visible_windows": windows, "eligible_origins_yx": [row["origin_yx"] for row in eligible]}
        survey_path.write_text(json.dumps(survey, indent=2, allow_nan=False), encoding="utf-8")
        print("Survey", start, "eligible", eligible,
              "largest visible BCC fraction", max(r["visible_beta_fraction"] for r in windows), flush=True)
        if eligible:
            layers, hidden_transferred = batched_layers(numbers, members, manifest["url"])
            survey["hidden_range_bytes_in_this_run"] = hidden_transferred
            quat, mask = (np.stack([layer[channel] for layer in layers]) for channel in (0, 1))
            for row in eligible:
                y, x = row["origin_yx"]
                q, m, shifts, residual = register_candidate(quat, mask, keep, (y, x))
                labels, _ = prep.segment_grains(q, m, threshold=5., min_voxels=16)
                volume = Path(f"data/processed/Zircaloy4Nb_beta_visible_{start}_{y}_{x}.npz")
                np.savez_compressed(volume, quat=q, mask=m, lab=labels)
                row.update({"volume": str(volume), "processed_sha256": sha256(volume),
                            "registration_shifts_yx": shifts.tolist(), "registration_score_improvement": residual})
        survey["processed_windows"] = eligible
        survey_path.write_text(json.dumps(survey, indent=2, allow_nan=False), encoding="utf-8")

    survey = json.loads(survey_path.read_text(encoding="utf-8"))
    np.testing.assert_array_equal(survey["keep"], keep)
    result = {"start_layer": start, "audit_sha256": sha256(survey_path), "windows": [], "skipped": []}
    for row in survey["processed_windows"]:
        input_path = Path(row["volume"])
        if sha256(input_path) != row["processed_sha256"]:
            raise ValueError(f"Volume and survey SHA disagree at {input_path}")
        with np.load(input_path, allow_pickle=False) as arrays:
            q, m, labels = (arrays[key] for key in ("quat", "mask", "lab"))
        fraction = float(m.mean())
        entry = {"origin_yx": row["origin_yx"], "visible_beta_fraction": row["visible_beta_fraction"],
                 "registered_beta_fraction": fraction, "volume_sha256": row["processed_sha256"]}
        if fraction < MIN_PHASE_FRACTION:
            result["skipped"].append(entry)
        else:
            entry.update(evaluate(q, m, labels, keep))
            result["windows"].append(entry)
        print(entry["origin_yx"], fraction,
              {k: (v["hidden_deg"], v["face_f1"]) for k, v in entry.get("metrics", {}).items()}, flush=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
