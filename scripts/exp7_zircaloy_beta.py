"""Run the frozen 4x protocol on serial EBSD of a BCC zirconium phase."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import re
import struct
import zlib

import numpy as np
import requests

from exp4_external import load_input, sha256
from exp4_linked_sections import evaluate
from exp7_ia_interior import verify_code
import prep_external_al6014 as prep


MANIFEST = Path("_audit/zircaloy_beta_3785085_manifest.json")
AUDIT = Path("_audit/zircaloy_beta_4x.json")
VOLUME = Path("data/processed/Zircaloy4Nb_beta.npz")
OUTPUT = Path("results/exp4/linked_sections_Zircaloy4Nb_beta_4x.json")
LAYERS = range(189, 253)
GRID = (8, 72, 136, 200, 264)
MIN_PHASE_FRACTION = .80


def read_slice(entry, url):
    with requests.Session() as session:
        offset = entry["offset"]
        header = prep.get_range(url, offset, offset + 29, session)
        start = offset + 30 + sum(struct.unpack("<HH", header[26:30]))
        compressed = prep.get_range(url, start, start + entry["csize"] - 1, session)
    return parse_ctf(entry, compressed)


def parse_ctf(entry, compressed):
    data = zlib.decompress(compressed, -15)
    if len(data) != entry["usize"] or zlib.crc32(data) != entry["crc"]:
        raise ValueError(f"Archive CRC or size mismatch at {entry['name']}")
    marker = re.search(rb"(?m)^Phase[ \t]+X[ \t]+Y[^\r\n]*\r*\n", data)
    if marker is None or marker[0].split() != b"Phase X Y Bands Error Euler1 Euler2 Euler3 MAD BC BS".split():
        raise ValueError(f"Unrecognized CTF column layout at {entry['name']}")
    header = data[:marker.start()]
    if b"Zirc-alloy4\t9" not in header or b"Zr\t11\t229" not in header:
        raise ValueError(f"Unrecognized phase order at {entry['name']}")
    values = np.fromstring(data[marker.end():], sep=" ").reshape(333, 333, 11)
    np.testing.assert_allclose(np.diff(values[0, :, 1]), .15, atol=1e-5, rtol=0)
    np.testing.assert_allclose(np.diff(values[:, 0, 2]), .15, atol=1e-5, rtol=0)
    return values


def beta_mask(values):
    return (values[..., 0] == 2) & (values[..., 4] == 0)


def select_strip(visible):
    fractions = {y: [float(visible[y:y + 64, x:x + 64].mean()) for x in GRID] for y in GRID}
    origin = max(GRID, key=lambda y: (sum(f >= MIN_PHASE_FRACTION for f in fractions[y]), sum(fractions[y])))
    return origin, fractions


def prepare(keep):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = {int(num[1]): row for row in manifest["entries"]
               if (num := re.fullmatch(r"ctf/Slice \d+/ebsd maps (\d+)\.ctf", row["name"]))}
    selected = [entries[index] for index in LAYERS]
    if len({row["crc"] for row in selected}) != len(selected) or sum(row["csize"] for row in selected) > 150_000_000:
        raise ValueError("Fixed 64-layer protocol failed unique-member or transfer-size check")
    read = partial(read_slice, url=manifest["url"])
    center = int(keep[len(keep) // 2])
    original = read(selected[center])
    y, phase_fractions = select_strip(beta_mask(original))
    print("Visible layer", LAYERS[center], "selected y", y, "fractions", phase_fractions[y], flush=True)
    row_start = max(0, y - 16)
    rows = slice(row_start, min(y + 80, 333))

    def prepare_layer(index):
        values = (original if index == center else read(selected[index]))[rows]
        valid = beta_mask(values)
        quat = prep.cr.euler_to_quat(*(values[..., k] for k in (5, 6, 7))).astype(np.float32)
        quat[~valid] = (1, 0, 0, 0)
        return quat, valid

    layers = []
    with ThreadPoolExecutor(max_workers=6) as executor:
        for row in executor.map(prepare_layer, range(len(selected))):
            layers.append(row)
            if len(layers) % 8 == 0:
                print(f"Read {len(layers)}/{len(selected)} CTF layers", flush=True)
    prep.CROP_X = slice(0, 384)
    quat, mask, shifts, residual = prep.register(np.stack([row[0] for row in layers]),
                                                 np.stack([row[1] for row in layers]), observed=keep,
                                                 crop_y=slice(y - row_start, y - row_start + 64))
    quat, mask = quat[..., :333, :].copy(), mask[..., :333].copy()
    labels, _ = prep.segment_grains(quat, mask, threshold=5., min_voxels=16)
    np.savez_compressed(VOLUME, quat=quat, mask=mask, lab=labels)
    audit = {"source_doi": "10.5281/zenodo.3785085", "source_manifest_sha256": sha256(MANIFEST),
             "sample": "Zircaloy-4 with 7 wt.% Nb, BCC beta phase only (mixed-phase specimen)",
             "voxel_step_um_zyx": [.1, .15, .15], "phase_id": 2, "layer_numbers": list(LAYERS),
             "observed_registration_layers": keep.tolist(), "visible_layer_for_strip": LAYERS[center],
             "strip_source_y": y, "fixed_x_origins": GRID, "center_layer_bcc_fractions": phase_fractions,
             "minimum_beta_fraction": MIN_PHASE_FRACTION, "registration_shifts_yx": shifts.tolist(),
             "registration_score_improvements": residual, "archive_members": selected,
             "compressed_member_bytes": sum(row["csize"] for row in selected),
             "driver_sha256": sha256(Path(__file__)), "processed_sha256": sha256(VOLUME)}
    AUDIT.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--mixed-phase-diagnostic", action="store_true",
                        help="Score all registered windows on paired BCC support; keep the primary 80%% gate intact")
    args = parser.parse_args()
    keep = verify_code()
    if not args.score_only:
        prepare(keep)
    quat, mask, reference, audit, digest = load_input(VOLUME, AUDIT)
    np.testing.assert_array_equal(keep, audit["observed_registration_layers"])
    output = OUTPUT.with_stem(OUTPUT.stem + "_mixed_phase_diagnostic") if args.mixed_phase_diagnostic else OUTPUT
    result = {"material": "Zircaloy4Nb_beta", "keep": keep.tolist(), "volume_sha256": digest,
              "mixed_phase_diagnostic": args.mixed_phase_diagnostic,
              "audit_sha256": sha256(AUDIT), "windows": [], "skipped": []}
    for x in GRID:
        tile = (slice(None), slice(None), slice(x, x + 64))
        phase_fraction = float(mask[tile].mean())
        row = {"origin_zyx_in_registered_strip": [0, 0, x], "beta_fraction": phase_fraction}
        if phase_fraction < MIN_PHASE_FRACTION and not args.mixed_phase_diagnostic:
            result["skipped"].append(row)
        else:
            row.update(evaluate(quat[tile], mask[tile], reference[tile], keep))
            result["windows"].append(row)
        print(x, phase_fraction, {k: (v["hidden_deg"], v["face_f1"]) for k, v in row.get("metrics", {}).items()},
              flush=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
