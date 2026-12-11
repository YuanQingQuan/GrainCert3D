"""Repeat the frozen linked-section comparison in the indexed interior of AA6014 IA."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import re

import numpy as np
import requests

from exp4_external import load_input, load_protocol, sha256
from exp4_hybrid_indep import window_grid
from exp4_linked_sections import evaluate
from exp4_observed import SIZE, rc
import prep_external_al6014 as prep


PREFIX = 5_200_000
RAW_Y = slice(128, 256)
CROP_Y = slice(40, 104)
SLICES = range(220, 284)
NPZ = Path("data/processed/AA6014_IA_interior.npz")
AUDIT = Path("_audit/aa6014_ia_interior.json")
REPORT = Path("results/exp4/linked_sections_AA6014_IA_interior_4x.json")
BASE_FREEZE = Path("_audit/exp4_linked_external_protocol.json")


def verify_code():
    load_protocol()
    freeze = json.loads(BASE_FREEZE.read_text(encoding="utf-8"))
    for filename, expected in freeze["sha256"].items():
        if sha256(Path(filename)) != expected:
            raise ValueError(f"Frozen dependency changed: {filename}")
    return np.asarray(freeze["keep"])


def prepare(keep):
    with requests.Session() as session:
        catalog, archive_size = prep.read_central_directory(prep.IA_URL, session)
    members = {}
    for row in catalog:
        number = re.search(r"(\d+)\.ctf$", row["name"])
        if number is not None:
            members[int(number[1])] = row
    selected = [members[i] for i in SLICES]
    if len({e["crc"] for e in selected}) != len(selected):
        raise ValueError("Duplicate orientation image in the fixed serial sequence")
    # The legacy reader uses its own strip coordinates. This new entry point isolates
    # the override and uses a different prefix, so the old audit and cache stay intact.
    prep.RAW_Y = RAW_Y
    reader = partial(prep.read_layer, url=prep.IA_URL, prefix=PREFIX, nominal_step=prep.IA_STEP)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(reader, selected):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(f"Read {len(rows)}/{len(selected)} interior strips", flush=True)
    q, mask, offset, residual = prep.register(np.stack([r[0] for r in rows]),
                                              np.stack([r[1] for r in rows]),
                                              observed=keep, crop_y=CROP_Y)
    labels, _ = prep.segment_grains(q, mask, threshold=5., min_voxels=16)
    np.savez_compressed(NPZ, quat=q, mask=mask, lab=labels)
    audit = {"source": prep.IA_URL, "doi": prep.DOI, "source_archive_size": archive_size,
             "specimen": "AA6014 with intermediate annealing (FCC)",
             "crop_decision": "Indexed interior located using the header and indexing mask of initially visible CTF layer 252",
             "registered_nominal_rows": [168, 232], "prefetch_nominal_rows": [128, 256],
             "prefetch_nominal_cols": [prep.RAW_X.start, prep.RAW_X.stop],
             "observed_registration_layers": keep.tolist(), "layers": [r[2] for r in rows],
             "raw_layer_indices": [SLICES.start, SLICES.stop - 1],
             "registration_shifts_yx": offset.tolist(), "registration_score_improvements": residual,
             "indexed_fraction": float(mask.mean()), "grain_count": int(labels.max()),
             "source_nominal_lattice_step_xy": prep.IA_STEP,
             "scoring_dependencies_sha256": sha256(BASE_FREEZE), "driver_sha256": sha256(Path(__file__)),
             "processed_sha256": sha256(NPZ)}
    AUDIT.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    keep = verify_code()
    np.testing.assert_array_equal(keep, rc.known_slices(SIZE, 4))
    if not args.score_only:
        prepare(keep)
    q, mask, ref, audit, digest = load_input(NPZ, AUDIT)
    np.testing.assert_array_equal(audit["observed_registration_layers"], keep)
    result = {"material": "AA6014_IA_interior", "keep": keep.tolist(), "input_sha256": digest,
              "audit_sha256": sha256(AUDIT), "windows": [], "skipped": []}
    for origin in window_grid(mask.shape):
        tile = tuple(slice(o, o + SIZE) for o in origin)
        index = float(mask[tile].mean())
        row = {"origin_zyx": origin, "indexed_fraction": index}
        if index < .8:
            result["skipped"].append(row)
        else:
            row.update(evaluate(q[tile], mask[tile], ref[tile], keep))
            result["windows"].append(row)
            print(origin, {k: round(v["hidden_deg"], 4) for k, v in row["metrics"].items()}, flush=True)
        temp = REPORT.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(REPORT)


if __name__ == "__main__":
    main()
