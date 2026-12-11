"""Evaluate frozen methods on independent aluminum LabDCT volumes."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import h5py
import numpy as np

from exp4_external import load_input, sha256
from exp4_linked_sections import evaluate as sparse_score
from exp4_observed import rc
from exp3_directional_pair_moments import score_axes
from exp5_directional_transport import evaluate as triple_score
from exp5_stereology import CHECK_POSITIONS, POSITIONS


SOURCE = Path("data/raw/crispy_lab_dct_Al1050.h5")
SOURCE_SHA256 = "0893afb8cd8208f42c6fe40d0f7d4766626d5b07aaf176299644579fcdc3af44"
COMMIT = "5822c236ee552338199cb34fed0cbf9b25fbee49"
URL = f"https://github.com/AxelHenningsson/crispy/blob/{COMMIT}/assets/lab_dct_Al1050.h5"
FROZEN_SPARSE_PROTOCOL = Path("_audit/exp4_linked_external_protocol.json")


def from_rodrigues(rod):
    """Use the publisher's active 2*atan(norm(r)) rotation in wxyz order."""
    q = np.concatenate([np.ones((*rod.shape[:-1], 1), dtype=rod.dtype), rod], axis=-1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def source_data():
    if sha256(SOURCE) != SOURCE_SHA256:
        raise ValueError("LabDCT source does not match the acquired reference")
    with h5py.File(SOURCE, "r") as file:
        if int(file["PhaseInfo/Phase01/SpaceGroup"][0]) != 225:
            raise ValueError("Expected crystallographic space group 225")
        dct = file["LabDCT/Data"]
        label = dct["GrainId"][...].astype(np.int32)
        phase = dct["PhaseId"][...]
        sample_mask = dct["Mask"][...] > 0
        mask = (label > 0) & sample_mask & (phase == 1)
        rod = dct["Rodrigues"][...]
        if not np.isfinite(rod[mask]).all():
            raise ValueError("Non-finite Rodrigues vectors on indexed sites")
        q = np.zeros((*label.shape, 4), dtype=np.float32)
        q[..., 0] = 1
        q[mask] = from_rodrigues(rod[mask])
        completeness = dct["Completeness"][...]
        details = {"source": URL, "file_bytes": SOURCE.stat().st_size, "sha256": SOURCE_SHA256,
                   "specimen": "Al1050 aluminium, cropped reconstructed measurement", "method": "laboratory DCT",
                   "dataset_order": "zyx", "shape": list(label.shape), "space_group": 225,
                   "voxel_size_xyz_um": (file["LabDCT/Spacing"][:] * 1000).tolist(),
                   "represented_grain_ids": int(len(np.unique(label[mask]))), "indexed_fraction": float(mask.mean()),
                   "finite_completeness_fraction_on_indexed": float(np.isfinite(completeness[mask]).mean()),
                   "orientation": "Active Rodrigues tangent-half-angle vectors converted to wxyz unit quaternions"}
    label[~mask] = 0
    return (q, mask, label), details


def centered_tiles(shape, side):
    return itertools.product(*(range((n % side) // 2, n - side + 1, side) for n in shape))


def al6016_data():
    q, mask, label, details, _ = load_input(Path("data/processed/Al6016_labdct.npz"),
                                           Path("_audit/al6016_labdct_source.json"))
    return (q, mask, label), details


def cube(arrays, origin, side):
    tile = tuple(slice(i, i + side) for i in origin)
    return tuple(a[tile] for a in arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("sparse", "sparse_shifted", "three_sections", "compatibility"),
                        required=True)
    parser.add_argument("--specimen", choices=("al1050", "al6016"), default="al1050")
    parser.add_argument("--shared-lattice", action="store_true", help="Match exact intersections of registered recuts")
    args = parser.parse_args()
    mode = args.mode
    if args.shared_lattice and mode != "three_sections":
        parser.error("--shared-lattice requires --mode three_sections")
    arrays, details = source_data() if args.specimen == "al1050" else al6016_data()
    # One physically centered large ROI, and separate nonoverlapping 32³ tiles.
    shape = arrays[1].shape
    large_side = min(64, *shape)
    large_origin = tuple((n - large_side) // 2 for n in shape)
    tiles = [(large_side, large_origin), *((32, origin) for origin in centered_tiles(shape, 32))]
    result = {"source": details, "rows": [], "skipped": []}
    if mode in ("sparse", "sparse_shifted"):
        protocol = json.loads(FROZEN_SPARSE_PROTOCOL.read_text(encoding="utf-8"))
        for name in ("scripts/exp4_linked_sections.py", "src/linked_sections.py"):
            if sha256(Path(name)) != protocol["sha256"][name]:
                raise ValueError(f"Frozen sparse reconstruction changed: {name}")
        result["sparse_protocol_sha256"] = sha256(FROZEN_SPARSE_PROTOCOL)
        for side, origin in tiles:
            patch = cube(arrays, origin, side)
            rates = (2, 4, 8) if mode == "sparse" and side == large_side else (4,)
            for rate in rates:
                keep = rc.known_slices(side, rate)
                if mode == "sparse_shifted":
                    # Reflect only the sampling pattern; specimen and reconstruction stay fixed.
                    keep = (side - 1) - keep[::-1]
                indexed = float(patch[1][keep].mean())
                row = {"origin_zyx": origin, "side": side, "rate": rate, "keep": keep.tolist(),
                       "visible_indexed_fraction": indexed}
                if indexed < .8:
                    result["skipped"].append(row)
                    continue
                row.update(sparse_score(*patch, keep))
                result["rows"].append(row)
                print(side, origin, rate, {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 5))
                                           for k, v in row["metrics"].items()}, flush=True)
    elif mode == "three_sections":
        patch = cube(arrays, large_origin, large_side)
        result.update(origin_zyx=large_origin, side=large_side, shared_lattice_registration=args.shared_lattice)
        for nominal_positions in (*POSITIONS, *CHECK_POSITIONS):
            positions = tuple(round(p * (large_side - 1) / 63) for p in nominal_positions)
            row = triple_score(*patch, positions, strict_hidden=True, shared_lattice=args.shared_lattice)
            result["rows"].append(row)
            print(positions, row["estimated_positions"], {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 5))
                                                          for k, v in row["metrics"].items()}, flush=True)
    else:
        for side, origin in tiles:
            axes = score_axes(cube(arrays, origin, side)[2])
            result["rows"].append({"origin_zyx": origin, "side": side, "axes": axes})
            print(side, origin, {k: round(v["mean_c2_lags_13_to_24"]["joint_width"], 5)
                                 for k, v in axes.items()}, flush=True)
    suffix = "_shared_lattice" if args.shared_lattice else ""
    path = Path(f"results/exp4/{args.specimen}_labdct_{mode}{suffix}.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
