"""Frozen 4× reconstruction along each native axis in independent ferritic steel."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp4_external import sha256
from exp4_linked_sections import evaluate
from exp4_observed import rc
from exp7_al1050_labdct import centered_tiles, cube


DATA = Path("data/processed/BeladiFerrite_full.npz")
AUDIT = Path("_audit/beladi_ferrite_audit.json")
OUTPUT = Path("results/exp4/beladi_ferrite_axis_replay.json")
SIDE = 64


def main():
    meta = json.loads(AUDIT.read_text(encoding="utf-8"))
    spacing = meta["spacing_um_zyx"]
    with np.load(DATA) as data:
        arrays = tuple(data[k] for k in ("quat", "mask", "lab"))
    result = {"source_sha256": sha256(DATA), "source_audit_sha256": sha256(AUDIT), "spacing_um_zyx": spacing,
              "rows": [], "skipped": []}
    for origin in centered_tiles(arrays[1].shape, SIDE):
        patch = cube(arrays, origin, SIDE)
        for axis, stride in ((0, 4), (1, 4), (2, 4), (0, 3)):
            oriented = [np.moveaxis(value, axis, 0) for value in patch]
            keep = rc.known_slices(SIDE, stride)
            coverage = float(oriented[1][keep].mean())
            row = {"origin_zyx": origin, "slice_normal": "zyx"[axis], "native_stride": stride,
                   "nominal_plane_spacing_um": spacing[axis] * stride, "keep": keep.tolist(),
                   "visible_indexed_fraction": coverage}
            if coverage < .8:
                result["skipped"].append(row)
                continue
            row.update(evaluate(*oriented, keep))
            result["rows"].append(row)
            print(origin, "zyx"[axis], stride,
                  {k: (round(v["hidden_deg"], 4), round(v["face_f1"], 5)) for k, v in row["metrics"].items()},
                  flush=True)
            tmp = OUTPUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
            tmp.replace(OUTPUT)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
