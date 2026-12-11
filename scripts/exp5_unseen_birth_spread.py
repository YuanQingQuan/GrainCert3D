"""Measure reproducibility and calibration of unobserved-grain candidate regions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_unseen_grain_births import OUTPUT as BIRTHS, sphere_at


OUTPUT = Path("results/exp5/unseen_birth_spread.json")


def mask_from_records(records, support):
    occupied = np.zeros_like(support)
    for entry in records:
        box, ball = sphere_at(np.array(entry["center_zyx"]), entry["radius_voxels"], support.shape)
        occupied[box] |= ball & support[box]
    return occupied


def audit(q, valid, reference, row):
    original, inferred = row["positions"], row["offsets"]
    sections = [q.take(p, axis=a) for a, p in enumerate(original)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(original)]
    _, aligned = nearest_planes(sections, masks, inferred)
    actual = geometry_exposure(valid.shape, original)
    inferred = geometry_exposure(valid.shape, inferred)
    support = aligned & ~inferred
    compare = support & ~actual & valid & (reference > 0)
    missing = ~np.isin(reference, np.unique(reference[actual & valid]))
    sets = {m: [mask_from_records(c["methods"][m]["proposals"], support) for c in row["candidates"]]
            for m in ("uniform", "clearance")}
    outcome = {}
    for m, proposals in sets.items():
        overlaps = sum(p[compare].astype(np.int8) for p in proposals)
        ref = missing[compare]
        bins = [{"frequency": k / len(proposals), "voxels": int((overlaps == k).sum()),
                 "truly_unseen": int((ref & (overlaps == k)).sum())}
                for k in range(len(proposals) + 1)]
        denominator = sum(p[compare].sum() for p in proposals)
        outcome[m] = {"frequency_bins": bins, "seed_pair_dice": float(2 * bins[-1]["voxels"] / denominator)
                      if denominator else None}
    return {"positions": original, "candidate_spread": outcome}


def main():
    data = json.loads(BIRTHS.read_text(encoding="utf-8"))
    index = {e["specimen"]: e for e in data["windows"]}
    if len(index) != 5 or any(len(e["rows"]) != 3 for e in index.values()):
        raise ValueError("Complete all five specimen birth runs first")
    windows = {}
    for name, origin, arrays in cases():
        if name in index:
            if list(origin) != index[name]["origin"]:
                raise ValueError("Birth window origin does not match the measured volume")
            windows[name] = [audit(*arrays, row) for row in index[name]["rows"]]
    OUTPUT.write_text(json.dumps(windows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
