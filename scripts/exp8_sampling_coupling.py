"""Quantify the axial sampling limit for nearest-plane grain propagation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp4_observed import BOXES, FERRITE, TUTORIAL, SIZE, load_reference, rc


def coupling(lab, valid, stride):
    """Audit the endpoint mismatch and exact bound on fully indexed paths."""
    valid = valid & (lab > 0)
    valid_edges = valid[:-1] & valid[1:]
    cut = (lab[:-1] != lab[1:]) & valid_edges
    zeros = np.zeros((1, *lab.shape[1:]), dtype=int)
    crossings = np.concatenate((zeros, np.cumsum(cut, axis=0)))
    gaps = np.concatenate((zeros, np.cumsum(~valid_edges, axis=0)))
    keep = rc.known_slices(lab.shape[0], stride)
    rows = {}
    endpoint_count = 0
    for z in np.setdiff1d(np.arange(lab.shape[0]), keep).tolist():
        nearest = int(keep[np.argmin(np.abs(keep - z))])
        lag = abs(nearest - z)
        pair = valid[z] & valid[nearest]
        endpoint_count += int(pair.sum())
        complete = pair & (gaps[z] == gaps[nearest])
        counts = np.abs(crossings[z] - crossings[nearest])[complete]
        row = rows.setdefault(lag, {"paths": 0, "different_endpoints": 0, "paths_with_crossing": 0,
                                    "crossings": 0})
        row["paths"] += int(complete.sum())
        row["different_endpoints"] += int((lab[z, complete] != lab[nearest, complete]).sum())
        row["paths_with_crossing"] += int((counts > 0).sum())
        row["crossings"] += int(counts.sum())
    paths = sum(row["paths"] for row in rows.values())
    different = sum(row["different_endpoints"] for row in rows.values())
    with_cut = sum(row["paths_with_crossing"] for row in rows.values())
    crossings_count = sum(row["crossings"] for row in rows.values())
    if not paths or not different <= with_cut <= crossings_count:
        raise ValueError("No supported transitions or violation of the crossing inequalities")
    mean_lag = sum(lag * row["paths"] for lag, row in rows.items()) / paths
    density = float(cut.sum() / valid_edges.sum())
    return {"stride_vox": stride, "reference_valid_paths": paths, "fully_indexed_fraction": paths / endpoint_count,
            "lag_counts": rows, "mean_lag_vox": mean_lag, "adjacent_boundary_probability": density,
            "lag_over_mean_chord_scale": mean_lag * density,
            "oracle_nearest_grain_mismatch": different / paths,
            "pathwise_upper": with_cut / paths, "crossing_count_upper": min(1., crossings_count / paths)}


def main():
    cases = {}
    for material in (*BOXES, TUTORIAL, FERRITE):
        start = {TUTORIAL: (0, 4, 4), FERRITE: (2, 4, 4)}.get(material, BOXES.get(material))
        window = tuple(slice(p, p + SIZE) for p in start)
        _, valid, lab = load_reference(material)
        cases[material] = [coupling(lab[window], valid[window], k) for k in (2, 4, 8)]
    with np.load("data/processed/NIST_IN718.npz") as source:
        lab, valid = source["lab"], source["mask"]
    cases["NIST_IN718"] = [coupling(lab, valid, k) for k in (2, 4, 8)]
    cases["NIST_IN718_same_fov_8_native_slabs"] = [
        {"native_grid_step": step, **coupling(lab[::step, ::step, ::step],
                                            valid[::step, ::step, ::step], 8 // step)}
        for step in (4, 2, 1)]
    path = Path("results/exp8/sampling_coupling.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases, indent=2, allow_nan=False), encoding="utf-8")
    for material, rows in cases.items():
        print(material, [(round(row["lag_over_mean_chord_scale"], 4),
                          round(row["oracle_nearest_grain_mismatch"], 4)) for row in rows])


if __name__ == "__main__":
    main()
