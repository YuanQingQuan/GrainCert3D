"""Separate measured-plane segmentation error from cross-plane tracking ambiguity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from exp7_4x_beladi_center_gap import moved_schedule
from exp7_beladi_axis_replay import DATA, OUTPUT as ARCHIVE
from exp7_frozen_4x_grain_geometry import cube
from observed import track_sections


OUTPUT = Path("results/exp4/frozen_4x_beladi_observed_identity.json")


def best_remapping_count(prediction, reference):
    if prediction.size == 0:
        return 0
    pred_ids, pred_inv = np.unique(prediction, return_inverse=True)
    ref_ids, ref_inv = np.unique(reference, return_inverse=True)
    counts = np.bincount(pred_inv * len(ref_ids) + ref_inv, minlength=len(pred_ids) * len(ref_ids))
    counts = counts.reshape((len(pred_ids), len(ref_ids)))
    pred_index, ref_index = linear_sum_assignment(counts, maximize=True)
    return int(counts[pred_index, ref_index].sum())


def evaluate(tracks, reference, support):
    all_matches = best_remapping_count(tracks[support], reference[support])
    separate_matches = sum(best_remapping_count(p[m], r[m])
                           for p, r, m in zip(tracks, reference, support))
    total = int(support.sum())
    assert 0 <= all_matches <= separate_matches <= total
    return {
        "voxels": total,
        "per_plane_mismatched": total - separate_matches,
        "shared_remapping_mismatched": total - all_matches,
        "cross_plane_excess_mismatched": separate_matches - all_matches,
    }


def main():
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))["rows"]
    rows = []
    with np.load(DATA) as data:
        arrays = tuple(data[key] for key in ("quat", "mask", "lab"))
    for row in archive:
        if row["slice_normal"] != "z" or row["native_stride"] != 4:
            continue
        origin = row["origin_zyx"]
        q, valid, ref = cube(arrays, origin, 64)
        end = np.asarray(row["keep"])
        center = moved_schedule(end)
        common_planes = np.intersect1d(end, center)
        arms = {}
        for key, keep in (("end_gap", end), ("center_gap", center)):
            with threadpool_limits(limits=2):
                tracks = track_sections(q[keep], valid[keep])
            support = valid[keep] & (ref[keep] > 0)
            shared = np.isin(keep, common_planes)
            arms[key] = {"own_observed_planes": evaluate(tracks, ref[keep], support),
                         "common_observed_planes": evaluate(tracks[shared], ref[keep][shared], support[shared])}
        assert arms["end_gap"]["common_observed_planes"]["per_plane_mismatched"] == (
            arms["center_gap"]["common_observed_planes"]["per_plane_mismatched"])
        rows.append({"origin_zyx": origin, "common_planes": common_planes.tolist(), "metrics": arms})
    assert len(rows) == 12
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
