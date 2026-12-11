"""Exact orientation-error floor for a fixed observed-grain dictionary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from exp4_observed import BOXES, SIZE, cr, load_reference, rc, track_orientations, track_sections


def dictionary_floor(quat, dictionary):
    """Minimum cubic disorientation to a finite candidate set via quaternion lifts."""
    candidates = cr.quat_mul(dictionary[:, None, :], cr.CUBIC_SYM_QUATS).reshape(-1, 4)
    candidates /= np.linalg.norm(candidates, axis=-1, keepdims=True)
    tree = cKDTree(np.concatenate((candidates, -candidates)))
    unit = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    distances, _ = tree.query(unit, workers=1)
    return np.degrees(4 * np.arcsin(np.clip(distances / 2, 0.0, 1.0)))


def floor_case(q, valid, truth, rate):
    keep = rc.known_slices(q.shape[0], rate)
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    tracks = track_sections(measured, valid[keep])
    ids = np.unique(tracks[tracks > 0])
    orientations = track_orientations(measured, tracks)[ids]
    present = np.unique(truth[keep][valid[keep]])
    is_visible = np.isin(truth, present)
    hidden = valid & (truth > 0)
    hidden[keep] = False
    floor = dictionary_floor(q[hidden], orientations)
    visible_cases = is_visible[hidden]

    def summarize(angles):
        return {"voxels": int(len(angles)), "floor_mean_deg": float(angles.mean()) if len(angles) else None,
                "fraction_floor_gt5deg": float(np.mean(angles > 5)) if len(angles) else None}

    return {"observed_dictionary_size": len(ids),
            "hidden_grain_ids_not_seen": len(np.unique(truth[hidden & ~is_visible])),
            "all": summarize(floor), "grain_observed": summarize(floor[visible_cases]),
            "grain_absent_from_observations": summarize(floor[~visible_cases])}


def main():
    path = Path("results/exp4/orientation_floor.json")
    output = {}
    for name in (*BOXES, "NIST_IN718"):
        if name == "NIST_IN718":
            with np.load("data/processed/NIST_IN718.npz") as data:
                q, mask, lab = data["quat"], data["mask"], data["lab"]
        else:
            q, mask, lab = load_reference(name)
            box = tuple(slice(i, i + SIZE) for i in BOXES[name])
            q, mask, lab = q[box], mask[box], lab[box]
        output[name] = {str(rate): floor_case(q, mask, lab, rate) for rate in (2, 4, 8)}
        path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
        print(name, {k: (v["hidden_grain_ids_not_seen"], v["all"]["floor_mean_deg"])
                     for k, v in output[name].items()}, flush=True)


if __name__ == "__main__":
    main()
