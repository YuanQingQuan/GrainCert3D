"""Compare raw and jointly feasible two-point targets inferred from three sections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from exp4_observed import BOXES, FERRITE, SIZE, cr, load_reference, mx, track_sections
from exp5_observed import nearest_planes, rank_offsets, texture_l1
from grains import grain_neighbors, segment_grains
from partition_constraints import PAIRS, four_point_marginals, nearest_partition_marginals


LAGS = (2, 4, 8, 12)
SCALES = ((1, 1, 1), (.65, 1, 1), (1, .65, 1), (1, 1, .65),
          (1.5, 1, 1), (1, 1.5, 1), (1, 1, 1.5))


def directional_pair_counts(lab, delta):
    slices = [(max(0, -step), min(n, n - step)) for n, step in zip(lab.shape, delta)]
    a = lab[tuple(slice(lo, hi) for lo, hi in slices)]
    b = lab[tuple(slice(lo + step, hi + step) for (lo, hi), step in zip(slices, delta))]
    mask = (a > 0) & (b > 0)
    return int(((a == b) & mask).sum()), int(mask.sum())


def partial_targets(sections, lag):
    coords = np.vstack((np.zeros(3, int), lag * np.eye(3, dtype=int)))
    targets = []
    for a, b in PAIRS:
        delta = coords[b] - coords[a]
        scores = [directional_pair_counts(section, np.delete(delta, i))
                  for i, section in enumerate(sections) if delta[i] == 0]
        equal, total = np.sum(scores, axis=0)
        if not total:
            raise ValueError("No observed pair for one target direction")
        targets.append(equal / total)
    return np.array(targets)


def score_held_out(q, lab, q_true, ref, valid, hidden):
    mask = valid & (ref > 0) & (lab > 0)
    use = hidden & mask
    distant = {}
    for axis in "zyx":
        _, pred = mx.c2_profile(lab, mask, axis, 24)
        _, true = mx.c2_profile(ref, mask, axis, 24)
        distant[axis] = float(np.sqrt(np.mean((pred[12:] - true[12:]) ** 2)))
    return {
        "hidden_deg": float(cr.misorientation_angle(q[use], q_true[use]).mean()),
        "hidden_texture_l1": texture_l1(q, q_true, use),
        "exact_face_f1": mx.interface_face_scores(lab, ref, mask, hidden)["exact_f1_micro"],
        "reference_grain_contacts": len(grain_neighbors(ref, mask)),
        "predicted_grain_contacts": len(grain_neighbors(lab, mask)),
        "unconditioned_lags_13_to_24_rmse": distant,
    }


def evaluate(q_true, valid, ref, positions):
    sections = [q_true.take(p, axis) for axis, p in enumerate(positions)]
    masks = [valid.take(p, axis) for axis, p in enumerate(positions)]
    labels = [track_sections(q[None], mask[None])[0] for q, mask in zip(sections, masks)]
    raw = np.stack([partial_targets(labels, lag) for lag in LAGS])
    feasible = np.stack([nearest_partition_marginals(row) for row in raw])
    offsets = rank_offsets(sections, masks, count=1)[0][0]
    candidates = []
    for scale in SCALES:
        predicted, mask = nearest_planes(sections, masks, offsets, scale)
        lab, _ = segment_grains(predicted, mask, threshold=5., min_voxels=16)
        profile = []
        for lag in LAGS:
            equal, total = four_point_marginals(lab, mask, (lag,) * 3)
            profile.append(equal / total)
        profile = np.asarray(profile)
        candidates.append({"axis_scale_zyx": scale, "profile": profile.tolist(),
                           "raw_l1": float(np.abs(profile - raw).mean()),
                           "feasible_l1": float(np.abs(profile - feasible).mean()),
                           "q": predicted, "lab": lab})
    chosen = {"nearest_plane": 0,
              "raw_target": int(np.argmin([x["raw_l1"] for x in candidates])),
              "feasible_target": int(np.argmin([x["feasible_l1"] for x in candidates]))}
    hidden = np.ones(valid.shape, bool)
    for axis, position in enumerate(positions):
        hidden[tuple(position if i == axis else slice(None) for i in range(3))] = False
    scores = {idx: score_held_out(candidates[idx]["q"], candidates[idx]["lab"],
                                  q_true, ref, valid, hidden) for idx in set(chosen.values())}
    return {"reference_offsets_zyx": positions, "estimated_offsets_zyx": offsets,
            "raw": raw.tolist(), "feasible": feasible.tolist(),
            "l1_correction_per_lag": np.abs(raw - feasible).sum(axis=1).tolist(),
            "candidate_profiles": [{k: v for k, v in c.items() if k not in ("q", "lab")} for c in candidates],
            "chosen": chosen, "selected_scores": {k: scores[v] for k, v in chosen.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*BOXES, FERRITE, "NIST_IN718"], required=True)
    args = parser.parse_args()
    if args.material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as data:
            q, valid, labels = data["quat"], data["mask"], data["lab"]
        origin = (32, 32, 32)
    else:
        q, valid, labels = load_reference(args.material)
        origin = (2, 4, 4) if args.material == FERRITE else BOXES[args.material]
    box = tuple(slice(i, i + SIZE) for i in origin)
    out = Path(f"results/exp5/joint_targets_{args.material}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {"material": args.material, "lags_vox": LAGS, "source_origin_zyx": origin, "runs": []}
    for positions in ((25, 36, 29), (22, 28, 41), (42, 19, 33)):
        run = evaluate(q[box], valid[box], labels[box], positions)
        results["runs"].append(run)
        out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, positions, run["chosen"], run["l1_correction_per_lag"],
              {k: round(v["hidden_deg"], 3) for k, v in run["selected_scores"].items()}, flush=True)


if __name__ == "__main__":
    main()
