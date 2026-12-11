"""Test volume-conserving hidden rearrangements from measured orthogonal sections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import wasserstein_distance

from exp4_external import load_input
from exp4_hybrid_indep import MATERIALS
from exp4_observed import BOXES, SIZE, cr, load_reference, mx, track_sections
from exp5_observed import nearest_planes, rank_offsets, section_scores, texture_l1
from exp5_stereology import POSITIONS, CHECK_POSITIONS, CENTRAL, clamped_plane_mask
from chord_exchange import constrained_exchange, lineal_count
from grains import grain_neighbors, grain_table, segment_grains


AL = "AA6014_NoIA"


def observed_targets(labels):
    targets = []
    for lag in (1, 4):
        for axis in range(3):
            samples = [lineal_count(lab, axis - (axis > normal), lag)
                       for normal, lab in enumerate(labels) if axis != normal]
            n, total = np.sum(samples, axis=0)
            targets.append(n / total)
    return np.asarray(targets)


def long_range_scores(labels, reference, common, hidden):
    """Use directional pairs with at least one hidden endpoint at lags 13–24."""
    scores = []
    for axis in range(3):
        pred, ref, mask, missing = [np.moveaxis(a, axis, 0) for a in (labels, reference, common, hidden)]
        delta = []
        for lag in range(13, 25):
            use = mask[:-lag] & mask[lag:] & (missing[:-lag] | missing[lag:])
            a = (pred[:-lag] == pred[lag:])[use]
            b = (ref[:-lag] == ref[lag:])[use]
            delta.append(float(a.mean()) - float(b.mean()))
        scores.append(float(np.sqrt(np.mean(np.square(delta)))))
    return scores


def aspect(field, mask):
    table = grain_table(np.where(mask, field, 0), (1, 1, 1))
    use = (table["count"] >= 16) & (np.linalg.eigvalsh(table["inertia"])[:, 0] > 1e-8)
    return np.log(table["aspect"][use])


def evaluate(q, valid, reference, positions, seeds, batches, move_limits=None):
    sections = [q.take(i, axis) for axis, i in enumerate(positions)]
    masks = [valid.take(i, axis) for axis, i in enumerate(positions)]
    start = perf_counter()
    offsets = rank_offsets(sections, masks, count=1)[0][0]
    initial_q, indexed = nearest_planes(sections, masks, offsets)
    fixed = clamped_plane_mask(valid.shape, masks, offsets)
    obs_labels = [track_sections(a[None], b[None]) for a, b in zip(sections, masks)]
    target = observed_targets([lab[0] for lab in obs_labels])
    base_label, _ = segment_grains(initial_q, indexed, threshold=5., min_voxels=16)
    initial_flat = initial_q.reshape(-1, 4)
    expected_fixed = initial_q[fixed]
    generated = {}
    for name, use_chords in (("faces", False), ("chords", True)):
        variants = []
        for j, seed in enumerate(seeds):
            field, order, info = constrained_exchange(base_label, fixed, target, seed, batches,
                                                       finite_chords=use_chords,
                                                       move_limit=None if move_limits is None else move_limits[j])
            q_rec = initial_flat[order]
            np.testing.assert_array_equal(q_rec[fixed], expected_fixed)
            variants.append((field, q_rec, {"seed": seed, **info,
                                           "observed_target_l2": float(np.linalg.norm(np.asarray(info["final"]) - target))}))
        generated[name] = variants
    elapsed = perf_counter() - start
    paired = valid & (reference > 0) & (base_label > 0)
    hidden = ~clamped_plane_mask(valid.shape, masks, positions)
    use = paired & hidden
    true_aspect = aspect(reference, paired)

    def score(field, predicted):
        error = cr.misorientation_angle(predicted[use], q[use])
        aspects = aspect(field, paired)
        return {"hidden_deg": float(error.mean()),
                "faces_f1": mx.interface_face_scores(field, reference, paired, hidden)["exact_f1_micro"],
                "hidden_c2_lag13_24_zyx": long_range_scores(field, reference, paired, hidden),
                "texture_l1": texture_l1(predicted, q, use),
                "size_distribution": mx.grain_scores(field, reference, paired),
                "aspect_log_wasserstein": float(wasserstein_distance(aspects, true_aspect))
                if len(aspects) and len(true_aspect) else None,
                "contacts": len(grain_neighbors(field, paired))}

    baseline = score(base_label, initial_q)
    outputs = {}
    for name, variants in generated.items():
        results = [{**info, **score(field, predicted)} for field, predicted, info in variants]
        mean_disagreement = None
        if len(variants) > 1:
            mean_disagreement = float(np.mean([np.mean(cr.misorientation_angle(p[use], variants[0][1][use]))
                                               for _, p, _ in variants[1:]]))
        outputs[name] = {"candidates": results, "candidate_mean_disagreement": mean_disagreement}
    return {"reference_offsets_zyx": positions, "estimated_offsets_zyx": offsets,
            "shared_hidden_voxels": int(use.sum()), "target_axes_lag1_then_lag4": target.tolist(),
            "measured_fit": section_scores(initial_q, indexed, sections, masks, offsets, obs_labels),
            "baseline": baseline, "methods": outputs, "seconds_generation": elapsed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*MATERIALS, AL], required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--first", action="store_true")
    modes.add_argument("--matched-count", action="store_true",
                       help="replay the first seed at matched accepted exchange count")
    args = parser.parse_args()
    material = args.material
    if material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as archive:
            arrays = [archive[name] for name in ("quat", "mask", "lab")]
    elif material == AL:
        arrays = load_input(Path("data/processed/AA6014_NoIA_remote.npz"),
                            Path("_audit/aa6014_noia_external.json"))[:3]
    else:
        arrays = load_reference(material)
    origin = (0, 0, 0) if material == AL else CENTRAL.get(material, BOXES.get(material))
    tile = tuple(slice(o, o + SIZE) for o in origin)
    arrays = [a[tile] for a in arrays]
    prefix = Path(f"results/exp5/chord_exchange_{material}.json")
    recorded = json.loads(prefix.read_text(encoding="utf-8")) if args.matched_count else None
    suffix = "_first" if args.first else "_matched" if args.matched_count else ""
    out = Path(f"results/exp5/chord_exchange_{material}{suffix}.json")
    results = {"material": material, "origin_zyx": origin, "batches": 180, "runs": []}
    for i, positions in enumerate(POSITIONS[:1] if args.first else (*POSITIONS, *CHECK_POSITIONS)):
        seeds = ((95172 + 3 * i,) if args.first or args.matched_count
                 else tuple(95172 + 3 * i + j for j in range(3)))
        limits = None
        if recorded is not None:
            run = recorded["runs"][i]
            assert tuple(run["reference_offsets_zyx"]) == positions
            limits = (min(run["methods"][k]["candidates"][0]["accepted"] for k in ("faces", "chords")),)
        result = evaluate(*arrays, positions, seeds, results["batches"], limits)
        if limits is not None:
            result["accepted_limit"] = limits[0]
        results["runs"].append(result)
        out.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        print(material, positions, result["baseline"]["hidden_c2_lag13_24_zyx"],
              {k: [(x["accepted"], x["hidden_c2_lag13_24_zyx"]) for x in v["candidates"]]
               for k, v in result["methods"].items()}, flush=True)


if __name__ == "__main__":
    main()
