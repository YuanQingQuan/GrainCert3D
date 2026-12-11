"""Stochastic 3D candidates conditioned on three measured EBSD sections."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from exp4_observed import BOXES, SIZE, FERRITE, TUTORIAL, cr, load_reference, mx, track_sections
from exp5_observed import nearest_planes, rank_offsets
from exp5_joint_targets import LAGS, directional_pair_counts, partial_targets, score_held_out
from generate import voronoi_labels
from grains import segment_grains
from partition_constraints import four_point_marginals, nearest_partition_marginals


CONFIGS = ((.5, 0), (1, 0), (2, 0), (.5, .5), (1, .5), (2, .5), (1, 1))
POSITIONS = ((25, 36, 29), (22, 28, 41), (42, 19, 33))
CHECK_POSITIONS = ((18, 40, 24), (29, 22, 46), (37, 43, 20))
CENTRAL = {TUTORIAL: (0, 4, 4), FERRITE: (2, 4, 4), "NIST_IN718": (32, 32, 32)}


def cut_probabilities(sections):
    """Observed axial nearest-neighbor boundary fractions, pooled by direction."""
    output = []
    for axis in range(3):
        delta = np.eye(3, dtype=int)[axis]
        same, n = np.sum([directional_pair_counts(lab, np.delete(delta, normal))
                          for normal, lab in enumerate(sections) if normal != axis], axis=0)
        # Half-count smoothing keeps the metric finite with no observed cuts.
        output.append((n - same + .5) / (n + 1))
    return np.asarray(output)


def reference_scale():
    """Calibrate the pixel-grid Voronoi constant solely on synthetic cubes."""
    rng = np.random.default_rng(820531)
    rates = []
    for _ in range(3):
        lab = voronoi_labels((48, 48, 48), rng.uniform(0, 48, (216, 3)))
        rates.extend(float((np.diff(lab, axis=i) != 0).mean()) for i in range(3))
    return float(np.mean(rates) * 48 / np.cbrt(216))


def target_profile(sections):
    cuts = cut_probabilities(sections)
    empirical = [partial_targets(sections, lag) for lag in LAGS]
    feasible = np.asarray([nearest_partition_marginals(p) for p in empirical])
    return np.r_[cuts, feasible.ravel()]


def quadrant_sensitivity(sections, target):
    """Measure sensitivity to excluding a different quadrant on each observed plane."""
    errors = []
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        subsample = []
        for sl in sections:
            ny, nx = sl.shape
            ys, xs = (0, ny // 2, ny), (0, nx // 2, nx)
            remainder = sl.copy()
            remainder[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = 0
            subsample.append(remainder)
        errors.append(float(np.mean(np.abs(target_profile(subsample) - target))))
    return float(np.median(errors))


def stable_selection(raw_choice, losses, sensitivity):
    """Require the advantage over the baseline to survive an L1 target perturbation."""
    return raw_choice if losses[0] - losses[raw_choice] > 2 * sensitivity else 0


def sampled_sites(grid, scale, n_seeds, rng):
    seeds = rng.uniform(0, 1, (n_seeds, 3)) * np.array(grid.shape[1:])
    tree = cKDTree(seeds * scale)
    distance, labels = tree.query(np.moveaxis(grid, 0, -1).reshape(-1, 3) * scale)
    return distance.reshape(grid.shape[1:]), labels.reshape(grid.shape[1:])


def clamped_plane_mask(shape, masks, offsets):
    observed = np.zeros(shape, dtype=bool)
    for axis, (mask, pos) in enumerate(zip(masks, offsets)):
        observed[tuple(pos if edge == axis else slice(None) for edge in range(3))] |= mask
    return observed


def profile_label_field(lab, valid):
    cuts = []
    for axis in range(3):
        delta = np.eye(3, dtype=int)[axis]
        equal, n = directional_pair_counts(lab, delta)
        cuts.append((n - equal) / n)
    distant = []
    for lag in LAGS:
        equal, total = four_point_marginals(lab, valid, (lag,) * 3)
        distant.append(equal / total)
    return np.r_[cuts, np.ravel(distant)]


def candidates_from_sections(sections, masks, offsets, calibrator, seed):
    """Use measured sections and a fixed random seed. No 3D truth enters this function."""
    base, valid = nearest_planes(sections, masks, offsets)
    labeled = [track_sections(q[None], m[None])[0] for q, m in zip(sections, masks)]
    target = target_profile(labeled)
    rates = target[:3]
    measured = clamped_plane_mask(valid.shape, masks, offsets)
    if not measured.any():
        raise ValueError("No measured voxels in the registered planes")
    # Distances are in units of the observed directional chord proxy 1 / b_i.
    distance = ndi.distance_transform_edt(~measured, sampling=rates)
    mean = float(np.exp(np.mean(np.log(rates))))
    count = int(np.clip(round(np.prod(valid.shape) * (mean / calibrator) ** 3), 1, 20_000))
    grid = np.indices(valid.shape, dtype=np.int16)
    bank = np.concatenate([q[m] for q, m in zip(sections, masks)])
    rng = np.random.default_rng(seed)
    proposals = []

    def remember(name, q, inserted, n_seeds, support):
        lab, _ = segment_grains(q, support, threshold=5.0, min_voxels=16)
        lab[~support] = 0
        profile = profile_label_field(lab, support)
        proposals.append({"design": name, "q": q, "lab": lab, "seeds": n_seeds,
                          "synthetic_fraction": inserted, "profile": profile.tolist(),
                          "fitted_loss": float(np.mean(np.abs(profile - target)))})

    remember("nearest_plane", base, 0., 0, valid)
    for factor, guard in CONFIGS:
        n = max(1, round(count * factor))
        dist, sites = sampled_sites(grid, rates, n, rng)
        populate = ~measured & (dist + guard < distance)
        q = base.copy()
        q[populate] = bank[rng.integers(0, len(bank), size=n)][sites[populate]]
        if not np.array_equal(q[measured], base[measured]):
            raise AssertionError("A candidate changed a registered measurement")
        remember(f"{factor:g}_intensity_{guard:g}_guard", q, float(populate.mean()), n, valid | populate)
    return proposals, target, rates, measured, count, quadrant_sensitivity(labeled, target)


def evaluate(q, valid, reference, positions, calibrator, seed, artifact=None):
    sections = [q.take(p, axis) for axis, p in enumerate(positions)]
    masks = [valid.take(p, axis) for axis, p in enumerate(positions)]
    offsets = rank_offsets(sections, masks, count=1)[0][0]
    start = perf_counter()
    candidates, target, rates, measured, count, sensitivity = candidates_from_sections(
        sections, masks, offsets, calibrator, seed)
    elapsed = perf_counter() - start
    losses = [p["fitted_loss"] for p in candidates]
    selected = int(np.argmin(losses))
    robust = stable_selection(selected, losses, sensitivity)
    hidden = ~clamped_plane_mask(valid.shape, masks, positions)
    # Require common scoring support so differences cannot arise from relabeling masked voxels.
    choice = {"nearest_plane": 0, "selected": selected, "guarded": robust}
    common = valid & (reference > 0)
    for i in set(choice.values()):
        common &= candidates[i]["lab"] > 0
    scored = {i: {**score_held_out(candidates[i]["q"], candidates[i]["lab"], q, reference, common, hidden),
                  "grain_volume_derived_sizes": mx.grain_scores(candidates[i]["lab"], reference, common)}
              for i in set(choice.values())}
    scores = {name: scored[i] for name, i in choice.items()}
    if artifact is not None:
        np.savez_compressed(artifact, quat=candidates[selected]["q"].astype(np.float32),
                            lab=candidates[selected]["lab"], observed=measured)
    use = common & hidden
    error = cr.misorientation_angle(candidates[selected]["q"][use], q[use])
    spread = np.mean([cr.misorientation_angle(candidates[selected]["q"][use], candidates[i]["q"][use])
                      for i in range(len(candidates)) if i != selected], axis=0)
    corr = float(spearmanr(error, spread).statistic) if np.ptp(spread) and np.ptp(error) else None
    return {"true_offsets": positions, "estimated_offsets": offsets, "seed": seed,
            "seconds_generation": elapsed, "target": target.tolist(), "cut_probabilities_zyx": rates.tolist(),
            "nominal_seed_count": count, "registered_measured_voxels": int(measured.sum()),
            "selected": selected, "guarded": robust, "quadrant_target_sensitivity": sensitivity,
            "candidates": [{k: v for k, v in a.items() if k not in ("q", "lab")} for a in candidates],
            "scores": scores, "paired_hidden_voxels": int(use.sum()), "spread_error_spearman": corr}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*BOXES, *CENTRAL], required=True)
    parser.add_argument("--check", action="store_true", help="Use the fixed alternate section locations")
    parser.add_argument("--save-example", action="store_true", help="Save only the first selected synthetic volume")
    args = parser.parse_args()
    if args.material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as data:
            q, valid, lab = data["quat"], data["mask"], data["lab"]
    else:
        q, valid, lab = load_reference(args.material)
    origin = CENTRAL.get(args.material, BOXES.get(args.material))
    box = tuple(slice(o, o + SIZE) for o in origin)
    suffix = "_check" if args.check else ""
    out = Path(f"results/exp5/stereology_{args.material}{suffix}.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    calibrator = reference_scale()
    report = {"material": args.material, "origin_zyx": origin,
              "synthetic_calibration_constant": calibrator, "runs": []}
    for i, pos in enumerate(CHECK_POSITIONS if args.check else POSITIONS):
        artifact = out.with_name(f"stereology_synthetic_{args.material}{suffix}.npz") if args.save_example and i == 0 else None
        trial = evaluate(q[box], valid[box], lab[box], pos, calibrator, 819103 + i, artifact)
        report["runs"].append(trial)
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(args.material, i, trial["selected"], [round(s["hidden_deg"], 3) for s in trial["scores"].values()],
              flush=True)


if __name__ == "__main__":
    main()
