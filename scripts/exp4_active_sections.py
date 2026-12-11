"""Select sparse EBSD sections using conditional uncertainty about boundary crossings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from exp4_external import load_input
from exp4_hybrid_indep import MATERIALS, load_volume, window_grid
from exp4_identifiability import interior_depth
from exp4_observed import SIZE, cr, mx, rc, track_sections
from exp4_section_flow import sampled_c2
from linked_sections import linked_sections
from section_flow import orientations_from_sections


AL = "AA6014_NoIA"
BUDGET = 4


def crossing_gain(lo, hi, depth):
    """Expected reduction of Bayes L1 loss for a uniformly placed single crossing."""
    n = hi - lo + 1
    left = np.clip(depth - lo + 1, 0, n)
    right = n - left
    return ((n * n // 4) - (left * left // 4) - (right * right // 4)) / n


def select_next(slices, conditional):
    """Use only revealed planes and return the acquisition depth and objective value."""
    keep = sorted(slices)
    measured = np.stack([slices[z][0] for z in keep])
    mask = np.stack([slices[z][1] for z in keep])
    labels = track_sections(measured, mask)
    gaps = []
    minimum_speed = 0.
    radii = np.stack([interior_depth(x) for x in labels]) if conditional else None
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap <= 1:
            continue
        cross = (labels[i] > 0) & (labels[i + 1] > 0) & (labels[i] != labels[i + 1])
        contrast = cr.misorientation_angle(measured[i][cross], measured[i + 1][cross])
        if conditional and cross.any():
            ra, rb = radii[i][cross], radii[i + 1][cross]
            minimum_speed = max(minimum_speed, float(np.max(ra + rb) / gap))
        else:
            ra = rb = None
        gaps.append((lo, hi, contrast, ra, rb))
    best = (-np.inf, -1, -1, None)
    for lo, hi, contrast, ra, rb in gaps:
        gap = hi - lo
        if ra is None:
            lower, upper = 1, gap
        else:
            # Round the last unit in the tolerant direction at equality.
            lower = np.maximum(1, np.ceil(ra / minimum_speed - 1e-6).astype(int))
            upper = gap + 1 - np.maximum(1, np.ceil(rb / minimum_speed - 1e-6).astype(int))
            if np.any(lower > upper):
                raise ValueError("The observed depth bounds are inconsistent")
        for r in range(1, gap):
            gain = float(np.sum(contrast * crossing_gain(lower, upper, r)))
            # Resolve degenerate scores by ordinary longest-gap bisection.
            candidate = (gain, min(r, gap - r), -abs(2 * r - gap), lo + r)
            if candidate[:3] > best[:3]:
                best = candidate
    return best[3], best[0], minimum_speed


def acquisitions(read, initial, budget, conditional):
    revealed = {z: read(z) for z in initial}
    events = []
    for _ in range(budget):
        pos, utility, speed = select_next(revealed, conditional)
        if pos is None or pos in revealed:
            raise ValueError("Invalid selection or no slices remaining")
        revealed[pos] = read(pos)
        events.append({"z": pos, "expected_angle_loss_reduction_sum": utility,
                       "observed_speed_lower_bound": speed if conditional else None})
    return tuple(sorted(revealed)), events


def uniform_keeps(initial, budget):
    """Two fixed, interleaved phases, each spanning the whole depth."""
    slots = np.array([(a + b) // 2 for a, b in zip(initial[:-1], initial[1:])])
    if len(slots) != budget * 2:
        raise ValueError("The two-phase comparison requires two gaps per additional slice")
    return [tuple(sorted((*initial, *slots[i::2].tolist()))) for i in (0, 1)]


def optimal_static_allocation(keep, contrast_by_gap, budget):
    """Exactly optimize the no-feedback uniform-crossing model."""
    plans = {0: (0., ())}
    for lo, hi, contrast in zip(keep[:-1], keep[1:], contrast_by_gap):
        h = hi - lo
        current = {}
        for used, (value, picked) in plans.items():
            for count in range(min(budget - used, h - 1) + 1):
                bins = count + 1
                length, extra = divmod(h, bins)
                loss = (bins - extra) * (length * length // 4) + extra * ((length + 1) ** 2 // 4)
                gain = value + contrast * ((h * h // 4) - loss) / h
                key = used + count
                if key not in current or gain > current[key][0]:
                    cuts = tuple(lo + round(j * h / bins) for j in range(1, bins))
                    current[key] = gain, (*picked, *cuts)
        plans = current
    utility, added = plans[budget]
    return tuple(sorted((*keep, *added))), float(utility)


def static_choices(read, initial, budget):
    inputs = [read(z) for z in initial]
    q = np.stack([a for a, _ in inputs])
    observed = np.stack([b for _, b in inputs])
    lab = track_sections(q, observed)
    weights = []
    for i in range(len(initial) - 1):
        differ = (lab[i] > 0) & (lab[i + 1] > 0) & (lab[i] != lab[i + 1])
        weights.append(float(cr.misorientation_angle(q[i][differ], q[i + 1][differ]).sum()))
    return optimal_static_allocation(initial, weights, budget)


def solve(q, mask, keep):
    observed = q[list(keep)].copy()
    avail = mask[list(keep)]
    observed[~avail] = (1, 0, 0, 0)
    tracks = track_sections(observed, avail)
    lab = linked_sections(observed, tracks, np.asarray(keep), mask.shape)
    pred = orientations_from_sections(observed, tracks, np.asarray(keep), lab)
    np.testing.assert_array_equal(pred[list(keep)], observed)
    return pred, lab


def score_field(pred, labels, q, reference, paired, hidden):
    use = paired & hidden
    angles = cr.misorientation_angle(pred[use], q[use])
    delta = sampled_c2(labels, paired, hidden) - sampled_c2(reference, paired, hidden)
    exact = mx.interface_face_scores(labels, reference, paired, hidden)["exact_f1_micro"]
    return {"hidden_deg": float(angles.mean()), "above15": float(np.mean(angles > 15)),
            "face_f1": exact, "c2_rmse_zyx": np.sqrt(np.mean(delta ** 2, axis=1)).tolist()}


def assess_crossing_prior(reference, mask, initial):
    different, multiple, equal, excursions = (0,) * 4
    for lo, hi in zip(initial[:-1], initial[1:]):
        eligible = np.all(mask[lo:hi + 1] & (reference[lo:hi + 1] > 0), axis=0)
        path = reference[lo:hi + 1]
        steps = (path[:-1] != path[1:]).sum(axis=0)
        mismatch = (path[0] != path[-1]) & eligible
        match = (path[0] == path[-1]) & eligible
        different += int(mismatch.sum())
        multiple += int((mismatch & (steps > 1)).sum())
        equal += int(match.sum())
        excursions += int((match & (steps > 0)).sum())
    return {"different_endpoints": different, "multiple_given_different": multiple,
            "same_endpoints": equal, "excursions_given_same": excursions}


def evaluate(q, mask, reference, include_static=False):
    initial = tuple(rc.known_slices(SIZE, 8).tolist())
    def read(z):
        return q[z], mask[z]
    started = perf_counter()
    chosen = {name: acquisitions(read, initial, BUDGET, conditional)
              for name, conditional in (("crossing", False), ("bounded_crossing", True))}
    acquisition_seconds = perf_counter() - started
    keep_by_name = {"initial": initial, **{name: item[0] for name, item in chosen.items()}}
    keep_by_name.update({f"uniform_{i}": a for i, a in enumerate(uniform_keeps(initial, BUDGET))})
    static_utility = None
    if include_static:
        keep_by_name["optimal_static"], static_utility = static_choices(read, initial, BUDGET)
    unique = {k: solve(q, mask, k) for k in dict.fromkeys(keep_by_name.values())}
    paired = mask & (reference > 0)
    common_hidden = np.ones(mask.shape, bool)
    original_hidden = common_hidden.copy()
    original_hidden[list(initial)] = False
    for k, (_, lab) in unique.items():
        paired &= lab > 0
        common_hidden[list(k)] = False
    rows = {}
    for name, keep in keep_by_name.items():
        pred, lab = unique[keep]
        rows[name] = {"keep": keep, "common_hidden": score_field(pred, lab, q, reference, paired, common_hidden),
                      "original_hidden": score_field(pred, lab, q, reference, paired, original_hidden)}
    return {"metrics": rows, "acquisitions": {name: item[1] for name, item in chosen.items()},
            "acquisition_seconds": acquisition_seconds, "shared_hidden_voxels": int((paired & common_hidden).sum()),
            "original_hidden_voxels": int((paired & original_hidden).sum()),
            "static_expected_angle_loss_reduction_sum": static_utility,
            "initial_crossing_audit": assess_crossing_prior(reference, mask, initial)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", choices=[*MATERIALS, AL], required=True)
    parser.add_argument("--include-static", action="store_true")
    args = parser.parse_args()
    material = args.material
    if material == AL:
        q, mask, ref, *_ = load_input(Path("data/processed/AA6014_NoIA_remote.npz"),
                                     Path("_audit/aa6014_noia_external.json"))
    else:
        q, mask, ref = load_volume(material)
    suffix = "_static" if args.include_static else ""
    out = Path(f"results/exp4/active_sections_{material}{suffix}.json")
    results = {"material": material, "budget": BUDGET, "windows": [], "skipped": []}
    for origin in window_grid(mask.shape):
        tile = tuple(slice(i, i + SIZE) for i in origin)
        if mask[tile].mean() < .8:
            results["skipped"].append(origin)
        else:
            row = evaluate(q[tile], mask[tile], ref[tile], args.include_static)
            results["windows"].append({"origin_zyx": origin, **row})
            print(material, origin, {k: round(v["common_hidden"]["hidden_deg"], 3)
                                    for k, v in row["metrics"].items()}, flush=True)
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(out)


if __name__ == "__main__":
    main()
