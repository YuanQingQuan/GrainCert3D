"""Fit a visible-section-only check for candidate area transfers in 4x reconstruction."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from exp4_linked_endpoint_area import disjoint_contact_cases, eligible_window, external_cases
from exp4_linked_true_area_and_placement import match_endpoints
from exp4_observed import cr, mx, rc, track_sections
from exp4_section_flow import sampled_c2
from exp5_scout_planes import cases
from exp7_al1050_labdct import centered_tiles
from linked_endpoint_area import area_budget, endpoint_curvature, gap_costs, limit_area_drift, measured_contacts
from linked_sections import linked_sections
from section_flow import orientations_from_sections


OUTPUT = Path("results/exp4/linked_endpoint_observed_transfer_rank.json")
TRANSFER_OUTPUT = Path("results/exp4/linked_endpoint_observed_transfer_external.json")
ATTRIBUTION_OUTPUT = Path("results/exp4/linked_endpoint_observed_transfer_attribution.json")
TRANSFER_SPECIMENS = ("E309L", "NIST_IN718", "Al1050", "AA6014_NoIA", "AA6014_IA_interior")
MIN_ADVANTAGE = 2.
MODES = ("curved_area", "observed_rank", "observed_abstain", "distance_matched")


def candidates(left, right, support, grains, area_left, area_right, cost, target, t, width):
    start = cost.argmin(axis=0)
    count = np.bincount(start, minlength=len(grains))
    active = ((count[start] > target[start])[None, :] & (count < target)[:, None]
              & (cost - cost[start, np.arange(len(start))] <= 2.))
    receiver, points = np.nonzero(active)
    donor = start[points]
    l, r = left[support][points], right[support][points]
    a, b = grains[donor], grains[receiver]
    left_a, right_a = area_left[donor], area_right[donor]
    left_b, right_b = area_left[receiver], area_right[receiver]
    geometry = measured_contacts(left, right, grains)
    features = np.column_stack((
        (cost[receiver, points] - cost[donor, points]) / width,
        cost[donor, points] / width,
        (l == a), (r == a), (l == b), (r == b),
        np.log1p(left_a + right_a), np.log1p(left_b + right_b),
        (left_a - right_a) / (left_a + right_a),
        (left_b - right_b) / (left_b + right_b),
        (count[donor] - target[donor]) / np.maximum(1, count[donor]),
        (target[receiver] - count[receiver]) / np.maximum(1, target[receiver]),
        geometry[donor, receiver],
        np.full(len(points), t),
    ))
    return start, receiver, points, features


def endpoint_orientations(a, b, qa, qb, grains, positions, requested):
    out = np.empty((len(requested), 4), dtype=qa.dtype)
    for track in np.unique(requested):
        use = track == requested
        region = np.argwhere(a == grains[track])
        values = qa
        if not len(region):
            region = np.argwhere(b == grains[track])
            values = qb
        _, j = cKDTree(region).query(positions[use])
        out[use] = values[tuple(region[j].T)]
    return out


def visible_examples(measured, available, keep):
    features, responses = [], []
    pseudo_windows = 0
    for parity in (0, 1):
        retained = np.arange(parity, len(keep), 2)
        if len(retained) < 2:
            continue
        measured_end = measured[retained]
        track = track_sections(measured_end, available[retained])
        endpoints = keep[retained]
        for i, lo, hi, fractions, support, grains, a, b, dense in gap_costs(track, endpoints):
            held = retained[i] + 1
            z = keep[held]
            j = z - lo - 1
            t = fractions[j]
            cost = dense[:, j]
            target = area_budget(a, b, t, cost.shape[1], "mixed")
            left, right = track[i:i+2]
            start, receiver, points, x = candidates(left, right, support, grains, a, b, cost, target, t, hi-lo)
            usable = available[held][support][points]
            receiver, points, x = receiver[usable], points[usable], x[usable]
            if not len(points):
                continue
            xy = np.argwhere(support)[points]
            # Use the nearer endpoint, with the other endpoint only as a fallback.
            if t > .5:
                left, right = right, left
                end_b, end_a = measured_end[i:i+2]
            else:
                end_a, end_b = measured_end[i:i+2]
            qa = endpoint_orientations(left, right, end_a, end_b, grains, xy, start[points])
            qb = endpoint_orientations(left, right, end_a, end_b, grains, xy, receiver)
            actual = measured[held][tuple(xy.T)]
            advantage = cr.misorientation_angle(qa, actual) - cr.misorientation_angle(qb, actual)
            decisive = np.abs(advantage) >= MIN_ADVANTAGE
            if decisive.any():
                features.append(x[decisive])
                responses.append(advantage[decisive] > 0)
                pseudo_windows += 1
    if not responses:
        return np.empty((0, 14)), np.empty(0, dtype=bool), 0
    return np.concatenate(features), np.concatenate(responses), pseudo_windows


def fit_rule(x, y):
    model = None
    if np.unique(y).size == 2:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=200))
        model.fit(x, y)
    return model


def visible_training(measured, available, keep):
    x, y, pseudo_windows = visible_examples(measured, available, keep)
    model = fit_rule(x, y)
    return model, {"visible_pseudo_gaps": pseudo_windows, "decisive_examples": len(y),
                   "positive_examples": int(y.sum())}


def reconstruct(measured, observed, keep, shape, model):
    tracks = track_sections(measured, observed)
    base = linked_sections(measured, tracks, keep, shape)
    result = {k: base.copy() for k in MODES}
    summary = {k: {"changes":0, "area_residual":0} for k in MODES}
    for i, lo, hi, fractions, support, grains, a, b, dense in gap_costs(tracks, keep):
        curvature = endpoint_curvature(tracks, keep, i, grains, a, b)
        for j, t in enumerate(fractions):
            cost = dense[:, j]
            target = area_budget(a, b, t, cost.shape[1], "mixed", curvature=curvature, gap=hi-lo)
            nominal = limit_area_drift(cost, target)
            start, receiver, points, features = candidates(*tracks[i:i+2], support, grains, a, b, cost, target, t, hi-lo)
            budget = int((nominal != start).sum())
            ranked = dict.fromkeys(MODES, nominal)
            if budget and model is not None and len(points):
                probability = model.predict_proba(features)[:, 1]
                order = np.full(cost.shape, 1.)
                order[start, np.arange(len(start))] = 0
                order[receiver, points] = -probability
                ranked["observed_rank"] = limit_area_drift(cost, target, ranking=order, change_budget=budget)
                # Abstention is implemented in the cost gate without changing the original costs of eligible moves.
                guarded = cost.copy()
                guarded[receiver[probability <= .5], points[probability <= .5]] = np.inf
                ranked["observed_abstain"] = limit_area_drift(guarded, target, ranking=order, change_budget=budget)
                same_budget = int((ranked["observed_abstain"] != start).sum())
                ranked["distance_matched"] = limit_area_drift(cost, target, change_budget=same_budget)
                assert int((ranked["distance_matched"] != start).sum()) == same_budget
            for name, labels in ranked.items():
                result[name][lo+j+1, support] = grains[labels]
                count = int((labels != start).sum())
                assert count <= budget
                summary[name]["changes"] += count
                summary[name]["area_residual"] += int(np.abs(np.bincount(labels, minlength=len(target)) - target).sum())
    return tracks, {"linked_centroid": base, **result}, summary


def face_events(part, baseline, truth, common, hidden):
    rows = []
    for axis in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        old, new, real = [v[a][use] != v[b][use] for v in (baseline, part, truth)]
        add, remove = new & ~old, old & ~new
        rows.append({"added_true": int((add & real).sum()), "added_false": int((add & ~real).sum()),
                     "removed_true": int((remove & real).sum()), "removed_false": int((remove & ~real).sum()),
                     "true_hits": int((real & new).sum()), "proposed": int(new.sum()), "truth": int(real.sum())})
    return rows


def identity_events(labels, baseline, truth, common, tracks, valid, keep):
    counts = {name: dict(changed=0, comparable=0, recovered=0, lost=0) for name in labels}
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        observed = tracks[i:i+2]
        ids = np.unique(observed[observed > 0])
        if not len(ids):
            continue
        mapping = match_endpoints(observed, truth[[lo, hi]], valid[[lo, hi]], ids)
        lookup = np.zeros(int(ids[-1]) + 1, dtype=mapping.dtype)
        lookup[ids] = mapping
        gap = slice(lo + 1, hi)
        old, actual = baseline[gap], truth[gap]
        for name, field in labels.items():
            new = field[gap]
            changed = common[gap] & (old != new)
            a, b = lookup[old[changed]], lookup[new[changed]]
            can_score = (a > 0) & (b > 0)
            correct_before, correct_after = a == actual[changed], b == actual[changed]
            row = counts[name]
            row["changed"] += int(changed.sum())
            row["comparable"] += int(can_score.sum())
            row["recovered"] += int((can_score & ~correct_before & correct_after).sum())
            row["lost"] += int((can_score & correct_before & ~correct_after).sum())
    return counts


def evaluate(q, valid, truth, axis, *, frozen=None, attribution=False):
    q, valid, truth = [np.moveaxis(x, axis, 0) for x in (q, valid, truth)]
    keep = rc.known_slices(len(valid), 4)
    measured = q[keep].copy()
    observed = valid[keep]
    measured[~observed] = (1,0,0,0)
    model, training = visible_training(measured, observed, keep)
    tracks, labels, diagnostics = reconstruct(measured, observed, keep, valid.shape, model)
    if frozen is not None:
        _, fixed_labels, fixed_diagnostics = reconstruct(measured, observed, keep, valid.shape, frozen)
        for key in ("observed_abstain", "distance_matched"):
            labels["frozen_" + key] = fixed_labels[key]
            diagnostics["frozen_" + key] = fixed_diagnostics[key]
    common = valid & (truth > 0) & (labels["linked_centroid"] > 0)
    hidden = np.ones_like(valid)
    hidden[keep] = False
    use = common & hidden
    reference = sampled_c2(truth, common, hidden)
    metrics = {}
    details = {}
    if attribution:
        active = {name: labels[name] for name in ("observed_abstain", "distance_matched",
                                                 "frozen_observed_abstain", "frozen_distance_matched")}
        base = labels["linked_centroid"]
        identity = identity_events(active, base, truth, common, tracks, valid, keep)
        detail_base = orientations_from_sections(measured, tracks, keep, base)
    for key, part in labels.items():
        np.testing.assert_array_equal(part[keep], tracks)
        field = orientations_from_sections(measured, tracks, keep, part)
        np.testing.assert_array_equal(field[keep], measured)
        c2 = sampled_c2(part, common, hidden) - reference
        metrics[key] = {"hidden_deg": float(cr.misorientation_angle(field[use], q[use]).mean()),
                        "face_f1": mx.interface_face_scores(part, truth, common, hidden)["exact_f1_micro"],
                        "axis_c2_rmse_zyx": np.sqrt(np.mean(c2**2, axis=1)).tolist()}
        if attribution and key in active:
            faces = face_events(part, base, truth, common, hidden)
            strict = 2 * sum(x["true_hits"] for x in faces) / sum(x["proposed"] + x["truth"] for x in faces)
            assert strict == metrics[key]["face_f1"]
            changed = use & (part != base)
            gain = (cr.misorientation_angle(detail_base[changed], q[changed])
                    - cr.misorientation_angle(field[changed], q[changed])) if changed.any() else np.empty(0)
            details[key] = {"identity": identity[key], "faces_zyx": faces,
                            "angle_gain_sum_deg": float(gain.sum()),
                            "angle_improved": int((gain > .001).sum()),
                            "angle_worsened": int((gain < -.001).sum()),
                            "c2_squared_error": np.square(c2).sum(axis=1).tolist()}
    result = {"slice_normal": "zyx"[axis], "training": training, "moves": diagnostics, "metrics": metrics}
    if attribution:
        result["attribution"] = details
    return result


def transfer_cases():
    for name, parent, arrays in cases():
        if name not in TRANSFER_SPECIMENS:
            continue
        count = 0
        for relative in centered_tiles(arrays[1].shape, 32):
            tile = eligible_window(arrays, relative, 32)
            if tile is not None:
                origin = tuple(a + b for a, b in zip(parent, relative))
                yield name, origin, tile, "new_to_transfer_rule"
                count += 1
                if count == 2:
                    break


def frozen_source():
    name, origin, (q, valid, _), _ = next(external_cases())
    assert name == "PureIron"
    examples = []
    for axis in range(3):
        q_axis, mask = (np.moveaxis(field, axis, 0) for field in (q, valid))
        keep = rc.known_slices(len(mask), 4)
        observed = mask[keep]
        measured = q_axis[keep].copy()
        measured[~observed] = (1, 0, 0, 0)
        examples.append(visible_examples(measured, observed, keep))
    x, y = (np.concatenate([entry[k] for entry in examples]) for k in (0, 1))
    model = fit_rule(x, y)
    assert model is not None
    return model, {"specimen": name, "origin": origin, "visible_examples": len(y),
                   "positive_examples": int(y.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true", help="Compare local and frozen-source calibration on new specimens.")
    parser.add_argument("--attribution", action="store_true", help="Audit edits in the frozen transfer replay.")
    options = parser.parse_args()
    transfer = options.transfer or options.attribution
    output = ATTRIBUTION_OUTPUT if options.attribution else TRANSFER_OUTPUT if transfer else OUTPUT
    result = {"minimum_advantage_deg": MIN_ADVANTAGE, "windows": []}
    frozen = None
    if transfer:
        with threadpool_limits(limits=2):
            frozen, result["frozen_source"] = frozen_source()
        windows = transfer_cases()
    else:
        windows = [*(w for w in external_cases() if w[3] == "held_specimen"), *disjoint_contact_cases()]
    for name, origin, arrays, cohort in windows:
        window = {"specimen": name, "origin": origin, "cohort": cohort, "rows": [],
                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(window)
        for axis in range(3):
            with threadpool_limits(limits=2):
                start = perf_counter()
                row = evaluate(*arrays, axis, frozen=frozen, attribution=options.attribution)
            if transfer:
                row["cpu_wall_seconds"] = perf_counter() - start
            window["rows"].append(row)
            print(name, origin, row["slice_normal"], row["training"],
                  {k: round(v["face_f1"], 6) for k, v in row["metrics"].items()}, flush=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)


if __name__ == "__main__":
    main()
