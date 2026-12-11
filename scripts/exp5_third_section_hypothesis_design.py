"""Choose the third orthogonal section to discriminate two prospective partitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_sequential_interface_acquisition import COVERAGE_LIMIT, depth_cost
from exp5_two_section_face_agreement import estimate
from grains import segment_grains


OUTPUT = Path("results/exp5/third_section_hypothesis_design.json")
HYPOTHESES = ((1., 2., 1.), (2., 1., 1.))


def competing_partitions(sections, masks, offsets, *, return_fields=False):
    tracks, _ = section_tracks(sections, masks, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    shape = (sections[1].shape[0], *sections[0].shape[:2])
    anchored = np.zeros(shape, dtype=bool)
    anchored[offsets[0]] = True
    anchored[:, offsets[1]] = True
    partitions = []
    for scale in HYPOTHESES:
        nearest = nearest_planes(sections, masks, offsets, scale)
        base, support, labels = transported_planes(sections, masks, offsets, nearest, tracks,
                                                   scale, return_tracks=True)
        out, _ = correct(base, labels, anchored, patches, paired=True, radius=PATCH_RADIUS, margin=True)
        labels = segment_grains(out, support, threshold=5., min_voxels=16)[0]
        partitions.append((out, labels) if return_fields else labels)
    return partitions


def interface_disagreement(first, second, z, y):
    usable = (first > 0) & (second > 0)
    usable[z] = False
    usable[:, y] = False
    flags = []
    for axis in (0, 1):
        a = [slice(None)] * 3
        b = a.copy()
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        disagreement = ((first[a] != first[b]) != (second[a] != second[b]))
        flags.append(usable[a] & usable[b] & disagreement)
    tally = sum(flag.sum(axis=(0, 1)) for flag in flags)
    return tally, flags


def measured_revelation(flags, reference, valid, predictions, x):
    count = 0
    a_correct = b_correct = 0
    for axis, mask in enumerate(flags):
        low = [slice(None)] * 3
        high = low.copy()
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low[2] = high[2] = x
        low, high = tuple(low), tuple(high)
        use = mask[:, :, x] & valid[low] & valid[high] & (reference[low] > 0) & (reference[high] > 0)
        real = (reference[low][use] != reference[high][use])
        count += len(real)
        a_correct += int(((predictions[0][low][use] != predictions[0][high][use]) == real).sum())
        b_correct += int(((predictions[1][low][use] != predictions[1][high][use]) == real).sum())
    assert a_correct + b_correct == count
    return {"validated_disagreements": count, "first_correct": a_correct, "second_correct": b_correct}


def evaluate(q, valid, reference, z):
    y, mid = valid.shape[1] // 2, valid.shape[2] // 2
    first_two = [q[z], q[:, y, :]]
    masks = [valid[z], valid[:, y, :]]
    prior = competing_partitions([*first_two, np.zeros_like(q[:, :, 0])],
                                 [*masks, np.zeros_like(valid[:, :, 0])], (z, y, mid))
    prediction, flags = interface_disagreement(*prior, z, y)
    cost = depth_cost(valid.shape, z)[y]
    feasible = [x for x in range(valid.shape[2] // 4, valid.shape[2] - valid.shape[2] // 4)
                if cost[x] <= COVERAGE_LIMIT * cost[mid]]
    chosen = min(feasible, key=lambda x: (-prediction[x], abs(x - mid), x))
    reflected = 2 * mid - chosen
    if reflected not in feasible:
        reflected = mid
    choices = {"center": mid, "information": chosen, "reflected": reflected}
    cache = {}
    exposed = np.zeros(valid.shape, bool)
    common = valid & (reference > 0)
    for x in sorted(set(choices.values())):
        sections = [*first_two, q[:, :, x]]
        visible = [*masks, valid[:, :, x]]
        offsets, registration = shared_lattice_offsets(sections, visible)
        out, part = estimate(sections, visible, offsets)
        cache[x] = offsets, registration, out, part
        common &= part > 0
        exposed |= geometry_exposure(valid.shape, (z, y, x)) | geometry_exposure(valid.shape, offsets)
    arms = {}
    for name, x in choices.items():
        offsets, registration, out, part = cache[x]
        arms[name] = {"third_plane": x, "registration": registration, "offsets": offsets,
                      "selection_cost": float(cost[x]), "predicted_disagreements": int(prediction[x]),
                      **measured_revelation(flags, reference, valid, prior, x),
                      **score(out, part, q, reference, common, ~exposed)}
    return {"first_two_planes": [z, y], "common_hidden_voxels": int((common & ~exposed).sum()),
            "full_planes_per_arm": 3, "allowed_third_planes": feasible, "arms": arms}


def main():
    result = {"hypotheses_axis_scale": HYPOTHESES, "depth_cost_ratio_limit": COVERAGE_LIMIT, "windows": []}
    for name, origin, arrays in cases():
        rows = []
        result["windows"].append({"specimen": name, "origin": origin, "rows": rows,
                                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        for m, n in SCOUT_FRACTIONS:
            row = evaluate(*arrays, arrays[1].shape[0] * m // n)
            rows.append(row)
            print(name, row["first_two_planes"],
                  {k: (v["third_plane"], v["validated_disagreements"], round(v["face_f1"], 5))
                   for k, v in row["arms"].items()}, flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
