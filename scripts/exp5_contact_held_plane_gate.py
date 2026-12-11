"""Check paired boundary predictions against measured labels on an unused plane."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import PATCH_RADIUS, correct, fit_patches, score
from exp5_observed import nearest_planes
from exp5_pair_contact_curves import chart, classify, eligible_sites, features, fit
from exp5_pair_contact_planes import HULL_PADDING, MAX_DEPTH, MIN_CONTACTS, SPECIMENS, contacts_for_plane
from exp5_scout_planes import SCOUT_FRACTIONS, cases, geometry_exposure
from exp5_screened_partition import representatives
from grains import segment_grains


OUTPUT = Path("results/exp5/contact_held_plane_gate.json")
MIN_CLASS_PIXELS = 4
MIN_ONE_CLASS_PIXELS = 8
PER_CLASS_AGREEMENT = .75
IDENTITY_PURITY = .8


def held_plane_test(tracks, offsets, pair, maps, held):
    train = [a for a in range(3) if a != held]
    samples = [maps[a].get(pair, ()) for a in train]
    if min(map(len, samples)) < MIN_CONTACTS:
        return None
    data = chart(samples)
    nominal = fit(data, 2, True) if data is not None else None
    if nominal is None:
        return None
    center, normal, tangents, hull, _, _, scale, _ = data
    plane = tracks[held]
    both = (plane == pair[0]) | (plane == pair[1])
    coords = np.insert(np.argwhere(both), held, offsets[held], axis=1)
    delta = coords - center
    inside = np.abs(delta @ normal) <= MAX_DEPTH
    projection = delta @ tangents.T
    inside &= np.all(projection @ hull[:, :2].T + hull[:, 2] <= HULL_PADDING + 1e-7, axis=1)
    for axis in train:
        inside &= np.abs(coords[:, axis] - offsets[axis]) > 2
    positions = coords[inside]
    true_right = plane[tuple(np.delete(positions, held, axis=1).T)] == pair[1]
    counts = [int((~true_right).sum()), int(true_right.sum())]
    two_sided = min(counts) >= MIN_CLASS_PIXELS
    scored = [n >= (MIN_CLASS_PIXELS if two_sided else MIN_ONE_CLASS_PIXELS) for n in counts]
    if not any(scored):
        return None
    coef, constant, _ = nominal
    right = features((positions - center) / scale, 2) @ coef + constant > 0
    hits = [int((~right & ~true_right).sum()), int((right & true_right).sum())]
    accuracy = [hit / n if use else None for hit, n, use in zip(hits, counts, scored)]
    return {"held_axis": held, "class_counts": counts, "class_accuracy": accuracy,
            "two_sided": two_sided,
            "passes": all(acc >= PER_CLASS_AGREEMENT for acc in accuracy if acc is not None)}


def build(support, prior, locked, tracks, offsets):
    maps = [contacts_for_plane(t, a, p) for a, (t, p) in enumerate(zip(tracks, offsets))]
    target = np.zeros_like(prior)
    status = np.zeros(support.shape, dtype=np.int8)
    conflict = np.zeros_like(support)
    evidence = []
    for pair in sorted(set().union(*maps)):
        gathered = [source[pair] for source in maps if pair in source and len(source[pair]) >= MIN_CONTACTS]
        if len(gathered) < 2:
            continue
        data = chart(gathered)
        nominal = fit(data, 2, True) if data is not None else None
        if nominal is None:
            continue
        checks = [x for a in range(3) if (x := held_plane_test(tracks, offsets, pair, maps, a)) is not None]
        state = 3
        if any(not x["passes"] for x in checks):
            state = 2
        elif any(x["two_sided"] for x in checks):
            state = 1
        region, eligible, xyz = eligible_sites(data, support, prior, locked, pair)
        owner, near = classify(xyz, data[-2], nominal, 2, pair)
        replace = (prior[region][eligible] != owner) & near
        update = eligible.copy()
        update[eligible] = replace
        new = owner[replace]
        touched = target[region]
        conflict[region][update] |= (touched[update] > 0) & (touched[update] != new)
        touched[update] = new
        status[region][update] = state
        evidence.append({"pair": list(map(int, pair)), "state": state, "held_checks": checks})
    target[conflict] = 0
    status[conflict] = 0
    return target, status, evidence, int(conflict.sum())


def true_identity_map(tracks, reference, positions):
    evidence = {}
    largest = max(int(t.max()) for t in tracks)
    for axis, (track, pos) in enumerate(zip(tracks, positions)):
        lab = reference.take(pos, axis=axis)
        use = (track > 0) & (lab > 0)
        for (a, b), n in zip(*np.unique(np.column_stack([track[use], lab[use]]), axis=0, return_counts=True)):
            counts = evidence.setdefault(a, {})
            counts[b] = counts.get(b, 0) + n
    resolved = np.zeros(largest + 1, dtype=reference.dtype)
    for a, counts in evidence.items():
        mode = max(counts, key=counts.get)
        if counts[mode] >= IDENTITY_PURITY * sum(counts.values()):
            resolved[a] = mode
    return resolved


def attribution(reference, before, after):
    known = (before > 0) & (after > 0) & (before != after)
    true = reference[known]
    old, new = before[known], after[known]
    return {"both_identities_mapped": int(known.sum()),
            "new_identity_right": int((true == new).sum()),
            "old_identity_right": int((true == old).sum()),
            "neither_identity_right": int(((true != new) & (true != old)).sum())}


def evaluate(q, valid, truth, positions):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, registration = shared_lattice_offsets(sections, masks)
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, prior = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(valid.shape, offsets)
    patches, _ = fit_patches(sections, tracks, offsets)
    local, _ = correct(base, prior, exposure, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    locked = exposure | np.any(local != base, axis=-1)
    dictionary = representatives(sections, tracks)
    target, status, evidence, conflicts = build(support, prior, locked, tracks, offsets)
    fields = {"local": local}
    for name, use in (("nominal", status > 0), ("passed_only", status == 1), ("reject_failed", (status == 1) | (status == 3))):
        field = local.copy()
        field[use] = dictionary[target[use]]
        fields[name] = field
    common = valid & (truth > 0)
    hidden = ~(exposure | geometry_exposure(valid.shape, positions))
    partitions = {}
    for name, field in fields.items():
        np.testing.assert_array_equal(field[locked], local[locked])
        cached = next((part for k, part in partitions.items() if np.array_equal(field, fields[k])), None)
        part = cached if cached is not None else segment_grains(field, support, threshold=5., min_voxels=16)[0]
        partitions[name] = part
        common &= part > 0
    identity = true_identity_map(tracks, truth, positions)
    categories = {}
    for val, name in ((1, "passed"), (2, "failed"), (3, "unavailable")):
        mask = hidden & common & (status == val)
        before = cr.misorientation_angle(q[mask], local[mask])
        after = cr.misorientation_angle(q[mask], fields["nominal"][mask])
        diff = before - after
        categories[name] = {
            "proposed_voxels": int((status == val).sum()), "scored_voxels": int(mask.sum()),
            "gain_sum_degrees": float(diff.sum()), "improved_voxels": int((diff > 1e-4).sum()),
            **attribution(truth[mask], identity[prior[mask]], identity[target[mask]]),
        }
    results = {name: score(field, partitions[name], q, truth, common, hidden) for name, field in fields.items()}
    return {"positions": positions, "offsets": offsets, "registration": registration, "evidence": evidence,
            "proposal_conflicts": conflicts, "common_hidden": int((common & hidden).sum()),
            "categories": categories, "metrics": results}


def main():
    result = {"minimum_class_pixels": MIN_CLASS_PIXELS, "minimum_one_class_pixels": MIN_ONE_CLASS_PIXELS,
              "per_class_agreement": PER_CLASS_AGREEMENT,
              "identity_purity": IDENTITY_PURITY, "windows": []}
    for name, origin, arrays in cases():
        if name not in SPECIMENS:
            continue
        entry = {"specimen": name, "origin": origin, "rows": [],
                 "sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        for num, den in SCOUT_FRACTIONS:
            positions = tuple(n * num // den if a == 0 else n // 2 for a, n in enumerate(arrays[1].shape))
            row = evaluate(*arrays, positions)
            entry["rows"].append(row)
            print(name, positions, {k: v["proposed_voxels"] for k, v in row["categories"].items()},
                  {k: round(v["face_f1"], 4) for k, v in row["metrics"].items()}, flush=True)
            temp = OUTPUT.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
