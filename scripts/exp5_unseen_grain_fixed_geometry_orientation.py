"""Change only orientations on archived three-section unseen-grain geometries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_scout_planes import cases
from exp5_unseen_grain_births import population, sphere_at
from exp5_unseen_grain_ensemble_coverage import OUTPUT as ARCHIVE, SEEDS, complementary, prepare, truth_matches


OUTPUT = Path("results/exp5/unseen_grain_fixed_geometry_orientation.json")
ARMS = ("drawn", "local", "contact_guard")
CONTACT_LIMIT = 5.
CONTACT_SLACK = .05


def mean_angle(q, orientation):
    return float(cr.misorientation_angle(q, np.broadcast_to(orientation, q.shape)).mean())


def sample_axes(sections, masks):
    maps = []
    for section, mask in zip(sections, masks):
        if mask.any():
            index = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
            maps.append(section[tuple(index)])
        else:
            maps.append(None)
    return maps


def outside_shell(field, eligible, coords):
    shape = np.asarray(field.shape)
    neighbor_q = []
    for axis in range(3):
        for sign in (-1, 1):
            indices = coords.copy()
            indices[:, axis] += sign
            inside = ((indices >= 0) & (indices < shape)).all(axis=1)
            idx = tuple(indices[inside].T)
            outside = eligible[idx] & (field[idx] == 0)
            neighbor_q.append(indices[inside][outside])
    return tuple(np.concatenate(neighbor_q).T)


def choose(base, measured_maps, field, eligible, info, drawn):
    center = info["center_zyx"]
    box, _ = sphere_at(np.asarray(center), info["radius_voxels"], field.shape)
    own = field[box] == info["proposal_id"]
    region = base[box][own]
    coords = np.argwhere(own) + np.array([s.start for s in box])
    shell = base[outside_shell(field, eligible, coords)]
    local = [base[tuple(center)]]
    for axis, plane in enumerate(measured_maps):
        if plane is not None:
            local.append(plane[tuple(center[i] for i in range(3) if i != axis)])
    candidates = [drawn, *local]
    distortion = np.array([mean_angle(region, q) for q in candidates])
    if len(shell):
        low_contact = np.array([np.count_nonzero(
            cr.misorientation_angle(shell, np.broadcast_to(q, shell.shape)) <= CONTACT_LIMIT)
            for q in candidates])
        keep = low_contact / len(shell) <= low_contact[0] / len(shell) + CONTACT_SLACK
    else:
        low_contact = np.zeros(len(candidates), dtype=int)
        keep = np.ones(len(candidates), dtype=bool)
    choices = [0, 1 + int(np.argmin(distortion[1:])),
               int(np.argmin(np.where(keep, distortion, np.inf)))]
    return {name: (candidates[i], int(low_contact[i])) for name, i in zip(ARMS, choices)}, len(shell)


def geometry_winners(tracks, offsets, eligible, bank, use, true):
    history = np.zeros(eligible.shape, dtype=np.uint8)
    best = {}
    geometries = []
    for i, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed)
        sizes, _ = population(tracks, eligible.shape, offsets, rng)
        rng.integers(0, 2**32-1)
        drawn = bank[rng.integers(0, len(bank), size=len(sizes) + 1)]
        field, records = complementary(tracks, offsets, eligible, seed, history)
        history += field > 0
        pred = field[use]
        pairs, ious = truth_matches(pred, true)
        geometries.append((field, pred, {x["proposal_id"]: x for x in records}, drawn))
        for j in np.argsort(-ious):
            if ious[j] < .25:
                break
            a, b = map(int, pairs[j])
            if b not in best or ious[j] > best[b][0]:
                best[b] = (float(ious[j]), i, a)
    return best, geometries


def evaluate(q, valid, labels, positions, archival):
    sections, masks, offsets, _, tracks, base, eligible, use, true, bank = prepare(q, valid, labels, positions)
    assert len(true) == archival["hidden_common_voxels"]
    assert list(offsets) == archival["offsets"]
    maps = sample_axes(sections, masks)
    best, geometries = geometry_winners(tracks, offsets, eligible, bank, use, true)
    old = archival["methods"]["complementary"]
    assert len(best) == old["prefixes"][-1]["covered_iou25"]
    assert sum(x[0] >= .50 for x in best.values()) == old["prefixes"][-1]["covered_iou50"]
    q_target, q_base = q[use], base[use]
    rows = []
    for target, (iou, draw, proposal) in sorted(best.items()):
        field, pred, entries, drawn = geometries[draw]
        scores, shell = choose(base, maps, field, eligible, entries[proposal], drawn[proposal])
        common = (pred == proposal) & (true == target)
        reference = q_target[common]
        rows.append({"reference_id": target, "iou": iou, "draw_seed": SEEDS[draw],
                     "proposal_id": proposal, "voxels_in_overlap": len(reference), "shell_faces": shell,
                     "transport_voxel_error": float(cr.misorientation_angle(reference, q_base[common]).mean()),
                     "arms": {name: {"hidden_deg": mean_angle(reference, choice), "low_angle_shell_faces": count}
                              for name, (choice, count) in scores.items()}})
    if rows:
        assert np.isclose(np.mean([r["arms"]["drawn"]["hidden_deg"] for r in rows]),
                          old["covered_instance_orientation_deg"], atol=1e-6, rtol=0.)
        assert np.isclose(np.mean([r["transport_voxel_error"] for r in rows]),
                          old["same_overlap_baseline_orientation_deg"], atol=1e-6, rtol=0.)
    return {"positions": positions, "matches": rows}


def write(data):
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUTPUT)


def main():
    prior = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    assert prior["complete"]
    by_name = {w["specimen"]: w for w in prior["windows"]}
    data = {"complete": False, "windows": []}
    for name, origin, arrays in cases():
        if name not in by_name:
            continue
        old = by_name[name]
        assert list(origin) == old["origin"]
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == old["sha256"]
        window = {"specimen": name, "origin": origin, "source_sha256": old["sha256"], "rows": []}
        data["windows"].append(window)
        for record in old["rows"]:
            with threadpool_limits(limits=2):
                row = evaluate(*arrays, record["positions"], record)
            window["rows"].append(row)
            print(name, record["positions"], len(row["matches"]), flush=True)
            write(data)
    assert len(data["windows"]) == 5 and all(len(w["rows"]) == 3 for w in data["windows"])
    data["complete"] = True
    write(data)


if __name__ == "__main__":
    main()
