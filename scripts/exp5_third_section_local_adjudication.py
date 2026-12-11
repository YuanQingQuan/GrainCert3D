"""Transfer third-section orientation evidence only within the measured grain competition."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from exp4_observed import cr, track_sections
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure
from exp5_third_section_hypothesis_design import HYPOTHESES, OUTPUT as DESIGN, competing_partitions
from exp5_two_section_face_agreement import estimate
from grains import segment_grains


OUTPUT = Path("results/exp5/third_section_local_adjudication.json")
DIRECT_OUTPUT = Path("results/exp5/third_section_direct_witness_transport.json")
GUARDED_OUTPUT = Path("results/exp5/third_section_guarded_witness_transport.json")
REACH = 8
MIN_VOTES = 8
WIN_FRACTION = .75
ANGLE_ADVANTAGE = 2.
GRAIN_ANGLE = 5.
AXIAL = ndimage.generate_binary_structure(3, 1)


def choice_map(provisional, measured, mask, offsets, *, return_roots=False):
    z, y, x = offsets
    (a, la), (b, lb) = provisional
    stride = int(lb.max()) + 1
    group = np.where((la > 0) & (lb > 0), la.astype(np.int64) * stride + lb, 0)
    plane = group[:, :, x]
    sampled = mask & (plane > 0)
    sampled[z] = False
    sampled[:, y] = False
    evidence = np.zeros(plane.shape)
    evidence[sampled] = (cr.misorientation_angle(b[:, :, x][sampled], measured[sampled])
                         - cr.misorientation_angle(a[:, :, x][sampled], measured[sampled]))
    proposed = np.zeros(group.shape, dtype=np.int8)
    root_indices = np.full(group.shape, -1, dtype=np.int32) if return_roots else None
    eligible_groups = 0
    roots = 0
    x_slice = slice(max(0, x - REACH), min(group.shape[2], x + REACH + 1))
    slab = group[:, :, x_slice]
    plane_index = x - x_slice.start
    transverse = np.arange(slab.shape[2]) - plane_index
    decisive = sampled & (np.abs(evidence) >= ANGLE_ADVANTAGE)
    for identity in np.unique(plane[decisive]):
        use = decisive & (plane == identity)
        positive = int(np.count_nonzero(evidence[use] > 0))
        total = int(use.sum())
        if total < MIN_VOTES or max(positive, total - positive) < WIN_FRACTION * total:
            continue
        selected = 1 if positive > total / 2 else 2
        witnesses = use & ((evidence > 0) if selected == 1 else (evidence < 0))
        # A root is a measured pixel that favors this same competing grain pair.
        lateral = ndimage.distance_transform_edt(~witnesses)
        near = lateral[:, :, None]**2 + transverse**2 <= REACH**2
        allowed = (slab == identity) & near
        start = np.zeros(slab.shape, bool)
        start[:, :, plane_index] = witnesses
        connected = ndimage.binary_propagation(start, structure=AXIAL, mask=allowed)
        proposed[:, :, x_slice][connected] = selected
        if return_roots:
            components, _ = ndimage.label(connected, structure=AXIAL)
            work = root_indices[:, :, x_slice]
            for part in np.unique(components[start]):
                taps = np.argwhere(start & (components == part))
                points = np.argwhere(components == part)
                _, nearest = cKDTree(taps).query(points)
                anchors = taps[nearest, :2]
                work[tuple(points.T)] = np.ravel_multi_index(anchors.T, plane.shape)
        eligible_groups += 1
        roots += int(witnesses.sum())
    details = {"sampled_measured_voxels": int(sampled.sum()), "decisive_measurements": int(decisive.sum()),
               "qualified_competitions": eligible_groups, "witness_voxels": roots,
               "proposed_connected_voxels": int(np.count_nonzero(proposed))}
    if return_roots:
        np.testing.assert_array_equal(root_indices >= 0, proposed > 0)
        return proposed, details, root_indices
    return proposed, details


def guarded_witness(provisional, measured, mask, chosen, root_indices, x):
    """Retain paths that stay in the same measured track shadow and orientation class."""
    section_ids = track_sections(measured[None], mask[None])[0]
    active = np.argwhere(chosen > 0)
    kept = np.zeros(chosen.shape, dtype=bool)
    if not len(active):
        return kept, {"track_compatible_voxels": 0, "orientation_compatible_voxels": 0,
                      "guarded_connected_voxels": 0}
    points = tuple(active.T)
    roots = root_indices[points]
    track_id = section_ids.ravel()[roots]
    in_track = (track_id > 0) & (track_id == section_ids[active[:, 0], active[:, 1]])
    measured_q = measured.reshape(-1, 4)[roots]
    votes = chosen[points]
    source_q = np.where((votes == 1)[:, None], provisional[0][0][points], provisional[1][0][points])
    orientation = in_track & (cr.misorientation_angle(source_q, measured_q) <= GRAIN_ANGLE)
    ids = np.column_stack((provisional[0][1][points], provisional[1][1][points], track_id))
    keys, inverse = np.unique(ids[orientation], axis=0, return_inverse=True)
    groups = np.zeros(chosen.shape, dtype=np.int32)
    groups[tuple(active[orientation].T)] = inverse + 1
    for label, box in enumerate(ndimage.find_objects(groups, max_label=len(keys)), start=1):
        if not box[2].start <= x < box[2].stop:
            continue
        allowed = groups[box] == label
        seed = np.zeros(allowed.shape, dtype=bool)
        seed[:, :, x - box[2].start] = allowed[:, :, x - box[2].start]
        reached = ndimage.binary_propagation(seed, structure=AXIAL, mask=allowed)
        kept[box] |= reached
    return kept, {"track_compatible_voxels": int(in_track.sum()),
                  "orientation_compatible_voxels": int(orientation.sum()),
                  "guarded_connected_voxels": int(kept.sum())}


def evaluate(q, valid, truth, design, *, direct=False, guarded=False):
    z, y = design["first_two_planes"]
    first = [q[z], q[:, y, :]]
    first_masks = [valid[z], valid[:, y, :]]
    centered = design["arms"]["center"]["third_plane"]
    hypotheses = competing_partitions([*first, np.zeros_like(q[:, :, 0])],
                                       [*first_masks, np.zeros_like(valid[:, :, 0])],
                                       (z, y, centered), return_fields=True)
    cache, placements = {}, {}
    common = valid & (truth > 0)
    visible = np.zeros(valid.shape, bool)
    for name in ("center", "information"):
        x = design["arms"][name]["third_plane"]
        if x not in cache:
            sections = [*first, q[:, :, x]]
            masks = [*first_masks, valid[:, :, x]]
            offsets, registration = shared_lattice_offsets(sections, masks)
            assert list(offsets) == design["arms"][name]["offsets"]
            evidence = choice_map(hypotheses, sections[2], masks[2], offsets, return_roots=direct or guarded)
            chosen, stats = evidence[:2]
            base, baseline = estimate(sections, masks, offsets)
            support = nearest_planes(sections, masks, offsets)[1]
            locked = geometry_exposure(valid.shape, offsets)
            outputs = {"baseline": (base, baseline)}
            editable = (chosen > 0) & ~locked & (baseline > 0)
            if guarded:
                variants = ()
            elif direct:
                fields = [field for field, _ in hypotheses]
                variants = (("provisional_winner", False), ("provisional_reversed", True))
            else:
                fields = [estimate(sections, masks, offsets, axis_scale=w)[0] for w in HYPOTHESES]
                variants = (("localized", False), ("reversed_vote", True))
            for variant, inverse in variants:
                field = base.copy()
                for i, candidate in enumerate(fields, start=1):
                    apply = editable & (chosen == (3 - i if inverse else i))
                    field[apply] = candidate[apply]
                np.testing.assert_array_equal(field[locked], base[locked])
                part = segment_grains(field, support, threshold=5., min_voxels=16)[0]
                outputs[variant] = (field, part)
            if direct or guarded:
                index = evidence[2][editable]
                field = base.copy()
                field[editable] = sections[2].reshape(-1, 4)[index]
                np.testing.assert_array_equal(field[locked], base[locked])
                part = segment_grains(field, support, threshold=5., min_voxels=16)[0]
                outputs["measured_witness"] = (field, part)
            if guarded:
                allowed, guard_stats = guarded_witness(hypotheses, sections[2], masks[2], chosen, evidence[2], x)
                stats.update(guard_stats)
                compatible = editable & allowed
                field = base.copy()
                field[compatible] = sections[2].reshape(-1, 4)[evidence[2][compatible]]
                np.testing.assert_array_equal(field[locked], base[locked])
                part = segment_grains(field, support, threshold=5., min_voxels=16)[0]
                outputs["guarded_witness"] = (field, part)
            visible |= geometry_exposure(valid.shape, (z, y, x)) | locked
            for _, part in outputs.values():
                common &= part > 0
            cache[x] = stats, registration, outputs
        placements[name] = x
    hidden = ~visible
    rows = {}
    for name, x in placements.items():
        stats, registration, outputs = cache[x]
        base = outputs["baseline"][0]
        rows[name] = {"third_plane": x, "evidence": stats, "registration": registration,
                      "metrics": {k: {**score(field, part, q, truth, common, hidden),
                                      "changed_quaternions": int(np.count_nonzero(
                                          (common & hidden) & np.any(field != base, axis=-1)))}
                                  for k, (field, part) in outputs.items()}}
    return {"first_two_planes": [z, y], "common_hidden_voxels": int((common & hidden).sum()), "arms": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--direct", action="store_true", help="Transport the chosen hypotheses and measured witnesses.")
    modes.add_argument("--guarded", action="store_true", help="Transport only within compatible witness paths.")
    options = parser.parse_args()
    destination = GUARDED_OUTPUT if options.guarded else DIRECT_OUTPUT if options.direct else OUTPUT
    design = {w["specimen"]: w for w in json.loads(DESIGN.read_text(encoding="utf-8"))["windows"]}
    output = {"reach_voxels": REACH, "minimum_votes": MIN_VOTES, "winning_fraction": WIN_FRACTION,
              "minimum_angle_advantage_deg": ANGLE_ADVANTAGE, "windows": []}
    if options.guarded:
        output["allowed_grain_angle_deg"] = GRAIN_ANGLE
    for name, origin, arrays in cases():
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        assert hashes == design[name]["source_sha256"]
        rows = []
        output["windows"].append({"specimen": name, "origin": origin, "source_sha256": hashes, "rows": rows})
        for d in design[name]["rows"]:
            row = evaluate(*arrays, d, direct=options.direct, guarded=options.guarded)
            rows.append(row)
            print(name, row["first_two_planes"],
                  {k: (v["evidence"]["qualified_competitions"], *[round(m["face_f1"], 6)
                                                                for m in v["metrics"].values()])
                   for k, v in row["arms"].items()}, flush=True)
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(destination)


if __name__ == "__main__":
    main()
