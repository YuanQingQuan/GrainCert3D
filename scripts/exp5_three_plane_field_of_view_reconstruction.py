"""Compare three-plane reconstructions at equal pixel dose over a large shared view."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_bounded_sections import section_tracks, transported_planes
from exp5_chord_exchange import long_range_scores
from exp5_observed import nearest_planes
from exp5_section_reach import off_axis_errors
from exp5_three_plane_field_of_view_transfer import OUTPUT as STATISTICS, SIZE, load, rectangles
from exp7_frozen_4x_grain_geometry import components, contact_pairs, score_geometry, shapes
from exp8_linked_resources import strict_faces
from grains import segment_grains


OUTPUT = Path("results/exp5/three_plane_field_of_view_reconstruction.json")
ARMS = ("core", "spread")


def observe(q, valid, positions, layout):
    sections, masks = [], []
    for axis, index in enumerate(positions):
        image = q.take(index, axis=axis)
        indexed = valid.take(index, axis=axis)
        read = np.zeros(indexed.shape, dtype=bool)
        for rect in rectangles(indexed.shape, "spread" if layout == "spread_rails" else layout):
            read[rect] = True
        if layout == "spread_rails":
            y, x = [positions[a] for a in range(3) if a != axis]
            yy, xx = np.indices(read.shape)
            distance = np.minimum(np.abs(yy-y), np.abs(xx-x))
            cross = distance == 0
            budget = int((cross & ~read).sum())
            available = np.flatnonzero(read & ~cross)
            remove = available[np.argsort(-distance.ravel()[available], kind="stable")[:budget]]
            read.ravel()[remove] = False
            read |= cross
        assert read.sum() == SIZE**2
        measured = indexed & read
        image[~measured] = (1, 0, 0, 0)
        masks.append(measured)
        sections.append(image)
    return sections, masks


def partition(q, sections, masks, positions, *, return_tracks=False, sym_quats=None):
    shape = q.shape[:-1]
    counted = np.zeros(shape, dtype=np.uint8)
    anchors = np.zeros(q.shape, dtype=q.dtype)
    for a, (xy, mask, position) in enumerate(zip(sections, masks, positions)):
        counts_on_plane = np.moveaxis(counted, a, 0)[position]
        # Follow nearest_planes at a tie between overlapping observations.
        first_observation = mask & (counts_on_plane == 0)
        np.moveaxis(anchors, a, 0)[position][first_observation] = xy[first_observation]
        counts_on_plane += mask
    use = counted > 0
    assert int(counted.sum()) == sum(int(x.sum()) for x in masks)
    nearest = nearest_planes(sections, masks, positions)
    tracks, _ = section_tracks(sections, masks, positions, sym_quats=sym_quats)
    prediction = transported_planes(sections, masks, positions, nearest, tracks, return_tracks=return_tracks)
    field, supported = prediction[:2]
    distance = ndi.distance_transform_edt(~use, return_distances=False, return_indices=True)
    # Fill only the columns unsupported by projections, using measured points in the same frame.
    field[~supported] = anchors[tuple(distance[:, ~supported])]
    np.testing.assert_array_equal(field[use], anchors[use])
    labels, _ = segment_grains(field, np.ones(shape, dtype=bool), threshold=5., min_voxels=16, sym_quats=sym_quats)
    if not labels.any():
        raise ValueError("No visible partition in this arm")
    result = field, labels, use, {
        "attempted_plane_pixels": 3*SIZE**2,
        "indexed_plane_pixels": int(counted.sum()),
        "unique_measured_voxels": int(use.sum()),
        "voxels_on_two_or_more_measured_planes": int((counted>=2).sum()),
        "pairwise_measured_intersections": int(((counted*(counted-1))//2).sum()),
        "native_projection_supported_voxels": int(supported.sum()),
    }
    if not return_tracks:
        return result
    assignment = prediction[2]
    assignment[~supported] = assignment[tuple(distance[:, ~supported])]
    assert np.all(assignment > 0)
    return (*result, assignment, tracks)


def evaluate(q, valid, ref, stats, layouts=ARMS):
    positions = stats["plane_positions"]
    fitted = {}
    for layout in layouts:
        sections, masks = observe(q,valid,positions,layout)
        fitted[layout] = partition(q,sections,masks,positions)
    hidden = ~np.logical_or.reduce([arm[2] for arm in fitted.values()])
    common = valid & (ref > 0)
    for field, part, measured, _ in fitted.values():
        common &= part > 0
        np.testing.assert_array_equal(field[measured],q[measured])
    use = common & hidden
    truth = components(np.where(common, ref, 0), connectivity=1)
    spacing = (1.,1.,1.)
    target_edges = contact_pairs(truth,hidden)
    target_shapes = shapes(truth,hidden,spacing)
    metrics = {}
    for layout,(field, labels, _, audit) in fitted.items():
        if layout in ARMS:
            assert audit["indexed_plane_pixels"] == stats["arms"][f"{layout}_orientation_only"]["indexed_pixels"]
        metrics[layout] = {
            **audit,
            "hidden_mean_deg": float(cr.misorientation_angle(field[use],q[use]).mean()),
            "strict_face_f1": strict_faces(labels,ref,common,hidden),
            "axial_13_24_rmse_zyx":long_range_scores(labels,ref,common,hidden),
            "off_axis_rmse": off_axis_errors(labels,ref,common,hidden),
            **score_geometry(labels,truth,common,hidden,spacing,target_edges,target_shapes),
        }
    return {"positions_zyx":positions,"paired_hidden_voxels":int(use.sum()),"metrics":metrics}


def save(result, output):
    tmp=output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(output)


def main():
    rails = "--rails" in sys.argv
    output = OUTPUT.with_name("three_plane_field_of_view_rails.json") if rails else OUTPUT
    layouts = (*ARMS, "spread_rails") if rails else ARMS
    prior=json.loads(STATISTICS.read_text(encoding="utf-8"))
    result={"complete":False, "registration":"given_virtual_recut_positions",
            "shape_spacing":"lattice_units", "specimens":[]}
    for w in prior["specimens"]:
        name=w["specimen"]
        origin,arrays=load(name)
        digest=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        assert list(origin)==w["origin_zyx"] and digest==w["sha256"]
        specimen={"specimen":name,"origin_zyx":origin,"shape":w["shape"],"source_sha256":digest,"rows":[]}
        result["specimens"].append(specimen)
        for row in (w["rows"][1:2] if rails else w["rows"]):
            with threadpool_limits(limits=2):
                report=evaluate(*arrays,row,layouts)
            specimen["rows"].append(report)
            save(result, output)
            print(name,row["plane_positions"],[round(v["strict_face_f1"],5) for v in report["metrics"].values()],flush=True)
    assert len(result["specimens"])==5 and all(len(s["rows"])==(1 if rails else 3) for s in result["specimens"])
    result["complete"]=True
    save(result, output)


if __name__=="__main__":
    main()
