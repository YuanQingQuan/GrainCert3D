"""Texture, geometry and interface-only disorientation for indexed real EBSD."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from exp4_observed import BOXES, FERRITE, TUTORIAL, cr, load_reference
from grains import grain_neighbors, grain_table


def quantiles(values):
    return [float(x) for x in np.quantile(values, [.1, .5, .9])]


def voxel_solid_aspect(inertia, spacing_xyz):
    """Include the within-voxel covariance of a uniform rectangular voxel."""
    spacing = np.asarray(spacing_xyz)
    physical = inertia * np.outer(spacing, spacing) + np.diag(spacing ** 2 / 12)
    eigenvalues = np.linalg.eigvalsh(physical)
    return np.sqrt(eigenvalues[:, -1] / eigenvalues[:, 0])


def interface_statistics(q, labels, valid, axis):
    ls = [slice(None)] * 3
    rs = ls.copy()
    ls[axis], rs[axis] = slice(None, -1), slice(1, None)
    left, right = tuple(ls), tuple(rs)
    interface = valid[left] & valid[right] & (labels[left] != labels[right])
    angles = cr.misorientation_angle(q[left][interface], q[right][interface])
    bins = np.arange(0, 65, 1)
    return {"n_faces": int(interface.sum()), "mean_deg": float(angles.mean()),
            "p10_p50_p90_deg": quantiles(angles), "angle_histogram_counts": np.histogram(angles, bins)[0].tolist(),
            "angle_bin_edges_deg": bins.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-nist", action="store_true")
    parser.add_argument("--include-ferrite", action="store_true")
    args = parser.parse_args()
    output = {}
    names = [*BOXES, TUTORIAL]
    if args.include_nist:
        names.append("NIST_IN718")
    if args.include_ferrite:
        names.append(FERRITE)
    for name in names:
        spacing = None
        if name in ("NIST_IN718", FERRITE):
            with np.load(f"data/processed/{name}.npz") as data:
                q, indexed, labels = data["quat"], data["mask"], data["lab"]
                spacing = data["spacing_um"]
        else:
            q, indexed, labels = load_reference(name)
        valid = indexed & (labels > 0)
        retained = np.where(valid, labels, 0)
        geometry = grain_table(retained, (1, 1, 1))
        live = geometry["count"] > 0
        edges = grain_neighbors(retained, valid)
        voxel_to_crystal = cr.quat_to_matrix(q[valid])
        # Under cubic symmetry, right multiplication permutes/negates the columns.
        # The maximum absolute projection therefore survives any equivalent representation.
        pole = np.degrees(np.arccos(np.clip(np.abs(voxel_to_crystal).max(axis=2), 0, 1)))
        output[name] = {"shape_zyx": list(labels.shape), "geometry_unit": "voxel",
                        "indexed_fraction": float(indexed.mean()),
                        "indexed_segmented_fraction": float(valid.mean()),
                        "grain_count": int(live.sum()),
                        "equivalent_diameter_p10_p50_p90_vox": quantiles(geometry["deq"][live]),
                        "aspect_p10_p50_p90": quantiles(voxel_solid_aspect(geometry["inertia"][live], (1, 1, 1))),
                        "n_adjacent_grain_pairs": len(edges),
                        "adjacent_grain_ids_and_shared_face_counts": edges.tolist(),
                        "nearest_cubic_100_pole_to_sample_axis_p10_p50_p90_deg": {
                            axis: quantiles(pole[:, i]) for i, axis in enumerate("xyz")},
                        "grain_boundary_mdf": {axis: interface_statistics(q, retained, valid, i)
                                               for i, axis in enumerate("zyx")}}
        if spacing is not None:
            output[name].update(
                spacing_um_zyx=spacing.tolist(),
                equivalent_diameter_p10_p50_p90_um=quantiles(geometry["deq"][live] * np.cbrt(np.prod(spacing))),
                aspect_physical_p10_p50_p90=quantiles(voxel_solid_aspect(geometry["inertia"][live], spacing[::-1])),
            )
        print(name, output[name]["grain_count"], len(edges), flush=True)
    path = Path("results/exp1/indexed_statistics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
