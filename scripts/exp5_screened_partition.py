"""Propagate tracked grains from sparse sections by a screened graph Dirichlet solve."""
from __future__ import annotations

import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from exp5_bounded_sections import section_tracks, transported_planes
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_edit_oracle import SPECIMENS
from exp5_interface_tangents import correct, fit_patches, MIN_SIGNAL, new_windows, PATCH_RADIUS, score
from exp5_observed import nearest_planes
from exp5_scout_planes import cases, geometry_exposure, SCOUT_FRACTIONS
from exp7_al1050_labdct import cube, source_data
from grains import segment_grains


OUTPUT = Path("results/exp5/screened_partition.json")
SCREEN = 1 / 16
CONDUCTANCE_CUT = .05
PRIOR_CONDUCTANCE = .15
TRACE_RADIUS = 2 * PATCH_RADIUS
CG_TOLERANCE = 5e-5
CG_LIMIT = 96
LABEL_BATCH = 12


def paired_slices(axis, dimensions=3):
    return (tuple(slice(None, -1) if i == axis else slice(None) for i in range(dimensions)),
            tuple(slice(1, None) if i == axis else slice(None) for i in range(dimensions)))


def conductances(support, assignment, patches, *, protect_prior=False):
    weights = []
    for axis in range(3):
        a, b = paired_slices(axis)
        use = (support[a] & support[b]).astype(np.float32)
        if protect_prior:
            use *= np.where(assignment[a] == assignment[b], 1., PRIOR_CONDUCTANCE)
        weights.append(use)
    blocked = [np.zeros(w.shape, dtype=bool) for w in weights]
    reopened = [np.zeros(w.shape, dtype=bool) for w in weights] if protect_prior else None
    for anchor, grains, _, normal, _, residual in patches:
        lo = np.maximum(0, np.ceil(anchor - TRACE_RADIUS).astype(int))
        hi = np.minimum(assignment.shape, np.floor(anchor + TRACE_RADIUS).astype(int) + 1)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        grid = [g - z for g, z in zip(np.ogrid[box], anchor)]
        d2 = sum(g**2 for g in grid)
        signed = sum(g * n for g, n in zip(grid, normal))
        sign = signed >= 0
        ids = assignment[box]
        eligible = (d2 <= TRACE_RADIUS**2) & ((ids == grains[0]) | (ids == grains[1]))
        for axis in range(3):
            a, b = paired_slices(axis)
            pair = eligible[a] & eligible[b]
            face_box = tuple(slice(l, h - (i == axis)) for i, (l, h) in enumerate(zip(lo, hi)))
            blocked[axis][face_box] |= pair & (sign[a] != sign[b])
            if protect_prior:
                stable = np.abs(signed) >= MIN_SIGNAL + residual
                reopened[axis][face_box] |= pair & stable[a] & stable[b] & (sign[a] == sign[b])
    for axis, weight in enumerate(weights):
        if protect_prior:
            weight[reopened[axis] & (weight > 0)] = 1.
        weight[blocked[axis] & (weight > 0)] = CONDUCTANCE_CUT
    return weights


def neighbor_sum(field, weights):
    result = torch.zeros_like(field)
    for axis, edge in enumerate(weights):
        a, b = paired_slices(axis + 1, dimensions=4)
        result[a].addcmul_(field[b], edge)
        result[b].addcmul_(field[a], edge)
    return result


def screened_solve(assignment, support, locked, weights, device, *, screen=SCREEN):
    """Solve each grain's Dirichlet problem and retain the maximum score."""
    labels = torch.as_tensor(assignment, device=device)
    fixed = torch.as_tensor(locked, device=device)
    unknown = torch.as_tensor(support & ~locked, device=device)
    edges = [torch.as_tensor(w, device=device) for w in weights]
    diagonal = (neighbor_sum(torch.ones((1, *assignment.shape), device=device), edges) + screen)
    output = torch.zeros_like(labels)
    largest = torch.full(assignment.shape, -torch.inf, device=device)
    grains = torch.unique(labels[labels > 0])
    iterations, residuals = [], []

    def apply(u):
        return (diagonal * u - neighbor_sum(u, edges)) * unknown

    for batch in grains.split(LABEL_BATCH):
        one_hot = (batch[:, None, None, None] == labels).to(torch.float32)
        prescribed = one_hot * fixed
        x = one_hot * unknown
        rhs = (screen * x + neighbor_sum(prescribed, edges)) * unknown
        residual = rhs - apply(x)
        adj = residual / diagonal
        search = adj.clone()
        scalar = torch.sum(residual * adj)
        rhs_norm = torch.linalg.vector_norm(rhs).clamp_min(1e-12)
        error = float(torch.linalg.vector_norm(residual) / rhs_norm)
        count = 0
        while error > CG_TOLERANCE and count < CG_LIMIT:
            direction = apply(search)
            step = scalar / torch.sum(search * direction)
            x = x + step * search
            residual = residual - step * direction
            adj = residual / diagonal
            new_scalar = torch.sum(residual * adj)
            search = adj + (new_scalar / scalar) * search
            scalar = new_scalar
            count += 1
            error = float(torch.linalg.vector_norm(residual) / rhs_norm)
        actual_error = float(torch.linalg.vector_norm(rhs - apply(x)) / rhs_norm)
        iterations.append(count)
        residuals.append(actual_error)
        values, best = x.max(dim=0)
        replace = unknown & (values > largest)
        output = torch.where(replace, batch[best], output)
        largest = torch.where(replace, values, largest)
    output[fixed] = labels[fixed]
    return output.cpu().numpy(), {"steps_max": max(iterations), "relative_residual_max": max(residuals)}


def representatives(sections, tracks):
    selected = {}
    for q, plane in zip(sections, tracks):
        for grain in np.unique(plane):
            if grain <= 0:
                continue
            points = np.argwhere(plane == grain)
            size = len(points)
            if grain in selected and selected[grain][0] >= size:
                continue
            index = np.argmin(np.sum((points - points.mean(axis=0))**2, axis=1))
            selected[grain] = size, q[tuple(points[index])]
    result = np.zeros((max(selected) + 1, 4), dtype=sections[0].dtype)
    for grain, (_, q) in selected.items():
        result[grain] = q
    return result


def reconstruct(sections, masks, offsets, device, variants, *, complete_plane_holes=False):
    tracks, _ = section_tracks(sections, masks, offsets)
    nearest = nearest_planes(sections, masks, offsets)
    base, support, assignment = transported_planes(sections, masks, offsets, nearest, tracks, return_tracks=True)
    exposure = geometry_exposure(support.shape, offsets)
    locked = np.zeros_like(support)
    for a, p in enumerate(offsets):
        np.moveaxis(locked, a, 0)[p] |= masks[a]
    patches, _ = fit_patches(sections, tracks, offsets)
    patch_lock = locked if complete_plane_holes else exposure
    local, _ = correct(base, assignment, patch_lock, patches, paired=True, radius=PATCH_RADIUS, margin=True)
    dictionary = representatives(sections, tracks)
    fields = {"transport": base, "local_tangent": local}
    solver = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for name, protect_prior, trace in variants:
        started = perf_counter()
        weights = conductances(support, assignment, patches if trace else [], protect_prior=protect_prior)
        predicted, diagnostics = screened_solve(assignment, support, locked, weights, device)
        solver[name] = {**diagnostics, "seconds": perf_counter() - started}
        output = base.copy()
        take = support & ~locked & (predicted != assignment)
        output[take] = dictionary[predicted[take]]
        fields[name] = output
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    for guess in fields.values():
        np.testing.assert_array_equal(guess[locked], nearest[0][locked])
    return fields, support, {"patches": len(patches), "peak_cuda_allocated_bytes": peak, "solver": solver}


def evaluate(q, valid, reference, positions, device, *, protect_prior=False):
    sections = [q.take(p, axis=a) for a, p in enumerate(positions)]
    masks = [valid.take(p, axis=a) for a, p in enumerate(positions)]
    offsets, info = shared_lattice_offsets(sections, masks)
    variants = (("screened_prior", True, False), ("screened_prior_trace", True, True)) if protect_prior else (
        ("screened_uniform", False, False), ("screened_trace", False, True))
    fields, support, diagnostics = reconstruct(sections, masks, offsets, device, variants)
    hidden = ~geometry_exposure(valid.shape, positions)
    common = valid & (reference > 0)
    parts = {}
    for name, guess in fields.items():
        parts[name] = segment_grains(guess, support, threshold=5., min_voxels=16)[0]
        common &= parts[name] > 0
    return {
        "positions": positions, "offsets": offsets, "registration": info, **diagnostics,
        "hidden_common_voxels": int((hidden & common).sum()),
        "methods": {
            name: {**score(field, parts[name], q, reference, common, hidden),
                   "changed_voxels": int((hidden & common & np.any(field != fields["transport"], axis=-1)).sum())}
            for name, field in fields.items()
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protect-prior", action="store_true")
    parser.add_argument("--al1050-spatial", action="store_true")
    args = parser.parse_args()
    suffix = "_protected" if args.protect_prior else ""
    if args.al1050_spatial:
        suffix += "_al1050_spatial"
    output = OUTPUT.with_name(OUTPUT.stem + suffix + ".json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    result = {"device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "screen": SCREEN, "trace_radius": TRACE_RADIUS, "barrier_conductance": CONDUCTANCE_CUT,
              "prior_conductance": PRIOR_CONDUCTANCE if args.protect_prior else 1.,
              "tolerance": CG_TOLERANCE, "windows": []}
    groups = chain((("disjoint", case) for case in new_windows()),
                   (("main", case) for case in cases() if case[0] in SPECIMENS))
    if args.al1050_spatial:
        source_arrays, _ = source_data()
        side = 48
        depth, height, width = source_arrays[1].shape
        if min(depth, width) < side or height < 2 * side:
            raise ValueError("The Al1050 volume cannot hold the two disjoint windows")
        lateral = ((depth - side) // 2, (width - side) // 2)
        origins = [(lateral[0], y, lateral[1]) for y in (0, height - side)]
        groups = ((f"replay_{i+1}", ("Al1050", origin, cube(source_arrays, origin, side)))
                  for i, origin in enumerate(origins))
    for group, (name, origin, arrays) in groups:
        entry = {"specimen": name, "window": group, "origin": origin, "rows": [],
                 "source_arrays_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]}
        result["windows"].append(entry)
        shape = arrays[1].shape
        for a, b in SCOUT_FRACTIONS:
            position = tuple(n*a // b if dim == 0 else n // 2 for dim, n in enumerate(shape))
            row = evaluate(*arrays, position, device, protect_prior=args.protect_prior)
            entry["rows"].append(row)
            print(name, group, position,
                  {k: round(v["face_f1"], 4) for k, v in row["methods"].items()}, flush=True)
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(output)


if __name__ == "__main__":
    main()
