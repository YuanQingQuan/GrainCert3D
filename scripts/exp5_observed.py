"""Three fixed orthogonal observations with hidden offsets along their normals."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr

from exp4_observed import BOXES, SIZE, cr, load_reference, mx, track_sections
from grains import grain_neighbors, segment_grains


def intersection_cost(a, b, valid_a, valid_b):
    """Matrix of disorientations where rows of two sections could intersect."""
    a, b = a[:, ::4], b[:, ::4]
    both = valid_a[:, None, ::4] & valid_b[None, :, ::4]
    angles = cr.misorientation_angle(np.broadcast_to(a[:, None], (*both.shape, 4)),
                                     np.broadcast_to(b[None], (*both.shape, 4)))
    count = both.sum(axis=-1)
    cost = (np.where(both, angles, 0).sum(axis=-1) +
            62.8 * (both.shape[-1] - count)) / both.shape[-1]
    return cost


def rank_offsets(sections, masks, count=5):
    z, y, x = sections  # each section retains the other two axes in ZYX order
    mz, my, mx_ = masks
    c_yz = intersection_cost(z, y, mz, my)
    c_xz = intersection_cost(z.transpose(1, 0, 2), x, mz.T, mx_)
    c_xy = intersection_cost(y.transpose(1, 0, 2), x.transpose(1, 0, 2),
                             my.T, mx_.T)
    costs = (c_yz.T[:, :, None] + c_xz.T[:, None, :] + c_xy.T[None, :, :]) / 3
    selected = []
    for index in np.argsort(costs.ravel(), kind="stable"):
        pos = tuple(int(k) for k in np.unravel_index(index, costs.shape))
        if all(sum(abs(a - b) for a, b in zip(pos, prev)) >= 4 for prev, _ in selected):
            selected.append((pos, float(costs[pos])))
            if len(selected) == count:
                return selected
    return selected


def nearest_planes(sections, masks, offsets, axis_scale=(1, 1, 1)):
    shape = (sections[1].shape[0], *sections[0].shape[:2])
    indices = np.ogrid[tuple(slice(n) for n in shape)]
    best = np.full(shape, np.inf)
    q = np.broadcast_to([1., 0., 0., 0.], (*shape, 4)).copy()
    for axis, (section, mask, offset) in enumerate(zip(sections, masks, offsets)):
        distance = np.abs(indices[axis] - offset) * axis_scale[axis]
        chosen = np.expand_dims(mask, axis) & (distance < best)
        best[chosen] = np.broadcast_to(distance, shape)[chosen]
        q[chosen] = np.broadcast_to(np.expand_dims(section, axis), q.shape)[chosen]
    return q, np.isfinite(best)


def consensus_planes(sections, masks, offsets, nearest, threshold=5.0):
    """Prefer supported projections while clamping every measured point."""
    initial, valid = nearest
    shape = initial.shape[:-1]
    ijk = np.ogrid[tuple(slice(n) for n in shape)]
    projections = [np.broadcast_to(np.expand_dims(q, axis), initial.shape)
                   for axis, q in enumerate(sections)]
    distance = [np.broadcast_to(np.abs(index - offset), shape) for index, offset in zip(ijk, offsets)]
    available = [np.broadcast_to(np.expand_dims(m, axis), shape) for axis, m in enumerate(masks)]
    weights = [np.where(m, 1 / (1 + d), 0.0) for m, d in zip(available, distance)]
    scores = [w.copy() for w in weights]
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pair = available[a] & available[b]
        ang = cr.misorientation_angle(projections[a][pair], projections[b][pair])
        agree = pair.copy()
        agree[pair] = ang <= threshold
        scores[a] += agree * weights[b]
        scores[b] += agree * weights[a]
    # Sums can tie when two candidates support each other. Then keep the closer one.
    best = np.full(shape, -np.inf)
    best_distance = np.full(shape, np.inf)
    result = initial.copy()
    clamped = np.logical_or.reduce([m & (d == 0) for m, d in zip(available, distance)])
    for a in range(3):
        swap = ~clamped & available[a] & ((scores[a] > best) |
                                          ((scores[a] == best) & (distance[a] < best_distance)))
        result[swap] = projections[a][swap]
        best[swap] = scores[a][swap]
        best_distance[swap] = distance[a][swap]
    return result, valid


def texture_l1(first, second, mask):
    """Compare nearest cubic {100} poles along each sample axis."""
    edges = np.linspace(0, 55, 12)
    histograms = []
    for q in (first, second):
        cos = np.abs(cr.quat_to_matrix(q[mask])).max(axis=2)
        ang = np.degrees(np.arccos(np.clip(cos, 0, 1)))
        histograms.append(np.asarray([np.histogram(axis, edges)[0] for axis in ang.T]) / ang.shape[0])
    return float(np.abs(histograms[0] - histograms[1]).sum(axis=1).mean())


def section_scores(q, valid, sections, masks, positions, reference_labels):
    rows = []
    for axis, pos in enumerate(positions):
        predicted = q.take(pos, axis)
        common = valid.take(pos, axis) & masks[axis]
        covered = common.sum()
        if not covered:
            rows.append({"axis": "zyx"[axis], "valid_overlap": 0})
            continue
        measured = sections[axis]
        reconstructed_labels = track_sections(predicted[None], common[None])
        observed_labels = reference_labels[axis]
        rows.append({
            "axis": "zyx"[axis], "valid_overlap": int(covered),
            "coverage_fraction": float(covered / masks[axis].sum()),
            "disorientation_mean_deg": float(cr.misorientation_angle(predicted[common], measured[common]).mean()),
            "texture_pole_histogram_l1": texture_l1(predicted, measured, common),
            "two_point_rmse_local_axes": {
                d: mx.c2_error(reconstructed_labels, observed_labels, common[None], d, 16) for d in "yx"
            },
        })
    return rows


def score_candidate(q, mask, q_true, valid, lab_true, observed, sections, masks, pos, reference_labels):
    lab, _ = segment_grains(q, mask, threshold=5.0, min_voxels=16)
    lab = np.where(mask, lab, 0)
    shared = valid & mask
    hidden = shared & ~observed
    return {"observed_section_scores": section_scores(q, mask, sections, masks, pos, reference_labels),
            "hidden_truth_mean_deg": float(cr.misorientation_angle(q[hidden], q_true[hidden]).mean()),
            "coverage_hidden": float(mask[valid & ~observed].mean()),
            "grains": mx.grain_scores(lab, lab_true, shared),
            "grain_contact_pairs_predicted": len(grain_neighbors(lab, shared)),
            "grain_contact_pairs_reference": len(grain_neighbors(lab_true, shared)),
            "hidden_texture_pole_histogram_l1": texture_l1(q, q_true, hidden),
            "boundary": mx.boundary_scores(lab, lab_true, shared),
            "c2_rmse": {d: mx.c2_error(lab, lab_true, shared, d, 16) for d in "xyz"}}


def run_material(material):
    if material == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as data:
            q, mask, labels = data["quat"], data["mask"], data["lab"]
        origin = (32, 32, 32)
    else:
        q, mask, labels = load_reference(material)
        origin = BOXES[material]
    crop = tuple(slice(i, i + SIZE) for i in origin)
    q_true, valid, lab_true = q[crop], mask[crop], labels[crop]
    # Non-central positions chosen before scoring. Candidate selection does not receive them.
    actual = (25, 36, 29)
    sections = tuple(q_true.take(i, axis).copy() for axis, i in enumerate(actual))
    masks = tuple(valid.take(i, axis).copy() for axis, i in enumerate(actual))
    reference_labels = [track_sections(s[None], v[None]) for s, v in zip(sections, masks)]
    observed = np.zeros(valid.shape, dtype=bool)
    for axis, i in enumerate(actual):
        observed[tuple(i if a == axis else slice(None) for a in range(3))] = True
    started = time.perf_counter()
    guesses = rank_offsets(sections, masks)
    candidates = [nearest_planes(sections, masks, pos) for pos, _ in guesses]
    seconds = time.perf_counter() - started
    best_q, best_mask = candidates[0]
    common = valid & best_mask & ~observed
    ensemble_common = common & np.logical_and.reduce([m for _, m in candidates])
    ref = best_q[ensemble_common]
    spread = np.mean([cr.misorientation_angle(q[ensemble_common], ref) for q, _ in candidates], axis=0)
    error = cr.misorientation_angle(ref, q_true[ensemble_common])
    corr = float(spearmanr(spread, error).statistic)
    entries = []
    for (pos, cost), (q, mask) in zip(guesses, candidates):
        metrics = score_candidate(q, mask, q_true, valid, lab_true, observed, sections, masks, pos, reference_labels)
        entries.append({"estimated_offsets_zyx": pos, "observed_intersection_cost_deg": cost, **metrics})
    pos = guesses[0][0]
    q, mask = consensus_planes(sections, masks, pos, candidates[0])
    consensus = score_candidate(q, mask, q_true, valid, lab_true, observed, sections, masks, pos, reference_labels)
    return {"withheld_offsets_zyx": actual, "candidates": entries,
            "consensus_at_first_offsets": consensus,
            "ensemble_hidden_voxels": int(ensemble_common.sum()),
            "spread_deg": float(spread.mean()), "error_deg": float(error.mean()),
            "spearman_error_vs_spread": corr if np.isfinite(corr) else None,
            "seconds_without_scoring": seconds}


if __name__ == "__main__":
    out = Path("results/exp5/observed_sections.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in (*BOXES, "NIST_IN718"):
        result[name] = run_material(name)
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(name, result[name]["candidates"][0]["estimated_offsets_zyx"],
              result[name]["candidates"][0]["hidden_truth_mean_deg"], flush=True)
