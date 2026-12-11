"""Relocate fixed 4× area exchanges while preserving axial chord evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_linked_observed_transfer_rank import face_events, frozen_source, reconstruct, transfer_cases
from exp4_observed import cr, rc
from exp4_section_flow import sampled_c2
from linked_endpoint_area import gap_costs
from section_flow import orientations_from_sections


OUTPUT = Path("results/exp4/linked_endpoint_axial_relocation.json")
GEOMETRY_LIMIT = 2.
AXIAL_COST = 1.


def column_transitions(field):
    a, b = field[:-1], field[1:]
    return ((a > 0) & (b > 0) & (a != b)).sum(axis=0)


def cut_delta(before, after, endpoint_a, endpoint_b):
    def cuts(value):
        return ((endpoint_a > 0) & (value != endpoint_a)).astype(np.int8) + (
            (endpoint_b > 0) & (value != endpoint_b))
    return cuts(after) - cuts(before)


def relocate_gap(base, initial, dense, grains, supported, *, preserve, edge_probability=None):
    """Swap the locations of selected edits without changing their donor or receiver."""
    out = initial.copy()
    mask = supported.ravel()
    flat = out.reshape(len(out), -1)
    original = base.reshape(len(base), -1)
    choices = flat[:, mask].copy()
    before = original[:, mask]
    crosses = column_transitions(choices)
    prior = column_transitions(before)
    edits = 0

    for z in range(1, len(choices)-1):
        current = choices[z]
        old = before[z]
        cost = dense[:, z-1]
        donor = np.searchsorted(grains, old)
        for p in np.flatnonzero(current != old):
            if current[p] == old[p]:
                continue
            a, b = old[p], current[p]
            target = int(np.searchsorted(grains, b))
            candidates = np.flatnonzero((current == old) & (old == a))
            if not len(candidates):
                continue
            initial_cost = cost[target, p] - cost[donor[p], p]
            penalties = cost[target, candidates] - cost[donor[candidates], candidates]
            n0, n1 = choices[z-1], choices[z+1]
            remove = cut_delta(b, a, n0[p], n1[p])
            add = cut_delta(a, b, n0[candidates], n1[candidates])
            if edge_probability is not None:
                weight = 1 - 2 * edge_probability[z-1:z+1]

                def pair_cut(value, left, right):
                    return np.stack(((left > 0) & (left != value), (right > 0) & (right != value))).astype(int)

                old_edges = pair_cut(a, n0, n1)
                new_edges = pair_cut(b, n0, n1)
                axial = np.sum(weight[:, candidates] * (new_edges - old_edges)[:, candidates], axis=0)
                axial -= np.sum(weight[:, p] * (new_edges - old_edges)[:, p])
            elif preserve:
                axial = (np.abs(crosses[p] + remove - prior[p]) - np.abs(crosses[p] - prior[p])
                         + np.abs(crosses[candidates] + add - prior[candidates])
                         - np.abs(crosses[candidates] - prior[candidates]))
            else:
                axial = remove + add
            trade = penalties - initial_cost + AXIAL_COST * axial
            trade[penalties > GEOMETRY_LIMIT] = np.inf
            chosen = int(np.argmin(trade))
            if trade[chosen] < -1e-9:
                q = candidates[chosen]
                current[p], current[q] = a, b
                crosses[p] += remove
                crosses[q] += add[chosen]
                edits += 1
    flat[:, mask] = choices
    np.testing.assert_array_equal(column_transitions(choices), crosses)
    np.testing.assert_array_equal(out[[0,-1]], initial[[0,-1]])
    return out, edits


def verify_transfers(old, a, b):
    for z in range(len(old)):
        def pairs(lab):
            new = lab[z]
            use = new != old[z]
            return np.unique(np.column_stack((old[z][use], new[use])), axis=0, return_counts=True)
        for x, y in zip(pairs(a), pairs(b), strict=True):
            np.testing.assert_array_equal(x, y)


def evaluate(q, valid, truth, axis, model, *, face_model=None):
    q, valid, truth = [np.moveaxis(a, axis, 0) for a in (q, valid, truth)]
    keep = rc.known_slices(len(valid), 4)
    measured = q[keep].copy()
    observed = valid[keep]
    measured[~observed] = (1, 0, 0, 0)
    tracks, labels, moves = reconstruct(measured, observed, keep, valid.shape, model)
    base = labels["linked_centroid"]
    control = labels["distance_matched"]
    variants = {"baseline": base, "frozen_learned": labels["observed_abstain"], "distance_matched": control,
                "axial_preserve": control.copy(), "axial_short": control.copy()}
    relocated = {k: 0 for k in ("axial_preserve", "axial_short")}
    if face_model is not None:
        variants["face_probability"] = control.copy()
        relocated["face_probability"] = 0
    for _, lo, hi, _, support, grains, _, _, dense in gap_costs(tracks, keep):
        probability = face_model(base[lo:hi+1], dense, support) if face_model is not None else None
        for key in relocated:
            out, changes = relocate_gap(base[lo:hi+1], control[lo:hi+1], dense, grains, support,
                                        preserve=key == "axial_preserve",
                                        edge_probability=probability if key == "face_probability" else None)
            variants[key][lo:hi+1] = out
            relocated[key] += changes
    common = valid & (truth > 0) & (base > 0)
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    use = common & hidden
    ref_c2 = sampled_c2(truth, common, hidden)
    scores = {}
    for key, part in variants.items():
        if key in relocated:
            verify_transfers(base, control, part)
        field = orientations_from_sections(measured, tracks, keep, part)
        np.testing.assert_array_equal(part[keep], tracks)
        np.testing.assert_array_equal(field[keep], measured)
        delta = sampled_c2(part, common, hidden) - ref_c2
        faces = face_events(part, base, truth, common, hidden)
        hit = sum(a["true_hits"] for a in faces)
        total = sum(a["proposed"] + a["truth"] for a in faces)
        scores[key] = {"face_f1": 2*hit/total,
                       "hidden_deg": float(cr.misorientation_angle(field[use], q[use]).mean()),
                       "axis_c2_rmse_zyx": np.sqrt(np.mean(delta**2, axis=1)).tolist(), "faces_zyx": faces}
    return {"slice_normal": "zyx"[axis], "moves_in_fixed_control": moves["distance_matched"]["changes"],
            "relocations": relocated, "common_hidden_voxels": int(use.sum()), "metrics": scores}


def main():
    with threadpool_limits(limits=2):
        model, source = frozen_source()
    result = {"frozen_source": source, "geometry_limit": GEOMETRY_LIMIT, "axial_cost": AXIAL_COST, "windows": []}
    for name, origin, arrays, _ in transfer_cases():
        rows = []
        result["windows"].append({"specimen": name, "origin": origin, "rows": rows,
                                  "source_sha256": [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        for axis in range(3):
            with threadpool_limits(limits=2):
                row = evaluate(*arrays, axis, model)
            rows.append(row)
            print(name, origin, row["slice_normal"], row["relocations"],
                  {k: round(v["face_f1"],6) for k,v in row["metrics"].items()}, flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
