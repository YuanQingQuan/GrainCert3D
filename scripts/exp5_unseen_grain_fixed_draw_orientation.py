"""Audit one preselected draw without using reference matches to select candidates."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_observed import cr
from exp5_scout_planes import cases
from exp5_unseen_grain_births import population
from exp5_unseen_grain_ensemble_coverage import OUTPUT as ARCHIVE, SEEDS, complementary, prepare
from exp5_unseen_grain_fixed_geometry_orientation import ARMS, choose, sample_axes


OUTPUT = Path("results/exp5/unseen_grain_fixed_draw_orientation.json")


def evaluate(q, valid, labels, positions, archival):
    sections, masks, offsets, _, tracks, base, eligible, use, _, bank = prepare(q, valid, labels, positions)
    assert len(base[use]) == archival["hidden_common_voxels"]
    state = np.random.default_rng(SEEDS[0])
    sizes, _ = population(tracks, eligible.shape, offsets, state)
    state.integers(0, 2**32-1)
    drawn = bank[state.integers(0, len(bank), size=len(sizes)+1)]
    field, records = complementary(tracks, offsets, eligible, SEEDS[0], np.zeros_like(valid, dtype=np.uint8))
    assert len(records) == archival["methods"]["complementary"]["prefixes"][0]["candidate_instances"]
    maps = sample_axes(sections, masks)
    p = field[use]
    affected = p > 0
    active = np.flatnonzero(affected)
    grouped = active[np.argsort(p[active], kind="stable")]
    edges = np.r_[0, np.bincount(p[active], minlength=len(sizes)+1).cumsum()]
    target, q_base = q[use], base[use]
    angle_base = cr.misorientation_angle(target, q_base)
    accumulated = {arm: {"angle_sum_on_affected": 0., "low_angle_shell_faces": 0} for arm in ARMS}
    shell = 0
    for info in records:
        identity = info["proposal_id"]
        affected_q = target[grouped[edges[identity]:edges[identity+1]]]
        choice, contacts = choose(base, maps, field, eligible, info, drawn[identity])
        shell += contacts
        for key, (q_arm, low) in choice.items():
            delta = cr.misorientation_angle(affected_q, np.broadcast_to(q_arm, affected_q.shape))
            accumulated[key]["angle_sum_on_affected"] += float(delta.sum(dtype=np.float64))
            accumulated[key]["low_angle_shell_faces"] += low
    return {"positions": positions, "hidden_voxels": len(p), "affected_voxels": int(affected.sum()),
            "candidates": len(records), "shell_faces": shell,
            "base_angle_sum_affected": float(angle_base[affected].sum(dtype=np.float64)),
            "base_angle_sum_unaffected": float(angle_base[~affected].sum(dtype=np.float64)),
            "arms": accumulated}


def save(data):
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(OUTPUT)


def main():
    old = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    assert old["complete"]
    lookup = {w["specimen"]: w for w in old["windows"]}
    data = {"complete": False, "seed": SEEDS[0], "windows": []}
    for name, origin, arrays in cases():
        if name not in lookup:
            continue
        archive = lookup[name]
        assert list(origin) == archive["origin"]
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == archive["sha256"]
        window = {"specimen": name, "origin": origin, "source_sha256": archive["sha256"], "rows": []}
        data["windows"].append(window)
        for old_row in archive["rows"]:
            with threadpool_limits(limits=2):
                row = evaluate(*arrays, old_row["positions"], old_row)
            window["rows"].append(row)
            print(name, old_row["positions"], row["affected_voxels"], flush=True)
            save(data)
    assert len(data["windows"]) == 5 and all(len(w["rows"]) == 3 for w in data["windows"])
    data["complete"] = True
    save(data)


if __name__ == "__main__":
    main()
