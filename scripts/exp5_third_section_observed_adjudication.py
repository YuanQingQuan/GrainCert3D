"""Use the third measured section to adjudicate prospective transport hypotheses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from exp4_observed import track_sections
from exp5_directional_transport import shared_lattice_offsets
from exp5_interface_tangents import score
from exp5_scout_planes import cases, geometry_exposure
from exp5_third_section_hypothesis_design import HYPOTHESES, OUTPUT as DESIGN, competing_partitions, interface_disagreement
from exp5_two_section_face_agreement import estimate


OUTPUT = Path("results/exp5/third_section_observed_adjudication.json")
MIN_QUADRANT_VOTES = 12
METHODS = ("isotropic", "first_weight", "second_weight")


def observed_ballot(flags, predictions, x, section, observed, z, y):
    measured = track_sections(section[None], observed[None])[0]
    grid = np.indices(measured.shape)
    quadrant = (grid[0] > z).astype(int) * 2 + (grid[1] > y)
    counts = np.zeros((4, 2), dtype=np.int64)
    for axis, flag in enumerate(flags):
        low = [slice(None)] * 2
        high = low.copy()
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        use = flag[:, :, x] & (measured[low] > 0) & (measured[high] > 0)
        held = measured[low][use] != measured[high][use]
        first = predictions[0][:, :, x]
        won = (first[low][use] != first[high][use]) == held
        tile = quadrant[low][use]
        for i, pick in enumerate((won, ~won)):
            counts[:, i] += np.bincount(tile[pick], minlength=4)
    balance = counts[:, 0] - counts[:, 1]
    majority = int(balance.sum())
    choose = METHODS[1 if majority > 0 else 2] if majority else METHODS[0]
    substantial = (counts.sum(axis=1) >= MIN_QUADRANT_VOTES) & (balance != 0)
    directions = np.sign(balance[substantial])
    stable = len(directions) >= 3 and np.all(directions == np.sign(majority))
    return {"by_quadrant_first_second": counts.tolist(), "selected": choose,
            "selected_if_stable": choose if stable else METHODS[0]}


def evaluate(q, valid, truth, design):
    z, y = design["first_two_planes"]
    first = [q[z], q[:, y, :]]
    first_masks = [valid[z], valid[:, y, :]]
    center = design["arms"]["center"]["third_plane"]
    provisional = competing_partitions([*first, np.zeros_like(q[:, :, 0])],
                                       [*first_masks, np.zeros_like(valid[:, :, 0])], (z, y, center))
    _, disagreements = interface_disagreement(*provisional, z, y)
    cache = {}
    arms = {}
    common = valid & (truth > 0)
    visible = np.zeros(valid.shape, bool)
    for name in ("center", "information"):
        x = design["arms"][name]["third_plane"]
        if x not in cache:
            tests = observed_ballot(disagreements, provisional, x, q[:, :, x], valid[:, :, x], z, y)
            sections = [*first, q[:, :, x]]
            masks = [*first_masks, valid[:, :, x]]
            offsets, registration = shared_lattice_offsets(sections, masks)
            assert list(offsets) == design["arms"][name]["offsets"]
            recon = {k: estimate(sections, masks, offsets, axis_scale=scale) for k, scale in
                     zip(METHODS, ((1, 1, 1), *HYPOTHESES))}
            visible |= geometry_exposure(valid.shape, (z, y, x)) | geometry_exposure(valid.shape, offsets)
            for field, labels in recon.values():
                common &= labels > 0
                for axis, offset in enumerate(offsets):
                    np.testing.assert_array_equal(field.take(offset, axis=axis)[masks[axis]],
                                                  sections[axis][masks[axis]])
            cache[x] = tests, registration, recon
        arms[name] = x
    rows = {}
    for name, x in arms.items():
        tests, registration, recon = cache[x]
        metrics = {k: score(field, labels, q, truth, common, ~visible)
                   for k, (field, labels) in recon.items()}
        rows[name] = {"third_plane": x, "vote": tests, "registration": registration, "metrics": metrics}
    return {"first_two_planes": [z, y], "common_hidden_voxels": int((common & ~visible).sum()), "arms": rows}


def main():
    design = {w["specimen"]: w for w in json.loads(DESIGN.read_text(encoding="utf-8"))["windows"]}
    output = {"minimum_quadrant_votes": MIN_QUADRANT_VOTES, "windows": []}
    for name, origin, arrays in cases():
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        assert hashes == design[name]["source_sha256"]
        rows = []
        output["windows"].append({"specimen": name, "origin": origin, "source_sha256": hashes, "rows": rows})
        for d in design[name]["rows"]:
            row = evaluate(*arrays, d)
            rows.append(row)
            print(name, row["first_two_planes"], {k: (v["vote"]["selected"], v["vote"]["selected_if_stable"],
                                                     round(v["metrics"][v["vote"]["selected"]]["face_f1"], 6))
                                                 for k, v in row["arms"].items()}, flush=True)
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
