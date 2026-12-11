"""Measure which reference grains have anchors at the archived 4× observation planes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from exp7_frozen_4x_grain_geometry import archives, components


OUTPUT = Path("results/exp4/frozen_4x_reference_observability.json")


def same_budget_gap_positions(valid, partition, keep):
    gaps = np.diff(keep)
    if not (gaps[-1] == 3 and (gaps[:-1] == 4).all()):
        raise ValueError("Expected one terminal three-layer gap in a native 4× schedule")
    counts = np.bincount(partition.ravel())
    counts[0] = 0
    choices = []
    # Endpoint lock and maximum gap four leave exactly one interval of length three.
    for short_gap in range(len(gaps)):
        planes = keep.copy()
        planes[short_gap + 1:-1] -= 1
        indexed = float(valid[planes].mean())
        absent = counts.copy()
        absent[np.unique(partition[planes])] = 0
        choices.append({"short_gap_index": short_gap, "indexed_fraction": indexed,
                        "unseen_component_voxels": int(absent.sum()),
                        "unseen_components_at_least_16_voxels": int((absent >= 16).sum())})
    return choices


def evaluate(valid, reference, keep, recorded):
    use = valid & (reference > 0)
    visible = np.zeros(valid.shape, dtype=bool)
    visible[keep] = True
    hidden = use & ~visible
    exact_common_count = int(hidden.sum()) == recorded["paired_hidden_voxels"]

    cropped = np.where(use, reference, 0)
    partition = components(cropped, connectivity=1)
    observed = use & visible
    seen_ids = np.unique(cropped[observed])
    seen_instances = np.unique(partition[observed])
    unseen_id = hidden & ~np.isin(cropped, seen_ids)
    unseen_instance = hidden & ~np.isin(partition, seen_instances)
    assert not np.any(unseen_id & ~unseen_instance)
    hidden_sizes = np.bincount(partition[hidden], minlength=int(partition.max()) + 1)
    unseen_sizes = hidden_sizes[np.unique(partition[unseen_instance])]
    return {
        "reference_support_matches_archived_hidden_count": exact_common_count,
        "hidden_voxels": int(hidden.sum()),
        "hidden_instances": int(len(np.unique(partition[hidden]))),
        "unseen_grain_ids": int(len(np.unique(cropped[unseen_id]))),
        "unseen_components": int(len(np.unique(partition[unseen_instance]))),
        "unseen_components_at_least_16_voxels": int((unseen_sizes >= 16).sum()),
        "unseen_component_voxels_in_components_at_least_16": int(unseen_sizes[unseen_sizes >= 16].sum()),
        "unseen_id_voxels": int(unseen_id.sum()),
        "unseen_component_voxels": int(unseen_instance.sum()),
        "observed_id_but_unrooted_voxels": int((unseen_instance & ~unseen_id).sum()),
        "same_budget_gap_positions": same_budget_gap_positions(valid, partition, keep),
    }


def main():
    rows = []
    for specimen, path, record, (_, valid, reference), _ in archives():
        row = evaluate(valid, reference, np.asarray(record["keep"]), record)
        rows.append({"specimen": specimen, "archive": path.name,
                     "origin_zyx": record["origin_zyx"], **row})
    assert len(rows) == 51
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"rows": rows}, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(OUTPUT)


if __name__ == "__main__":
    main()
