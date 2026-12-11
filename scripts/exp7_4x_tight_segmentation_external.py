"""External 4× transfer of the 3° section segmentation with unchanged link rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from exp4_external import load_input
from exp7_4x_tight_segmentation import evaluate
from exp7_frozen_4x_grain_geometry import cube


OUTPUT = Path("results/exp4/frozen_4x_tight_segmentation_external.json")
SPECIMENS = {
    "AA6014_IA_interior": ("AA6014_IA_interior.npz", "aa6014_ia_interior.json"),
    "AA6014_NoIA": ("AA6014_NoIA_remote.npz", "aa6014_noia_external.json"),
}


def write(rows, complete):
    temp = OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps({"complete": complete, "rows": rows}, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(OUTPUT)


def main():
    rows = []
    for material, (source, audit) in SPECIMENS.items():
        q, mask, lab, _, digest = load_input(Path("data/processed") / source, Path("_audit") / audit)
        file = Path(f"results/exp4/linked_sections_{material}_4x.json")
        archive = json.loads(file.read_text(encoding="utf-8"))
        if "input_sha256" in archive:
            assert archive["input_sha256"] == digest
        for record in archive["windows"]:
            origin = record["origin_zyx"]
            patch = cube((q, mask, lab), origin, 64)
            with threadpool_limits(limits=2):
                metrics, scored = evaluate(*patch, np.asarray(archive["keep"]), (1., 1., 1.), record)
            rows.append({"specimen": material, "origin_zyx": origin, "input_sha256": digest,
                         "paired_hidden_voxels": scored, "shape_units": "lattice_voxels", "metrics": metrics})
            write(rows, complete=False)
            print(material, origin, *(round(a["face_f1"], 6) for a in metrics.values()), flush=True)
    assert len(rows) == 9
    write(rows, complete=True)


if __name__ == "__main__":
    main()
