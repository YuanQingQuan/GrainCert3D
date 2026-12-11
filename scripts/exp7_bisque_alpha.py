"""Independent HCP reconstruction on the fixed BisQue Ti64 ROI."""
from __future__ import annotations

import json

import numpy as np

from exp4_external import sha256
from exp4_observed import rc
from exp7_bisque_beta import AUDIT, DATA, OUTPUT
from exp7_hcp_ti64_r3 import evaluate


def main():
    manifest = json.loads(AUDIT.read_text(encoding="utf-8"))
    digest = sha256(DATA)
    if digest != manifest["processed_sha256"]:
        raise ValueError("Unexpected ROI for the independent HCP replay")
    with np.load(DATA) as source:
        q, valid, phase, reference = (source[key] for key in ("quat", "mask", "phase", "lab"))
    mask = valid & (phase == 1)
    reference = np.where(mask, reference, 0)
    output = {"source_audit_sha256": sha256(AUDIT), "source_sha256": digest,
              "phase": "HCP alpha", "rows": []}
    for rate in (2, 4, 8):
        keep = rc.known_slices(len(q), rate)
        row = {"rate": rate, "visible_indexed_alpha_fraction": float(mask[keep].mean()),
               **evaluate(q, mask, reference, keep, spacing_zyx=manifest["axis_spacing_zyx_um"])}
        output["rows"].append(row)
        print(rate, {m: (v["hidden_deg"], v["face_f1"]) for m, v in row["metrics"].items()}, flush=True)
    path = OUTPUT.with_name("ti64_bisque_alpha.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
