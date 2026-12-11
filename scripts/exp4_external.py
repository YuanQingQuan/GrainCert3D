"""Apply the frozen 4x comparison to an audited external EBSD volume."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from exp4_section_flow import evaluate
from exp4_hybrid_indep import window_grid


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "_audit/exp4_external_protocol.json"


def sha256(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    for name, expected in protocol["sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Frozen evaluation code changed: {name}")
    return protocol


def load_input(volume, audit):
    metadata = json.loads(audit.read_text(encoding="utf-8"))
    actual_digest = sha256(volume)
    if metadata["processed_sha256"].lower() != actual_digest:
        raise ValueError("Volume and audit checksum disagree")
    with np.load(volume, allow_pickle=False) as arrays:
        q, valid, reference = (arrays[name] for name in ("quat", "mask", "lab"))
    if reference.shape != valid.shape or q.shape != (*valid.shape, 4) or valid.ndim != 3:
        raise ValueError("Expected ZYX lattice and matching scalar-first quaternion array")
    if valid.dtype != np.bool_ or not np.issubdtype(reference.dtype, np.integer):
        raise ValueError("Expected Boolean indexing and integer grain labels")
    np.testing.assert_allclose(np.linalg.norm(q[valid], axis=-1), 1, atol=1e-4, rtol=0)
    return q, valid, reference, metadata, actual_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("volume", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol = load_protocol()
    q, valid, reference, metadata, digest = load_input(args.volume, args.audit)
    expected = {"protocol_sha256": sha256(PROTOCOL), "volume_sha256": digest,
                "audit_sha256": sha256(args.audit)}
    if args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if not all(report.get(k) == v for k, v in expected.items()):
            raise ValueError("Existing results refer to a different protocol, input or audit")
    else:
        report = {**expected, "audit": metadata, "windows": [], "skipped": []}
    done = {tuple(row["origin_zyx"]) for row in report["windows"]}
    done.update(tuple(orig) for orig in report["skipped"])
    keep = np.array(protocol["keep"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for origin in window_grid(valid.shape):
        if origin in done:
            continue
        window = tuple(slice(i, i + protocol["size"]) for i in origin)
        if np.mean(valid[window]) < protocol["minimum_indexed_fraction"]:
            report["skipped"].append(origin)
        else:
            scores = evaluate(q[window], valid[window], reference[window], keep, bounded=True, spatial=True)
            report["windows"].append({"origin_zyx": origin, **scores})
            print(origin, {k: round(v["hidden_deg"], 3) for k, v in scores["metrics"].items()}, flush=True)
        partial = args.output.with_suffix(".tmp")
        partial.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        partial.replace(args.output)


if __name__ == "__main__":
    main()
