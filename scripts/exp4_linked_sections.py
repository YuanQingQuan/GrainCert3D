"""Compare all-track and one-ended-track distance caps on measured specimens."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from exp4_external import load_input, load_protocol, sha256
from exp4_hybrid_indep import MATERIALS, load_volume, window_grid
from exp4_observed import SIZE, cr, mx, rc, track_sections
from exp4_section_flow import sampled_c2
from advected import interpolate_tracks
from linked_sections import linked_sections
from section_flow import orientations_from_sections, reconstruct_bounded


AL = ("AA6014_NoIA", "AA6014_IA")


def reconstruct(measured, available, keep, shape):
    observed = track_sections(measured, available)
    source = np.abs(np.arange(shape[0])[:, None] - keep).argmin(axis=1)
    output = {"nearest": (measured[source], observed[source], 0.)}
    start = perf_counter()
    centroid, _ = interpolate_tracks(observed, keep, shape, transport=True, chords=False)
    q_centroid = orientations_from_sections(measured, observed, keep, centroid)
    output["centroid_local_q"] = q_centroid, centroid, perf_counter() - start
    start = perf_counter()
    qb, bounded = reconstruct_bounded(measured, observed, keep, shape, move=True)
    output["bounded_flow"] = qb, bounded, perf_counter() - start
    for name, move in (("linked_centroid", False), ("linked_flow", True)):
        start = perf_counter()
        lab = linked_sections(measured, observed, keep, shape, local_transport=move)
        q = orientations_from_sections(measured, observed, keep, lab)
        output[name] = q, lab, perf_counter() - start
    return output


def evaluate(q, valid, reference, keep):
    observed = q[keep].copy()
    observed[~valid[keep]] = (1, 0, 0, 0)
    candidates = reconstruct(observed, valid[keep], keep, valid.shape)
    score = valid & (reference > 0)
    hidden = np.ones(score.shape, dtype=bool)
    hidden[keep] = False
    for pred, labels, _ in candidates.values():
        np.testing.assert_array_equal(pred[keep], observed)
        score &= labels > 0
    use = hidden & score
    ref_c2 = sampled_c2(reference, score, hidden)
    rows = {}
    for name, (pred, labels, elapsed) in candidates.items():
        angle = cr.misorientation_angle(pred[use], q[use])
        faces = mx.interface_face_scores(labels, reference, score, hidden)
        delta = sampled_c2(labels, score, hidden) - ref_c2
        rows[name] = {"hidden_deg": float(angle.mean()), "above15": float(np.mean(angle > 15)),
                      "face_f1": faces["exact_f1_micro"],
                      "face_f1_zyx": [faces["axes"][a]["exact_f1"] for a in "zyx"],
                      "hidden_c2_rmse_zyx": np.sqrt(np.mean(delta ** 2, axis=1)).tolist(),
                      "coverage": float(np.mean((labels > 0)[hidden & valid])), "seconds": elapsed}
    return {"paired_hidden_voxels": int(use.sum()), "metrics": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True, choices=[*MATERIALS, *AL])
    parser.add_argument("--rate", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    material = args.material
    keep = rc.known_slices(SIZE, args.rate)
    external_protocol = None
    if material == "AA6014_IA":
        load_protocol()
        external_protocol = Path("_audit/exp4_linked_external_protocol.json")
        protocol = json.loads(external_protocol.read_text(encoding="utf-8"))
        for name, expected in protocol["sha256"].items():
            if sha256(Path(name)) != expected:
                raise ValueError(f"Frozen experiment code changed: {name}")
        np.testing.assert_array_equal(protocol["keep"], keep)
    if material in AL:
        q, valid, ref, audit, digest = load_input(Path(f"data/processed/{material}_remote.npz"),
                                                   Path(f"_audit/{material.lower()}_external.json"))
        if "observed_registration_layers" in audit:
            np.testing.assert_array_equal(audit["observed_registration_layers"], keep)
    else:
        q, valid, ref = load_volume(material)
    windows, skipped = [], []
    report = {"material": material, "keep": keep.tolist(), "windows": windows, "skipped": skipped}
    if material in AL:
        report["volume_sha256"] = digest
    if external_protocol is not None:
        report["external_protocol_sha256"] = sha256(external_protocol)
        report["audit_sha256"] = sha256(Path(f"_audit/{material.lower()}_external.json"))
    out = Path(f"results/exp4/linked_sections_{material}_{args.rate}x.json")
    for origin in window_grid(valid.shape):
        box = tuple(slice(i, i + SIZE) for i in origin)
        if valid[box].mean() < .8:
            skipped.append(origin)
        else:
            result = evaluate(q[box], valid[box], ref[box], keep)
            windows.append({"origin_zyx": origin, **result})
            print(material, origin, {k: (round(v["hidden_deg"], 3), round(v["face_f1"], 3))
                                    for k, v in result["metrics"].items()}, flush=True)
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(out)


if __name__ == "__main__":
    main()
