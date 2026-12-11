"""Test whether face agreement helps a complete 4x partition."""
from __future__ import annotations

import argparse
from itertools import islice
import json

import numpy as np
from skimage.measure import label as connected_components

from exp4_external import sha256
from exp4_linked_sections import reconstruct
from exp4_observed import cr, mx, track_sections
from exp7_cap_selection import PRIMARY, ROOT, score_path
from exp7_endpoint_paths import cases
from exp7_face_agreement import VOTERS
from exp7_ia_interior import verify_code
from face_projection import project_faces
from section_flow import orientations_from_sections


def evaluate(q, mask, reference, keep):
    measured = q[keep].copy()
    measured[~mask[keep]] = (1, 0, 0, 0)
    sections = track_sections(measured, mask[keep])
    reconstructions = reconstruct(measured, mask[keep], keep, mask.shape)
    proposals = np.stack([reconstructions[name][1] for name in VOTERS])
    del reconstructions
    visible = np.zeros(mask.shape, dtype=bool)
    visible[keep] = True
    variants = dict(zip(VOTERS, proposals))
    variants["label_majority"], variants["label_and_face_projection"] = project_faces(proposals, visible)
    use = mask & (reference > 0)
    for labels in variants.values():
        np.testing.assert_array_equal(labels[keep], sections)
        use &= labels > 0
    hidden = use & ~visible
    metrics = {}
    for name, labels in variants.items():
        predicted = orientations_from_sections(measured, sections, keep, labels)
        angle = cr.misorientation_angle(predicted[hidden], q[hidden])
        faces = mx.interface_face_scores(labels, reference, use, ~visible)
        components = connected_components(labels, connectivity=1, background=0)
        anchored = np.isin(components, np.unique(components[visible & (labels > 0)]))
        metrics[name] = {"angle_deg": float(angle.mean()), "strict_f1": faces["exact_f1_micro"],
                         "visible_component_coverage": float(anchored[hidden].mean()),
                         "face_projection_changes": int(np.count_nonzero((labels != proposals[0]) & hidden))}
    return int(hidden.sum()), metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--specimen", choices=PRIMARY, required=True)
    args = parser.parse_args()
    source = score_path(args.specimen)
    report = json.loads(source.read_text(encoding="utf-8"))
    keep = verify_code()
    result = {"specimen": args.specimen, "source_sha256": sha256(source), "windows": []}
    for origin, arrays in islice(cases(args.specimen, report), 2):
        count, metrics = evaluate(*arrays, keep)
        result["windows"].append({"origin_zyx": origin, "hidden_voxels": count, "metrics": metrics})
        print(args.specimen, origin, {k: (round(x["angle_deg"], 5), round(x["strict_f1"], 5))
                                     for k, x in metrics.items()}, flush=True)
    dest = ROOT / f"face_projection_{args.specimen}.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
