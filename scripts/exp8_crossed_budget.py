"""Same-voxel-budget replay of axial and crossed section acquisitions."""
from __future__ import annotations

import argparse
import json

import numpy as np

from exp4_external import sha256
from exp4_observed import cr, mx, rc, track_sections
from exp4_section_flow import sampled_c2
from exp7_cap_selection import PRIMARY, ROOT, score_path
from exp7_endpoint_paths import cases
from advected import interpolate_tracks
from observed import track_orientations
from section_flow import average_compatible, orientations_from_sections


def evenly_spaced(length, count):
    keep = np.rint(np.linspace(0, length - 1, count)).astype(int)
    if len(np.unique(keep)) != count:
        raise ValueError("Requested more distinct planes than the normal axis supports")
    return keep


def build(q, valid, axis, keep):
    measured = np.moveaxis(q, axis, 0)[keep].copy()
    mask = np.moveaxis(valid, axis, 0)[keep]
    measured[~mask] = (1, 0, 0, 0)
    labels = track_sections(measured, mask)
    shape = (valid.shape[axis], *mask.shape[1:])
    lab, _ = interpolate_tracks(labels, keep, shape, transport=True, chords=False)
    prediction = orientations_from_sections(measured, labels, keep, lab)
    raw = np.zeros(shape, dtype=lab.dtype)
    raw[keep] = labels
    return tuple(np.moveaxis(a, 0, axis) for a in (prediction, lab, raw)), track_orientations(measured, labels)


def cross_id_map(first, second, first_truth, second_truth, first_mean, second_mean):
    common = (first_truth > 0) & (second_truth > 0)
    pairs, weights = np.unique(np.column_stack((first_truth[common], second_truth[common])),
                               return_counts=True, axis=0)
    eligible = cr.misorientation_angle(first_mean[pairs[:, 0]], second_mean[pairs[:, 1]]) <= 5
    a, b = {}, {}
    for i in np.argsort(-weights, kind="stable"):
        if eligible[i]:
            x, y = pairs[i]
            a.setdefault(x, y)
            b.setdefault(y, x)
    table = np.arange(int(second.max()) + 1) + int(first.max())
    table[0] = 0
    for x, y in a.items():
        if b[y] == x:
            table[y] = x
    return table


def crossed(q, valid, axis):
    z_keep = evenly_spaced(len(q), 12)
    other_keep = evenly_spaced(q.shape[axis], 6)
    (p, a, visible_z), ma = build(q, valid, 0, z_keep)
    (s, b, visible_other), mb = build(q, valid, axis, other_keep)
    b = cross_id_map(a, b, visible_z, visible_other, ma, mb)[b]
    grid = np.ogrid[tuple(slice(n) for n in valid.shape)]
    dz = np.min(abs(grid[0][..., None] - z_keep), axis=-1)
    db = np.min(abs(grid[axis][..., None] - other_keep), axis=-1)
    # Normalize by each family's average interplane spacing. Observations
    # are restored explicitly where only one projection is measured.
    normalized_z = dz / np.mean(np.diff(z_keep))
    normalized_b = db / np.mean(np.diff(other_keep))
    take_b = (b > 0) & ((a == 0) | (normalized_b < normalized_z))
    take_b[visible_other > 0] = True
    take_b[visible_z > 0] = False
    prediction = np.where(take_b[..., None], s, p)
    labels = np.where(take_b, b, a)
    measured_voxels = (visible_z > 0) | (visible_other > 0)
    agreement = (a > 0) & (a == b) & ~measured_voxels
    both_fit = cr.misorientation_angle(p[agreement], s[agreement]) <= 5.
    near = np.broadcast_to(normalized_z, a.shape)[agreement]
    far = np.broadcast_to(normalized_b, a.shape)[agreement]
    compatible = agreement.copy()
    compatible[agreement] = both_fit
    w = (near[both_fit] + .5) / (near[both_fit] + far[both_fit] + 1.)
    prediction[compatible] = average_compatible(p[compatible], s[compatible], w[:, None])
    exposed = np.broadcast_to((dz == 0) | (db == 0), valid.shape)
    np.testing.assert_array_equal(prediction[measured_voxels], q[measured_voxels])
    return prediction, labels, exposed


def evaluate(q, mask, ref):
    keep = rc.known_slices(len(q), 4)
    (a, lab, _), _ = build(q, mask, 0, keep)
    exposed = np.zeros(mask.shape, dtype=bool)
    exposed[keep] = True
    variants = {"axial": (a, lab, exposed), "cross_x": crossed(q, mask, 2), "cross_y": crossed(q, mask, 1)}
    common, hidden = mask & (ref > 0), np.ones_like(mask)
    for _, predicted, observed in variants.values():
        common &= predicted > 0
        hidden &= ~observed
    use = common & hidden
    target = sampled_c2(ref, common, hidden)
    output = {}
    for name, (q_pred, labels, observed) in variants.items():
        angle = cr.misorientation_angle(q_pred[use], q[use])
        faces = mx.interface_face_scores(labels, ref, common, hidden)
        c2 = sampled_c2(labels, common, hidden) - target
        output[name] = {"sampled_attempted_voxels": int(observed.sum()), "sampled_valid_voxels": int((observed & mask).sum()),
                        "hidden_deg": float(angle.mean()), "exact_face_f1": faces["exact_f1_micro"],
                        "hidden_c2_rmse_zyx": np.sqrt(np.mean(c2**2, axis=1)).tolist()}
    if any(item["sampled_attempted_voxels"] > output["axial"]["sampled_attempted_voxels"] for item in output.values()):
        raise ValueError("The crossed strategy exceeded the axial attempted-voxel budget")
    return {"shared_hidden_voxels": int(use.sum()), "metrics": output}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--specimen", choices=PRIMARY, required=True)
    specimen = cli.parse_args().specimen
    source = score_path(specimen)
    record = json.loads(source.read_text(encoding="utf-8"))
    origin, arrays = next(cases(specimen, record))
    result = {"specimen": specimen, "origin_zyx": origin, "source_sha256": sha256(source),
              **evaluate(*arrays)}
    output = ROOT.parent / "exp8" / f"crossed_budget_{specimen}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(specimen, result["metrics"], flush=True)


if __name__ == "__main__":
    main()
