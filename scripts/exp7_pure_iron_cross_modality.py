"""Register paired pure-iron measurements on a calibration slab before replay."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import itertools
import json
from pathlib import Path
import zlib

import h5py
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from exp4_external import sha256
from exp4_observed import cr, load_reference
from exp7_pure_iron_dct import get_member, UNCOMPRESSED_SIZE, CRC32, SHA, convert_orientation


OUTPUT = Path("results/exp4/pure_iron_cross_modality_registration.json")
CALIBRATION_STOP = 40
MIN_GRAIN_VOXELS = 150
ANGLE_CAP = 3.0
SEED_RADIUS = 8.0
CUBE_ROTATIONS = cr.CUBIC_SYM_MATRICES.astype(int)
GEOMETRY_STEP = 4


def features(labels, valid, q_source, *, interior_only=False):
    """Return grain centroids and symmetry-aware orientation samples."""
    label = np.where(valid, labels, 0)
    ids = np.unique(label[label > 0])
    count = np.bincount(label.ravel())
    ids = ids[count[ids] >= MIN_GRAIN_VOXELS]
    if interior_only:
        margins = np.unique(np.concatenate([np.take(label, 0, a).ravel() for a in range(3)]
                                           + [np.take(label, -1, a).ravel() for a in range(3)]))
        ids = np.setdiff1d(ids, margins)
    centers = np.asarray(ndi.center_of_mass(valid, label, ids))
    output = []
    # Sort positive points once, then sample deterministically within each grain.
    positive = np.flatnonzero(label.ravel())
    order = np.argsort(label.ravel()[positive], kind="stable")
    planar = positive[order]
    bounds = np.r_[0, np.cumsum(count[1:])]
    for grain in ids:
        subset = planar[bounds[grain - 1]:bounds[grain]]
        chosen = subset[np.linspace(0, len(subset) - 1, min(len(subset), 80), dtype=int)]
        output.append(cr.symmetric_mean(q_source(chosen), iters=4))
    return ids, centers, np.asarray(output)


def dct_measurement(h5):
    fields = h5["DataContainers/PureIron/CellData"]
    # Subsample only the landmark extraction; voxel-level validation uses the original lattice.
    grid = (slice(None, None, 2),) * 3
    label = fields["GrainID"][grid]
    valid = (label > 0) & (fields["Phases"][grid] == 1) & (fields["Mask"][grid] > 0)
    read = fields["Quats"][grid]
    nonzero = np.flatnonzero(valid.ravel())[::503]
    angle = fields["EulerAngles"][grid].reshape(-1, 3)
    signs, agreement = convert_orientation(angle[nonzero], read.reshape(-1, 4)[nonzero])
    quats = read[..., [3, 0, 1, 2]] * signs.astype(np.float32)
    ids, coords, orientations = features(label, valid, lambda i: quats.reshape(-1, 4)[i])
    return fields, (ids, coords * 2, orientations), signs, agreement


def seed_candidates(reference_q, moving_q):
    lifted = cr.quat_mul(reference_q[:, None, :], cr.CUBIC_SYM_QUATS).reshape(-1, 4)
    count = len(lifted)
    tree = cKDTree(np.concatenate([lifted, -lifted]))
    threshold = 2 * np.sin(np.deg2rad(ANGLE_CAP) / 4)
    for matrix in CUBE_ROTATIONS:
        rot_q = cr.matrix_to_quat(matrix)
        oriented = cr.quat_mul(rot_q, moving_q)
        neighbors = tree.query_ball_point(oriented, threshold)
        left, right = [], []
        for i, matches in enumerate(neighbors):
            hits = sorted({(j % count) // len(cr.CUBIC_SYM_QUATS) for j in matches})
            left.extend([i] * len(hits))
            right.extend(hits)
        yield matrix, np.asarray(left, dtype=int), np.asarray(right, dtype=int)


def continuous_frames(reference_q, moving_q):
    """Propose sample frames from one orientation correspondence and rank by the rest."""
    symmetry = cr.CUBIC_SYM_QUATS
    lifted = cr.quat_mul(reference_q[:, None, :], symmetry).reshape(-1, 4)
    tree = cKDTree(np.concatenate([lifted, -lifted]))
    threshold = 2 * np.sin(np.deg2rad(ANGLE_CAP) / 4)
    frames = cr.quat_mul(lifted[:, None, :], cr.quat_conj(moving_q[None, :, :])).reshape(-1, 4)
    candidates = []
    for start in range(0, len(frames), 1024):
        trial = frames[start:start + 1024]
        judged = cr.quat_mul(trial[:, None, :], moving_q[None, :, :])
        distances, _ = tree.query(judged, distance_upper_bound=threshold)
        hits = np.isfinite(distances).sum(axis=1)
        loss = np.where(np.isfinite(distances), distances, threshold).sum(axis=1)
        best = np.lexsort((loss, -hits))[:12]
        candidates.extend((int(hits[i]), float(loss[i]), trial[i]) for i in best)
    picked = []
    from scipy.spatial.transform import Rotation
    for hits, _, frame in sorted(candidates, key=lambda row: (-row[0], row[1])):
        if hits < 4:
            break
        if any(abs(frame @ prior) > np.cos(np.deg2rad(.8) / 2) for prior in picked):
            continue
        picked.append(frame)
        sample_frame = Rotation.from_quat(frame[[1, 2, 3, 0]]).as_matrix()
        orientations = cr.quat_mul(frame, moving_q)
        neighborhoods = tree.query_ball_point(orientations, threshold)
        pairs = [(i, j) for i, neighbors in enumerate(neighborhoods)
                 for j in sorted({(k % len(lifted)) // len(symmetry) for k in neighbors})]
        left, right = np.asarray(pairs, dtype=int).T
        yield sample_frame, left, right
        if len(picked) >= 64:
            break


def strongest_seeds(reference, moving, *, continuous=False):
    _, refs, q_ref = reference
    _, movs, q_mov = moving
    candidates = []
    candidates_by_frame = continuous_frames(q_ref, q_mov) if continuous else seed_candidates(q_ref, q_mov)
    for frame, left, right in candidates_by_frame:
        if len(left) < 3:
            continue
        physical = frame[::-1, ::-1]
        geometries = itertools.chain(CUBE_ROTATIONS, -CUBE_ROTATIONS, (physical, physical.T, -physical, -physical.T))
        for rot in geometries:
            proposals = refs[right] - movs[left] @ rot.T
            tree = cKDTree(proposals)
            density = tree.query_ball_point(proposals, SEED_RADIUS, return_length=True)
            for top in np.argsort(-density, kind="stable")[:2]:
                accepted = tree.query_ball_point(proposals[top], SEED_RADIUS)
                unique = len(set(left[accepted]))
                if unique < 3:
                    continue
                center = np.median(proposals[accepted], axis=0)
                residual = np.linalg.norm(proposals[accepted] - center, axis=1)
                candidates.append((unique, len(set(right[accepted])), -float(np.median(residual)),
                                   rot, frame, center, left[accepted], right[accepted]))
    return sorted(candidates, key=lambda row: row[:3], reverse=True)


def boundary_signal(labels, valid):
    active = valid & (labels > 0)
    signal = np.zeros(labels.shape, np.float32)
    for a in range(3):
        p, m, s = (np.moveaxis(v, a, 0) for v in (labels, active, signal))
        edge = m[1:] & m[:-1] & (p[1:] != p[:-1])
        s[1:] += edge
        s[:-1] += edge
    return ndi.gaussian_filter(signal, .65), active


def correlation_seeds(target, target_mask, observed, observed_mask, *, source_depth=None):
    """Coarse axial alignment from boundary geometry, with no held-out EBSD layers."""
    center = (np.asarray(observed.shape) - 1) / 2
    candidates = []
    flip = (slice(None, None, -1),) * 3
    active_z = np.flatnonzero(target_mask.any(axis=(1, 2))) * GEOMETRY_STEP

    def correlate(first, second):
        return fftconvolve(first, second[flip], mode="valid")

    for reverse, mirror, degrees in itertools.product((-1, 1), (-1, 1), range(0, 360, 10)):
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[reverse, 0., 0.], [0., c, -mirror*s], [0., s, mirror*c]])
        inverse = rotation.T
        offset = center - inverse @ center
        trace = ndi.affine_transform(observed, inverse, offset, order=1)
        mask = ndi.affine_transform(observed_mask.astype(np.float32), inverse, offset, order=0)
        count = mask.sum()
        centered = (trace - (trace * mask).sum() / count) * mask
        target_sum = correlate(target, mask)
        energy = correlate(target**2, mask) - target_sum**2 / count
        eligible = (correlate(target_mask, mask) > .75 * count) & (energy > 0)
        if source_depth is not None:
            # Restrict to the published end-section geometry. Only DCT support
            # and source raster dimensions enter this constraint.
            shift = (np.arange(eligible.shape[0]) + center[0] * (1 - reverse)) * GEOMETRY_STEP
            far = shift + reverse * (source_depth - 1)
            low, high = np.minimum(shift, far), np.maximum(shift, far)
            in_support = (low >= active_z[0]) & (high <= active_z[-1] + GEOMETRY_STEP - 1)
            near_end = (low - active_z[0] <= 24) | (active_z[-1] - high <= 24)
            eligible &= (in_support & near_end)[:, None, None]
        score = np.full_like(energy, -np.inf)
        dot = correlate(target, centered)
        score[eligible] = dot[eligible] / np.sqrt(energy[eligible] * np.sum(centered**2))
        flat = int(score.argmax())
        if np.isfinite(score.flat[flat]):
            start = np.array(np.unravel_index(flat, score.shape))
            translation = (center + start - rotation @ center) * GEOMETRY_STEP
            candidates.append((float(score.flat[flat]), rotation, translation))
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def paired_frame(q_ebsd, q_dct):
    """Fit a common orientation frame to already spatially paired calibration points."""
    sample = np.linspace(0, len(q_ebsd) - 1, min(96, len(q_ebsd)), dtype=int)
    variants = cr.quat_mul(q_dct[:, None, :], cr.CUBIC_SYM_QUATS)
    frames = cr.quat_mul(variants[sample], cr.quat_conj(q_ebsd[sample, None, :])).reshape(-1, 4)
    cutoff = np.cos(np.deg2rad(5 / 2))
    score = []
    for start in range(0, len(frames), 96):
        oriented = cr.quat_mul(frames[start:start+96, None, :], q_ebsd[None, :, :])
        dot = np.max(np.abs(np.einsum("avi,vki->avk", oriented, variants)), axis=-1)
        score.extend((dot >= cutoff).mean(axis=1))
    winner = int(np.argmax(score))
    return frames[winner], float(score[winner])


def volume_sample(q, mask, intervals, seed):
    points = np.argwhere(mask[intervals])
    points[:, 0] += intervals.start
    rng = np.random.default_rng(seed)
    if len(points) > 320:
        points = points[rng.choice(len(points), 320, replace=False)]
    return points, q[tuple(points.T)]


def target_pairs(coords, quats, labels, orientation_by_id, rotation, translation):
    at = np.rint(coords @ rotation.T + translation).astype(int)
    inside = np.all((at >= 0) & (at < labels.shape), axis=1)
    ids = np.zeros(len(at), dtype=np.int32)
    ids[inside] = labels[tuple(at[inside].T)]
    # Ignore small grains omitted from the DCT landmark dictionary.
    keep = (ids > 0) & (np.abs(orientation_by_id[ids]).sum(axis=1) > 0)
    return quats[keep], orientation_by_id[ids[keep]], int(keep.sum())


def geometry_control(q, mask, label, fields, reference, *, restrict_to_end=False):
    coarse_grid = (slice(None, None, GEOMETRY_STEP),) * 3
    dct_label = fields["GrainID"][:]
    target = boundary_signal(dct_label[coarse_grid], dct_label[coarse_grid] > 0)
    region = (slice(0, CALIBRATION_STOP, GEOMETRY_STEP), *coarse_grid[1:])
    observed = boundary_signal(label[region], mask[region])
    seeds = correlation_seeds(*target, *observed, source_depth=len(q) if restrict_to_end else None)
    calibration = slice(0, CALIBRATION_STOP)
    holdout = slice(CALIBRATION_STOP, len(q))
    calib_coords, calib_q = volume_sample(q, mask, calibration, 4083)
    blind_coords, blind_q = volume_sample(q, mask, holdout, 5738)
    ids, _, orientations = reference
    orientation_by_id = np.zeros((int(dct_label.max())+1, 4))
    orientation_by_id[ids] = orientations
    fitted = []
    for geometry, spatial, shift in seeds[:8]:
        e, d, size = target_pairs(calib_coords, calib_q, dct_label, orientation_by_id, spatial, shift)
        if size < len(calib_q) / 2:
            continue
        frame, fraction = paired_frame(e, d)
        fitted.append((fraction, geometry, spatial, shift, frame))
    if not fitted:
        return {"coarse_geometry_candidates": len(seeds), "scored_candidates": 0}
    fraction, geometry, spatial, shift, frame = max(fitted, key=lambda x: x[:2])
    e, d, size = target_pairs(blind_coords, blind_q, dct_label, orientation_by_id, spatial, shift)
    angle = cr.misorientation_angle(cr.quat_mul(frame, e), d)
    return {"coarse_geometry_candidates": len(seeds), "scored_candidates": len(fitted),
            "calibration_correlation": geometry, "calibration_within_5deg": fraction,
            "chosen_spatial_zyx": spatial.tolist(), "chosen_translation_zyx": shift.tolist(),
            "chosen_orientation_rotation_wxyz": frame.tolist(), "holdout_attempted": len(blind_q),
            "holdout_paired": size, "holdout_median_deg": float(np.median(angle)) if size else None,
            "holdout_within_5deg": float(np.mean(angle <= 5)) if size else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse-ebsd", action="store_true",
                        help="Check calibration and holdout in the reverse acquisition order")
    args = parser.parse_args()
    path = OUTPUT.with_name(OUTPUT.stem + "_reverse.json") if args.reverse_ebsd else OUTPUT
    q, mask, labels = load_reference("PureIron")
    if args.reverse_ebsd:
        q, mask, labels = q[::-1], mask[::-1], labels[::-1]
    data = zlib.decompress(get_member(), -15)
    if len(data) != UNCOMPRESSED_SIZE or zlib.crc32(data) != CRC32:
        raise ValueError("Unexpected pure-iron LabDCT reconstruction")
    calib = (slice(0, CALIBRATION_STOP), slice(None), slice(None))
    q_calib = np.ascontiguousarray(q[calib])
    moving = features(labels[calib], mask[calib], lambda i: q_calib.reshape(-1, 4)[i],
                      interior_only=True)
    with h5py.File(io.BytesIO(data), "r") as h5:
        fields, reference, signs, orientation_check = dct_measurement(h5)
        cubic = strongest_seeds(reference, moving)
        continuous = strongest_seeds(reference, moving, continuous=True)
        seeds = sorted(cubic + continuous, key=lambda row: row[:3], reverse=True)
        print("DCT, EBSD orientation anchors", len(reference[0]), len(moving[0]), flush=True)
        groups = Counter((s[0], s[1]) for s in seeds)
        out = {"ebsd_source_sha256": sha256(Path("data/raw/datasetA/PureIron.h5ebsd")),
               "dct_compressed_sha256": SHA, "calibration_z_stop": CALIBRATION_STOP,
               "reversed_ebsd_acquisition_order": args.reverse_ebsd,
               "orientation_cap_deg": ANGLE_CAP, "seed_radius_voxels": SEED_RADIUS,
               "dct_euler_check_min_abs_dot": orientation_check, "dct_quaternion_signs": signs.tolist(),
               "ebsd_landmarks": len(moving[0]), "dct_landmarks": len(reference[0]), "groups": [],
               "cubic_frame_max_unique": cubic[0][0] if cubic else 0,
               "continuous_frame_max_unique": continuous[0][0] if continuous else 0,
               "top_seeds": []}
        out["groups"] = [{"unique_ebsd": k[0], "unique_dct": k[1], "candidates": v} for k, v in sorted(groups.items())]
        for n, m, e, spatial, frame, t, left, right in seeds[:12]:
            entry = {"ebsd": n, "dct": m, "median_residual_voxels": -e,
                     "spatial_zyx": spatial.tolist(), "sample_frame_xyz": frame.tolist(), "translation_zyx": t.tolist(),
                     "ebsd_ids": moving[0][left].tolist(), "dct_ids": reference[0][right].tolist()}
            out["top_seeds"].append(entry)
            print(entry, flush=True)
        out["geometry_seeded_holdout"] = geometry_control(q, mask, labels, fields, reference)
        out["end_restricted_geometry_holdout"] = geometry_control(q, mask, labels, fields, reference,
                                                                  restrict_to_end=True)
        print(out["geometry_seeded_holdout"], flush=True)
        print(out["end_restricted_geometry_holdout"], flush=True)
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + chr(10), encoding="utf-8")


if __name__ == "__main__":
    main()
