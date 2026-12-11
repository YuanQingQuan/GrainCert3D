"""Test registered grain-identity evidence with equal acquisition and projection support."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from threadpoolctl import threadpool_limits

from exp5_bounded_sections import section_tracks
from exp5_chord_exchange import long_range_scores
from exp5_section_reach import off_axis_errors
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_field_of_view_transfer import load
from exp5_three_plane_grid_grain_coverage import OUT as REFERENCE
from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import OUT as PROTOCOL, REGIMES, cr, masks, perturb
from exp8_linked_resources import strict_faces
from grains import segment_grains

OUT = Path('results/exp5/three_plane_identity_consensus.json')
GATED_OUT = Path('results/exp5/three_plane_identity_consensus_gated.json')


def projections(sections, seen, tracks, positions):
    shape = (sections[1].shape[0], *sections[0].shape[:2])
    plane_q, plane_id, distance = [], [], []
    for axis, (section, mask, track, pos) in enumerate(zip(sections, seen, tracks, positions)):
        lateral, indices = distance_transform_edt(~mask, return_indices=True)
        mapped = tuple(indices)
        normal = np.square(np.arange(shape[axis], dtype=np.float32) - pos)
        normal = normal.reshape(tuple(shape[axis] if i == axis else 1 for i in range(3)))
        distance.append((normal + np.expand_dims(np.square(lateral).astype(np.float32), axis)))
        plane_q.append(np.broadcast_to(np.expand_dims(section[mapped], axis), (*shape, 4)))
        plane_id.append(np.broadcast_to(np.expand_dims(track[mapped], axis), shape))
    return plane_q, plane_id, np.stack(distance)


def evaluate(q, valid, truth, sections, seen, positions, preserve_transport):
    base_q, base_labels, measured, _ = partition(q, sections, seen, positions)
    tracks, _ = section_tracks(sections, seen, positions)
    plane_q, plane_id, distance = projections(sections, seen, tracks, positions)
    nearest = distance.argmin(axis=0)
    weight = 1.0 / (1.0 + np.sqrt(distance))
    scores = {k: weight.copy() for k in ('orientation_agreement','identity_agreement')}
    pair_stats = []
    for a,b in ((0,1),(0,2),(1,2)):
        joined = (plane_id[a] == plane_id[b]) & (plane_id[a] > 0)
        similar = cr.misorientation_angle(plane_q[a], plane_q[b]) <= 5.
        pair_stats.append(dict(axes=[a,b], same_track=int(joined.sum()), similar_orientation=int(similar.sum())))
        for tag, match in (('identity_agreement', joined), ('orientation_agreement', similar)):
            scores[tag][a] += weight[b] * match
            scores[tag][b] += weight[a] * match
    candidates = {'transport': base_labels}
    changes = {}
    hidden = ~measured
    arms = scores if preserve_transport else {'distance_only': weight, **scores}
    for tag, score in arms.items():
        # Keep the nearer projection when the two votes are for the same identity.
        best = score.max(axis=0)
        winning_distance = np.where(score == best, distance, np.inf)
        winner = winning_distance.argmin(axis=0)
        override = (winner != nearest) & hidden
        changes[tag] = int(np.count_nonzero(override & valid))
        replaced = override if preserve_transport else hidden
        if not replaced.any():
            candidates[tag] = base_labels
            continue
        field = base_q.copy()
        for axis in range(3):
            take = (winner == axis) & replaced
            field[take] = plane_q[axis][take]
        candidates[tag], _ = segment_grains(field, np.ones(valid.shape, dtype=bool), threshold=5., min_voxels=16)
    common = valid & (truth > 0)
    for labels in candidates.values():
        common &= labels > 0
    assert np.count_nonzero(common & hidden)
    results = {}
    for tag, labels in candidates.items():
        results[tag] = dict(strict_face_f1=strict_faces(labels, truth, common, hidden),
                            axial_c2_rmse=long_range_scores(labels, truth, common, hidden),
                            off_axis_c2_rmse=off_axis_errors(labels, truth, common, hidden))
    return dict(scores=results, changed_nearest_hidden_voxels=changes, pair_support=pair_stats,
                hidden_scored_voxels=int(np.count_nonzero(common & hidden)))


def save(rows, complete, output):
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(complete=complete, rows=rows), indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(output)


def main():
    preserve_transport = '--preserve-transport' in sys.argv[1:]
    output = GATED_OUT if preserve_transport else OUT
    protocol, reference = [json.loads(p.read_text(encoding='utf-8')) for p in (PROTOCOL, REFERENCE)]
    assert protocol['complete'] and reference['complete']
    rows = []
    for plan, ref in zip(protocol['rows'], reference['rows'], strict=True):
        name = plan['specimen']
        assert name == ref['specimen']
        _, arrays = load(name)
        digest = [hashlib.sha256(x.tobytes()).hexdigest() for x in arrays]
        assert digest == ref['source_sha256']
        q, valid, truth = arrays
        planned = plan['planned']
        mask = masks(valid.shape, 'grid', planned)
        guarded = [guard(a, tuple(p for j,p in enumerate(planned) if j != i))[0] for i,a in enumerate(mask)]
        trial, = [t for t in plan['runs'] if t['placement'] == 'off_nominal' and t['profile']=='clean']
        pos = trial['actual']
        sections, seen = perturb(q, valid, REGIMES['clean'], guarded, pos, np.random.default_rng(trial['seed']))
        with threadpool_limits(limits=2):
            result = evaluate(q, valid, truth, sections, seen, pos, preserve_transport)
        rows.append(dict(specimen=name, actual=pos, sha256=digest, **result))
        save(rows, False, output)
        print(name, flush=True)
    assert len(rows)==5
    save(rows, True, output)


if __name__ == '__main__':
    main()
