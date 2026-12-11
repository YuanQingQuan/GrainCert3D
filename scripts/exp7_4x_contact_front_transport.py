"""Replay a measured, pair-specific grain-boundary transport on archived 4× windows."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from exp4_section_flow import sampled_c2
from exp5_three_plane_connected_relaxation import moves
from exp7_4x_connected_boundary_transfer_external import (
    OUT as ARCHIVED, ZIRCALOY_SURVEY, source_cases, write,
)
from exp7_4x_local_contact_transfer import OUT as LOCAL_CONTACT
from exp7_frozen_4x_grain_geometry import components, contact_pairs, cr, mx, reconstruct, score_geometry, shapes
from section_flow import orientations_from_sections

OUT = Path('results/exp4/contact_front_transport_4x.json')
FREEZE = Path('_audit/contact_front_transport_4x.json')
RADIUS = 2.0
OFFSETS = np.indices((5, 5)).reshape(2, -1).T - 2


def oriented_contacts(section):
    """Index measured face midpoints by axis and the ordered grain IDs."""
    contacts = {}
    for axis in range(2):
        left = np.take(section, np.arange(section.shape[axis] - 1), axis=axis)
        right = np.take(section, np.arange(1, section.shape[axis]), axis=axis)
        use = (left > 0) & (right > 0) & (left != right)
        if not use.any():
            continue
        points = np.argwhere(use).astype(float)
        points[:, axis] += 0.5
        pair = np.column_stack((left[use], right[use]))
        order = np.lexsort((pair[:, 1], pair[:, 0]))
        keys, start = np.unique(pair[order], axis=0, return_index=True)
        for (a, b), lo, hi in zip(keys, start, np.r_[start[1:], len(order)]):
            contacts[axis, a, b] = points[order[lo:hi]]
    return contacts


def correspondences(first, last, gap):
    """Pair reciprocal nearest contacts, bounded by the plane gap in lattice units."""
    rows = []
    for key in sorted(first.keys() & last.keys()):
        a, b = first[key], last[key]
        distance, nearest_b = cKDTree(b).query(a)
        _, nearest_a = cKDTree(a).query(b)
        matched = (distance <= gap) & (nearest_a[nearest_b] == np.arange(len(a)))
        if matched.any():
            rows.append((key, a[matched], b[nearest_b[matched]]))
    return rows


def face_votes(plane, fronts):
    """Use the closest compatible face, retaining the base label on conflicting ties."""
    addresses, distances, targets = [], [], []
    for (axis, a, b), centers in fronts:
        sites = np.rint(centers).astype(int)[:, None] + OFFSETS
        delta = sites - centers[:, None]
        distance = np.sum(delta ** 2, axis=-1)
        valid = (distance <= RADIUS ** 2) & (sites >= 0).all(axis=-1) & (sites < plane.shape).all(axis=-1)
        nearest = tuple(sites[valid].T)
        prior = plane[nearest]
        compatible = (prior == a) | (prior == b)
        signed = delta[..., axis][valid][compatible]
        targets.append(np.where(signed < 0, a, np.where(signed > 0, b, prior[compatible])))
        distances.append(distance[valid][compatible])
        addresses.append(np.ravel_multi_index(nearest, plane.shape)[compatible])

    proposal, priority = plane.copy(), np.zeros(plane.shape)
    if not addresses:
        return proposal, priority
    site, distance, target = (np.concatenate(rows) for rows in (addresses, distances, targets))
    order = np.lexsort((target, distance, site))
    site, distance, target = site[order], distance[order], target[order]
    chosen, start = np.unique(site, return_index=True)
    distance_margin, destination = distance[start], target[start]
    group = np.repeat(np.arange(len(chosen)), np.diff(np.r_[start, len(site)]))
    conflict = (np.abs(distance - distance_margin[group]) <= 1e-12) & (target != destination[group])
    ambiguous = np.bincount(group[conflict], minlength=len(chosen)) > 0
    proposal.ravel()[chosen[~ambiguous]] = destination[~ambiguous]
    priority.ravel()[chosen[~ambiguous]] = RADIUS ** 2 - distance_margin[~ambiguous]
    return proposal, priority


def predict(base, keep):
    planes = [oriented_contacts(base[z]) for z in keep]
    proposals = {name: base.copy() for name in ('transport', 'stationary')}
    priorities = {name: np.zeros(base.shape) for name in proposals}
    links = moving_links = 0
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        matched = correspondences(planes[i], planes[i + 1], gap)
        links += sum(len(first) for _, first, _ in matched)
        moving_links += sum(np.count_nonzero(np.any(first != last, axis=1)) for _, first, last in matched)
        for z in range(lo + 1, hi):
            t = (z - lo) / gap
            transported = [(key, (1 - t) * first + t * last) for key, first, last in matched]
            stationary = [(key, first if t <= 0.5 else last) for key, first, last in matched]
            for name, fronts in [('transport', transported), ('stationary', stationary)]:
                proposals[name][z], priorities[name][z] = face_votes(base[z], fronts)

    candidates, accepted = {}, {}
    for name in proposals:
        candidates[name], rank, done = moves(base, proposals[name], priorities[name], 1)
        accepted[name] = rank[done]
    count = min(map(len, accepted.values()))
    for name in proposals:
        subset = accepted[name][:count]
        matched = base.copy()
        matched.ravel()[subset] = candidates[name].ravel()[subset]
        candidates[f'{name}_matched'] = matched
    audit = dict(matched_faces=links, moving_faces=int(moving_links),
                 proposed={name: int(np.count_nonzero(labels != base)) for name, labels in proposals.items()})
    return candidates, audit


def score(arrays, keep, prior, earlier):
    q, valid, truth = arrays
    measured = q[keep].copy()
    measured[~valid[keep]] = (1, 0, 0, 0)
    arms = reconstruct(measured, valid[keep], keep, valid.shape)
    base_q, base, _ = arms['bounded_flow']
    guide = arms['linked_centroid'][1]
    np.testing.assert_array_equal(base[keep], guide[keep])
    candidates, audit = predict(base, keep)
    hidden = np.ones(valid.shape, dtype=bool)
    hidden[keep] = False
    common = valid & (truth > 0)
    for _, labels, _ in arms.values():
        common &= labels > 0
    use = common & hidden
    assert use.sum() == prior['audit']['hidden']
    reference = components(np.where(common, truth, 0), connectivity=1)
    edges = contact_pairs(reference, hidden)
    sizes = shapes(reference, hidden, (1., 1., 1.))
    ref_c2 = sampled_c2(truth, common, hidden)
    scores = earlier['metrics'].copy()
    assert scores['bounded_flow']['face_f1'] == mx.interface_face_scores(base, truth, common, hidden)['exact_f1_micro']
    base_components = components(base, connectivity=1).max()
    base_angle = cr.misorientation_angle(base_q[use], q[use])
    audit['edits_on_common'] = {}
    audit['novel_vs_guide_on_common'] = {}
    for name, labels in candidates.items():
        changed = labels != base
        assert not changed[keep].any() and np.array_equal(labels > 0, base > 0)
        # The local connectivity check allows joining existing components of the destination grain.
        assert components(labels, connectivity=1).max() <= base_components
        audit['edits_on_common'][name] = int(np.count_nonzero(changed & use))
        audit['novel_vs_guide_on_common'][name] = int(np.count_nonzero(changed & use & (labels != guide)))
        field = orientations_from_sections(measured, base[keep], keep, np.where(changed, labels, 0))
        field[~changed] = base_q[~changed]
        np.testing.assert_array_equal(field[keep], measured)
        updated = changed & use
        angle = base_angle.copy()
        angle[changed[use]] = cr.misorientation_angle(field[updated], q[updated])
        diff = sampled_c2(labels, common, hidden) - ref_c2
        scores[name] = dict(face_f1=mx.interface_face_scores(labels, truth, common, hidden)['exact_f1_micro'],
                            hidden_deg=float(angle.mean()), p90_deg=float(np.percentile(angle, 90)),
                            c2_rmse_zyx=np.sqrt(np.mean(diff ** 2, axis=1)).tolist(), moves=int(changed.sum()),
                            **score_geometry(labels, reference, common, hidden, (1., 1., 1.), edges, sizes))
    return scores, audit


def run_one(item):
    row, earlier, arrays, keep = item
    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays] == row['sha256'] == earlier['sha256']
    with threadpool_limits(limits=2):
        scores, audit = score(arrays, keep, row, earlier)
    return dict(specimen=row['specimen'], origin_zyx=row['origin_zyx'], sha256=row['sha256'], metrics=scores, audit=audit)


def main():
    catalog = json.loads(ARCHIVED.read_text(encoding='utf-8'))
    previous = json.loads(LOCAL_CONTACT.read_text(encoding='utf-8'))
    assert catalog['complete'] and previous['complete'] and len(catalog['rows']) == len(previous['rows']) == 25
    deps = (Path(__file__), ARCHIVED, LOCAL_CONTACT, ZIRCALOY_SURVEY,
            Path('scripts/exp5_three_plane_connected_relaxation.py'),
            Path('scripts/exp4_linked_sections.py'), Path('src/section_flow.py'))
    protocol = dict(
        primary=catalog['primary'], auxiliary=catalog['auxiliary'], lattice_radius=RADIUS,
        matching='same oriented pair, reciprocal nearest, distance at most plane gap',
        stationary='same correspondences, hold nearest endpoint',
        matched='connectivity-accepted prefix at minimum edit count of two variants',
        metrics=['face_f1', 'instance_f1', 'contact_f1', 'hidden_deg', 'mean_c2_rmse_zyx'],
        dependencies={str(path.name): hashlib.sha256(path.read_bytes()).hexdigest() for path in deps},
    )
    if FREEZE.exists():
        assert protocol == json.loads(FREEZE.read_text(encoding='utf-8'))
    else:
        write(FREEZE, protocol)

    old_rows = {(r['specimen'], tuple(r['origin_zyx'])): r for r in previous['rows']}
    work = []
    order = ['Zircaloy4Nb_beta', *(n for n in catalog['primary'] if n != 'Zircaloy4Nb_beta'), *catalog['auxiliary']]
    for specimen in order:
        old = [r for r in catalog['rows'] if r['specimen'] == specimen]
        data = json.loads((Path('results/exp4') / old[0]['archive']).read_text(encoding='utf-8'))
        keep = json.loads(ZIRCALOY_SURVEY.read_text(encoding='utf-8'))['keep'] if specimen == 'Zircaloy4Nb_beta' else data['keep']
        for (origin, arrays), row in zip(source_cases(specimen, data), old, strict=True):
            assert list(origin) == row['origin_zyx']
            work.append((row, old_rows[specimen, tuple(origin)], arrays, np.asarray(keep)))

    payload = dict(complete=False, freeze_sha256=hashlib.sha256(FREEZE.read_bytes()).hexdigest(),
                   primary=catalog['primary'], auxiliary=catalog['auxiliary'], rows=[])
    rows = {}
    if OUT.exists():
        partial = json.loads(OUT.read_text(encoding='utf-8'))
        assert partial['freeze_sha256'] == payload['freeze_sha256']
        index = {(r['specimen'], tuple(r['origin_zyx'])): i for i, (r, *_) in enumerate(work)}
        for row in partial['rows']:
            i = index[row['specimen'], tuple(row['origin_zyx'])]
            assert i not in rows and row['sha256'] == work[i][0]['sha256']
            rows[i] = row
    with ProcessPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(run_one, item): i for i, item in enumerate(work) if i not in rows}
        for future in as_completed(futures):
            row = rows[futures[future]] = future.result()
            payload['rows'] = [rows[i] for i in sorted(rows)]
            write(OUT, payload)
            print(len(rows), row['specimen'], row['origin_zyx'], row['audit'], flush=True)
    assert len(rows) == 25
    payload['rows'] = [rows[i] for i in range(len(work))]
    payload['complete'] = True
    write(OUT, payload)


if __name__ == '__main__':
    main()
