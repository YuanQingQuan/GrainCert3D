"""Measure one-to-one boundary matches at fixed physical cross-instrument tolerances."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from exp5_three_plane_hidden_boundary_ranking import endpoints
from exp5_three_plane_pure_iron_bidirectional_consensus import main
from exp7_pure_iron_cross_score import SPACING

OUT = Path('results/exp5/three_plane_pure_iron_tolerant_consensus.json')
TOLERANCES = (0., 3.5, 7.)


def distances(faces):
    if not faces.any():
        return np.full(faces.shape, np.inf)
    return distance_transform_edt(~faces,sampling=SPACING)


def matched_once(target, predictions, radius):
    if radius==0:
        return int((target & predictions).sum())
    a,b = np.argwhere(target),np.argwhere(predictions)
    if not len(a) or not len(b):
        return 0
    tree = cKDTree(b*np.asarray(SPACING))
    neighbors = tree.query_ball_point(a*np.asarray(SPACING),radius)
    counts = np.fromiter(map(len,neighbors), dtype=int,count=len(a))
    indices = np.fromiter((j for row in neighbors for j in row),dtype=int,count=int(counts.sum()))
    graph = csr_matrix((np.ones(len(indices),dtype=np.uint8),indices,np.r_[0,np.cumsum(counts)]),shape=(len(a),len(b)))
    pairing = maximum_bipartite_matching(graph,perm_type='column')
    return int(np.count_nonzero(pairing >= 0))


def compare(parts, references, common, hidden, exact):
    scores = {anchor:{str(r):{name:dict(target=0,predicted=0,hits=0,excluded_predictions=0)
                             for name in parts} for r in TOLERANCES} for anchor in ('ebsd','original')}
    for direction in range(3):
        a,b = endpoints(3,direction)
        support = common[a] & common[b] & (hidden[a] | hidden[b])
        faces = {k:(v[a] != v[b]) & support for k,v in references.items()}
        distance = {k:distances(v) for k,v in faces.items()}
        nearest_surface = np.minimum.reduce(list(distance.values()))
        furthest_surface = np.maximum.reduce(list(distance.values()))
        predictions = {k:(v[a] != v[b]) & support for k,v in parts.items()}
        for anchor in scores:
            for radius in TOLERANCES:
                target = faces[anchor] & (furthest_surface <= radius)
                near_target = distances(target) <= radius
                negative = nearest_surface > radius
                for k,pred in predictions.items():
                    selected = pred & (near_target | negative)
                    row = scores[anchor][str(radius)][k]
                    row['target'] += int(target.sum())
                    row['predicted'] += int(selected.sum())
                    row['hits'] += matched_once(target,pred & near_target,radius)
                    row['excluded_predictions'] += int((pred & ~selected).sum())
    for by_radius in scores.values():
        for by_method in by_radius.values():
            for row in by_method.values():
                total = row['target'] + row['predicted']
                row['strict_equivalent_f1'] = 2*row['hits']/total if total else None
                assert row['hits'] <= min(row['target'],row['predicted'])
        for k,row in by_radius['0.0'].items():
            old = exact['all_transforms'][k]
            assert row['target'] == old['agreed_boundary'] and row['hits'] == old['hits']
            assert row['predicted'] == old['prediction'] and row['strict_equivalent_f1'] == old['strict_face_f1']
    return scores


if __name__ == '__main__':
    main(compare, OUT)
