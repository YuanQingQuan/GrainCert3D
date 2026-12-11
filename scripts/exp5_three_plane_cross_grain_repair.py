"""Repair the fixed partition with measured walls and measured cross-label contacts."""
from pathlib import Path
from functools import partial
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import main as replay_cohorts
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_hidden_boundary_ranking import endpoints
from exp5_three_plane_observed_multicut import forest, graph, measured_faces, measurement_agreement
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_pair_preserving_moves import CUTS

OUT = Path('results/exp5/three_plane_cross_grain_repair.json')
LOCAL_OUT = Path('results/exp5/three_plane_cross_grain_repair_local.json')


def bridges(fixed, positive):
    """Collect measured within-grain edges crossing label pairs in the fixed partition."""
    ids = np.arange(fixed.size, dtype=np.int32).reshape(fixed.shape)
    left, right = [], []
    for axis, seen in enumerate(positive):
        a, b = endpoints(3, axis)
        use = seen & (fixed[a] > 0) & (fixed[b] > 0) & (fixed[a] != fixed[b])
        left.append(ids[a][use])
        right.append(ids[b][use])
    a, b = np.concatenate(left), np.concatenate(right)
    parent = fixed.ravel()
    pair = np.sort(np.column_stack((parent[a], parent[b])), axis=1)
    _, inverse, count = np.unique(pair, axis=0, return_inverse=True, return_counts=True)
    return a, b, count[inverse.ravel()]


def candidate_fields(fixed, field, negative, positive, distance, *, localized=False):
    a, b, _, trace, walls = graph(fixed, field, negative, positive, distance)
    supported = fixed.ravel() > 0
    walls = walls[supported[walls].all(axis=1)]
    x, y, counts = bridges(fixed, positive)
    internal = np.argsort(trace, kind='stable')
    orders = {'global': internal}
    if localized:
        constrained = np.zeros(fixed.shape, dtype=bool)
        violated = walls[fixed.ravel()[walls[:, 0]] == fixed.ravel()[walls[:, 1]]]
        constrained.ravel()[violated.ravel()] = True
        distances = (distance_transform_edt(~constrained).ravel() if len(violated)
                     else np.full(fixed.size, np.inf))
        edge_distances = np.minimum(distances[a], distances[b])
        orders = {str(radius): np.lexsort((trace, edge_distances <= radius)) for radius in (2, 4)}
    fields, audits = {}, {}
    modes = {'split_only': (np.zeros(len(counts), dtype=bool), 'late'),
             'join_any': (counts >= 1, 'late'), 'join_repeated': (counts >= 2, 'late'),
             'join_repeated_early': (counts >= 2, 'early')}
    if localized:
        modes = {k: modes[k] for k in ('split_only', 'join_repeated')}
    for configuration, inner in orders.items():
        repaired, rows = assemble(fixed, a, b, x, y, counts, inner, walls, modes)
        suffix = f'_{configuration}' if localized else ''
        fields.update({name + suffix: field for name, field in repaired.items()})
        audits.update({name + suffix: row for name, row in rows.items()})
    return fields, audits


def assemble(fixed, a, b, x, y, counts, internal, walls, modes):
    fields, audits = {}, {}
    for name, (use, timing) in modes.items():
        bridge_order = np.argsort(-counts[use], kind='stable') + len(a)
        sequence = (internal, bridge_order) if timing == 'late' else (bridge_order, internal)
        labels, refused = forest(fixed.size, np.r_[a, x[use]], np.r_[b, y[use]], np.concatenate(sequence), walls)
        assert not np.any(labels[walls[:, 0]] == labels[walls[:, 1]])
        audits[name] = dict(eligible_bridges=int(use.sum()),
                            joined_bridge_faces=int(np.count_nonzero(labels[x[use]] == labels[y[use]])),
                            refused_edges=int(refused))
        fields[name] = np.where(fixed > 0, labels.reshape(fixed.shape) + 1, 0)
    return fields, audits


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, localized=False):
    def run(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        layout = np.broadcast_to(np.array((1, 0, 0, 0), dtype=sections[0].dtype), (*pred.shape, 4))
        field, check, _, _ = partition(layout, sections, seen, positions)
        np.testing.assert_array_equal(check, pred)
        base, split, order, denied, plans, _ = build_partition_family(pred, cuts, sections, seen, positions, prediction_hidden)
        budget = round(.75 * min(map(len, plans.values())))
        fixed, picked = merge(split, base, order['axial_to_diagonal_cost'], denied, budget)
        assert len(picked) == budget
        negative, positive, distance = measured_faces(fixed.shape, sections, seen, positions)
        candidates, audits = candidate_fields(fixed, field, negative, positive, distance, localized=localized)
        fields = {'base': base, 'fixed': fixed, **candidates}
        observed = {name: measurement_agreement(labels, positive, negative) for name, labels in fields.items()}
        scores = {name: metrics(labels, truth, common, hidden) for name, labels in fields.items()}
        assert scores['base'] == prior['scores']['base']
        assert all(observed[k]['negative_joined'] == 0 for k in candidates)
        return dict(scores=scores, measured=observed, bridge_audit=audits, scored_hidden=int(np.sum(common & hidden)))
    return run


if __name__ == '__main__':
    localized = '--localized' in sys.argv
    replay_cohorts(observation_experiment=partial(experiment, localized=localized),
                   output=LOCAL_OUT if localized else OUT, extra_cut_fractions=CUTS)
