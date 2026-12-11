"""Constrain exact per-lag axial drift during three-plane partition repair."""
from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_disagreement_probes import experiment
from exp5_three_plane_exact_directional_budgets import PairBudget, added_counts, band_counts
from exp5_three_plane_observed_split_merge import merge

OUT = Path('results/exp5/three_plane_lag_residual_merge.json')
LAG_BINS = tuple((axis,(lag,)) for axis in range(3) for lag in range(13,25))


class ResidualBudget(PairBudget):
    def __init__(self, graph, initial, totals):
        super().__init__(graph,initial)
        self.totals = totals
        self.axis_limit = self.loss(self.used)

    def loss(self, total):
        residual = (total-self.limit) / self.totals
        return np.mean(residual.reshape(3,-1)**2,axis=1)

    def allows(self, total):
        axis_loss = self.loss(total)
        return np.all(axis_loss <= self.axis_limit) and axis_loss.sum() <= self.loss(self.used).sum()


def augment(pred, cuts, cut_variants, sections, seen, positions, prediction_hidden):
    candidates, audit = {}, {}
    for fraction, cut in ((.01,cut_variants[.01]),(.05,cuts)):
        base,split,order,denied,plans,_ = build_partition_family(pred,cut,sections,seen,positions,prediction_hidden)
        graph, initial, totals = band_counts(base,split,prediction_hidden,LAG_BINS)
        assert np.all(totals > 0)
        maximum = min(map(len,plans.values()))
        proposals = order['axial_to_diagonal_cost']
        for dose in (.25,.75):
            budget = ResidualBudget(graph,initial,totals)
            tag = f'{fraction:g}/{dose:g}'
            attempt = round(dose*maximum)
            candidates[f'constrained_{tag}'], picked = merge(split,base,proposals,denied,attempt,accept=budget)
            candidates[f'matched_{tag}'], control = merge(split,base,proposals,denied,len(picked))
            observed = added_counts(split,candidates[f'constrained_{tag}'],prediction_hidden,LAG_BINS)
            assert len(control)==len(picked) and np.array_equal(observed,budget.used)
            audit[tag] = dict(accepted=len(picked),rejected=budget.rejected,attempted_limit=attempt,
                              split_axis_loss=budget.axis_limit.tolist(),
                              constrained_axis_loss=budget.loss(budget.used).tolist(),
                              matched_axis_loss=budget.loss(added_counts(
                                  split,candidates[f'matched_{tag}'],prediction_hidden,LAG_BINS)).tolist())
    return candidates, audit


if __name__ == '__main__':
    run(output=OUT,builder=partial(experiment,augment=augment))
