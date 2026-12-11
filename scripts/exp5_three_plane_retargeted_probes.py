"""Retarget the same 32 virtual boundary reads to novel merge candidates."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_disagreement_probes import CONTROL, cover_pairs, probe_choices
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_lag_residual_merge import augment
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_split_merge_geometry_grid import partitions

OUT = Path('results/exp5/three_plane_retargeted_probes.json')
SEED = 60703


def distinct_predictions(votes, original_count):
    grouped = {}
    for i,row in enumerate(np.packbits(votes,axis=1)):
        grouped.setdefault(row.tobytes(), i)
    representatives = np.fromiter(grouped.values(),dtype=int)
    return votes[representatives], representatives < original_count


def design(votes, original_count, legacy):
    distinct, known = distinct_predictions(votes, original_count)
    permutation = np.random.default_rng(SEED).permutation(votes.shape[1])
    varies = np.any(distinct != distinct[0],axis=0)
    broad = cover_pairs(distinct,permutation[varies[permutation]],permutation[~varies[permutation]],len(legacy))
    cross = known[:,None] != known[None,:]
    cross_signal = varies.copy()
    if not np.any(cross):
        cross_signal[:] = False
    focused = cover_pairs(distinct,permutation[cross_signal[permutation]],
                          permutation[~cross_signal[permutation]],len(legacy),pair_mask=cross)
    return {'legacy':legacy,'all_distinct':broad,'cross_family':focused}, int((~known).sum())


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, volume_orientation,
               shifts=(), fixed_reference=None, score_family=False):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        args = (pred,cuts,cut_variants,sections,seen,positions,prediction_hidden)
        original = {k:p for k,p,_,_ in partitions(*args)}
        if prior is not None:
            assert metrics(original['base'],truth,common,hidden)==prior['scores']['base']
            assert metrics(original[CONTROL],truth,common,hidden)==fixed_reference
        names = ['base',CONTROL,*(k for k in original if k not in ('base',CONTROL))]
        left,right,legacy_votes,choices = probe_choices([original[k] for k in names],prediction_hidden,
                                                        np.random.default_rng(SEED))
        new,_ = augment(*args)
        candidates = original | new
        added_votes = np.array([p.ravel()[left]!=p.ravel()[right] for p in new.values()])
        votes = np.concatenate((legacy_votes,added_votes))
        layouts,novel = design(votes,len(names),choices['pair_coverage'])
        order = names + list(new)
        evaluation = common.copy()
        indexed = common.ravel()
        q = volume_orientation.reshape(-1,4)
        selected, diagnostics = {}, {}
        for label,take in layouts.items():
            a,b = left[take],right[take]
            evaluation.flat[np.concatenate((a,b))] = False
            use = indexed[a] & indexed[b]
            measured = cr.misorientation_angle(q[a[use]],q[b[use]]) >= 5.
            error = np.count_nonzero(votes[:,take[use]] != measured,axis=1)
            original_error = error[:len(names)]
            selected[label] = order[int(np.argmin(error))]
            selected[f'{label}_legacy_only'] = names[int(np.argmin(original_error))]
            diagnostics[label] = dict(attempted=len(take),read=int(use.sum()),
                                      unique_voxels=len(np.unique(np.concatenate((a,b)))),
                                      new_selected=selected[label] in new,
                                      best_error=int(np.min(error)),
                                      best_legacy_error=int(np.min(original_error)),
                                      ties=int(np.count_nonzero(error == np.min(error))))
        return dict(selected=selected,probes=diagnostics,novel_edge_predictions=novel,
                    scores={k:metrics(p,truth,evaluation,hidden) for k,p in candidates.items()},
                    scored_hidden=int((evaluation & hidden).sum()))
    return execute


if __name__ == '__main__':
    run(output=OUT,builder=experiment)
