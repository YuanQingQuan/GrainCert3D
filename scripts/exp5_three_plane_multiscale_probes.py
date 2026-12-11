"""At 64 attempted EBSD reads, compare many short and a few long line segments."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_disagreement_probes import CONTROL, probe_choices
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_lag_residual_merge import augment
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_retargeted_probes import SEED
from exp5_three_plane_split_merge_geometry_grid import partitions

OUT = Path('results/exp5/three_plane_multiscale_probes.json')
BUDGET = 64
LENGTHS = (2,4,16)
POOL_PER_AXIS = 2048


def paths(candidates, support, length):
    grid = np.arange(support.size).reshape(support.shape)
    eligible, addresses = [], []
    rng = np.random.default_rng(SEED)
    for axis in range(3):
        ordered = np.moveaxis(grid,axis,-1)
        windows = sliding_window_view(ordered,length,axis=-1)
        use = sliding_window_view(np.moveaxis(support,axis,-1),length,axis=-1).all(axis=-1)
        options = windows[use]
        counts = []
        for labels in candidates:
            field = np.moveaxis(labels,axis,-1)
            prefix = np.cumsum(field[...,1:] != field[...,:-1],axis=-1,dtype=np.uint32)
            prefix = np.pad(prefix,[(0,0)]*(field.ndim-1)+[(1,0)])
            flat = np.moveaxis(prefix,-1,axis).ravel()
            counts.append(flat[options[:,-1]]-flat[options[:,0]])
        counts = np.asarray(counts,dtype=np.uint8)
        priority = rng.permutation(len(options))
        varying = np.any(counts != counts[0],axis=0)
        contrast = priority[varying[priority]][:POOL_PER_AXIS]
        fallback = priority[~varying[priority]][:POOL_PER_AXIS]
        keep = np.concatenate((contrast,fallback))
        eligible.append(counts[:,keep])
        addresses.append(options[keep])
    return np.concatenate(addresses),np.concatenate(eligible,axis=1)


def choose_lines(points, counts, size):
    """Greedily separate candidate pairs by predicted crossing counts."""
    alternatives = np.unique(counts,axis=0)
    i,j = np.triu_indices(len(alternatives),k=1)
    separates = alternatives[i] != alternatives[j]
    hits = np.zeros(len(i))
    allowed = np.ones(len(points),dtype=bool)
    chosen = []
    for _ in range(size):
        gain = np.einsum('ij,i->j',separates,1 / (1+hits))
        gain[~allowed] = -1
        best = int(np.argmax(gain))
        if gain[best] < 0:
            raise ValueError('Insufficient disjoint candidate lines for a matched budget')
        chosen.append(best)
        hits += separates[:,best]
        allowed &= ~np.isin(points,points[best]).any(axis=1)
    return points[chosen]


def select(candidates, lines, q, indexed):
    a,b = lines[:,:-1],lines[:,1:]
    read = indexed[a] & indexed[b]
    measured = np.zeros(a.shape,dtype=bool)
    measured[read] = cr.misorientation_angle(q[a[read]],q[b[read]]) >= 5.
    predicted = np.array([labels[a] != labels[b] for labels in candidates])
    face_loss = np.count_nonzero((predicted != measured) & read,axis=(1,2))
    count_loss = np.abs((predicted & read).sum(axis=-1) - measured.sum(axis=-1)).sum(axis=-1)
    return int(np.argmin(face_loss)), int(np.argmin(count_loss)), dict(
        attempted=int(lines.size), distinct_attempted=len(np.unique(lines)),
        indexed=int(indexed[lines].sum()), observed_edges=int(read.sum()),
        complete_lines=int(read.all(axis=1).sum()),
        face_ties=int((face_loss==face_loss.min()).sum()), count_ties=int((count_loss==count_loss.min()).sum()))


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, volume_orientation,
               shifts=(), fixed_reference=None, score_family=False):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        args = (pred,cuts,cut_variants,sections,seen,positions,prediction_hidden)
        original = {k:p for k,p,_,_ in partitions(*args)}
        if prior is not None:
            assert metrics(original['base'],truth,common,hidden)==prior['scores']['base']
            assert metrics(original[CONTROL],truth,common,hidden)==fixed_reference
        names = ['base',CONTROL,*(k for k in original if k not in ('base',CONTROL))]
        left,right,_,legacy = probe_choices([original[k] for k in names],prediction_hidden,
                                            np.random.default_rng(SEED))
        added,_ = augment(*args)
        family = original | added
        order = names + list(added)
        fields = [family[k] for k in order]
        probes = {'legacy':np.column_stack((left[legacy['pair_coverage']],right[legacy['pair_coverage']]))}
        support = prediction_hidden & (original['base'] > 0)
        for length in LENGTHS:
            addresses,counts = paths(fields,support,length)
            probes[f'length_{length}'] = choose_lines(addresses,counts,BUDGET//length)
        selected, audits = {}, {}
        evaluation = common.copy()
        q, indexed = volume_orientation.reshape(-1,4), common.ravel()
        for name,lines in probes.items():
            evaluation.flat[lines.ravel()] = False
            face,count,inspected = select([p.ravel() for p in fields],lines,q,indexed)
            assert inspected['attempted'] == BUDGET
            selected[f'{name}_faces'] = order[face]
            selected[f'{name}_counts'] = order[count]
            audits[name] = inspected
        return dict(selected=selected,probes=audits,
                    scores={k:metrics(p,truth,evaluation,hidden) for k,p in family.items()},
                    scored_hidden=int((evaluation & hidden).sum()))
    return execute


if __name__ == '__main__':
    run(output=OUT,builder=experiment)
