"""Select virtual scan segments using indexability learned on the three input planes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_disagreement_probes import CONTROL
from exp5_three_plane_lag_residual_merge import augment
from exp5_three_plane_multiscale_probes import BUDGET, choose_lines, paths, select
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_split_merge_geometry_grid import partitions

OUT = Path('results/exp5/three_plane_indexable_probes.json')
WINDOW = 9
LENGTHS = (4,16)


def index_probability(shape, positions, attempts, reads):
    pooled = sum(m.sum() for m in reads) / sum(m.sum() for m in attempts)
    numerator, denominator = np.full(shape,2*pooled), np.full(shape,2.)
    for axis, (position, attempted, read) in enumerate(zip(positions,attempts,reads)):
        assert not np.any(read & ~attempted)
        depth = np.arange(shape[axis])-position
        weight = (1 / (1+(depth/WINDOW)**2))[:,None,None]
        successful = uniform_filter(read.astype(float),WINDOW,mode='constant')*WINDOW**2
        tried = uniform_filter(attempted.astype(float),WINDOW,mode='constant')*WINDOW**2
        np.moveaxis(numerator,axis,0)[:] += weight*successful
        np.moveaxis(denominator,axis,0)[:] += weight*tried
    return np.clip(numerator/denominator,0,1)


def distinguish_probability(difference, probability):
    """Probability of reading a differing edge, with shared endpoints handled exactly."""
    pairs, lines, steps = difference.shape
    absent = np.broadcast_to(1-probability[:,0],(pairs,lines))
    present = np.broadcast_to(probability[:,0],(pairs,lines))
    for edge in range(steps):
        p = probability[:,edge+1]
        absent,present = (absent+present)*(1-p), (absent+present*~difference[:,:,edge])*p
    return np.clip(1-absent-present,0,1)


def choose_observable(points, detection, probability):
    observed_edges = np.sum(probability[:,:-1]*probability[:,1:],axis=1)
    available = np.ones(len(points),dtype=bool)
    hits = np.zeros(len(detection))
    chosen = []
    for _ in range(BUDGET//points.shape[1]):
        gain = np.einsum('ij,i->j',detection,1/(1+hits))
        gain[~available] = -1
        best_gain = gain.max()
        if best_gain < 0:
            raise ValueError('Insufficient disjoint segments for a matched budget')
        tied = np.flatnonzero(gain==best_gain)
        best = tied[np.argmax(observed_edges[tied])]
        hits += detection[:,best]
        available &= ~np.isin(points,points[best]).any(axis=1)
        chosen.append(best)
    return points[chosen]


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, volume_orientation,
               attempted_masks, read_masks, fixed_reference=None, **_):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        args = (pred,cuts,cut_variants,sections,seen,positions,prediction_hidden)
        original = {k:p for k,p,_,_ in partitions(*args)}
        if prior is not None:
            assert metrics(original['base'],truth,common,hidden)==prior['scores']['base']
            assert metrics(original[CONTROL],truth,common,hidden)==fixed_reference
        new,_ = augment(*args)
        family = original | new
        order = ['base',CONTROL,*(k for k in family if k not in ('base',CONTROL))]
        fields = [family[k].ravel() for k in order]
        support = prediction_hidden & (original['base']>0)
        probability = index_probability(pred.shape,positions,attempted_masks,read_masks).ravel()
        indexed = common.ravel()
        probes = {}
        for length in LENGTHS:
            points,counts = paths([family[k] for k in order],support,length)
            probes[f'counts_{length}'] = choose_lines(points,counts,BUDGET//length)
            signatures = np.array([p[points[:,:-1]] != p[points[:,1:]] for p in fields])
            packed = np.packbits(signatures.reshape(len(fields),-1),axis=1)
            _,keep = np.unique(packed,axis=0,return_index=True)
            i,j = np.triu_indices(len(keep),k=1)
            difference = signatures[keep[i]] != signatures[keep[j]]
            for name,weights in (('all_indexed',np.ones(points.shape)),('estimated',probability[points]),
                                 ('oracle',indexed[points].astype(float))):
                detection = distinguish_probability(difference,weights)
                probes[f'{name}_{length}'] = choose_observable(points,detection,weights)
        evaluation = common.copy()
        q = volume_orientation.reshape(-1,4)
        selected,audits = {},{}
        for name,lines in probes.items():
            evaluation.flat[lines.ravel()] = False
            face,count,audit = select(fields,lines,q,indexed)
            assert audit['attempted'] == audit['distinct_attempted'] == BUDGET
            selected[f'{name}_faces'] = order[face]
            selected[f'{name}_counts'] = order[count]
            audits[name] = dict(audit,estimated_indexed=float(probability[lines].sum()),
                                estimated_edge_reads=float(np.sum(probability[lines[:,:-1]]*
                                                                  probability[lines[:,1:]])))
        scoring = dict.fromkeys(['base',CONTROL,*selected.values()])
        union = np.unique(np.concatenate([lines.ravel() for lines in probes.values()]))
        return dict(selected=selected,probes=audits,
                    prediction=dict(brier=float(np.mean((probability[union]-indexed[union])**2)),
                                    pooled_input_rate=float(sum(m.sum() for m in read_masks)/
                                                            sum(m.sum() for m in attempted_masks)),
                                    evaluated_sites=int(len(union))),
                    scores={k:metrics(family[k],truth,evaluation,hidden) for k in scoring},
                    scored_hidden=int((evaluation & hidden).sum()))
    return execute


if __name__ == '__main__':
    run(output=OUT,builder=experiment,provide_read_masks=True)
