"""Adapt the acquisition raster among whole-plane layouts with exactly equal planned support."""
from pathlib import Path
from itertools import product

import numpy as np

from exp5_three_plane_grid_guarded_registration import guard
from exp5_three_plane_grid_noisy_registration import masks
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_line_support import LAGS, mask_support
from exp5_three_plane_observed_split_merge import metrics
from exp5_three_plane_unknown_position_chord_selection import footprint

OUT = Path('results/exp5/three_plane_reflected_layouts.json')
FACTORIAL_OUT = Path('results/exp5/three_plane_reflected_factorial.json')
SEED = 88109
SHIFTS = ((1,0),(0,1),*(d for group in LAGS for d in group))


def select_score(labels, pilot, layout):
    """Count disagreement on pairs that would become readable after the second scan."""
    score = []
    for shift in SHIFTS:
        a,b = (tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip(shift,layout.shape)),
               tuple(slice(max(0,d),min(n,n+d)) for d,n in zip(shift,layout.shape)))
        use = layout[a] & layout[b] & ~(pilot[a]&pilot[b])
        votes = np.sum([p[a][use]==p[b][use] for p in labels],axis=0)
        score.append(int(np.minimum(votes,len(labels)-votes).sum()))
    return score


def experiment(arrays,row,reconstruct,measured_only,*,factorial=False):
    q,valid,truth = arrays
    planned,actual = row['planned'],row['actual']
    original = [guard(m,tuple(x for j,x in enumerate(planned) if axis!=j))[0]
                for axis,m in enumerate(masks(valid.shape,'grid',planned))]
    other = [np.flip(m,axis=1) for m in original]
    pilot = [a&b for a,b in zip(original,other)]
    physical = [valid.take(p,axis=i) for i,p in enumerate(actual)]
    data = [q.take(p,axis=i) for i,p in enumerate(actual)]
    seen = [m&v for m,v in zip(pilot,physical)]
    measured = measured_only(data,seen)
    estimated,ties = fit_positions(measured,seen,planned)
    fit = estimated if estimated is not None else planned
    hypotheses = reconstruct(measured,seen,fit,valid.shape,pilot=True)
    active, randomized, records = [],[],[]
    rng = np.random.default_rng(SEED+row['seed'])
    for axis,(a,b,c) in enumerate(zip(original,other,pilot)):
        support = mask_support(a)
        assert a.sum()==b.sum() and np.array_equal(support,mask_support(b))
        levels = [p.take(fit[axis],axis=axis) for p in hypotheses]
        scores = [select_score(levels,c,m) for m in (a,b)]
        choose = int(sum(scores[1])>sum(scores[0]))
        random = int(rng.integers(2))
        active.append((a,b)[choose]); randomized.append((a,b)[random])
        records.append(dict(dose=int(a.sum()),pilot=int(c.sum()),indexed_pilot=int(seen[axis].sum()),
                            support=support.tolist(),same_position=int(np.count_nonzero(a==b)),
                            disagreement=scores,active=choose,random=random,
                            indexed_support=[mask_support(m&physical[axis]).tolist() for m in (a,b)]))

    hidden = np.ones(valid.shape,dtype=bool)
    partitions = {}
    layouts = [('identity',original),('reflected',other),('randomized',randomized),('active',active)]
    if factorial:
        layouts = [(''.join(map(str,choose)),[other[i] if bit else original[i] for i,bit in enumerate(choose)])
                   for choose in product((0,1),repeat=3)]
    for name,layout in layouts:
        physical_read = [m&v for m,v in zip(layout,physical)]
        hidden &= ~(footprint(physical_read,actual,valid.shape)|footprint(physical_read,fit,valid.shape))
        partitions[name] = reconstruct(measured_only(data,physical_read),physical_read,fit,valid.shape)
    common = valid & (truth>0)
    for labels in partitions.values():
        common &= labels>0
    scores = {k:metrics(v,truth,common,hidden) for k,v in partitions.items()}
    selected = dict(identity='000',reflected='111',active=''.join(str(r['active']) for r in records),
                    randomized=''.join(str(r['random']) for r in records))
    return dict(position=fit,actual=actual,ties=ties,audit=records,scores=scores,selected=selected,
                scored_hidden=int((common&hidden).sum()))
