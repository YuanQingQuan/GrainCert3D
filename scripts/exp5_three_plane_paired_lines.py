"""Enumerate strictly support-preserving pairs of local contiguous read-segment moves."""
from functools import lru_cache

import numpy as np
from numba import njit

from exp5_three_plane_line_support import LENGTH, LAGS, TRIALS, candidates, choose, mask_support


def incidences(shape):
    ids = np.arange(np.prod(shape),dtype=np.int32).reshape(shape)
    terms = [np.column_stack((ids[:-2].ravel(),ids[1:-1].ravel(),ids[2:].ravel())),
             np.column_stack((ids[:,:-2].ravel(),ids[:,1:-1].ravel(),ids[:,2:].ravel()))]
    groups = [np.full(len(terms[0]),0,dtype=np.int8),np.full(len(terms[1]),1,dtype=np.int8)]
    for i, shifts in enumerate(LAGS,2):
        for dy,dx in shifts:
            a,b = (tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip((dy,dx),shape)),
                   tuple(slice(max(0,d),min(n,n+d)) for d,n in zip((dy,dx),shape)))
            first,second = ids[a].ravel(),ids[b].ravel()
            terms.append(np.column_stack((first,second,second)))
            groups.append(np.full(len(first),i,dtype=np.int8))
    terms = np.concatenate(terms)
    groups = np.concatenate(groups)
    entries = [[] for _ in range(ids.size)]
    for t,(a,b,c) in enumerate(terms.tolist()):
        entries[a].append(t)
        entries[b].append(t)
        if c!=b:
            entries[c].append(t)
    degree = np.asarray([len(e) for e in entries],dtype=np.int32)
    adjacent = np.full((ids.size,degree.max()),-1,dtype=np.int32)
    for i,row in enumerate(entries):
        adjacent[i,:len(row)] = row
    return terms,groups,adjacent,degree


@njit
def feasible_pairs(mask, edits, terms, groups, adjacent, degree):
    """Apply both moves before checking each affected support term exactly once."""
    original = mask[terms[:,0]] & mask[terms[:,1]] & mask[terms[:,2]]
    stamp = np.zeros(len(terms),dtype=np.int32)
    support = np.zeros(5,dtype=np.int32)
    seq = 0
    accepted = []
    for i in range(len(edits)):
        first = edits[i]
        for j in range(i+1,len(edits)):
            second = edits[j]
            overlap = False
            for a in first:
                for b in second:
                    if a==b:
                        overlap = True
                        break
                if overlap:
                    break
            if overlap:
                continue
            seq += 1
            support[:] = 0
            for sites in (first,second):
                for a in sites:
                    mask[a] = not mask[a]
            for sites in (first,second):
                for a in sites:
                    for l in range(degree[a]):
                        k = adjacent[a,l]
                        if stamp[k]==seq:
                            continue
                        stamp[k] = seq
                        x,y,z = terms[k]
                        after = mask[x] and mask[y] and mask[z]
                        support[groups[k]] += int(after)-int(original[k])
            for sites in (first,second):
                for a in sites:
                    mask[a] = not mask[a]
            if (support>=0).all():
                accepted.append((i,j))
    return accepted


@lru_cache(maxsize=12)
def catalog(shape, pilot_bytes, original_bytes, eligible_bytes, center, seed):
    pilot,original,eligible = (np.frombuffer(x,dtype=bool).reshape(shape)
                               for x in (pilot_bytes,original_bytes,eligible_bytes))
    remove,add = candidates(original,eligible,center)
    exhaustive = len(remove)<=1000
    selection = (np.arange(len(remove)) if exhaustive else
                 np.random.default_rng(seed).permutation(len(remove))[:TRIALS])
    remove,add = remove[selection],add[selection]
    edits = np.column_stack((remove,add)).astype(np.int32)
    terms,groups,adjacent,degree = incidences(shape)
    feasible = np.asarray(feasible_pairs((pilot|original).ravel(),edits,terms,groups,adjacent,degree),
                          dtype=np.intp).reshape(-1,2)
    return remove[feasible].reshape(-1,2*LENGTH),add[feasible].reshape(-1,2*LENGTH),len(edits),exhaustive


def paired_choices(pilot, original, eligible, score, center, seed):
    a,b,considered,exhaustive = catalog(pilot.shape,pilot.tobytes(),original.tobytes(),eligible.tobytes(),tuple(center),seed)
    initial = mask_support(pilot|original)
    rng = np.random.default_rng(seed)
    randomized = rng.permutation(len(a))[:2000]
    delta = score.ravel()[b].sum(axis=1)-score.ravel()[a].sum(axis=1)
    ranked = randomized[np.argsort(-delta[randomized],kind='stable')]
    baseline = choose(pilot,original,a,b,randomized,initial)
    active = choose(pilot,original,a,b,ranked,initial)
    matched = min(len(baseline),len(active))-1
    control,targeted = baseline[matched],active[matched]
    for mask in (control,targeted):
        assert (mask_support(pilot|mask)>=initial).all() and mask.sum()==original.sum()
        assert np.count_nonzero(mask!=original)==4*LENGTH*matched
    return control,targeted,dict(single_candidates=considered,exhaustive=exhaustive,
                                feasible_pairs=len(a),matched_transactions=matched,
                                support=[mask_support(pilot|x).tolist() for x in (original,control,targeted)],
                                score=[float(score[x].sum()) for x in (original,control,targeted)])
