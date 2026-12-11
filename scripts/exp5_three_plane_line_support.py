"""Move whole read segments only if the pilot-plus-supplement keeps directional support."""
import numpy as np

LENGTH = 4
SWAPS = 8
TRIALS = 400
LAGS = (((13,0),(20,0)),((0,13),(0,20)),((6,6),(6,-6),(12,12),(12,-12)))


def mask_support(mask):
    """Count exact axis triplets and far pairs on the planned acquisition raster."""
    counts = [np.count_nonzero(mask[:-2]&mask[1:-1]&mask[2:]),
              np.count_nonzero(mask[:,:-2]&mask[:,1:-1]&mask[:,2:])]
    for shifts in LAGS:
        count = 0
        for shift in shifts:
            a,b = (tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip(shift,mask.shape)),
                   tuple(slice(max(0,d),min(n,n+d)) for d,n in zip(shift,mask.shape)))
            count += np.count_nonzero(mask[a]&mask[b])
        counts.append(count)
    return np.asarray(counts)


def line_runs(mask, quadrant, axis):
    view = mask if axis==1 else mask.T
    ids = np.arange(mask.size).reshape(mask.shape)
    ids = ids if axis==1 else ids.T
    labels = quadrant if axis==1 else quadrant.T
    runs = np.lib.stride_tricks.sliding_window_view(view,LENGTH,axis=1).all(-1)
    start = np.argwhere(runs)
    coordinates = ids[start[:,0,None],start[:,1,None]+np.arange(LENGTH)]
    region = labels[start[:,0,None],start[:,1,None]+np.arange(LENGTH)]
    use = (region==region[:,:1]).all(axis=1)
    return coordinates[use], region[use,0]


def candidates(original, eligible, center):
    y,x = np.indices(original.shape)
    quadrant = (y>=center[0]).astype(np.int8)*2+(x>=center[1])
    remove, add = [], []
    for axis in (0,1):
        before,q1 = line_runs(original,quadrant,axis)
        after,q2 = line_runs(eligible & ~original,quadrant,axis)
        first = np.column_stack(np.unravel_index(before[:,0],original.shape))
        second = np.column_stack(np.unravel_index(after[:,0],original.shape))
        near = (np.abs(first[:,None]-second[None]).max(axis=2)<=8) & (q1[:,None]==q2)
        a,b = np.nonzero(near)
        remove.append(before[a]); add.append(after[b])
    return np.concatenate(remove),np.concatenate(add)


def choose(pilot, original, remove, add, order, minimum):
    mask = original.copy()
    used = np.zeros_like(mask)
    acquired = pilot | original
    history = [mask.copy()]
    for i in order:
        a,b = remove[i],add[i]
        if used.ravel()[a].any() or used.ravel()[b].any():
            continue
        acquired.ravel()[a] = False
        acquired.ravel()[b] = True
        if (mask_support(acquired)>=minimum).all():
            mask.ravel()[a] = False
            mask.ravel()[b] = True
            used.ravel()[a] = used.ravel()[b] = True
            history.append(mask.copy())
            if len(history)>SWAPS:
                break
        else:
            acquired.ravel()[a] = True
            acquired.ravel()[b] = False
    return history


def line_choices(pilot, original, eligible, score, center, seed, retention=1.):
    initial = mask_support(pilot|original)
    minimum = np.ceil(initial*retention).astype(int)
    remove,add = candidates(original,eligible,center)
    delta = score.ravel()[add].sum(axis=1)-score.ravel()[remove].sum(axis=1)
    random = np.random.default_rng(seed).permutation(len(delta))
    # Both priorities consider the same fixed pool of spatially admissible moves.
    pool = random[:TRIALS]
    order = pool[np.argsort(-delta[pool],kind='stable')]
    control = choose(pilot,original,remove,add,pool,minimum)
    targeted = choose(pilot,original,remove,add,order,minimum)
    shared = min(len(control),len(targeted))-1
    uniform,active = control[shared],targeted[shared]
    planned = [initial,mask_support(pilot|uniform),mask_support(pilot|active)]
    assert all((count>=minimum).all() for count in planned[1:])
    assert all(a.sum()==original.sum() and not np.any(a&pilot) for a in (uniform,active))
    return uniform,active,dict(candidates=len(delta),candidates_tried=len(pool),matched_swaps=shared,
                              segment_length=LENGTH,retention=retention,planned_support=[a.tolist() for a in planned],
                              score=[float(score[a].sum()) for a in (original,uniform,active)])
