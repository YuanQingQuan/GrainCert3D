"""Use the same three planes and read count to measure directional model disagreements."""
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from exp5_three_plane_boundary_confidence import measured_angle_volumes, solve
from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import SPECIMENS, WINDOWS, load, load_center
from exp5_three_plane_field_of_view_reconstruction import partition
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import masks
from exp5_three_plane_guard_common_support import fit_positions
from exp5_three_plane_hidden_boundary_ranking import evaluate, save
from exp5_three_plane_line_support import line_choices, mask_support
from exp5_three_plane_observed_split_merge import merge, metrics
from exp5_three_plane_paired_lines import paired_choices
from exp5_three_plane_reflected_layouts import FACTORIAL_OUT, OUT as REFLECTED_OUT, experiment as reflected_experiment
from exp5_three_plane_unknown_position_chord_selection import footprint, reserve

OUT = Path('results/exp5/three_plane_disagreement_acquisition.json')
PATCH_OUT = Path('results/exp5/three_plane_disagreement_patch_acquisition.json')
LINE_OUT = Path('results/exp5/three_plane_disagreement_line_acquisition.json')
SLACK_OUT = Path('results/exp5/three_plane_disagreement_line_slack.json')
PAIRED_OUT = Path('results/exp5/three_plane_disagreement_paired_lines.json')
LAGS = ((13,0),(20,0),(0,13),(0,20),(6,6),(6,-6),(12,12),(12,-12))
SEED = 116431


def measured_only(sections, read):
    return [np.where(visible[...,None],q,(1,0,0,0)).astype(q.dtype)
            for q, visible in zip(sections,read)]


def reconstruct(sections, read, coordinates, shape, *, pilot=False):
    dummy = np.ones(shape, dtype=np.uint8)
    layout = np.broadcast_to(np.array((1,0,0,0),dtype=sections[0].dtype),(*shape,4))
    hidden = ~footprint(read,coordinates,shape)

    def build(pred,cuts,sections,seen,positions,*_):
        base,split,order,denied,plans,_ = build_partition_family(pred,cuts,sections,seen,positions,hidden)
        limit = round(.75*min(map(len,plans.values())))
        fixed, accepted = merge(split,base,order['axial_to_diagonal_cost'],denied,limit)
        assert len(accepted)==limit
        if not pilot:
            return fixed
        field, check, _, _ = partition(layout,sections,seen,positions)
        np.testing.assert_array_equal(check,pred)
        angles = measured_angle_volumes(shape,sections,seen,positions)
        positive = [(a>=0)&(a<5.) for a in angles]
        strong = [a>=15. for a in angles]
        changed, _ = solve(fixed,field,positive,strong)
        return [base,fixed,changed['split'],changed['join']]

    _, result = evaluate(layout,dummy,dummy,sections,read,coordinates,True,build,score_controls=False)
    return result['split_merge']


def pair_options(available, hypotheses, center, seed):
    ids = np.arange(available.size).reshape(available.shape)
    rng = np.random.default_rng(seed)
    groups = []
    for dy,dx in LAGS:
        start, end = (tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip((dy,dx),available.shape)),
                      tuple(slice(max(0,d),min(n,n+d)) for d,n in zip((dy,dx),available.shape)))
        use = available[start] & available[end]
        a,b = ids[start][use],ids[end][use]
        votes = np.sum([p.ravel()[a]==p.ravel()[b] for p in hypotheses],axis=0)
        disagreement = np.minimum(votes,len(hypotheses)-votes)
        y,x = np.unravel_index(a,available.shape)
        quadrant = (y>=center[0]).astype(np.int8)*2+(x>=center[1])
        for z in range(4):
            pool = np.flatnonzero(quadrant==z)
            if len(pool):
                shuffle = rng.permutation(pool)
                groups.append((a,b,disagreement,shuffle))
    return groups


def choose_pairs(groups, available, dose, targeted):
    chosen = np.zeros(available.size,dtype=bool)
    order = [shuffle[np.argsort(-score[shuffle],kind='stable')] if targeted else shuffle
             for _,_,score,shuffle in groups]
    cursor = np.zeros(len(groups),dtype=int)
    counts = np.zeros(len(groups),dtype=int)
    taken = disputed = 0
    while taken+2 <= dose:
        before = taken
        for i,(a,b,score,_) in enumerate(groups):
            while cursor[i] < len(order[i]):
                pair = order[i][cursor[i]]
                cursor[i] += 1
                if chosen[a[pair]] or chosen[b[pair]]:
                    continue
                chosen[[a[pair],b[pair]]] = True
                disputed += score[pair]>0
                taken += 2
                counts[i] += 1
                break
            if taken+2>dose:
                break
        if taken==before:
            break
    remaining = np.flatnonzero(available.ravel() & ~chosen)
    assert len(remaining)>=dose-taken
    chosen[remaining[:dose-taken]] = True
    return chosen.reshape(available.shape),dict(per_group=counts.tolist(),pairs=taken//2,disputed=int(disputed),fill=dose-taken)


def matched_pairs(groups, available, dose):
    control,u = choose_pairs(groups,available,dose,False)
    targeted,d = choose_pairs(groups,available,dose,True)
    if u['per_group']==d['per_group'] and u['fill']==d['fill']:
        return control,targeted,u,d

    chosen = np.zeros((2,available.size),dtype=bool)
    order = [(shuffle,shuffle[np.argsort(-score[shuffle],kind='stable')]) for _,_,score,shuffle in groups]
    cursor = np.zeros((len(groups),2),dtype=int)
    counts = np.zeros(len(groups),dtype=int)
    disputed = np.zeros(2,dtype=int)
    taken = 0
    while taken+2 <= dose:
        before = taken
        for i,(a,b,score,_) in enumerate(groups):
            picked = []
            for arm in range(2):
                rank = order[i][arm]
                while cursor[i,arm]<len(rank):
                    pair = rank[cursor[i,arm]]
                    cursor[i,arm] += 1
                    if not (chosen[arm,a[pair]] or chosen[arm,b[pair]]):
                        picked.append(pair)
                        break
            if len(picked)!=2:
                continue
            for arm,pair in enumerate(picked):
                chosen[arm,[a[pair],b[pair]]] = True
                disputed[arm] += score[pair]>0
            counts[i] += 1
            taken += 2
            if taken+2>dose:
                break
        if taken==before:
            break
    summaries = []
    for mask,gain in zip(chosen,disputed):
        free = np.flatnonzero(available.ravel() & ~mask)
        assert len(free)>=dose-taken
        mask[free[:dose-taken]] = True
        summaries.append(dict(per_group=counts.tolist(),pairs=taken//2,disputed=int(gain),fill=dose-taken))
    return chosen[0].reshape(available.shape),chosen[1].reshape(available.shape),*summaries


def disagreement_image(maps):
    image = np.zeros(maps[0].shape, dtype=float)
    for dy,dx in ((1,0),(0,1),(6,6),(6,-6),(13,0),(0,13)):
        a,b = (tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip((dy,dx),image.shape)),
               tuple(slice(max(0,d),min(n,n+d)) for d,n in zip((dy,dx),image.shape)))
        score = np.sum([label[a]==label[b] for label in maps],axis=0)
        delta = np.minimum(score,len(maps)-score)
        image[a] += delta
        image[b] += delta
    return image


def patch_choices(pilot, original, eligible, maps, center, seed):
    y,x = np.indices(pilot.shape)
    # Keep the original acquisitions across three of each four staggered 8x8 tiles.
    retained = original & ((y//8+x//8)%4!=0)
    free = eligible & ~retained
    score = disagreement_image(maps)
    quadrant = (y>=center[0]).astype(np.int8)*2+(x>=center[1])
    rng = np.random.default_rng(seed)
    targeted, control = retained.copy(), retained.copy()
    picked = []
    for z in range(4):
        amount = np.count_nonzero(original & ~retained & (quadrant==z))
        pool = np.flatnonzero(free & (quadrant==z))
        # Use the same geometry preference in both arms: acquire whole 2x2 tiles first.
        tile = (y.ravel()[pool]//2)*(pilot.shape[1]+1)+x.ravel()[pool]//2
        order = np.argsort(tile,kind='stable')
        groups = np.split(pool[order],np.flatnonzero(np.diff(tile[order]))+1)
        permutation = rng.permutation(len(groups))
        priority = [np.mean(score.ravel()[g]) if len(g) else -1. for g in groups]
        control_ids = np.concatenate([groups[i] for i in permutation])[:amount]
        sorted_groups = permutation[np.argsort(-np.asarray(priority)[permutation],kind='stable')]
        active_ids = np.concatenate([groups[i] for i in sorted_groups])[:amount]
        assert len(active_ids)==len(control_ids)==amount
        targeted.ravel()[active_ids] = control.ravel()[control_ids] = True
        picked.append(int(amount))
    return control, targeted, dict(retained=int(retained.sum()),quadrants=picked,
                                    uniform_score=float(score[control&~retained].sum()),
                                    disputed_score=float(score[targeted&~retained].sum()))


def run_one(item):
    cohort,row, arrays, design = item
    if design in ('reflected','factorial'):
        with threadpool_limits(limits=2):
            result = reflected_experiment(arrays,row,reconstruct,measured_only,factorial=design=='factorial')
        return dict(specimen=row['specimen'],offset=row['offset'],cohort=cohort,**result)
    q,valid,truth = arrays
    planned,actual = row['planned'],row['actual']
    with threadpool_limits(limits=2):
        guarded = [guard(mask,tuple(p for j,p in enumerate(planned) if i!=j))[0]
                   for i,mask in enumerate(masks(valid.shape,'grid',planned))]
        pilot, reserved = reserve(guarded,planned)
        physical = [valid.take(p,axis=i) for i,p in enumerate(actual)]
        sections = [q.take(p,axis=i) for i,p in enumerate(actual)]
        seen = [a&v for a,v in zip(pilot,physical)]
        pilot_q = measured_only(sections,seen)
        inferred,ties = fit_positions(pilot_q,seen,planned)
        fit = inferred if inferred is not None else planned
        hypotheses = reconstruct(pilot_q,seen,fit,valid.shape,pilot=True)
        acquired = {'original':reserved,'uniform_pairs':[],'disputed_pairs':[]}
        audits = []
        for axis,(pilot_mask,original) in enumerate(zip(pilot,reserved)):
            center = [p for i,p in enumerate(planned) if i!=axis]
            y,x = np.indices(pilot_mask.shape)
            eligible = ~pilot_mask & (np.abs(y-center[0])>GUARD_RADIUS) & (np.abs(x-center[1])>GUARD_RADIUS)
            maps = [labels.take(fit[axis],axis=axis) for labels in hypotheses]
            seed = SEED+row['seed']+axis
            if design=='paired_lines':
                uniform,disputed,detail = paired_choices(pilot_mask,original,eligible,disagreement_image(maps),center,seed)
                detail['indexed_support'] = [mask_support((pilot_mask|x)&physical[axis]).tolist()
                                             for x in (original,uniform,disputed)]
            elif design in ('lines','line_slack'):
                retention = 1. if design=='lines' else .995
                uniform,disputed,detail = line_choices(pilot_mask,original,eligible,disagreement_image(maps),center,seed,retention)
                detail['indexed_support'] = [mask_support((pilot_mask|x)&physical[axis]).tolist()
                                             for x in (original,uniform,disputed)]
            elif design=='patches':
                uniform,disputed,detail = patch_choices(pilot_mask,original,eligible,maps,center,seed)
            else:
                groups = pair_options(eligible,maps,center,seed)
                uniform,disputed,u,d = matched_pairs(groups,eligible,int(original.sum()))
                assert u['per_group']==d['per_group'] and u['fill']==d['fill']
                detail = dict(uniform=u,disputed=d)
            acquired['uniform_pairs'].append(uniform)
            acquired['disputed_pairs'].append(disputed)
            audits.append(dict(pilot=int(pilot_mask.sum()),reserved=int(original.sum()),**detail))
        hidden = np.ones(valid.shape,dtype=bool)
        results = {}
        for name, supplement in acquired.items():
            full = [(a|b)&v for a,b,v in zip(pilot,supplement,physical)]
            assert all(not np.any(a&b) and b.sum()==c.sum() for a,b,c in zip(pilot,supplement,reserved))
            hidden &= ~(footprint(full,actual,valid.shape)|footprint(full,fit,valid.shape))
            results[name] = reconstruct(measured_only(sections,full),full,fit,valid.shape)
        common = valid & (truth>0)
        for labels in results.values():
            common &= labels>0
        scores = {k:metrics(v,truth,common,hidden) for k,v in results.items()}
    return dict(specimen=row['specimen'],offset=row['offset'],cohort=cohort,position=fit,actual=actual,ties=ties,
                audit=audits,scores=scores,scored_hidden=int((common&hidden).sum()))


def main(design, resume):
    output = {'lines':LINE_OUT,'line_slack':SLACK_OUT,'patches':PATCH_OUT,'pairs':OUT,
              'paired_lines':PAIRED_OUT,'reflected':REFLECTED_OUT,'factorial':FACTORIAL_OUT}[design]
    work = []
    for cohort, path in (('other_specimens',SPECIMENS),('disjoint_windows',WINDOWS)):
        source = json.loads(path.read_text(encoding='utf-8'))
        assert source['complete']
        parents = {}
        for row in source['rows']:
            name = row['specimen']
            if cohort=='other_specimens':
                arrays = load_center(name,row['origin_zyx'])
                assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
            else:
                if name not in parents:
                    parents.clear()
                    parents[name] = load(name)
                    assert [hashlib.sha256(a.tobytes()).hexdigest() for a in parents[name][1]]==row['parent_sha256']
                origin,parent = parents[name]
                box = tuple(slice(a-o,b-o) for (a,b),o in zip(row['box_zyx'],origin))
                arrays = tuple(a[box].copy() for a in parent)
            work.append((cohort,row,arrays,design))
    result = {}
    if resume and output.exists():
        partial = json.loads(output.read_text(encoding='utf-8'))
        indices = {(c,w['specimen'],tuple(w['offset'])):i for i,(c,w,_,_) in enumerate(work)}
        for row in partial['rows']:
            index = indices[row['cohort'],row['specimen'],tuple(row['offset'])]
            assert index not in result
            result[index] = row
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(run_one,w):i for i,w in enumerate(work) if i not in result}
        for job in as_completed(jobs):
            result[jobs[job]] = row = job.result()
            save([result[i] for i in sorted(result)],False,output)
            print(len(result),row['specimen'],row['scores'],flush=True)
    assert len(result)==len(work)==14
    save([result[i] for i in range(len(result))],True,output)


if __name__=='__main__':
    design = ('factorial' if '--factorial' in sys.argv else 'reflected' if '--reflected' in sys.argv
              else 'paired_lines' if '--paired-lines' in sys.argv
              else 'line_slack' if '--line-slack' in sys.argv else 'lines' if '--lines' in sys.argv
              else 'patches' if '--patches' in sys.argv else 'pairs')
    main(design, '--resume' in sys.argv)
