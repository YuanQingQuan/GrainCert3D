"""Count contiguous spatial support of the original and equal-dose control masks."""
import hashlib
import json
from pathlib import Path

import numpy as np

from exp5_three_plane_disagreement_acquisition import LAGS, SEED, choose_pairs, pair_options, patch_choices
from exp5_three_plane_exact_directional_budgets import SPECIMENS, load_center
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import masks
from exp5_three_plane_unknown_position_chord_selection import reserve

OUT = Path('results/exp5/three_plane_acquisition_support_audit.json')


def counts(mask):
    # These counts characterize the scan support, regardless of every voxel's grain identity.
    adjacent = int(np.count_nonzero(mask[1:]&mask[:-1]) + np.count_nonzero(mask[:,1:]&mask[:,:-1]))
    triples = int(np.count_nonzero(mask[2:]&mask[1:-1]&mask[:-2]) +
                  np.count_nonzero(mask[:,2:]&mask[:,1:-1]&mask[:,:-2]))
    distant = 0
    for dy,dx in LAGS:
        a,b = (tuple(slice(max(0,-d),min(n,n-d)) for d,n in zip((dy,dx),mask.shape)),
               tuple(slice(max(0,d),min(n,n+d)) for d,n in zip((dy,dx),mask.shape)))
        distant += np.count_nonzero(mask[a]&mask[b])
    return dict(indexed=int(mask.sum()),adjacent=adjacent,contiguous_triples=triples,distant=int(distant))


def main():
    protocol = json.loads(SPECIMENS.read_text(encoding='utf-8'))
    results = []
    for row in protocol['rows']:
        name = row['specimen']
        arrays = load_center(name,row['origin_zyx'])
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
        _,valid,_ = arrays
        planned,actual = row['planned'],row['actual']
        initial = [guard(m,tuple(p for j,p in enumerate(planned) if i!=j))[0]
                   for i,m in enumerate(masks(valid.shape,'grid',planned))]
        pilot,reserved = reserve(initial,planned)
        planes = []
        for i,(a,b) in enumerate(zip(pilot,reserved)):
            center = [v for j,v in enumerate(planned) if i!=j]
            y,x = np.indices(a.shape)
            free = ~a & (np.abs(y-center[0])>GUARD_RADIUS) & (np.abs(x-center[1])>GUARD_RADIUS)
            # Uniform control ordering does not depend on the pilot hypotheses.
            dummy = [np.ones_like(a,dtype=np.int8)]
            seed = SEED+row['seed']+i
            scattered,_ = choose_pairs(pair_options(free,dummy,center,seed),free,int(b.sum()),False)
            patch,_,_ = patch_choices(a,b,free,dummy,center,seed)
            native = valid.take(actual[i],axis=i)
            planes.append({k:counts((a|c)&native) for k,c in (('original',b),('pairs',scattered),('patches',patch))})
        results.append(dict(specimen=name,planes=planes))
    assert len(results)==4
    OUT.write_text(json.dumps(dict(complete=True,rows=results),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for k in ('original','pairs','patches'):
        print(k,{v:sum(p[k][v] for r in results for p in r['planes']) for v in results[0]['planes'][0][k]})


if __name__=='__main__':
    main()
