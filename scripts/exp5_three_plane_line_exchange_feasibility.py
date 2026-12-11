"""Enumerate every first exchange in the frozen contiguous-run design space."""
from pathlib import Path
import json

import numpy as np

from exp5_three_plane_exact_directional_budgets import SPECIMENS, WINDOWS, load_center
from exp5_three_plane_grid_guarded_registration import GUARD_RADIUS, guard
from exp5_three_plane_grid_noisy_registration import masks
from exp5_three_plane_line_support import LENGTH, candidates, mask_support
from exp5_three_plane_unknown_position_chord_selection import reserve

OUT = Path('results/exp5/three_plane_line_exchange_feasibility.json')


def enumerate_plane(pilot, original, center):
    y,x = np.indices(pilot.shape)
    eligible = ~pilot & (np.abs(y-center[0])>GUARD_RADIUS) & (np.abs(x-center[1])>GUARD_RADIUS)
    remove,add = candidates(original,eligible,center)
    mask = pilot | original
    original_counts = mask_support(mask)
    feasible = 0
    nearest = None
    for a,b in zip(remove,add,strict=True):
        mask.ravel()[a] = False
        mask.ravel()[b] = True
        counts = mask_support(mask)
        feasible += bool(np.all(counts>=original_counts))
        needed = float(np.max(np.maximum(0,original_counts-counts)/np.maximum(original_counts,1)))
        nearest = needed if nearest is None else min(nearest,needed)
        mask.ravel()[a] = True
        mask.ravel()[b] = False
    return dict(candidates=len(remove),feasible_at_zero=feasible,minimax_fractional_loss=nearest,
                support=original_counts.tolist())


def main():
    layouts = {}
    for corpus,path in (('other_specimens',SPECIMENS),('disjoint_windows',WINDOWS)):
        source = json.loads(path.read_text(encoding='utf-8'))
        assert source['complete']
        for record in source['rows']:
            shape = (load_center(record['specimen'],record['origin_zyx'])[1].shape if corpus=='other_specimens'
                     else tuple(b-a for a,b in record['box_zyx']))
            planned = record['planned']
            slices = [guard(m,tuple(p for j,p in enumerate(planned) if i!=j))[0]
                      for i,m in enumerate(masks(shape,'grid',planned))]
            train,heldout = reserve(slices,planned)
            for i,(pilot,original) in enumerate(zip(train,heldout)):
                center = tuple(p for j,p in enumerate(planned) if i!=j)
                key = (pilot.shape,center,pilot.tobytes(),original.tobytes())
                if key not in layouts:
                    layouts[key] = dict(shape=list(pilot.shape),center=center,planes=0,
                                        **enumerate_plane(pilot,original,center))
                layouts[key]['planes'] += 1
    files = list(layouts.values())
    assert sum(row['planes'] for row in files)==42
    OUT.write_text(json.dumps(dict(complete=True,segment_length=LENGTH,layouts=files),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(files)


if __name__=='__main__':
    main()
