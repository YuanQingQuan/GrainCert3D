"""Move transported boundaries by a clamped, stereology-scaled local threshold step."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, gaussian_filter

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_disagreement_probe_transfer import run
from exp5_three_plane_grid_noisy_registration import cr
from exp5_three_plane_hidden_boundary_ranking import endpoints, split_with_faces
from exp5_three_plane_observed_split_merge import merge, metrics
from metrics import grain_scores

OUT = Path('results/exp5/three_plane_boundary_relaxation.json')
WIDTH = 1.25


def intercept_rates(sections, observed):
    successes, exposure = np.zeros(3),np.zeros(3)
    for normal,(q,mask) in enumerate(zip(sections,observed)):
        for direction in range(2):
            axis = direction + (direction>=normal)
            a,b = endpoints(2,direction)
            use = mask[a] & mask[b]
            separation = cr.misorientation_angle(q[a][use],q[b][use])
            successes[axis] += np.count_nonzero(separation>=5.)
            exposure[axis] += use.sum()
    return (successes+.5)/(exposure+1)


def geometric_seam(shape, positions):
    depth = [np.broadcast_to(np.abs(axis-pos),shape)
             for axis,pos in zip(np.ogrid[tuple(slice(n) for n in shape)],positions)]
    owner = np.argmin(depth,axis=0)
    seam = np.zeros(shape,dtype=bool)
    for axis in range(3):
        a,b = endpoints(3,axis)
        crossing = owner[a] != owner[b]
        seam[a] |= crossing
        seam[b] |= crossing
    return binary_dilation(seam,iterations=2)


def relax(labels, editable, width, *, return_margin=False):
    """One Gaussian threshold step, retaining old labels in exact ties."""
    best = np.zeros(labels.shape,dtype=np.float32)
    winner = labels.copy()
    incumbent = np.zeros_like(best) if return_margin else None
    padding = np.ceil(3*np.asarray(width)).astype(int)
    for grain,box in enumerate(find_objects(labels),1):
        if box is None:
            continue
        patch = tuple(slice(max(s.start-p,0),min(s.stop+p,n)) for s,p,n in zip(box,padding,labels.shape))
        if not editable[patch].any():
            continue
        initial = labels[patch]
        vote = gaussian_filter((initial==grain).astype(np.float32),width,mode='constant',truncate=3)
        if incumbent is not None:
            current = initial==grain
            incumbent[patch][current] = vote[current]
        score = best[patch]
        take = editable[patch] & ((vote>score) | ((vote==score) & (initial==grain)))
        score[take] = vote[take]
        winner[patch][take] = grain
    return winner if incumbent is None else (winner,best-incumbent)


def band_faces(labels, truth, common, hidden, seam):
    outputs = dict(seam=np.zeros((3,3),dtype=int),elsewhere=np.zeros((3,3),dtype=int))
    for axis in range(3):
        a,b = endpoints(3,axis)
        use = common[a] & common[b] & (hidden[a] | hidden[b])
        near = seam[a] | seam[b]
        found, actual = labels[a]!=labels[b], truth[a]!=truth[b]
        for key, region in (('seam',near),('elsewhere',~near)):
            mask = use & region
            outputs[key][axis] = [np.count_nonzero(mask & item) for item in (found,actual,found & actual)]
    return {k:v.tolist() for k,v in outputs.items()}


def experiment(_sampled, _heldout, hidden, prediction_hidden, prior, *, fixed_reference=None, **_):
    def execute(pred, cuts, sections, seen, positions, truth, common, _, *, cut_variants):
        base,split,order,denied,plans,_ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        limit = round(.75*min(map(len,plans.values())))
        fixed,picked = merge(split,base,order['axial_to_diagonal_cost'],denied,limit)
        assert len(picked)==limit
        if prior is not None:
            assert metrics(base,truth,common,hidden)==prior['scores']['base']
            assert metrics(fixed,truth,common,hidden)==fixed_reference
        seam = geometric_seam(base.shape,positions)
        rates = intercept_rates(sections,seen)
        ratio = rates / np.exp(np.mean(np.log(rates)))
        directional = WIDTH / np.clip(ratio,.6,1.67)
        editable = prediction_hidden & (base>0)
        isotropic = relax(base,editable,(WIDTH,)*3)
        anisotropic = relax(base,editable,directional)
        variants = dict(base=base, fixed=fixed, isotropic=isotropic, anisotropic=anisotropic,
                        seam_only=np.where(seam,anisotropic,base),off_seam_only=np.where(seam,base,anisotropic))
        empty = [np.zeros_like(base[endpoints(3,d)[0]],dtype=bool) for d in range(3)]
        scores,groups = {},{}
        for name,raw in variants.items():
            if name not in ('base','fixed'):
                np.testing.assert_array_equal(raw[~editable],base[~editable])
            connected = split_with_faces(raw,empty)
            result = metrics(connected,truth,common,hidden)
            result['as_labelled'] = metrics(raw,truth,common,hidden)
            result['size_wasserstein'] = grain_scores(connected,truth,common & hidden).get('wasserstein')
            result['components_beyond_label_count'] = int(np.unique(connected).size - np.unique(raw).size)
            result['changed_hidden_voxels'] = int(np.count_nonzero((raw!=base)&common&hidden)) if name!='fixed' else None
            scores[name] = result
            groups[name] = band_faces(connected,truth,common,hidden,seam)
        return dict(selected={'primary':'anisotropic'},scores=scores,faces_by_region=groups,
                    directional_rates=rates.tolist(),widths_zyx=directional.tolist(),
                    scored_hidden=int((common & hidden).sum()))
    return execute


if __name__ == '__main__':
    run(output=OUT,builder=experiment)
