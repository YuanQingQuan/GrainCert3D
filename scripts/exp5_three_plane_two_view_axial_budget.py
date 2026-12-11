"""Require two independent held-out planes to agree on the sign of a budget correction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from exp5_three_plane_directional_merge_order import build_partition_family
from exp5_three_plane_exact_directional_budgets import PairBudget, added_counts, band_counts, main, replay, signed_counts
from exp5_three_plane_fixed_directional_dose_replay import DOSE
from exp5_three_plane_frozen_specimen_transfer import OUT as SPECIMENS, load_center
from exp5_three_plane_heldout_chord_selection import validation_pairs
from exp5_three_plane_hidden_boundary_ranking import save, split_with_faces
from exp5_three_plane_observed_split_merge import merge, metrics

OUT = Path('results/exp5/three_plane_two_view_axial_budget.json')
ORACLE_OUT = Path('results/exp5/three_plane_two_view_same_site_oracle.json')
MIN_PAIRS = 32
MIN_LINES = 2


def infer_correction(base, positions, pairs, *, endpoints_only=False):
    residual = np.zeros((6,3),dtype=np.int64)
    counts = np.zeros_like(residual)
    lines = [[set() for _ in range(3)] for _ in range(6)]
    faces = [base.take(p,axis=i) for i,p in enumerate(positions)]
    boundaries = {}
    for normal,axis,direction,lag,line,start,observed in pairs:
        key = (normal,axis)
        plane = faces[normal] if axis==1 else faces[normal].T
        if endpoints_only:
            expected = plane[line,start] == plane[line,start+lag]
        else:
            if key not in boundaries:
                boundaries[key] = np.pad(np.cumsum(plane[:,:-1]!=plane[:,1:],axis=1),((0,0),(1,0)))
            prefix = boundaries[key]
            expected = prefix[line,start] == prefix[line,start+lag]
        band = 2*direction + int(lag>=19)
        residual[band,normal] += int(observed.sum()) - int(expected.sum())
        counts[band,normal] += len(line)
        lines[band][normal].update(line.tolist())
    supported = (counts >= MIN_PAIRS) & (np.array([[len(x) for x in row] for row in lines]) >= MIN_LINES)
    correction = np.zeros(6,dtype=float)
    available = np.zeros(6,dtype=bool)
    directions = np.zeros(6,dtype=bool)
    for band in range(6):
        idx = np.flatnonzero(supported[band])
        if len(idx) != 2:
            continue
        available[band] = True
        observed = residual[band,idx] / counts[band,idx]
        if np.prod(observed) <= 0:
            continue
        directions[band] = True
        correction[band] = observed[np.argmin(abs(observed))]
    return correction, dict(pair_counts=counts.tolist(), observed_minus_predicted_chords=residual.tolist(),
                            line_counts=[[len(x) for x in row] for row in lines],
                            two_view_support=available.tolist(), same_sign=directions.tolist())


def experiment(sampled, heldout, hidden, prediction_hidden, prior, *, include_fixed=False):
    pairs = validation_pairs(sampled,heldout)

    def execute(pred,cuts,sections,seen,positions,truth,common,_):
        base,split,order,denied,plans,_ = build_partition_family(pred,cuts,sections,seen,positions,prediction_hidden)
        graph,available,totals = band_counts(base,split,prediction_hidden)
        signed,diagnostic = infer_correction(base,positions,pairs)
        limit = available + np.rint(signed*totals).astype(np.int64)
        unsupported_target = limit<0
        cap = np.maximum(limit,0)
        budget = round(DOSE*min(map(len,plans.values())))
        proposed = order['axial_to_diagonal_cost']
        candidates = {'base':base,'split':split}
        audit = {}
        for k,capacity in (('base_upper_bound',available),('observation_corrected',cap)):
            accounting=PairBudget(graph,capacity)
            labels,accepted=merge(split,base,proposed,denied,budget,accept=accounting)
            assert added_counts(split,labels,prediction_hidden)==accounting.used.tolist()
            candidates[k]=labels
            audit[k]=dict(accepted=len(accepted),rejected=accounting.rejected,pair_counts=accounting.used.tolist(),
                          limits=capacity.tolist())
        matched=audit['observation_corrected']['accepted']
        candidates['matched_order'], accepted=merge(split,base,proposed,denied,matched)
        assert len(accepted)==matched
        if include_fixed:
            candidates['fixed_direction'], accepted=merge(split,base,proposed,denied,budget)
            assert len(accepted)==budget
        scores={k:metrics(labels,truth,common,hidden) for k,labels in candidates.items()}
        if prior is not None:
            assert scores['base']==prior['scores']['base'] and scores['split']==prior['scores']['0.0']
        true_sign=signed_counts(base,common,truth,hidden)
        return dict(scores=scores,cap_audit=audit,correction=signed.tolist(),
                    split_already_above_adjusted_target=unsupported_target.tolist(),
                    signed_truth_audit=true_sign, **diagnostic)
    return execute


def same_site_oracle(actual):
    def factory(sampled,heldout,hidden,_prediction_hidden,prior):
        pairs = validation_pairs(sampled,heldout)

        def execute(pred,cuts,sections,seen,positions,truth,common,_):
            base = split_with_faces(pred,[np.zeros_like(c,dtype=bool) for c in cuts])
            measured_planes = [truth.take(p,axis=i) for i,p in enumerate(actual)]
            oracle_pairs = []
            for normal,axis,direction,lag,line,start,_ in pairs:
                ref = measured_planes[normal] if axis==1 else measured_planes[normal].T
                left,right = ref[line,start],ref[line,start+lag]
                use = (left>0) & (right>0)
                oracle_pairs.append((normal,axis,direction,lag,line[use],start[use],(left==right)[use]))
            correction,audit = infer_correction(base,positions,oracle_pairs,endpoints_only=True)
            assert metrics(base,truth,common,hidden)==prior['scores']['base']
            return dict(correction=correction.tolist(), signed_truth_audit=signed_counts(base,common,truth,hidden),
                        cap_audit={}, **audit)
        return execute
    return factory


def audit_oracle():
    source = json.loads(SPECIMENS.read_text(encoding='utf-8'))
    assert source['complete']
    output = []
    for row in source['rows']:
        arrays = load_center(row['specimen'],row['origin_zyx'])
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]==row['sha256']
        result = replay(arrays,row,observation_experiment=same_site_oracle(row['actual']))
        output.append(dict(specimen=row['specimen'], **result))
        print(row['specimen'],result['correction'],flush=True)
    assert len(output)==4
    save(output,True,ORACLE_OUT)


if __name__ == '__main__':
    if '--same-site-oracle' in sys.argv[1:]:
        audit_oracle()
    else:
        main(observation_experiment=experiment,output=OUT)
