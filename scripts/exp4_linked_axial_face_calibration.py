"""Calibrate axial face priors from visible-only wider-gap replays."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits

from exp4_linked_axial_relocation import evaluate
from exp4_linked_endpoint_area import external_cases
from exp4_linked_observed_transfer_rank import fit_rule, frozen_source, transfer_cases
from exp4_observed import cr, rc, track_sections
from linked_endpoint_area import gap_costs


OUTPUT = Path("results/exp4/linked_endpoint_axial_face_calibration.json")
MISO = 5.


def boundary_distance(field, support):
    edge = np.zeros(field.shape, bool)
    for dim in (0, 1):
        a = [slice(None)]*2
        b = a.copy()
        a[dim], b[dim] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        contact = (field[a] > 0) & (field[b] > 0) & (field[a] != field[b])
        edge[a] |= contact
        edge[b] |= contact
    return ndi.distance_transform_edt(~edge)[support] if edge.any() else np.full(support.sum(), max(field.shape))


def edge_features(volume, dense, support):
    width = len(volume)-1
    ids = volume[:, support]
    end_a, end_b = ids[0], ids[-1]
    margins = np.zeros(ids.shape)
    if len(dense) > 1:
        pair = np.partition(dense, 1, axis=0)[:2]
        margins[1:-1] = pair[1] - pair[0]
    da, db = [boundary_distance(v, support) for v in (volume[0], volume[-1])]
    position = ((np.arange(width)+.5)/width)[:, None]
    common = (
        (end_a > 0), (end_b > 0), (end_a != end_b) & (end_a > 0) & (end_b > 0),
        np.minimum(da/width, 4), np.minimum(db/width, 4),
    )
    fields = (
        (ids[:-1] > 0) & (ids[1:] > 0) & (ids[:-1] != ids[1:]),
        margins[:-1]/width, margins[1:]/width, position,
        ids[:-1] == end_a, ids[1:] == end_b, *common,
    )
    return np.stack([np.broadcast_to(v, (width, ids.shape[1])) for v in fields], axis=-1)


def calibration_source():
    name, origin, (q, valid, _), _ = next(external_cases())
    assert name == "PureIron"
    samples, responses, gaps = [], [], 0
    for axis in range(3):
        arr, mask = [np.moveaxis(x, axis, 0) for x in (q, valid)]
        keep = rc.known_slices(len(mask), 4)
        visible = arr[keep].copy()
        indexed = mask[keep]
        visible[~indexed] = (1, 0, 0, 0)
        for spacing in (2, 3):
            for phase in range(spacing):
                retained = np.arange(phase, len(keep), spacing)
                if len(retained)<2:
                    continue
                tracks = track_sections(visible[retained], indexed[retained])
                for idx, lo, hi, _, support, grains, _, _, dense in gap_costs(tracks, keep[retained]):
                    part = np.zeros((hi-lo+1,*support.shape),dtype=tracks.dtype)
                    part[[0,-1]] = tracks[idx:idx+2]
                    part[1:-1, support] = grains[dense.argmin(axis=0)]
                    features = edge_features(part, dense, support)
                    first, last = retained[idx:idx+2]
                    for i in range(first,last):
                        j = keep[i]-lo
                        k = keep[i+1]-lo
                        valid_pair = indexed[i][support] & indexed[i+1][support]
                        if not valid_pair.any():
                            continue
                        # Label the midpoint of the measured interval using only those two measured quaternions.
                        mid = (j+k-1)//2
                        a = visible[i][support][valid_pair]
                        b = visible[i+1][support][valid_pair]
                        samples.append(features[mid,valid_pair])
                        responses.append(cr.misorientation_angle(a,b)>MISO)
                    gaps += 1
    x,y = np.concatenate(samples), np.concatenate(responses)
    model = fit_rule(x,y)
    assert model is not None

    def predict(part, costs, support):
        feature = edge_features(part,costs,support)
        return model.predict_proba(feature.reshape(-1, feature.shape[-1]))[:,1].reshape(feature.shape[:2])

    return predict, {"specimen":name,"origin":origin,"visible_examples":len(y),"positive_examples":int(y.sum()),
                     "pseudo_gaps":gaps,"coarse_positive_threshold_deg":MISO}


def main():
    with threadpool_limits(limits=2):
        model, donor_source = frozen_source()
        face_model, face_source = calibration_source()
    output={"frozen_source":donor_source,"face_source":face_source,"windows":[]}
    for name,origin,arrays,_ in transfer_cases():
        rows=[]
        output["windows"].append({"specimen":name,"origin":origin,"rows":rows,
                                  "source_sha256":[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]})
        for axis in range(3):
            with threadpool_limits(limits=2):
                row=evaluate(*arrays,axis,model,face_model=face_model)
            rows.append(row)
            print(name,origin,row["slice_normal"],row["relocations"],
                  round(row["metrics"]["face_probability"]["face_f1"],6),flush=True)
    temp=OUTPUT.with_suffix(".tmp")
    temp.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(OUTPUT)


if __name__=="__main__":
    main()
