"""Audit sample-frame ambiguity of the published ROGSH map on the fixed Beladi windows."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from exp4_external import sha256
from exp4_observed import cr
from exp7_al1050_labdct import cube
from exp7_beladi_axis_replay import DATA, OUTPUT as WINDOWS

COMMIT = '9fb97e16d01565f99c08491fa9c2efdd40872993'
RELEASE = Path('data/external/polymicros') / COMMIT
OUT = Path('results/exp4/polymicros_beladi_orientation_audit.json')


def euler(q):
    rot = cr.quat_to_matrix(np.asarray(q, dtype=np.float64))
    angle = cr.matrix_to_euler(rot)
    singular = np.hypot(rot[..., 0, 2], rot[..., 1, 2]) < 1e-10
    angle[singular, 0] = np.degrees(np.arctan2(rot[singular, 1, 0], rot[singular, 0, 0]))
    angle[singular, 2] = 0
    return np.radians(angle)


def from_euler(a):
    return cr.euler_to_quat(*np.degrees(a.T))


def summary(angle):
    return dict(mean_deg=float(np.mean(angle)), median_deg=float(np.median(angle)),
                p90_deg=float(np.quantile(angle, .9)), within_5deg=float(np.mean(angle <= 5)))


def main():
    files = [RELEASE / name for name in ('ROGSHUtils.py', 'GSHTrees/euler_432.npy', 'GSHTrees/rogsh_432.npy')]
    spec = importlib.util.spec_from_file_location('polymicros_rogsh_public', files[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The shipped Euler and ROGSH rows suffice to reconstruct the nearest-neighbour lookup.
    codec = module.ROGSH432.__new__(module.ROGSH432)
    ea, encoded = (np.load(p, allow_pickle=False) for p in files[1:])
    code_error = float(np.max(np.abs(codec.ROGSH(ea) - encoded)))
    assert code_error < 1e-10
    tree = cKDTree(encoded)
    template = np.array([[.345, .83, .52]])
    rotated = template + [np.pi / 2, 0, 0]
    witness = dict(euler_rad=template[0].tolist(), sample_z_rotation_deg=90,
                   max_abs_code_delta=float(np.max(np.abs(codec.ROGSH(template)-codec.ROGSH(rotated)))),
                   cubic_angle_deg=float(cr.misorientation_angle(from_euler(template), from_euler(rotated))[0]))
    assert witness['max_abs_code_delta'] < 1e-12 and witness['cubic_angle_deg'] > 30

    disk = json.loads(WINDOWS.read_text(encoding='utf-8'))
    assert disk['source_sha256'] == sha256(DATA)
    with np.load(DATA, allow_pickle=False) as block:
        volume = block['quat'], block['mask']
    rz = cr.euler_to_quat(np.arange(4) * 90., 0., 0.)
    rx = cr.euler_to_quat(0., 180., 0.)
    orbit = np.concatenate([rz, cr.quat_mul(rz, rx)])
    rows = []
    for record in disk['rows']:
        if record['native_stride'] != 4 or record['slice_normal'] != 'z':
            continue
        q, valid = cube(volume, record['origin_zyx'], 64)
        keep = np.asarray(record['keep'])
        nearest = keep[np.argmin(np.abs(np.arange(64)[:, None]-keep), axis=1)]
        hidden = valid.copy()
        hidden[keep] = False
        use = hidden & valid[nearest]
        truth, anchor = q[use], q[nearest][use]
        a = euler(truth)
        np.testing.assert_array_less(cr.misorientation_angle(from_euler(a), truth), .001)
        code = codec.ROGSH(a)
        distance, index = tree.query(code)
        decoded = from_euler(ea[index])
        best = np.full(len(truth), np.inf)
        choice = decoded.copy()
        for rotation in orbit:
            candidate = cr.quat_mul(rotation, decoded)
            error = cr.misorientation_angle(candidate, anchor)
            update = error < best
            choice[update], best[update] = candidate[update], error[update]
        alt = cr.quat_mul(rz[1], truth)
        code_delta = float(np.max(np.abs(code - codec.ROGSH(euler(alt)))))
        assert code_delta < 1e-9
        row = dict(origin_zyx=record['origin_zyx'], keep=keep.tolist(), hidden_count=int(use.sum()),
                   max_abs_rotated_code_delta=code_delta, z90_disorientation=summary(cr.misorientation_angle(truth, alt)),
                   nearest_section=summary(cr.misorientation_angle(truth, anchor)),
                   lookup_on_exact_hidden_codes=summary(cr.misorientation_angle(truth, decoded)),
                   anchored_lookup_on_exact_hidden_codes=summary(cr.misorientation_angle(truth, choice)),
                   lookup_code_residual_median=float(np.median(distance)))
        rows.append(row)
        print(row['origin_zyx'], row['lookup_on_exact_hidden_codes']['mean_deg'],
              row['anchored_lookup_on_exact_hidden_codes']['mean_deg'], flush=True)
    assert len(rows) == 12
    result = dict(complete=True, scope='representation diagnostic using exact hidden ROGSH, no diffusion inference',
                  commit=COMMIT, inputs={str(p): sha256(p) for p in (*files, DATA, WINDOWS, Path(__file__))},
                  table_rows=len(ea), max_abs_reencoded_table_delta=code_error, witness=witness, rows=rows)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
