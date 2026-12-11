"""Independent local training of the public QRBSA architecture for a Beladi replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

from exp4_external import sha256
from exp4_observed import cr, mx, track_sections
from exp4_section_flow import sampled_c2
from exp7_al1050_labdct import cube
from exp7_beladi_axis_replay import DATA, OUTPUT as WINDOWS
from exp7_frozen_4x_grain_geometry import components, contact_pairs, score_geometry, shapes
from grains import segment_grains
from section_flow import reconstruct_bounded

COMMIT = '2203058b2c6aa7d246448d7749f2fb2047c7cb12'
SOURCE = Path('data/external/qrbsa') / COMMIT
TRAIN = tuple(Path('data/processed') / f'{name}.npz' for name in ('PureIron_full', 'E309L_full'))
OUT = Path('results/exp4/qrbsa_beladi_local_training.json')
MODEL = OUT.with_suffix('.pt')
SEED = 18074
STEPS = 384


def load(path):
    with np.load(path, allow_pickle=False) as d:
        return d['quat'], d['mask']


def canonical(q):
    flat = q.reshape(-1, 4)
    sym = cr.CUBIC_SYM_QUATS
    scalar = flat[:, :1] * sym[:, 0] - flat[:, 1:] @ sym[:, 1:].T
    index = np.abs(scalar).argmax(axis=1)
    representative = cr.quat_mul(flat, sym[index])
    representative *= np.where(representative[:, :1] < 0, -1, 1)
    return representative.reshape(q.shape).astype(np.float32)


def batch(data, rng):
    orientations, masks = [], []
    for example in range(4):
        q, valid = data[example % len(data)]
        normal = 1 + int(rng.integers(2))
        z = int(rng.integers(q.shape[0] - 31))
        i = int(rng.integers(q.shape[normal]))
        start = int(rng.integers(q.shape[3-normal] - 15))
        box = [slice(z, z+32), None, None]
        box[normal], box[3-normal] = i, slice(start, start+16)
        orientations.append(q[tuple(box)])
        masks.append(valid[tuple(box)])
    y = torch.as_tensor(canonical(np.stack(orientations)), device='cuda').permute(0, 3, 1, 2).contiguous()
    mask = torch.as_tensor(np.stack(masks), device='cuda')
    y = torch.where(mask[:, None], y, y.new_tensor([1, 0, 0, 0])[None, :, None, None])
    return y, mask


def train(model):
    rng = np.random.default_rng(SEED)
    data = [load(p) for p in TRAIN]
    updated = torch.optim.AdamW(model.parameters(), lr=2e-4)
    symmetry = torch.as_tensor(cr.CUBIC_SYM_QUATS.astype(np.float32), device='cuda')
    start = perf_counter()
    history = []
    for i in range(STEPS):
        y, mask = batch(data, rng)
        updated.zero_grad(set_to_none=True)
        prediction = F.normalize(model(y[:, :, ::4, :]), dim=1)
        mask[:, ::4] = False
        a = prediction.permute(0, 2, 3, 1)[mask]
        b = y.permute(0, 2, 3, 1)[mask]
        aw, ax, ay, az = b.unbind(-1)
        sw, sx, sy, sz = symmetry.unbind(-1)
        wa, xa, ya, za = (v[:, None] for v in (aw, ax, ay, az))
        equivalent = torch.stack((wa*sw-xa*sx-ya*sy-za*sz, wa*sx+xa*sw+ya*sz-za*sy,
                                  wa*sy-xa*sz+ya*sw+za*sx, wa*sz+xa*sy-ya*sx+za*sw), dim=-1)
        loss = (1 - torch.einsum('nd,nsd->ns', a, equivalent).abs().amax(1)).mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        updated.step()
        if (i+1) % 32 == 0:
            history.append([i+1, float(loss.detach())])
            print(history[-1], round(perf_counter()-start, 1), flush=True)
    return dict(seconds=perf_counter()-start, curve=history, peak_bytes=torch.cuda.max_memory_allocated())


@torch.inference_mode()
def network_prediction(model, measured, normal):
    planes = np.moveaxis(canonical(measured), normal, 0)
    predictions = []
    for chunk in np.array_split(planes, 16):
        a = torch.as_tensor(chunk, device='cuda').permute(0, 3, 1, 2).contiguous()
        p = model(a)
        assert p.shape[2] == 4 * a.shape[2]
        predictions.append(F.normalize(p, dim=1).permute(0, 2, 3, 1).cpu().numpy())
    return np.moveaxis(np.concatenate(predictions), 0, normal)[:61].copy()


def evaluate(model):
    archive = json.loads(WINDOWS.read_text(encoding='utf-8'))
    assert sha256(DATA) == archive['source_sha256']
    with np.load(DATA, allow_pickle=False) as d:
        arrays = d['quat'], d['mask'], d['lab']
    rows = []
    keep = np.arange(0, 61, 4)
    for row in archive['rows']:
        if row['slice_normal'] != 'z' or row['native_stride'] != 4:
            continue
        assert row['keep'][:-1] == keep.tolist()
        q, valid, truth = (x[:61] for x in cube(arrays, row['origin_zyx'], 64))
        assert valid[keep].all()
        measured = q[keep].copy()
        visible_labels = track_sections(measured, valid[keep])
        bounded_q, bounded_lab = reconstruct_bounded(measured, visible_labels, keep, valid.shape, move=True)
        nearest = keep[np.argmin(np.abs(np.arange(61)[:, None]-keep), axis=1)]
        candidates = {'bounded_flow': bounded_q, 'nearest': q[nearest]}
        for normal in (1, 2):
            field = network_prediction(model, measured, normal)
            field[keep] = measured
            candidates[f'qrbsa_{normal}'] = field
        hidden = np.ones(valid.shape, dtype=bool)
        hidden[keep] = False
        common = valid & (truth > 0) & (bounded_lab > 0)
        use = hidden & common
        reference = components(np.where(common, truth, 0), connectivity=1)
        spacing = archive['spacing_um_zyx']
        edges, size = contact_pairs(reference, hidden), shapes(reference, hidden, spacing)
        ref_c2 = sampled_c2(truth, common, hidden)
        scores = {}
        for name, field in candidates.items():
            np.testing.assert_array_equal(field[keep], measured)
            # Apply the same segmenter to every arm, including the physical baseline.
            labels, _ = segment_grains(field, common, threshold=5., min_voxels=16)
            assert np.array_equal(labels > 0, common)
            delta = sampled_c2(labels, common, hidden) - ref_c2
            angle = cr.misorientation_angle(field[use], q[use])
            scores[name] = dict(hidden_deg=float(angle.mean()), p90_deg=float(np.percentile(angle, 90)),
                                strict_f1=mx.interface_face_scores(labels, truth, common, hidden)['exact_f1_micro'],
                                c2_rmse_zyx=np.sqrt(np.mean(delta**2, axis=1)).tolist(),
                                **score_geometry(labels, reference, common, hidden, spacing, edges, size))
        rows.append(dict(origin_zyx=row['origin_zyx'], hidden_count=int(use.sum()), scores=scores))
        print(row['origin_zyx'], {k:round(v['hidden_deg'], 3) for k,v in scores.items()}, flush=True)
    assert len(rows) == 12
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(SOURCE.resolve()))
    from model.qrbsa_1d import QRBSA_1D

    assert torch.cuda.is_available()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    model = QRBSA_1D(SimpleNamespace(n_feats=128, n_resblocks=10, n_colors=4, scale=4)).cuda()
    inputs = {str(p): sha256(p) for p in (*TRAIN, DATA, WINDOWS, Path(__file__), SOURCE/'model/qrbsa_1d.py')}
    if args.score_only:
        payload = torch.load(MODEL, weights_only=True, map_location='cpu')
        training_inputs = payload['inputs']
        assert {p:d for p,d in training_inputs.items() if p != str(Path(__file__))} == {
            p:d for p,d in inputs.items() if p != str(Path(__file__))}
        torch.nn.Module.load_state_dict(model, payload['state_dict'], strict=True)
        info = payload['training']
    else:
        training_inputs = inputs
        with threadpool_limits(limits=2):
            info = train(model)
        torch.save(dict(inputs=inputs, training=info, state_dict=model.state_dict()), MODEL)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with threadpool_limits(limits=2):
        rows = evaluate(model)
    result = dict(complete=True, scope='local supervised training of public architecture, no released weights',
                  code_commit=COMMIT, inputs=inputs, training_inputs=training_inputs, checkpoint_sha256=sha256(MODEL),
                  seed=SEED, steps=STEPS, device=torch.cuda.get_device_name(), training=info,
                  peak_inference_bytes=torch.cuda.max_memory_allocated(), inference_and_scoring_seconds=perf_counter()-start,
                  keep=list(range(0, 61, 4)), rows=rows)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
