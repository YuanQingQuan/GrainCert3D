"""ExpL step 8 (HCP): the ordinary point-reconstruction metrics of the frozen pipeline with the sectioning replaced.

Amendment 8 replaced the hexagonal 5 deg grain sectioning by a 2 deg one after the voxel error on the HCP windows
turned out to be a candidate-coverage problem.  This script measures what that does to the usual point-reconstruction
metrics -- class accuracy, mean angular error, strict interface-face F1 -- exactly as expF_blind_test.py computes
them, for the transport winner (cand0) and the gated network, on the five HCP calibration windows and the blind window.
For hex5 the blind numbers must reproduce results/expF/blind_test_full.json.
Usage: python scripts/expL_hcp_pointmetrics.py hex5 hex2
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
import metrics as mx
import symm_shell_3d as s3d
from expB_shell_dataset import endpoint_reference_map
from expF_blind_test import reconstruct_orientations
from expG_core import GATE, window_context
from expJ_bnd_dump import frozen_model, infer, jobs_blind, jobs_hcp
from expL_hcp_fix import tracks_for
from grains import segment_grains
from hexagonal import HEX_SYM_QUATS, disorientation as hex_miso


def point_metrics(job, variant, model, device):
    q, valid, ref_lab, crystal, material, origin = job
    qw, vw, rw, keep, _, _ = window_context(q, valid, ref_lab, origin, HEX_SYM_QUATS)
    measured = qw[keep].copy()
    measured[~vw[keep]] = (1, 0, 0, 0)
    avail = vw[keep]
    tracks = tracks_for(variant, measured, avail)
    ref_map = endpoint_reference_map(tracks, rw, keep)
    recs, _, qg = s3d.extract_gap_tensors(measured, avail, keep, crystal="hexagonal", ref_lab=rw, ref_map=ref_map, tracks=tracks)
    probs_all = infer(model, device, recs)
    lab = {"cand0": np.zeros(vw.shape, np.int32), "gated": np.zeros(vw.shape, np.int32)}
    for lab_ in lab.values():
        lab_[keep] = tracks
    hit = {"cand0": [], "gated": []}
    for r, probs in zip(recs, probs_all):
        lo, hi = r["lo"], r["hi"]
        p4 = probs[..., :4]
        k_best = p4.argmax(axis=-1)
        p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
        pred_k = np.where((p_best - p4[..., 0]) >= GATE, k_best, 0)
        gid = np.take_along_axis(r["cand_ids"], pred_k[..., None], axis=-1)[..., 0]
        sup, vt = r["support"], r["valid_tgt"]
        lab["cand0"][lo + 1:hi] = np.where(sup, r["cand_ids"][..., 0], 0)
        lab["gated"][lo + 1:hi] = np.where(sup, gid, 0)
        hit["cand0"].append(r["correct1"][vt])
        hit["gated"].append((pred_k[vt] == r["target_cls"][vt]).astype(np.float32))
    hidden = np.ones(vw.shape, bool)
    hidden[keep] = False
    out = {}
    for name in lab:
        qq = reconstruct_orientations(measured, tracks, keep, lab[name], "hexagonal")
        common = vw & (rw > 0) & (lab[name] > 0)
        use = hidden & common
        seg, _ = segment_grains(qq, common, threshold=5.0, min_voxels=16, sym_quats=HEX_SYM_QUATS)
        out[name] = {"acc": float(np.concatenate(hit[name]).mean()),
                     "ang": float(hex_miso(qq[use], qw[use]).mean()),
                     "strict_f1": float(mx.interface_face_scores(seg, rw, common, hidden)["exact_f1_micro"]),
                     "scored": float(use.sum() / max((hidden & vw & (rw > 0)).sum(), 1))}
    return out


def main():
    variants = sys.argv[1:]
    model, device = frozen_model()
    res = {}
    jobs = {("cal", k): v for k, v in jobs_hcp()}
    jobs.update({("blind", k): v for k, v in dict(jobs_blind()).items() if v[3] == "hexagonal"})
    for variant in variants:
        for (group, key), job in jobs.items():
            res.setdefault(variant, {})[f"{group}/{key}"] = point_metrics(job, variant, model, device)
            print(variant, group, key, res[variant][f"{group}/{key}"], flush=True)
    stored = json.loads(Path("results/expF/blind_test_full.json").read_text(encoding="utf-8"))["specimens"]
    if "hex5" in res:
        b = next(iter({k: v for k, v in res["hex5"].items() if k.startswith("blind/")}.values()))
        s = stored["Ti64BisQue"]["pooled"] if "pooled" in stored["Ti64BisQue"] else stored["Ti64BisQue"]
        d = max(abs(b["gated"]["acc"] - s["acc_symm"]), abs(b["gated"]["ang"] - s["ang_symm"]), abs(b["gated"]["strict_f1"] - s["strict_f1_symm"]),
                abs(b["cand0"]["acc"] - s["acc_base"]), abs(b["cand0"]["ang"] - s["ang_base"]), abs(b["cand0"]["strict_f1"] - s["strict_f1_base"]))
        print(f"consistency (hex5, blind window, vs results/expF/blind_test_full.json): max abs diff {d:.2e}")
        assert d < 1e-6, "hex5 does not reproduce the frozen blind-test point metrics"
    print("\npoint-reconstruction metrics (gated network | transport winner cand0): class accuracy, mean angular error deg, strict interface-face F1")
    for variant in variants:
        print(f"  {variant}")
        for group in ("cal", "blind"):
            for k, r in res[variant].items():
                if k.startswith(group):
                    print(f"    {k:26s} acc {r['gated']['acc']:.4f} | {r['cand0']['acc']:.4f}   ang {r['gated']['ang']:.3f} | {r['cand0']['ang']:.3f}   F1 {r['gated']['strict_f1']:.4f} | {r['cand0']['strict_f1']:.4f}")
    json.dump(res, open("results/expL/hcp_point_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
