"""ExpH step 3 (amendment 1c, descriptive): is the S_v interval informative?

For every blind window, the S_v interval of the frozen protocol (boundary-face fraction of hidden-hidden
adjacencies: min = faces between two certified voxels with different grains, max = every face that touches an
uncertified voxel or two different grains) is recomputed for
  * the frozen expF voxel certificate (tau = 0.5150)      -- must reproduce expF's own sv_report
  * the SA-CRC voxel certificate at alpha = 0.10 / 0.05  -- thresholds from the frozen / amended evaluation
and compared with a placement null model: the SAME number of ambiguous voxels placed uniformly at random over
the hidden voxels (mean over N_PERM permutations).  An interval that only reflects how many voxels are left
ambiguous looks like the null; an informative one is much narrower.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import window_grid
from expB_shell_dataset import crop, endpoint_reference_map
from expB_shell_test import specimen_registry
from expG_certify import FROZEN
from expG_core import GATE, window_context
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation

OUT = Path("results/expH")
OUT.mkdir(exist_ok=True)
N_PERM = 50
SPECIMENS = [("BeladiFerrite", "cubic"), ("AA6014_IA_interior", "cubic"), ("AA6014_NoIA", "cubic"),
             ("SmallIN100", "cubic"), ("Al1050", "cubic"), ("Ti64BisQue", "hexagonal")]


def sv_counts(hidden: np.ndarray, ambig: np.ndarray, lab: np.ndarray, ref: np.ndarray) -> tuple[int, int, int, int]:
    n_pair = n_true = n_min = n_max = 0
    for ax in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        ok = hidden[a] & hidden[b]
        if not ok.any():
            continue
        diff = lab[a][ok] != lab[b][ok]
        amb = ambig[a][ok] | ambig[b][ok]
        n_pair += int(ok.sum())
        n_true += int((ref[a][ok] != ref[b][ok]).sum())
        n_min += int((diff & ~amb).sum())
        n_max += int((diff | amb).sum())
    return n_pair, n_true, n_min, n_max


def as_interval(counts) -> dict:
    n_pair, n_true, n_min, n_max = counts
    return {"sv_true": n_true / n_pair, "sv_min": n_min / n_pair, "sv_max": n_max / n_pair,
            "covered": bool(n_min <= n_true <= n_max), "n_pair": int(n_pair)}


@torch.inference_mode()
def main():
    device = torch.device("cuda")
    ckpt = Path(FROZEN["model_ckpt"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == FROZEN["model_sha256"]
    model = s3d.SymmShell3DNet(dim=FROZEN["dim"], n_blocks=FROZEN["n_blocks"], topk=FROZEN["topk"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    pre = json.loads(Path("results/expG/blind_sa_cert.json").read_text())["rows"]
    amd = json.loads(Path("results/expH/blind_amendment.json").read_text())["rows"]
    expF_sv = json.loads(Path("results/expF/blind_test_full.json").read_text())["sv_report"]
    reg = specimen_registry()
    rng = np.random.default_rng(20261205)
    report, max_repro_diff = {}, 0.0
    for name, crystal in SPECIMENS:
        q, valid, ref_lab = reg[name]["loader"]()
        miso_hex = crystal == "hexagonal"
        sym_quats = HEX_SYM_QUATS if miso_hex else None
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
            qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref_lab, origin, sym_quats)
            ref_map = endpoint_reference_map(tracks, rw, keep)
            recs, _, _ = s3d.extract_gap_tensors(measured, vw[keep], keep, crystal=crystal, ref_lab=rw, ref_map=ref_map, tracks=tracks)
            lab = np.zeros(vw.shape, np.int64)        # chosen grain on hidden voxels only (kept slices are not part of S_v)
            hidden = np.zeros(vw.shape, bool)
            p_all = np.full(vw.shape, -1.0, np.float32)
            for r in recs:
                cf = torch.from_numpy(r["cand_feats"][None]).to(device)
                gf = torch.from_numpy(r["glob_feats"][None]).to(device)
                cid = torch.from_numpy(r["cand_ids"][None]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = model(cf, gf, cid)[0].float().cpu().numpy()
                p = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
                p /= p.sum(axis=-1, keepdims=True)
                p4 = p[..., :4]
                k_best = np.argmax(p4, axis=-1)
                p_best = np.take_along_axis(p4, k_best[..., None], axis=-1)[..., 0]
                swapped = (p_best - p4[..., 0]) >= GATE
                pred_k = np.where(swapped, k_best, 0)
                lo, hi, vt = r["lo"], r["hi"], r["valid_tgt"]
                gid = np.take_along_axis(r["cand_ids"], pred_k[..., None], axis=-1)[..., 0]
                lab[lo + 1:hi] = np.where(vt, gid, 0)
                p_all[lo + 1:hi] = np.where(vt, np.where(swapped, p_best, p4[..., 0]), -1.0)
                hidden[lo + 1:hi] = vt
            assert (hidden == (lab > 0)).all() and (hidden == (p_all >= 0)).all()
            taus = {"expF": 1.0 - FROZEN["tau_vox_crc"]}
            for tag in ("10", "05"):
                taus[f"SA{tag}"] = (amd if name == "Ti64BisQue" else pre)[key][f"sa{tag}_sqrt_tau"]
            row = {"n_hidden": int(hidden.sum())}
            for arm, tau_err in taus.items():
                amb = hidden & ~(p_all >= 1.0 - tau_err)
                itv = as_interval(sv_counts(hidden, amb, lab, rw))
                itv["ambiguous_frac"] = float(amb.sum() / hidden.sum())
                row[arm] = itv
                # placement null: same number of ambiguous voxels, uniformly random over the hidden voxels
                idx = np.flatnonzero(hidden)
                k = int(amb.sum())
                null_min, null_max = [], []
                for _ in range(N_PERM):
                    pick = idx[np.argpartition(rng.random(len(idx)), k)[:k]] if 0 < k < len(idx) else idx[:k]
                    amb_r = np.zeros(hidden.shape, bool)
                    amb_r.flat[pick] = True
                    c = sv_counts(hidden, amb_r, lab, rw)
                    null_min.append(c[2] / c[0])
                    null_max.append(c[3] / c[0])
                row[arm]["null_sv_min"] = float(np.mean(null_min))
                row[arm]["null_sv_max"] = float(np.mean(null_max))
            max_repro_diff = max(max_repro_diff, abs(row["expF"]["sv_min"] - expF_sv[key]["sv_min"]),
                                 abs(row["expF"]["sv_max"] - expF_sv[key]["sv_max"]), abs(row["expF"]["sv_true"] - expF_sv[key]["sv_true"]))
            report[key] = row
            print(f"[sv] {key}: " + " | ".join(f"{arm}: [{row[arm]['sv_min']:.3f},{row[arm]['sv_max']:.3f}] true {row[arm]['sv_true']:.3f} null width {row[arm]['null_sv_max'] - row[arm]['null_sv_min']:.3f}" for arm in taus), flush=True)
    print(f"\nreproduction of expF sv_report: max abs diff = {max_repro_diff:.2e}")
    print("\n" + "=" * 112)
    print(f"{'arm':6s} {'specimen':>20s} {'n':>2s} {'covered':>8s} {'ambig%':>6s} {'min/true':>8s} {'max/true':>8s} {'span':>6s} {'null span':>9s} {'span ratio':>10s} {'truth pos':>9s}")
    for arm in ("expF", "SA10", "SA05"):
        for name, _ in SPECIMENS:
            rs = [r[arm] for k, r in report.items() if k.split("_w")[0] == name]
            t = np.array([r["sv_true"] for r in rs]); lo = np.array([r["sv_min"] for r in rs]); hi = np.array([r["sv_max"] for r in rs])
            span = (hi - lo) / t
            null = np.array([r["null_sv_max"] - r["null_sv_min"] for r in rs]) / t
            pos = (t - lo) / np.maximum(hi - lo, 1e-12)
            print(f"{arm:6s} {name:>20s} {len(rs):2d} {sum(r['covered'] for r in rs):>3d}/{len(rs):<4d} {100 * np.mean([r['ambiguous_frac'] for r in rs]):6.1f} "
                  f"{np.mean(lo / t):8.3f} {np.mean(hi / t):8.3f} {np.mean(span):6.3f} {np.mean(null):9.3f} {np.mean(null / span):10.1f} {np.median(pos):9.3f}")
    json.dump({"n_perm": N_PERM, "expF_reproduction_max_abs_diff": max_repro_diff, "rows": report},
              open(OUT / "sv_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
