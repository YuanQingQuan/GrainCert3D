"""Gate B3: closed-loop ambiguity-driven adaptive sectioning vs uniform slicing.

Protocol (no new fitting -- frozen model + frozen tau only):
  start    : sections {0, mid, nz-1} measured
  iterate  : extract shell rows with current keep set; compute certified
             ambiguity per (gap, depth); measure the depth carrying the maximum
             ambiguity mass inside the highest-ambiguity gap;
  stop     : when budget K sections measured;
  evaluate : bounded_flow hidden angular error + total certified ambiguity,
             compared against uniform slicing with the same K on the same window.

Windows: BeladiFerrite (12) + AA6014_IA_interior (6) + SmallIN100 (1) at K = 9.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crystal as cr
import shell_model as sm
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import SIZE, track_sections
from expB_shell_dataset import extract_window, crop
from recon import known_slices
from section_flow import reconstruct_bounded

OUT = Path("results/expB")
ROWS = Path("data/processed/shell_test_rows")
BUDGET = 9


def uniform_keep(nz, k):
    if k < 2:
        raise ValueError
    pos = np.linspace(0, nz - 1, k).round().astype(int)
    pos = np.unique(pos)
    return pos


def hidden_angle(q, valid, ref_lab, pred_lab, keep):
    hidden = np.ones(q.shape[0], bool)
    hidden[keep] = False
    use = valid & hidden[:, None, None] & (ref_lab > 0) & (pred_lab > 0)
    if not use.any():
        return np.nan
    # orientation of prediction: majority of matched reference grain -- instead use
    # measured-section mean per grain like orientations_from_sections; here score
    # geometric wrong fraction plus angle of nearest-section copy as a proxy is NOT
    # acceptable, so compute exact orientation volume.
    return None  # replaced by exact scoring below


def score_reconstruction(q, valid, ref_lab, measured, tracks, keep, pred_lab):
    from section_flow import orientations_from_sections
    q_pred = orientations_from_sections(measured, tracks, keep, pred_lab)
    hidden = np.ones(q.shape[0], bool)
    hidden[keep] = False
    use = valid & hidden[:, None, None] & (ref_lab > 0) & (pred_lab > 0)
    if not use.any():
        return {"mean_angle": np.nan, "n_hidden": 0}
    ang = cr.misorientation_angle(q_pred[use], q[use])
    return {"mean_angle": float(ang.mean()), "n_hidden": int(use.sum())}


def adaptive_run(q, valid, ref_lab, model, freeze, budget=BUDGET, seedstart=None):
    nz = q.shape[0]
    keep = np.array([0, nz // 2, nz - 1])
    history = []
    while len(keep) < budget:
        packed, _, _ = extract_window(q, valid, ref_lab, (0, 0, 0), keep=keep)
        if not len(packed["correct1"]):
            break
        x = np.stack([packed[f].astype(np.float32) for f in freeze["features"]], axis=1)
        p = sm.apply_temperature(model.predict(x), freeze["temperature"])
        uncert = p < freeze["tau_crc"]
        # per-depth ambiguity density a(z) = uncertified fraction at that depth
        zpos = packed["z"].astype(int)
        nz = q.shape[0]
        count = np.zeros(nz)
        unc = np.zeros(nz)
        for z, u in zip(zpos, uncert):
            count[z] += 1
            unc[z] += float(u)
        density = np.zeros(nz)
        nzmask = count > 0
        density[nzmask] = unc[nzmask] / count[nzmask]
        # hidden depths with no extraction rows (no support) count as fully ambiguous
        hidden_depths = [z for z in range(1, nz - 1) if z not in keep]
        for z in hidden_depths:
            if count[z] == 0:
                density[z] = 1.0
        # principled placement: choose z* minimising sum_z density(z) * dist(z, keep+z*)
        best_z, best_obj = None, np.inf
        for zc in hidden_depths:
            meas = np.sort(np.append(keep, zc))
            obj = 0.0
            for z in range(nz):
                if z in meas or density[z] == 0:
                    continue
                d = np.min(np.abs(meas - z))
                obj += density[z] * d
            if obj < best_obj - 1e-9:
                best_obj, best_z = obj, zc
        if best_z is None:
            break
        zstar = best_z
        keep = np.sort(np.append(keep, zstar))
        history.append({"z": int(zstar), "obj": float(best_obj)})
    return keep, history


def eval_keep(q, valid, ref_lab, keep):
    measured = q[keep]
    avail = valid[keep]
    tracks = track_sections(measured, avail)
    q_pred, pred_lab = reconstruct_bounded(measured, tracks, keep, q.shape[:3], move=True)
    return score_reconstruction(q, valid, ref_lab, measured, tracks, keep, pred_lab)


def main():
    freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text())
    import lightgbm as lgb
    booster = lgb.Booster(model_file=freeze["model_file"])
    report = {}
    specimens = [("BeladiFerrite", "BeladiFerrite"), ("SmallIN100", "SmallIN100"),
                 ("AA6014_IA_interior", None)]
    for name, mat in specimens:
        print(f"[adaptive] {name}", flush=True)
        if mat:
            q, valid, ref_lab = load_volume(mat)
        else:
            with np.load("data/processed/AA6014_IA_interior.npz") as z:
                q, valid, ref_lab = z["quat"], z["mask"], z["lab"]
        res_u, res_a = [], []
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            qw, vw, rw = crop(q, origin), crop(valid, origin).astype(bool), crop(ref_lab, origin)
            key = f"{name}_w{origin[0]}_{origin[1]}_{origin[2]}"
            t0 = perf_counter()
            try:
                keep_a, hist = adaptive_run(qw, vw, rw, booster, freeze)
                sc_a = eval_keep(qw, vw, rw, keep_a)
                keep_u = uniform_keep(qw.shape[0], len(keep_a))
                sc_u = eval_keep(qw, vw, rw, keep_u)
                res_a.append(sc_a["mean_angle"])
                res_u.append(sc_u["mean_angle"])
                print(f"  {key}: adaptive={sc_a['mean_angle']:.3f} uniform={sc_u['mean_angle']:.3f} "
                      f"({perf_counter()-t0:.0f}s) picks={[h['z'] for h in hist]}", flush=True)
                report[key] = {"adaptive_angle": sc_a["mean_angle"], "uniform_angle": sc_u["mean_angle"],
                               "keep_adaptive": keep_a.tolist(), "keep_uniform": keep_u.tolist(),
                               "history": hist}
            except Exception as exc:
                print(f"  {key} failed: {exc}", flush=True)
                report[key] = {"error": str(exc)}
            (OUT / "adaptive_sectioning.json").write_text(json.dumps(report, indent=2, allow_nan=True))
        if res_a:
            print(f"[adaptive] {name}: mean adaptive={np.nanmean(res_a):.3f} uniform={np.nanmean(res_u):.3f}",
                  flush=True)
    # summary
    pairs = [(v["adaptive_angle"], v["uniform_angle"]) for v in report.values()
             if "adaptive_angle" in v and np.isfinite(v["adaptive_angle"])]
    if pairs:
        a = np.array([p[0] for p in pairs])
        u = np.array([p[1] for p in pairs])
        summary = {"n_windows": len(pairs), "adaptive_mean": float(a.mean()), "uniform_mean": float(u.mean()),
                   "improvement_frac": float((u - a).mean() / u.mean()), "wins": int((a < u).sum())}
        (OUT / "adaptive_summary.json").write_text(json.dumps(summary, indent=2))
        print("[adaptive] summary:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
