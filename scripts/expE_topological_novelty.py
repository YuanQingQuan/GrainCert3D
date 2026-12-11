"""expE: is hidden-layer error concentrated in 3D topological novelty, and does the certificate find it blind?
event voxel := true grain at hidden voxel absent from left OR right bounding measured section (hidden truth, scoring only)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import lightgbm as lgb
import shell_model as sm
from recon import known_slices
from expB_shell_test import specimen_registry
from expB_shell_dataset import crop
from expD_gradient_closure import parse_origin, specimen_of
from sklearn.metrics import roc_auc_score

freeze = json.loads(Path("_audit/shell_model_freeze.json").read_text())
booster = lgb.Booster(model_file=freeze["model_file"])
reg = specimen_registry(); cache = {}; out = {}
for path in sorted(Path("data/processed/shell_test_rows").glob("*.npz")):
    key = path.stem; name = specimen_of(key, reg)
    if name is None: continue
    if name not in cache: cache[name] = reg[name]["loader"]()
    q, valid, ref = cache[name]
    with np.load(path) as z: r = {k: z[k] for k in z.files}
    if not len(r["correct1"]): continue
    x = np.stack([r[f].astype(np.float32) for f in freeze["features"]], axis=1)
    p = sm.apply_temperature(booster.predict(x), freeze["temperature"])
    cert = p >= freeze["tau_crc"]
    rw = crop(ref, parse_origin(key)); keep = known_slices(rw.shape[0], 4)
    zs = r["z"].astype(int); g = r["ref_grain"].astype(int); wrong = ~r["correct1"].astype(bool)
    lo = keep[np.searchsorted(keep, zs) - 1]; hi = keep[np.searchsorted(keep, zs)]
    sets = {int(k): set(np.unique(rw[k]).tolist()) for k in keep}
    event = np.array([(gi not in sets[a]) or (gi not in sets[b]) for gi, a, b in zip(g, lo, hi)])
    out[key] = dict(event_frac=float(event.mean()), wrong_frac=float(wrong.mean()),
        wrong_rate_event=float(wrong[event].mean()) if event.any() else None,
        wrong_rate_persist=float(wrong[~event].mean()),
        share_of_errors_from_events=float((wrong & event).sum() / max(wrong.sum(), 1)),
        uncert_rate_event=float((~cert[event]).mean()) if event.any() else None,
        uncert_rate_persist=float((~cert[~event]).mean()),
        auroc_event=float(roc_auc_score(event, 1 - p)) if 0 < event.mean() < 1 else None)
    print(key, {k: round(v, 3) for k, v in out[key].items() if v is not None}, flush=True)
ks = list(out)
ef = np.array([out[k]["event_frac"] for k in ks]); wf = np.array([out[k]["wrong_frac"] for k in ks])
summ = {k2: float(np.nanmean([out[k][k2] if out[k][k2] is not None else np.nan for k in ks]))
        for k2 in out[ks[0]]}
summ["corr_eventfrac_wrongfrac_across_windows"] = float(np.corrcoef(ef, wf)[0, 1])
json.dump({"summary": summ, "per_window": out}, open("results/expE_topological_novelty.json", "w"), indent=2)
print("SUMMARY", json.dumps(summ, indent=1))
