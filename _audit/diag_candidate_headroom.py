"""Candidate-set ceiling on the DEV windows (diagnostic only; hidden truth used post hoc, never for selection).

For each dev window and three selectors over the SAME top-4 candidate tensors:
  base    : always cand0 (= bounded_flow transport winner)
  oracle  : the true candidate whenever it is inside the top-4 set, else cand0
  anti    : a wrong non-zero candidate whenever one exists (worst case, for scale)
report voxel accuracy, mean angular error and strict face F1.  This bounds what ANY selector over the
top-4 family can reach, and separates "truth not in set" from "in set but mis-ranked".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

from expF_dev_and_freeze import DEV, eval_window_reconstruction, load_cached_window

meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text())
rows = []
for k in sorted(meta):
    recs, keep, _ = load_cached_window(Path(meta[k]["file"]))
    out = {}
    for mode in ("base", "oracle", "anti"):
        lgs = []
        for r in recs:
            lg = np.zeros(r["cand_ids"].shape[:-1] + (5,), np.float32)
            if mode == "base":
                lg[..., 0] = 20.0
            else:
                tgt = r["target_cls"]
                n_cand = (r["cand_ids"] > 0).sum(axis=-1)
                if mode == "oracle":
                    pick = np.where(tgt < 4, tgt, 0)
                else:
                    pick = np.where(n_cand >= 2, 1, 0)
                np.put_along_axis(lg, pick[..., None], 20.0, axis=-1)
            lgs.append(lg)
        ev = eval_window_reconstruction(meta[k]["material"], tuple(meta[k]["origin"]), recs, lgs, keep)
        out[mode] = ev
    vt_all = np.concatenate([r["valid_tgt"][r["valid_tgt"]] for r in recs])
    tgt_all = np.concatenate([r["target_cls"][r["valid_tgt"]] for r in recs])
    nc_all = np.concatenate([(r["cand_ids"] > 0).sum(axis=-1)[r["valid_tgt"]] for r in recs])
    margin_all = np.concatenate([r["cand_feats"][..., 1, 0][r["valid_tgt"]] for r in recs])
    in_set = tgt_all < 4
    # accuracy of cand0 as a function of the cost margin to the runner-up
    bins = {}
    for lo, hi in ((0.0, 1e-6), (1e-6, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.40), (0.40, 9.0)):
        m = (margin_all >= lo) & (margin_all < hi)
        if m.any():
            bins[f"{lo:g}-{hi:g}"] = {"frac": float(m.mean()), "acc0": float(out["base"]["y_win"][m].mean()) if False else float((tgt_all[m] == 0).mean()),
                                      "recall": float(in_set[m].mean())}
    row = {
        "window": k, "material": meta[k]["material"], "n_valid": int(len(tgt_all)),
        "n_cand_hist": [float((nc_all == i).mean()) for i in range(5)],
        "target_cls_hist": [float((tgt_all == i).mean()) for i in range(5)],
        "recall_top4": float(in_set.mean()),
        "recall_top2": float((tgt_all < 2).mean()),
        "acc_base": out["base"]["acc_symm"], "acc_oracle": out["oracle"]["acc_symm"], "acc_anti": out["anti"]["acc_symm"],
        "ang_base": out["base"]["ang_symm"], "ang_oracle": out["oracle"]["ang_symm"], "ang_anti": out["anti"]["ang_symm"],
        "f1_base": out["base"]["strict_f1_symm"], "f1_oracle": out["oracle"]["strict_f1_symm"], "f1_anti": out["anti"]["strict_f1_symm"],
        "margin_bins": bins,
    }
    rows.append(row)
    print(f"{k:22s} n={row['n_valid']:6d} ncand={np.round(row['n_cand_hist'],3).tolist()} recall4={row['recall_top4']:.4f} "
          f"recall2={row['recall_top2']:.4f} acc {row['acc_base']:.4f}->{row['acc_oracle']:.4f} (anti {row['acc_anti']:.4f}) | "
          f"ang {row['ang_base']:.3f}->{row['ang_oracle']:.3f} (anti {row['ang_anti']:.2f}) | F1 {row['f1_base']:.4f}->{row['f1_oracle']:.4f} (anti {row['f1_anti']:.4f})", flush=True)
    print("    tgt_hist", np.round(row["target_cls_hist"], 4).tolist(), "margin bins", {b: (round(v["frac"], 3), round(v["acc0"], 3), round(v["recall"], 3)) for b, v in bins.items()}, flush=True)

Path("_audit/diag_candidate_headroom.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
print("\n=== per-material means ===")
for m in DEV:
    rs = [r for r in rows if r["material"] == m]
    print(m, " ".join(f"{f}={np.mean([r[f] for r in rs]):.4f}" for f in ("recall_top4", "recall_top2", "acc_base", "acc_oracle", "ang_base", "ang_oracle", "f1_base", "f1_oracle")))
