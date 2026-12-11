"""expE: sectioning-direction validation of the frozen spacing law.

The law E[theta] = c * Pz(Delta) * E[dtheta_GB] makes a falsifiable prediction:
error must scale with boundary flux measured along the SECTIONING direction.
Columnar grains (E309L) sectioned along the growth axis should show far lower
error than sectioned across it. Protocol: transpose the volume so each axis in
turn becomes depth, rerun the standard 4x bounded_flow scan on disjoint windows,
compare error ratios against flux x contrast ratios. Frozen prediction only; no fitting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import crystal as cr
import shell_physics as sp
from exp4_hybrid_indep import load_volume, window_grid
from expA_spacing_law import scan_window, crop  # reuse frozen scan machinery

OUT = Path("results/expA")
SPECIMENS = ("E309L", "PureIron", "NIST_IN718", "BeladiFerrite")
MAX_WINDOWS = 2
RATE = (4,)


def transpose_to_depth(arr, axis):
    if axis == 0:
        return arr
    order = list(range(arr.ndim))
    order[0], order[axis] = order[axis], order[0]
    return np.transpose(arr, order)


def main():
    report = {}
    for material in SPECIMENS:
        q, valid, ref_lab = load_volume(material)
        report[material] = {}
        for axis, aname in ((0, "z"), (1, "y"), (2, "x")):
            qt = transpose_to_depth(q, axis)
            vt = transpose_to_depth(valid, axis)
            lt = transpose_to_depth(ref_lab, axis)
            if min(qt.shape[:3]) < 64:
                report[material][aname] = {"error": "too thin"}
                continue
            windows = window_grid(qt.shape[:3])[:MAX_WINDOWS]
            per = {}
            for origin in windows:
                t0 = perf_counter()
                rows = scan_window(qt, vt, lt, material, origin, rates=RATE)
                wkey = f"w{origin[0]}_{origin[1]}_{origin[2]}"
                entry = rows[str(RATE[0])]
                feats, tgt = entry["features"], entry["target"]
                per[wkey] = {
                    "mean_angle": tgt["mean_angle"], "wrong_frac": tgt["wrong_frac"],
                    "flux_pz_mean": float(np.mean(feats["pz_mean"])),
                    "contrast": feats["gb_contrast"],
                    "law_input": float(np.mean(feats["pz_mean"])) * feats["gb_contrast"],
                }
                print(material, aname, wkey, "ang", round(tgt["mean_angle"], 3),
                      "fluxxcontrast", round(per[wkey]["law_input"], 2), flush=True)
            report[material][aname] = per
    # direction ratios per specimen
    summary = {}
    for material, dirs in report.items():
        rows = []
        for aname in ("z", "y", "x"):
            per = dirs.get(aname)
            if not per or "error" in per:
                continue
            ang = float(np.mean([v["mean_angle"] for v in per.values()]))
            law = float(np.mean([v["law_input"] for v in per.values()]))
            flux = float(np.mean([v["flux_pz_mean"] for v in per.values()]))
            rows.append({"dir": aname, "mean_angle": ang, "law_input": law, "flux": flux})
        if len(rows) == 3:
            errs = np.array([r["mean_angle"] for r in rows])
            laws = np.array([r["law_input"] for r in rows])
            summary[material] = {
                "per_direction": rows,
                "err_maxmin_ratio": float(errs.max() / max(errs.min(), 1e-9)),
                "law_maxmin_ratio": float(laws.max() / max(laws.min(), 1e-9)),
                "corr_err_vs_lawinput": float(np.corrcoef(errs, laws)[0, 1]) if errs.std() > 0 else None,
                "best_dir_measured": rows[int(errs.argmin())]["dir"],
                "best_dir_predicted": rows[int(laws.argmin())]["dir"],
            }
    json.dump({"per_window": report, "summary": summary,
               "protocol": "frozen 4x scan, volume transposed per direction; law inputs from measured sections only"},
              open(OUT / "direction_validation.json", "w"), indent=2)
    print("SUMMARY", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
