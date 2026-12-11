"""Post-hoc per-gap oracle diagnostic; truth is used only for scoring."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import crystal as cr
from exp4_observed import load_reference, BOXES, SIZE, slab_candidates, slab_scores
from exp4_selfsupervised import geometry_candidates
from exp4_icm import icm_slab, LAMBDAS
from observed import track_sections, track_orientations

q, valid, ref = load_reference("PureIron")
z, y, x = BOXES["PureIron"]
box = tuple(slice(a, a + SIZE) for a in (z, y, x))
qt, mask, labt = q[box], valid[box], ref[box]
keep = np.unique(np.r_[0, np.arange(0, SIZE, 4), SIZE - 1])
measured = qt[keep].copy()
labels = track_sections(measured, mask[keep])
table = track_orientations(measured, labels)
rows = []
totals = {}
for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
    if hi - lo < 2:
        continue
    slabs = {f"fixed_{s}": slab for (kind, s), slab in geometry_candidates(labels[i], labels[i + 1], hi - lo) if kind == "fixed"}
    slabs["transport"] = dict(geometry_candidates(labels[i], labels[i + 1], hi - lo))[("transport", 0.0)]
    fixed = list(slab_candidates(labels[i], labels[i + 1], hi - lo))
    values = [slab_scores(c, labels[i], labels[i + 1]) for c in fixed]
    slabs["surface"] = fixed[int(np.argmin(np.asarray(values)[:, 0]))]
    initial = slabs["surface"]
    for lam in LAMBDAS:
        slabs[f"icm_{lam}"] = icm_slab(labels[i], labels[i + 1], hi - lo, lam, initial)
    target_q, target_mask = qt[lo + 1:hi], mask[lo + 1:hi]
    row = {"gap": i, "z": [int(lo), int(hi)], "methods": {}}
    for name, slab in slabs.items():
        pred = slab[1:-1]
        common = target_mask & (pred > 0)
        angles = cr.misorientation_angle(table[pred[common]], target_q[common])
        total = float(angles.sum())
        count = int(common.sum())
        row["methods"][name] = {"sum_deg": total, "count": count,
                                "mean_deg": total / count if count else None}
        a, n = totals.get(name, (0.0, 0))
        totals[name] = (a + total, n + count)
    rows.append(row)
    print(i, {k: round(v["mean_deg"], 3) for k, v in row["methods"].items()}, flush=True)
means = {k: a / n for k, (a, n) in totals.items()}
oracle_sum, oracle_n = 0.0, 0
for row in rows:
    best = min(row["methods"].values(), key=lambda v: v["mean_deg"] if v["count"] else np.inf)
    oracle_sum += best["sum_deg"]
    oracle_n += best["count"]
out = {"material": "PureIron", "rate": 4, "truth_use": "post-hoc scoring only",
       "method_means_deg": means, "per_gap_oracle_deg": oracle_sum / oracle_n,
       "gaps": rows}
path = ROOT / "results/exp4/gap_oracle_PureIron_4x.json"
path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("SUMMARY", means, "oracle", oracle_sum / oracle_n)
