"""Aggregate traced-graph replays on paired geometry and coverage."""
from __future__ import annotations

import json
from statistics import mean

from exp5_trace_continuation import OUTPUT


def summarize(rows):
    modes = {}
    scored = sum(r["scored"] for r in rows)
    for method in rows[0]["methods"]:
        data = [r["methods"][method] for r in rows]
        base = [r["methods"]["baseline"] for r in rows]
        result = {}
        for k in ("hidden_deg", "face_f1", "chart_face_f1", "extension_face_f1", "axis_c2_rmse", "off_axis_c2_rmse"):
            scores = [mean(v[k]) if isinstance(v[k], list) else v[k] for v in data if v[k] is not None]
            result[k] = mean(scores) if scores else None
        for k in ("chart_face_f1", "extension_face_f1"):
            result[k + "_gain_runs"] = sum(
                v[k] is not None and v[k] > b[k] for v, b in zip(data, base))
        result["joint_gain_runs"] = sum(v["hidden_deg"] < b["hidden_deg"] and v["face_f1"] > b["face_f1"]
                                        for v, b in zip(data, base))
        changed = sum(v["changed"] for v in data)
        result["changed_fraction"] = changed / scored
        result["covered_fraction"] = sum(v["covered"] for v in data) / scored
        for k in ("before_deg_changed", "after_deg_changed"):
            result[k] = sum(v["changed"] * v[k] for v in data if v[k] is not None) / changed if changed else None
        modes[method] = result
    return {"runs": len(rows), "shared_chart_runs": sum(r["chart_support"] > 0 for r in rows),
            "chart_fraction": sum(r["chart_support"] for r in rows) / scored,
            "extension_fraction": sum(r["extension_support"] for r in rows) / scored,
            "methods": modes}


if __name__ == "__main__":
    data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    groups = {s["specimen"]: s["rows"] for s in data["specimens"]}
    if len(groups) != 8 or any(len(r) != 6 for r in groups.values()):
        raise ValueError("Expected eight complete six-position replays")
    results = {"all": summarize([r for rows in groups.values() for r in rows]),
               "labdct": summarize(groups["Al1050"] + groups["Al6016-T4"]),
               **{specimen: summarize(rows) for specimen, rows in groups.items()}}
    path = OUTPUT.with_name(OUTPUT.stem + "_summary.json")
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
