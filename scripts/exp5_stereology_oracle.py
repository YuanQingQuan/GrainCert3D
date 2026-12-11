"""Post-hoc oracle audit of the stereology candidate family (diagnostic only).

``exp5_stereology`` showed that selecting a candidate by section-derived
statistical fit usually picks a *worse* hidden orientation field than the
nearest-plane baseline, and that the quadrant-sensitivity guard still keeps a
worse candidate on SmallIN100 and NIST_IN718.  Two explanations remain open:
either the selector is bad, or the candidate family simply contains no member
better than the baseline.  This script separates them by scoring *every*
candidate against the hidden truth after generation (a post-hoc diagnostic,
never a selection rule) on the common support shared by all candidates and the
baseline.  If the family oracle cannot beat the baseline, the negative result is
structural to the family, not to the selector.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import crystal as cr
from exp4_observed import BOXES, SIZE, load_reference
from exp5_observed import rank_offsets
from exp5_stereology import (CENTRAL, POSITIONS, reference_scale,
                             candidates_from_sections, clamped_plane_mask)


def hidden_deg(q_pred, truth, support):
    if not support.any():
        return None
    return float(cr.misorientation_angle(q_pred[support], truth[support]).mean())


def main():
    calibrator = reference_scale()
    records = []
    for material in ("PureIron", "E309L", "SmallIN100", "BeladiFerrite", "NIST_IN718"):
        if material == "NIST_IN718":
            with np.load("data/processed/NIST_IN718.npz") as data:
                q_all, valid_all, ref_all = data["quat"], data["mask"], data["lab"]
        else:
            q_all, valid_all, ref_all = load_reference(material)
        origin = CENTRAL.get(material, BOXES.get(material))
        box = tuple(slice(a, a + SIZE) for a in origin)
        q, valid, reference = q_all[box], valid_all[box], ref_all[box]
        for i, position in enumerate(POSITIONS):
            sections = [q.take(p, axis) for axis, p in enumerate(position)]
            masks = [valid.take(p, axis) for axis, p in enumerate(position)]
            offsets = rank_offsets(sections, masks, count=1)[0][0]
            candidates, *_ = candidates_from_sections(sections, masks, offsets, calibrator, 819103 + i)
            hidden = ~clamped_plane_mask(valid.shape, masks, position)
            common = valid & (reference > 0)
            for cand in candidates:
                common &= cand["lab"] > 0
            support = common & hidden
            base = hidden_deg(candidates[0]["q"], q, support)
            errors = [hidden_deg(c["q"], q, support) for c in candidates]
            errors = [e for e in errors if e is not None]
            best = min(errors) if errors else None
            rec = {
                "material": material, "run": i,
                "baseline_hidden_deg": base,
                "family_best_hidden_deg": best,
                "family_worst_hidden_deg": max(errors) if errors else None,
                "n_candidates": len(errors),
                "n_beat_baseline": sum(e < base for e in errors) if base is not None else None,
                "family_oracle_gain_deg": (base - best) if (base is not None and best is not None) else None,
            }
            records.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    out = {"note": "post-hoc diagnostic; truth used only for scoring, never for selection",
           "runs": records}
    path = Path("results/exp5/stereology_oracle.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()