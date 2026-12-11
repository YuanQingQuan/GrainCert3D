"""Hybrid axial/transposed observed-only selection of coupled 3D slabs.

Development uses one PureIron window.  The protocol is then frozen for other
materials: equal weight is given to local axial leave-one-section-out validation
and same-gap transposed-line validation.  For each gap, both endpoint sections
are removed together during axial validation and predicted from outer sections.
Surface is the default and a challenger
must improve the combined observed angular error by 0.1 degree.  Hidden slices
are used only by the final scorer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import crystal as cr
import metrics as mx
from exp4_observed import (BOXES, SIZE, TUTORIAL, FERRITE, load_reference, score,
                           reconstruct)
from exp4_selfsupervised import geometry_candidates
from exp4_icm import icm_slab, LAMBDAS, surface_initial
from exp4_transposed import ORIGINS
from observed import track_sections, track_orientations

MISSING_PENALTY_DEG = 20.0
SELECTION_MARGIN_DEG = 0.1


def load_material(name):
    if name == "NIST_IN718":
        with np.load("data/processed/NIST_IN718.npz") as volume:
            return volume["quat"], volume["mask"], volume["lab"]
    return load_reference(name)
METHOD_NAMES = ([f"fixed_{s}" for s in (0.0, -0.65, 0.65, -1.3, 1.3)] +
                ["transport_0.0", "surface"] + [f"icm_{s}" for s in LAMBDAS])


def make_candidates(left, right, gap):
    out = {f"{kind}_{shift}": slab for (kind, shift), slab in
           geometry_candidates(left, right, gap)}
    initial = surface_initial(left, right, gap)
    out["surface"] = initial
    for lam in LAMBDAS:
        out[f"icm_{lam}"] = icm_slab(left, right, gap, lam, initial)
    return out


def angular_score(slab, table, true_q, true_valid):
    pred = slab[1:-1]
    common = true_valid & (pred > 0)
    angles = cr.misorientation_angle(table[pred[common]], true_q[common])
    missing = true_valid & (pred == 0)
    return float(angles.sum()) + MISSING_PENALTY_DEG * int(missing.sum()), int(common.sum() + missing.sum())


def axial_validation(measured, valid, keep):
    """Leave out both endpoints of each gap and reconstruct from outer sections."""
    n = len(measured)
    output = [None] * (n - 1)
    for i in range(1, n - 2):
        train = np.asarray([j for j in range(n) if j not in (i, i + 1)])
        tracked = track_sections(measured[train], valid[train])
        table = track_orientations(measured[train], tracked)
        left, right = tracked[i - 1], tracked[i]
        gap = int(keep[i + 2] - keep[i - 1])
        depths = (int(keep[i] - keep[i - 1]), int(keep[i + 1] - keep[i - 1]))
        if gap < 3 or not all(0 < depth < gap for depth in depths):
            raise ValueError("Pair holdout requires two interior observed sections")
        candidates = make_candidates(left, right, gap)
        scores = {}
        for name, slab in candidates.items():
            err, count = 0.0, 0
            for target, depth in zip((i, i + 1), depths):
                pred = slab[depth]
                common = valid[target] & (pred > 0)
                angles = cr.misorientation_angle(table[pred[common]], measured[target][common])
                missing = valid[target] & (pred == 0)
                err += float(angles.sum()) + MISSING_PENALTY_DEG * int(missing.sum())
                count += int(common.sum() + missing.sum())
            scores[name] = (err, count)
        output[i] = scores
        print("axial_pair", i, flush=True)
    return output


def transposed_validation(measured, valid, rate):
    output = []
    for section, (quat, mask) in enumerate(zip(measured, valid)):
        sums = {name: [0.0, 0] for name in METHOD_NAMES}
        for axis in (0, 1):
            qview = np.moveaxis(quat, axis, 0)
            vview = np.moveaxis(mask, axis, 0)
            line_keep = np.unique(np.r_[0, np.arange(0, len(qview), rate), len(qview) - 1])
            pseudo_q = qview[line_keep][:, None, :]
            pseudo_valid = vview[line_keep][:, None, :]
            # Re-track the pseudo-volume from retained lines only.  Full-section
            # component IDs would leak connectivity through the hidden lines.
            pseudo_labels = track_sections(pseudo_q, pseudo_valid)
            table = track_orientations(pseudo_q, pseudo_labels)
            for j, (lo, hi) in enumerate(zip(line_keep[:-1], line_keep[1:])):
                if hi - lo < 2:
                    continue
                candidates = make_candidates(pseudo_labels[j], pseudo_labels[j + 1], hi - lo)
                true_q = qview[lo + 1:hi][:, None]
                true_valid = vview[lo + 1:hi][:, None]
                for name, slab in candidates.items():
                    err, count = angular_score(slab, table, true_q, true_valid)
                    sums[name][0] += err
                    sums[name][1] += count
        output.append(sums)
        print("transposed", section, flush=True)
    return output


def _mean(pair):
    return pair[0] / pair[1] if pair[1] else 180.0


def choose_method(combined, has_axial):
    if not has_axial:
        return "surface"
    best = min(combined, key=lambda name: combined[name][0])
    return best if combined["surface"][0] - combined[best][0] > SELECTION_MARGIN_DEG else "surface"


def reconstruct_hybrid(measured, valid, keep, shape, rate):
    labels = track_sections(measured, valid)
    table = track_orientations(measured, labels)
    axial = axial_validation(measured, valid, keep)
    transposed = transposed_validation(measured, valid, rate)
    selected, diagnostics = [], []
    out_lab = np.zeros(shape, dtype=np.int32)
    out_lab[keep] = labels
    out_q = np.zeros((*shape, 4))
    out_q[..., 0] = 1
    for i, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        if hi - lo < 2:
            continue
        combined = {}
        for name in METHOD_NAMES:
            ax_pair = axial[i]
            ax_value = _mean(ax_pair[name]) if ax_pair is not None else None
            tr_pair = [transposed[i][name][k] + transposed[i + 1][name][k] for k in (0, 1)]
            tr_value = _mean(tr_pair)
            # If axial validation is unavailable at an edge, transposed evidence
            # is the only observed-only signal and receives full weight.
            value = tr_value if ax_value is None else 0.5 * ax_value + 0.5 * tr_value
            combined[name] = (value, ax_value, tr_value)
        chosen = choose_method(combined, axial[i] is not None)
        selected.append(chosen)
        diagnostics.append({"gap": i, "selected": chosen, "combined_deg": combined[chosen][0],
                            "axial_deg": combined[chosen][1], "transposed_deg": combined[chosen][2],
                            "surface_combined_deg": combined["surface"][0]})
        candidates = make_candidates(labels[i], labels[i + 1], hi - lo)
        slab = candidates[chosen]
        out_lab[lo:hi + 1] = slab
        out_q[lo + 1:hi] = table[slab[1:-1]]
    out_q[keep] = measured
    return out_q, out_lab, selected, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--material", required=True,
                        choices=[*BOXES, TUTORIAL, FERRITE, "NIST_IN718"])
    parser.add_argument("--rate", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--start", type=int, default=0,
                        help="resume at this repeat index and preserve earlier JSON runs")
    args = parser.parse_args()
    q, valid, reference = load_material(args.material)
    origin = ORIGINS.get(args.material, BOXES.get(args.material))
    path = Path(f"results/exp4/hybrid_{args.material}_{args.rate}x.json")
    new_report = {"material": args.material, "rate": args.rate,
                  "selection_margin_deg": SELECTION_MARGIN_DEG,
                  "protocol": "equal-weight axial pair-holdout and same-gap transposed observed angular validation",
                  "runs": []}
    if args.start:
        if not path.exists():
            raise FileNotFoundError("Cannot resume without an existing result file")
        report = json.loads(path.read_text(encoding="utf-8"))
        if len(report["runs"]) != args.start or report["material"] != args.material or report["rate"] != args.rate:
            raise ValueError("Resume index does not match the completed runs in the JSON")
    else:
        report = new_report
    offsets = ((0, 0), (0, 8), (8, 0), (-4, -4), (8, 8))
    for run in range(args.start, args.repeats):
        z, y0, x0 = origin
        off = offsets[run]
        start = (z, y0 + off[0], x0 + off[1])
        box = tuple(slice(a, a + SIZE) for a in start)
        qt, mask, labt = q[box], valid[box], reference[box]
        keep = np.unique(np.r_[0, np.arange(run % args.rate, SIZE, args.rate), SIZE - 1])
        measured = qt[keep].copy()
        measured[~mask[keep]] = (1, 0, 0, 0)
        started = time.perf_counter()
        qr, lr, selected, diagnostics = reconstruct_hybrid(measured, mask[keep], keep, mask.shape, args.rate)
        baseline = reconstruct(measured, mask[keep], keep, mask.shape)
        bt = mx.boundary_voxels(labt, mask)
        metrics = {"hybrid": score(qr, lr, qt, labt, mask, keep, bt)}
        for name in ("nearest", "sdf", "surface"):
            metrics[name] = score(*baseline[name], qt, labt, mask, keep, bt)
        report["runs"].append({"origin_zyx": start, "keep": keep.tolist(), "selected": selected,
                               "validation": diagnostics, "seconds": time.perf_counter() - started,
                               "metrics": metrics})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("FINAL", args.material, run, selected,
              {k: round(v["hidden_deg"], 3) for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()