"""Build the shell-feature dataset for dev specimens (rate 4, primary protocol).

For every dev window: run the bounded-transport cost extraction per gap, emit
one compressed npz per window with per-hidden-voxel feature rows and targets.
Targets use the reference labels ONLY as training/evaluation ground truth --
never as features.

Target definition: candidate grains are observed-track grains; reference grains
are segmentation grains.  We map each observed grain to its dominant overlapping
reference grain measured on the ENDPOINT sections (visible data), then mark a
hidden voxel correct1 if its reference label equals ref_map[cand1].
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
import shell_features as sf
from exp4_hybrid_indep import load_volume, window_grid
from exp4_observed import SIZE, track_sections
from recon import known_slices
from section_flow import cubic_features, reliable_flow

OUT = Path("data/processed/shell_dataset")
OUT.mkdir(parents=True, exist_ok=True)
DEV = ("PureIron", "E309L", "NIST_IN718")
RATE = 4

FEATURES = ("cost1", "margin12", "rel_margin", "rawdist1", "depth_t", "edge_dist", "gap",
            "n_candidates", "support", "miso12", "persistent1", "flow_mag")


def crop(volume, origin, size=SIZE):
    z, y, x = origin
    return volume[z:z + size, y:y + size, x:x + size]


def endpoint_reference_map(tracks, ref_lab, keep):
    """Map each observed-track grain to its dominant overlapping reference grain,
    measured on visible sections only."""
    mapping = {}
    for i, z in enumerate(keep):
        section = tracks[i]
        ref = ref_lab[z]
        for grain in np.unique(section):
            if grain <= 0:
                continue
            overlap = ref[(section == grain) & (ref > 0)]
            if not len(overlap):
                continue
            vals, counts = np.unique(overlap, return_counts=True)
            best = vals[counts.argmax()]
            if grain in mapping:
                # keep the majority assignment across sections
                mapping[grain][0][best] = mapping[grain][0].get(best, 0) + int(counts.max())
            else:
                mapping[grain] = [{best: int(counts.max())}]
    out = {}
    for grain, (votes,) in mapping.items():
        out[grain] = max(votes, key=votes.get)
    return out


def extract_window(q, valid, ref_lab, origin, rate=RATE, miso_fn=None, keep=None):
    if miso_fn is None:
        miso_fn = cr.misorientation_angle
    q = crop(q, origin)
    valid = crop(valid, origin).astype(bool)
    ref_lab = crop(ref_lab, origin)
    if keep is None:
        keep = known_slices(q.shape[0], rate)
    measured = q[keep]
    available = valid[keep]
    tracks = track_sections(measured, available)
    ref_map = endpoint_reference_map(tracks, ref_lab, keep)
    grid = np.indices(q.shape[1:3], dtype=np.float32)
    feats_cubic = cubic_features(measured)

    rows = {name: [] for name in FEATURES}
    targets = {"correct1": [], "ref_grain": [], "cand1": [], "cand2": [], "z": [], "y": [], "x": [],
               "gap_id": []}
    t0 = perf_counter()
    for gi, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = hi - lo
        if gap < 2:
            continue
        left, right = tracks[gi], tracks[gi + 1]
        va, vb = available[gi], available[gi + 1]
        flow_a, flow_b = reliable_flow(feats_cubic[gi], feats_cubic[gi + 1], left > 0, right > 0, gap, grid)
        res = sf.gap_candidate_costs(left, right, va, vb, gap, q.shape[1:3], flow_a=flow_a, flow_b=flow_b)
        if res is None:
            continue
        qg = sf.candidate_orientations(measured, tracks, res["grains"])
        flow_mag = (np.linalg.norm(flow_a, axis=0) + np.linalg.norm(flow_b, axis=0)) / 2
        both = np.isin(res["cand_labels"][..., 0], np.intersect1d(left[left > 0], right[right > 0]))
        # NOTE: persistence evaluated per candidate below using endpoint presence
        present_left = set(np.unique(left[left > 0]).tolist())
        present_right = set(np.unique(right[right > 0]).tolist())
        persistent = present_left & present_right
        for depth in range(1, gap):
            z = lo + depth
            f = sf.build_voxel_features(res["cand_costs"], res["cand_labels"], res["support"], gap, depth)
            c1lab = res["cand_labels"][depth - 1, :, :, 0]
            c2lab = res["cand_labels"][depth - 1, :, :, 1]
            yy, xx = np.indices(c1lab.shape)
            sel = res["support"][depth - 1] & (ref_lab[z] > 0) & (c1lab > 0)
            if not sel.any():
                continue
            # crystallographic contrast between top two candidates
            miso = np.zeros(c1lab.shape, np.float32)
            bothc = (c2lab > 0)
            idx = np.argwhere(bothc)
            if len(idx):
                q1 = np.array([qg.get(int(c1lab[tuple(p)]), np.array([1., 0, 0, 0], np.float32)) for p in idx])
                q2 = np.array([qg.get(int(c2lab[tuple(p)]), np.array([1., 0, 0, 0], np.float32)) for p in idx])
                ang = miso_fn(q1, q2)
                miso[idx[:, 0], idx[:, 1]] = ang
            # raw unclipped distance of candidate 1 at nearest endpoint (no advection)
            raw = np.full(c1lab.shape, np.inf, np.float32)
            for grain in np.unique(c1lab[sel]):
                if grain <= 0 or grain not in res["dist_left"]:
                    continue
                da, db = res["dist_left"][grain], res["dist_right"][grain]
                mag = np.minimum(np.abs(da), np.abs(db))
                hit = c1lab == grain
                raw[hit] = np.minimum(raw[hit], mag[hit])
            flat = lambda arr: arr[sel]
            rows["cost1"].append(flat(f["cost1"]))
            rows["margin12"].append(flat(f["margin12"]))
            rows["rel_margin"].append(flat(f["rel_margin"]))
            rows["rawdist1"].append(flat(np.where(np.isfinite(raw), raw, 2 * gap)))
            rows["depth_t"].append(flat(f["depth_t"]))
            rows["edge_dist"].append(flat(f["edge_dist"]))
            rows["gap"].append(flat(f["gap"]))
            rows["n_candidates"].append(flat(f["n_candidates"]))
            rows["support"].append(flat(f["support"]))
            rows["miso12"].append(flat(miso))
            rows["persistent1"].append(np.isin(c1lab, list(persistent)).astype(np.float32)[sel])
            rows["flow_mag"].append(flat(flow_mag))
            ref_hit = ref_lab[z][sel]
            cand1_hit = c1lab[sel]
            cand2_hit = c2lab[sel]
            correct = np.array([ref_map.get(int(g), -1) == r for g, r in zip(cand1_hit, ref_hit)], dtype=np.float32)
            targets["correct1"].append(correct)
            targets["ref_grain"].append(ref_hit)
            targets["cand1"].append(cand1_hit)
            targets["cand2"].append(cand2_hit)
            targets["z"].append(np.full(sel.sum(), z, np.int16))
            ys, xs = np.nonzero(sel)
            targets["y"].append(ys.astype(np.int16))
            targets["x"].append(xs.astype(np.int16))
            targets["gap_id"].append(np.full(sel.sum(), gi, np.int16))
    runtime = perf_counter() - t0
    packed = {name: np.concatenate(v) if v else np.array([]) for name, v in rows.items()}
    packed.update({name: np.concatenate(v) if v else np.array([]) for name, v in targets.items()})
    packed["runtime_s"] = runtime
    return packed, int((valid.mean() >= 0.8)), runtime


def main():
    meta = {}
    for material in DEV:
        q, valid, ref_lab = load_volume(material)
        for origin in window_grid(valid.shape):
            if crop(valid, origin).mean() < 0.8:
                continue
            key = f"{material}_w{origin[0]}_{origin[1]}_{origin[2]}"
            print(f"[extract] {key}", flush=True)
            packed, ok, runtime = extract_window(q, valid, ref_lab, origin)
            np.savez_compressed(OUT / f"{key}.npz", **packed)
            meta[key] = {"material": material, "origin": list(origin), "n_rows": int(len(packed["correct1"])),
                         "base_rate_correct1": float(np.mean(packed["correct1"])) if len(packed["correct1"]) else None,
                         "runtime_s": round(runtime, 1)}
            print(f"  rows={meta[key]['n_rows']} base_correct1={meta[key]['base_rate_correct1']:.4f} "
                  f"({runtime:.0f}s)", flush=True)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print("dataset complete", flush=True)


if __name__ == "__main__":
    main()
