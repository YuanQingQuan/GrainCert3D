"""ExpL (dev, diagnostic): where does the directional in-plane mismatch of the reconstruction come from, and what
is the residual (tolerance-aware) error made of?

expK part D found a mismatch direction that did not flip across the gap on PureIron (x) and E309L (y).  The
first version of that histogram counted voxels whose reference label is unindexed; corrected here (valid truth
only) and split by window and by pipeline stage.  A voxel-wise pipeline cannot prefer an array direction unless
something upstream does; the code has no directional construct (symmetric message passing offsets, cost-sorted
candidates, symmetric block matching), so the candidates are compared with the two label fields involved:
  F1  track labels of the MEASURED orientation field (what the reconstruction interpolates), mapped to reference ids
  F2  reference grain labels (what the hidden slices are scored against)
1. Same-slice comparison of F1 and F2 on the measured sections (no gap, no reconstruction), and the nature of
   the disagreements: track purity, and the measured misorientation across reference boundaries.
2. Mismatch direction of the frozen reconstruction per window and hidden slice, split by stage: cand0 (lowest-cost
   candidate = the transport winner) and the voxels the network swapped.
3. Mean estimated flow per specimen (the advection field of the candidate step).
4. What the residual error is: strict and tolerance-aware errors (label level, 26 neighbours) split by whether the
   true label is among the candidates at all (target class 4 = "novel") and whether it is a non-dominant
   sub-grain of the predicted track.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
import symm_shell_3d as s3d
from exp4_hybrid_indep import load_volume
from expF_dev_and_freeze import load_cached_window
from expG_core import _win, window_context
from expK_voxel_diag import DIRS, load_probs, network_choice, ref_table

OUT = Path("results/expL")


def read(p, s, A, B):
    """A pair (first, second) defined in the reference field, read in another field: (toward first side, toward second side, in place, other)."""
    first, second, place = (p == B) & (s == B), (p == A) & (s == A), (p == A) & (s == B)
    return np.array([int(first.sum()), int(second.sum()), int(place.sum()), int((~first & ~second & ~place).sum())])


def axes_pairs():
    yield "x", (slice(None, -1), slice(None)), (slice(1, None), slice(None))
    yield "y", (slice(None), slice(None, -1)), (slice(None), slice(1, None))


def shares(a):
    d = max(int(a[0] + a[1]), 1)
    return f"{100 * a[0] / d:5.1f} / {100 * a[1] / d:5.1f} (in place {100 * a[2] / max(int(a.sum()), 1):4.1f}%)"


def bal(plane):
    """'-axis/+axis' balance per hidden slice for each axis of a (slices, 8 directions) histogram."""
    out = {}
    for ax, comp in (("x", 1), ("y", 0)):
        minus, plus = [i for i, e in enumerate(DIRS) if e[comp] == -1], [i for i, e in enumerate(DIRS) if e[comp] == 1]
        out[ax] = [f"{100 * p[minus].sum() / max(p[minus].sum() + p[plus].sum(), 1):3.0f}/{100 * p[plus].sum() / max(p[minus].sum() + p[plus].sum(), 1):3.0f}"
                   for p in plane if p[minus].sum() + p[plus].sum()]
    return out


def main():
    meta = json.loads(Path("data/processed/symmshell_dev/meta.json").read_text(encoding="utf-8"))
    vols = {m: load_volume(m) for m in {v["material"] for v in meta.values()}}
    same, stage, flow, resid = {}, {}, {}, {}
    for k, v in meta.items():
        m = v["material"]
        recs, _, _ = load_cached_window(Path(v["file"]))
        q, valid, ref = vols[m]
        qw, vw, rw, keep, measured, tracks = window_context(q, valid, ref, tuple(v["origin"]))
        rtab = ref_table(recs, tracks, rw, keep)
        sec = np.flatnonzero(keep) if np.asarray(keep).dtype == bool else np.asarray(keep, int)
        sm = same.setdefault(m, {"F2 in F1": {"x": np.zeros(4, np.int64), "y": np.zeros(4, np.int64)},
                                 "F1 in F2": {"x": np.zeros(4, np.int64), "y": np.zeros(4, np.int64)},
                                 "miso": np.zeros(3, np.int64), "miso_inplace": np.zeros(3, np.int64), "ori_bnd_is_ref": np.zeros(2, np.int64),
                                 "tracks": set(), "grains": set(), "pur_n": 0, "pur_ok": 0})
        F1 = rtab[tracks]                                   # one slice per measured section (tracks holds the measured sections only)
        for i, z in enumerate(sec):
            okt = (tracks[i] > 0) & (rw[z] > 0)
            sm["tracks"] |= set(np.unique(tracks[i][okt]).tolist())
            sm["grains"] |= set(np.unique(rw[z][okt]).tolist())
            sm["pur_n"] += int(okt.sum())
            sm["pur_ok"] += int((okt & (F1[i] == rw[z])).sum())
            for name, sa, sb in axes_pairs():
                both = (F1[i][sa] > 0) & (F1[i][sb] > 0) & (rw[z][sa] > 0) & (rw[z][sb] > 0)
                for key, Fa, Fb in (("F2 in F1", rw[z], F1[i]), ("F1 in F2", F1[i], rw[z])):
                    bnd = both & (Fa[sa] != Fa[sb])
                    r = read(Fb[sa][bnd], Fb[sb][bnd], Fa[sa][bnd], Fa[sb][bnd])
                    sm[key][name] += r
                    if key == "F2 in F1":
                        ang = cr.misorientation_angle(qw[z][sa][bnd], qw[z][sb][bnd])
                        inpl = (Fb[sa][bnd] == Fa[sa][bnd]) & (Fb[sb][bnd] == Fa[sb][bnd])
                        for b, (lo, hi) in enumerate(((0, 5), (5, 15), (15, 180))):
                            sel = (ang >= lo) & (ang < hi)
                            sm["miso"][b] += int(sel.sum())
                            sm["miso_inplace"][b] += int((sel & inpl).sum())
                ori = cr.misorientation_angle(qw[z][sa], qw[z][sb]) >= 5.0
                okq = ori & (rw[z][sa] > 0) & (rw[z][sb] > 0) & vw[z][sa] & vw[z][sb]
                sm["ori_bnd_is_ref"] += (int((okq & (rw[z][sa] != rw[z][sb])).sum()), int(okq.sum()))
        # dominant reference label of every track on the measured sections, and the set of reference labels it covers
        cover = {}
        for i, z in enumerate(sec):
            t, lab = tracks[i].ravel(), rw[z].ravel()
            ok = (t > 0) & (lab > 0)
            for tt, ll in zip(t[ok], lab[ok]):
                cover.setdefault(int(tt), {}).setdefault(int(ll), 0)
                cover[int(tt)][int(ll)] += 1
        st = stage.setdefault(m, {})
        fl = flow.setdefault(m, [])
        rs = resid.setdefault(m, {n: 0 for n in ("n", "strict", "strict_novel", "strict_sub", "tol", "tol_novel", "tol_sub", "novel")})
        feats = s3d.cubic_features(measured)
        grid = np.indices(measured.shape[1:3], dtype=np.float32)
        for r, probs in zip(recs, load_probs("dev", k)):
            lo, hi = r["lo"], r["hi"]
            ref_sl = r["ref_slice"]
            nz, ny, nx = ref_sl.shape
            vt = r["valid_tgt"]
            pred_k, wrong, pred_gid = network_choice(probs, r)
            pr = rtab[pred_gid]
            gid0 = r["cand_ids"][..., 0]
            w = st.setdefault(k, {s: np.zeros((nz, 8), np.int64) for s in ("cand0", "swapped", "final")})
            for s, pg, wr in (("cand0", gid0, (rtab[gid0] != ref_sl) & (rtab[gid0] > 0)), ("swapped", np.where(pred_k != 0, pred_gid, 0), wrong & (pred_k != 0)),
                              ("final", pred_gid, wrong)):
                base = vt & wr & (rtab[pg] > 0) & (rtab[pg] != ref_sl)
                prr = rtab[pg]
                for i, (dy, dx) in enumerate(DIRS):
                    yd, ys = _win(ny, dy)
                    xd, xs = _win(nx, dx)
                    mm = np.zeros_like(base)
                    mm[:, yd, xd] = base[:, yd, xd] & (ref_sl[:, ys, xs] == prr[:, yd, xd])
                    for j in range(nz):
                        w[s][j, i] += int(mm[j].sum())
            # residual error anatomy: own / 26-neighbour presence of the predicted grain (as expG_core.window_outputs)
            own = vt & (pr > 0) & (pr == ref_sl)
            near = np.zeros_like(own)
            for dy, dx in ((0, 0),) + DIRS:
                yd, ys = _win(ny, dy)
                xd, xs = _win(nx, dx)
                near[:, yd, xd] |= ref_sl[:, ys, xs] == pr[:, yd, xd]
            near3 = near.copy()
            ref_ext = rw[lo:hi + 1]
            for dz in (-1, 1):
                src = ref_ext[1 + dz:1 + dz + nz]
                for dy, dx in ((0, 0),) + DIRS:
                    yd, ys = _win(ny, dy)
                    xd, xs = _win(nx, dx)
                    near3[:, yd, xd] |= src[:, ys, xs] == pr[:, yd, xd]
            strict = vt & wrong & (pr > 0) & (pr != ref_sl)
            tol = strict & ~own & ~(near3 & (pr > 0))
            novel = r["target_cls"] >= 4
            sub = np.zeros_like(own)
            for g in np.unique(pred_gid[strict]):
                labs = cover.get(int(g), {})
                if labs and max(labs, key=labs.get) != int(rtab[g]):
                    sub |= strict & (pred_gid == g) & np.isin(ref_sl, list(labs))
            rs["n"] += int(vt.sum())
            rs["novel"] += int((vt & novel).sum())
            rs["strict"] += int(strict.sum())
            rs["strict_novel"] += int((strict & novel).sum())
            rs["strict_sub"] += int((strict & sub).sum())
            rs["tol"] += int(tol.sum())
            rs["tol_novel"] += int((tol & novel).sum())
            rs["tol_sub"] += int((tol & sub).sum())
            gi = int(np.flatnonzero(sec == lo)[0])
            fa, fb = s3d.reliable_flow(feats[gi], feats[gi + 1], tracks[gi] > 0, tracks[gi + 1] > 0, hi - lo, grid)
            msk = tracks[gi] > 0
            fl.append((float(fa[0][msk].mean()), float(fa[1][msk].mean()), float(fb[0][msk].mean()), float(fb[1][msk].mean())))

    print("1. same-slice comparison of the two label fields on the MEASURED sections (no reconstruction), dev windows")
    print("   'F2 in F1': pairs that are boundaries in the reference labels F2, read in the track labels F1 (mapped to reference ids):")
    print("   share toward the first (-axis) / second (+axis) side among displaced pairs")
    for m, sm in same.items():
        for key in ("F2 in F1", "F1 in F2"):
            print(f"   {m:10s} {key:8s} x: {shares(sm[key]['x'])} | y: {shares(sm[key]['y'])}")
        mi, mp, ob = sm["miso"], sm["miso_inplace"], sm["ori_bnd_is_ref"]
        print(f"   {'':10s} reference boundaries by measured misorientation across the pair (<5 / 5-15 / >=15 deg): "
              + " / ".join(f"{100 * a / max(mi.sum(), 1):.1f}% (same place in F1: {100 * b / max(a, 1):.1f}%)" for a, b in zip(mi, mp))
              + f" | >=5 deg orientation pairs that are reference boundaries: {100 * ob[0] / max(ob[1], 1):.1f}%")
        print(f"   {'':10s} tracks {len(sm['tracks'])} / reference grains {len(sm['grains'])} on the measured sections | track purity (voxels carrying the track's dominant reference label): {100 * sm['pur_ok'] / max(sm['pur_n'], 1):.2f}%")
    print("\n2. frozen reconstruction: in-plane mismatch direction ('-axis/+axis' per hidden slice) of the strictly wrong voxels with valid truth")
    for m, st in stage.items():
        for k, w in st.items():
            b = bal(w["final"])
            print(f"   {k:24s} final   x: {' '.join(b['x'])} | y: {' '.join(b['y'])}")
        bc = bal(sum(w["cand0"] for w in st.values()))
        bf = bal(sum(w["final"] for w in st.values()))
        print(f"   {m:10s} specimen  cand0 x: {' '.join(bc['x'])} | y: {' '.join(bc['y'])}  ||  final x: {' '.join(bf['x'])} | y: {' '.join(bf['y'])}")
    print("\n3. mean estimated flow over the gap per specimen (y, x): flow_a from the lower slice, flow_b from the upper slice")
    for m, fl in flow.items():
        a = np.array(fl)
        print(f"   {m:10s} flow_a ({a[:, 0].mean():+.3f}, {a[:, 1].mean():+.3f}) | flow_b ({a[:, 2].mean():+.3f}, {a[:, 3].mean():+.3f}) | n gaps {len(a)}")
    print("\n4. what the error is made of (label level; valid hidden voxels): 'novel' = true label is no candidate's label; 'sub-grain' = true label is covered by the")
    print("   predicted track on the measured sections but is not that track's dominant label")
    for m, r in resid.items():
        n = r["n"]
        print(f"   {m:10s} novel-label voxels {100 * r['novel'] / n:.2f}% | strict error {100 * r['strict'] / n:.2f}% (novel {100 * r['strict_novel'] / max(r['strict'], 1):.1f}%, sub-grain {100 * r['strict_sub'] / max(r['strict'], 1):.1f}%) | "
              f"tolerance-aware error {100 * r['tol'] / n:.2f}% (novel {100 * r['tol_novel'] / max(r['tol'], 1):.1f}%, sub-grain {100 * r['tol_sub'] / max(r['tol'], 1):.1f}%)")
    dump = {"same_slice": {}, "stage": {m: {k: {s: w[s].tolist() for s in w} for k, w in st.items()} for m, st in stage.items()},
            "flow": {m: np.array(fl).mean(axis=0).tolist() for m, fl in flow.items()}, "residual": resid}
    for m, sm in same.items():
        dump["same_slice"][m] = {key: {ax: sm[key][ax].tolist() for ax in "xy"} for key in ("F2 in F1", "F1 in F2")}
        dump["same_slice"][m].update({"miso": sm["miso"].tolist(), "miso_inplace": sm["miso_inplace"].tolist(), "ori_bnd_is_ref": sm["ori_bnd_is_ref"].tolist(),
                                      "n_tracks": len(sm["tracks"]), "n_grains": len(sm["grains"]), "purity": sm["pur_ok"] / max(sm["pur_n"], 1)})
    json.dump(dump, open(OUT / "bias_attrib_dev.json", "w"), indent=1)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    main()
