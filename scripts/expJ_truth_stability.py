"""ExpJ step 4: reconstruction-free persistence of grain boundaries between slices, on every volume that has truth.

For all in-plane +x column pairs (no reconstruction involved):
  p1        P(pair is a boundary in slice z+1 | it is a boundary in slice z)
  both4     P(boundary in slice z+d | boundary in BOTH slice z and z+4), d = 1, 2, 3   -- sections 4x apart
  by labels (reference grain labels differ) and by orientation (misorientation >= 5 deg).
Also the tolerance view of the same pairs: is there a boundary within one voxel in the hidden slice.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, "src")

import crystal as cr
from exp4_hybrid_indep import load_volume
from expB_shell_test import load_al1050, specimen_registry
from hexagonal import disorientation as hex_disorientation


def maps(q, valid, lab, fn):
    nz = lab.shape[0]
    O, L = [], []
    for z in range(nz):
        ok = valid[z, :, :-1] & valid[z, :, 1:]
        o = (fn(q[z, :, :-1], q[z, :, 1:]) >= 5) & ok
        l = (lab[z, :, :-1] != lab[z, :, 1:]) & ok & (lab[z, :, :-1] > 0) & (lab[z, :, 1:] > 0)
        O.append(o)
        L.append(l)
    return O, L


def dil(m):
    p = np.pad(m, 1)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | p[1:-1, 1:-1]


def stats(M):
    nz = len(M)
    p1 = float(np.mean([M[z + 1][M[z]].mean() for z in range(nz - 1) if M[z].any()]))
    both = [M[z] & M[z + 4] for z in range(nz - 4)]
    n = sum(int(b.sum()) for b in both)
    mid = [float(sum(int(M[z + d][b].sum()) for z, b in enumerate(both)) / max(n, 1)) for d in (1, 2, 3)]
    near = [float(sum(int(dil(M[z + d])[b].sum()) for z, b in enumerate(both)) / max(n, 1)) for d in (1, 2, 3)]
    return p1, n, mid, near


def main():
    reg = specimen_registry()
    vols = [("PureIron", *load_volume("PureIron"), cr.misorientation_angle), ("E309L", *load_volume("E309L"), cr.misorientation_angle),
            ("NIST_IN718", *load_volume("NIST_IN718"), cr.misorientation_angle)]
    for name, miso in (("BeladiFerrite", cr.misorientation_angle), ("SmallIN100", cr.misorientation_angle),
                       ("AA6014_IA_interior", cr.misorientation_angle), ("AA6014_NoIA", cr.misorientation_angle),
                       ("Ti64BisQue", hex_disorientation)):
        vols.append((name, *reg[name]["loader"](), miso))
    vols.append(("Al1050", *load_al1050(), cr.misorientation_angle))
    for f in ("Zircaloy4Nb_beta_visible_189_200_200", "Zircaloy4Nb_beta_visible_189_8_200"):
        with np.load(f"data/processed/{f}.npz") as z:
            vols.append((f.replace("Zircaloy4Nb_beta_visible_", "Zircaloy_beta_"), z["quat"], z["mask"].astype(bool), z["lab"], cr.misorientation_angle))
    out = {}
    print("reconstruction-free, all in-plane +x column pairs of every volume with truth")
    print(f"  {'volume':22s} {'grains':>6s} | {'p1 lab':>6s} {'p1 ori':>6s} | {'both4 lab':>9s} {'middle d=1,2,3':>18s} {'within 1 voxel d=1,2,3':>24s} | {'both4 ori':>9s} {'middle d=1,2,3':>18s} {'within 1 voxel':>24s}")
    for name, q, valid, lab, fn in vols:
        if lab.shape[0] < 8:
            continue
        O, L = maps(q, valid, lab, fn)
        r = {"label": stats(L), "ori": stats(O)}
        out[name] = {"n_grains": int(len(np.unique(lab[lab > 0]))), "shape": list(lab.shape),
                     "label": {"p1": r["label"][0], "n": r["label"][1], "middle": r["label"][2], "near": r["label"][3]},
                     "ori": {"p1": r["ori"][0], "n": r["ori"][1], "middle": r["ori"][2], "near": r["ori"][3]}}
        pl, nl, ml, nl_ = r["label"]
        po, no, mo, no_ = r["ori"]
        print(f"  {name[:22]:22s} {out[name]['n_grains']:6d} | {100*pl:6.1f} {100*po:6.1f} | {nl:9d} " + " ".join(f"{100*x:5.1f}" for x in ml) + "  "
              + " ".join(f"{100*x:7.1f}" for x in nl_) + f" | {no:9d} " + " ".join(f"{100*x:5.1f}" for x in mo) + "  "
              + " ".join(f"{100*x:7.1f}" for x in no_))
    json.dump(out, open("results/expJ/truth_stability_all.json", "w"), indent=1)


if __name__ == "__main__":
    main()
