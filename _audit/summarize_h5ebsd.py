import sys
import json
import h5py
import numpy as np

for path in sys.argv[1:]:
    print("=" * 70)
    print(path)
    with h5py.File(path, "r") as f:
        keys = [k for k in f.keys() if k.isdigit()]
        keys = sorted(keys, key=int)
        print("slices:", len(keys), "first/last:", keys[:3], keys[-3:])
        info = {}
        for k in keys[:1] + keys[-1:]:
            h = f[k]["Header"]
            d = f[k]["Data"]
            g = lambda n: np.array(h[n]).ravel()[0] if n in h else None
            info[k] = {
                "XCells": int(g("XCells")), "YCells": int(g("YCells")),
                "XStep": float(g("XStep")), "YStep": float(g("YStep")),
                "n_points": int(d["Euler1"].shape[0]),
                "phase_names": {p: f[k]["Header"]["Phases"][p]["PhaseName"][()].decode("utf8", "replace")
 for p in f[k]["Header"]["Phases"].keys()},
                "laue": {p: f[k]["Header"]["Phases"][p]["LaueGroup"].attrs.get("Name", b"").decode("utf8","replace") if isinstance(f[k]["Header"]["Phases"][p]["LaueGroup"].attrs.get("Name", b""), bytes) else str(f[k]["Header"]["Phases"][p]["LaueGroup"].attrs.get("Name")) for p in f[k]["Header"]["Phases"].keys()},
                "lattice": {p: np.array(f[k]["Header"]["Phases"][p]["LatticeConstants"]).tolist() for p in f[k]["Header"]["Phases"].keys()},
                "euler_min": [float(np.min(np.array(d["Euler"+str(i)]))) for i in (1,2,3)],
                "euler_max": [float(np.max(np.array(d["Euler"+str(i)]))) for i in (1,2,3)],
                "phase_values": np.unique(np.array(d["Phase"])).tolist(),
            }
            # coordinate sampling
            X = np.array(d["X"]); Y = np.array(d["Y"])
            print(f"  slice {k}: XCells={g('XCells')} YCells={g('YCells')} XStep={g('XStep')} YStep={g('YStep')} n={d['Euler1'].shape[0]}")
            print(f"    X range {X.min():.3f}..{X.max():.3f} Y range {Y.min():.3f}..{Y.max():.3f}")
            print(f"    phases={np.unique(np.array(d['Phase'])).tolist()} euler ranges={info[k]['euler_min']} {info[k]['euler_max']}")
            print(f"    phase names={info[k]['phase_names']} laue={info[k]['laue']} lattice={info[k]['lattice']}")
            print(f"    MAD mean={np.mean(np.array(d['MAD'])):.3f} max={np.max(np.array(d['MAD'])):.3f}")
        # count per-slice phase mix quickly
        nz = len(keys)
        pcount = {}
        nn = 0
        for k in keys:
            ph = np.array(f[k]["Data"]["Phase"])
            vals, cnt = np.unique(ph, return_counts=True)
            nn += ph.size
            for v, c in zip(vals, cnt):
                pcount[int(v)] = pcount.get(int(v), 0) + int(c)
        print("total points:", nn, "phase voxel counts:", pcount)
        print("shape guess (z,y,x):", (nz, int(g("YCells")), int(g("XCells"))))
