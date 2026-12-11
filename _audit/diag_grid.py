import sys
import h5py
import numpy as np


def load_slice(f, k):
    d = f[str(k)]["Data"]
    h = f[str(k)]["Header"]
    xc = int(np.array(h["XCells"]).ravel()[0])
    yc = int(np.array(h["YCells"]).ravel()[0])
    xs = float(np.array(h["XStep"]).ravel()[0])
    ys = float(np.array(h["YStep"]).ravel()[0])
    X = np.array(d["X"], dtype=np.float64)
    Y = np.array(d["Y"], dtype=np.float64)
    i = np.rint(X / xs).astype(int)
    j = np.rint(Y / ys).astype(int)
    ph = np.array(d["Phase"], dtype=np.int16)
    eu = np.stack([np.array(d["Euler1"]), np.array(d["Euler2"]), np.array(d["Euler3"])], axis=1).astype(np.float32)
    mad = np.array(d["MAD"], dtype=np.float32)
    return dict(xc=xc, yc=yc, xs=xs, ys=ys, i=i, j=j, phase=ph, euler=eu, mad=mad)


for path, metal in [("data/raw/datasetA/PureIron.h5ebsd", "PureIron"),
                    ("data/raw/datasetA/E309L.h5ebsd", "E309L")]:
    print("=" * 70)
    print(metal)
    with h5py.File(path, "r") as f:
        keys = sorted([k for k in f.keys() if k.isdigit()], key=int)
        recs = []
        for k in [keys[0], keys[len(keys)//2], keys[-1]]:
            s = load_slice(f, k)
            ph = s["phase"]
            valid = ph > 0
            unidx = ph == 0
            print(f"slice {k}: grid {s['yc']}x{s['xc']} step {s['ys']},{s['xs']} valid={valid.mean():.3f} unindexed={unidx.mean():.3f}")
            # bounding box of valid
            jj, ii = np.where(valid.reshape(s["yc"], s["xc"]))
            if len(ii):
                print(f"   valid bbox i:{ii.min()}..{ii.max()} j:{jj.min()}..{jj.max()}  extent {(ii.max()-ii.min()+1)*(s['xs']):.1f} x {(jj.max()-jj.min()+1)*(s['ys']):.1f} um")
            # rows/cols fully unindexed
            rowvalid = valid.reshape(s["yc"], s["xc"]).any(axis=1)
            colvalid = valid.reshape(s["yc"], s["xc"]).any(axis=0)
            print(f"   rows with data {rowvalid.sum()}/{s['yc']}, cols {colvalid.sum()}/{s['xc']}")
        # global extremes across all slices
        allxc, allyc = [], []
        for k in keys:
            h = f[k]["Header"]
            allxc.append(int(np.array(h["XCells"]).ravel()[0]))
            allyc.append(int(np.array(h["YCells"]).ravel()[0]))
        print("XCells min/max", min(allxc), max(allxc), "YCells min/max", min(allyc), max(allyc), "nz", len(keys))
