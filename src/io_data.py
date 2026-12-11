"""Load serial-section 3D-EBSD H5EBSD archives into dense arrays."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

import crystal as cr


def _slice_keys(f):
    return sorted([k for k in f.keys() if k.isdigit()], key=int)


def load_h5ebsd(path: str | Path) -> dict:
    path = str(path)
    with h5py.File(path, "r") as f:
        keys = _slice_keys(f)
        nz = len(keys)
        # common grid: maximum extents, all slices share the same origin at 0
        xmax = max(int(np.array(f[k]["Header"]["XCells"]).ravel()[0]) for k in keys)
        ymax = max(int(np.array(f[k]["Header"]["YCells"]).ravel()[0]) for k in keys)
        euler = np.zeros((nz, ymax, xmax, 3), dtype=np.float32)
        phase = np.zeros((nz, ymax, xmax), dtype=np.int8)
        mad = np.zeros((nz, ymax, xmax), dtype=np.float32)
        filled = np.zeros((nz, ymax, xmax), dtype=bool)
        dx = float(np.array(f[keys[0]]["Header"]["XStep"]).ravel()[0])
        dy = float(np.array(f[keys[0]]["Header"]["YStep"]).ravel()[0])
        for iz, k in enumerate(keys):
            d = f[k]["Data"]
            xs = float(np.array(f[k]["Header"]["XStep"]).ravel()[0])
            ys = float(np.array(f[k]["Header"]["YStep"]).ravel()[0])
            i = np.rint(np.array(d["X"]) / xs).astype(np.int32)
            j = np.rint(np.array(d["Y"]) / ys).astype(np.int32)
            ok = (i >= 0) & (i < xmax) & (j >= 0) & (j < ymax)
            euler[iz, j[ok], i[ok], 0] = np.array(d["Euler1"])[ok]
            euler[iz, j[ok], i[ok], 1] = np.array(d["Euler2"])[ok]
            euler[iz, j[ok], i[ok], 2] = np.array(d["Euler3"])[ok]
            phase[iz, j[ok], i[ok]] = np.array(d["Phase"])[ok].astype(np.int8)
            mad[iz, j[ok], i[ok]] = np.array(d["MAD"])[ok]
            filled[iz, j[ok], i[ok]] = True
        ph_names = {}
        lattice = {}
        laue = {}
        for p in f[keys[0]]["Header"]["Phases"].keys():
            g = f[keys[0]]["Header"]["Phases"][p]
            ph_names[int(p)] = g["PhaseName"][()].decode("utf8", "replace")
            lattice[int(p)] = np.array(g["LatticeConstants"]).tolist()
            laue[int(p)] = str(g["LaueGroup"].attrs.get("Name", ""))
    return {
        "euler": euler, "phase": phase, "mad": mad, "filled": filled,
        "dx": dx, "dy": dy, "dz": None, "nz": nz, "ny": ymax, "nx": xmax,
        "phase_names": ph_names, "lattice": lattice, "laue": laue,
        "source": str(path),
    }


def clean_mask(vol: dict, mad_max: float = 2.0) -> np.ndarray:
    """Valid material mask: indexed, low MAD, largest 3D component, holes filled."""
    from scipy import ndimage as ndi

    mask = vol["filled"] & (vol["phase"] > 0) & np.isfinite(vol["mad"]) & (vol["mad"] <= mad_max)
    # remove tiny islands slice-wise, then take the largest 3D component
    mask = ndi.binary_opening(mask, structure=np.ones((1, 3, 3)))
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), dtype=int))
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.argmax(sizes) + 1
    mask = lab == keep
    mask = ndi.binary_fill_holes(mask)
    return mask


def dominant_phase(vol: dict) -> int:
    ph = vol["phase"][vol["filled"] & (vol["phase"] > 0)]
    if ph.size == 0:
        raise ValueError("no indexed voxels")
    vals, cnt = np.unique(ph, return_counts=True)
    return int(vals[np.argmax(cnt)])


def crop_box(mask: np.ndarray, size, anchor: str = "largest") -> tuple[slice, slice, slice]:
    """Pick a size^3 box inside the valid mask; anchor='largest' maximizes valid voxels."""
    nz, ny, nx = mask.shape
    sz = [min(size, n) for n in (nz, ny, nx)]
    best = None
    # integral volume for fast scoring
    integ = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1).cumsum(2), ((1, 0), (1, 0), (1, 0)))
    for z0 in range(0, nz - sz[0] + 1, max(1, sz[0] // 2)):
        for y0 in range(0, ny - sz[1] + 1, max(1, sz[1] // 2)):
            for x0 in range(0, nx - sz[2] + 1, max(1, sz[2] // 2)):
                z1, y1, x1 = z0 + sz[0], y0 + sz[1], x0 + sz[2]
                s = (integ[z1, y1, x1] - integ[z0, y1, x1] - integ[z1, y0, x1] - integ[z1, y1, x0]
                     + integ[z0, y0, x1] + integ[z0, y1, x0] + integ[z1, y0, x0] - integ[z0, y0, x0])
                if best is None or s > best[0]:
                    best = (s, z0, y0, x0)
    _, z0, y0, x0 = best
    return (slice(z0, z0 + sz[0]), slice(y0, y0 + sz[1]), slice(x0, x0 + sz[2]))


def save_subvolume(path, vol, box, mask, phase_id):
    e = vol["euler"][box]
    ph = vol["phase"][box]
    m = mask[box]
    ph = np.where(m & (ph != phase_id), phase_id, ph).astype(np.int8)
    q = cr.euler_to_quat(e[..., 0], e[..., 1], e[..., 2])
    np.savez_compressed(path, quat=q, phase=ph, mask=m,
                        euler=e.astype(np.float32),
                        spacing=np.array([vol["dz"], vol["dy"], vol["dx"]], dtype=np.float64))


if __name__ == "__main__":
    import sys
    v = load_h5ebsd(sys.argv[1])
    m = clean_mask(v)
    print("mask fraction", m.mean(), "shape", m.shape, "phase", dominant_phase(v))
    b = crop_box(m, int(sys.argv[2]) if len(sys.argv) > 2 else 64)
    print("box", b, "valid in box", m[b].mean())
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/processed/test.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_subvolume(out, v, b, m, dominant_phase(v))
    print("saved", out, out.stat().st_size / 1e6, "MB")
