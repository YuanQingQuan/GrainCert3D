"""Controlled synthetic polycrystals for compatibility experiments.

The generator produces a bimodal grain structure: a fraction w of the volume is
occupied by large, single-orientation clusters of caliper size L_c, embedded in a
matrix of fine grains of size d.  It is deliberately simple and fully labelled as
synthetic; it is never presented as experimental data.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def voronoi_labels(shape, seeds, metric=None) -> np.ndarray:
    """Nearest-seed labels on a regular grid (approximate Voronoi tessellation)."""
    idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3).astype(float)
    if metric is not None:
        idx = idx @ np.asarray(metric).T
        seeds = seeds @ np.asarray(metric).T
    tree = cKDTree(seeds)
    _, lab = tree.query(idx, k=1, workers=-1)
    return lab.reshape(shape).astype(np.int32)


def bimodal_structure(n: int, w: float, lc: float, d: float, rng: np.random.Generator,
                      n_clusters: int | None = None) -> dict:
    """Build a labelled bimodal structure on an n^3 grid.

    w   : target cluster volume fraction
    lc  : cluster caliper diameter (voxels)
    d   : matrix grain diameter (voxels)
    Returns labels (0..G-1) and metadata.
    """
    shape = (n, n, n)
    vol = n ** 3
    rc = lc / 2.0
    cluster_vol = 4.0 / 3.0 * np.pi * rc ** 3
    if n_clusters is None:
        n_clusters = max(1, int(round(w * vol / cluster_vol)))
    # place cluster centres on a jittered grid to reduce overlap
    centres = []
    attempts = 0
    min_dist = 0.9 * lc
    while len(centres) < n_clusters and attempts < 200 * n_clusters:
        attempts += 1
        c = rng.uniform(0, n, 3)
        if all(np.linalg.norm(c - x) > min_dist for x in centres):
            centres.append(c)
    centres = np.array(centres)
    labels = -np.ones(shape, dtype=np.int32)
    if len(centres):
        idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
        tree = cKDTree(centres)
        dist, cid = tree.query(idx, k=1, workers=-1)
        inside = dist <= rc
        labels.reshape(-1)[inside] = cid[inside].astype(np.int32)
    # matrix grains: number of seeds from target d (Voronoi mean deq ~ 0.62 N^-1/3 * n)
    n_seeds = max(1, int(round(vol / max(d, 1.0) ** 3 * 1.4)))
    seeds = rng.uniform(0, n, (n_seeds, 3))
    mat = voronoi_labels(shape, seeds)
    offset = int(labels.max()) + 1 if labels.max() >= 0 else 0
    empty = labels < 0
    labels[empty] = mat[empty] + offset
    # compact
    used = np.unique(labels)
    remap = -np.ones(int(labels.max()) + 1, dtype=np.int32)
    remap[used] = np.arange(len(used))
    labels = remap[labels]
    n_grains = int(labels.max()) + 1
    return {"labels": labels, "n_grains": n_grains, "n_clusters": int(len(centres)),
            "cluster_fraction": float(np.isin(labels, np.arange(len(centres))).mean()),
            "w_target": w, "lc": lc, "d": d, "shape": shape}


def cluster_fraction_of(labels: np.ndarray, n_clusters: int) -> float:
    return float((labels < n_clusters).mean())


def cell_cluster_structure(n: int, w: float, lc: float, d: float, rng: np.random.Generator,
                           k: float = 2.432) -> dict:
    """Bimodal structure with an analytically known cluster interface density.

    The box is split into cells of linear size ``lc``; a random fraction ``w`` of
    the cells becomes one single-orientation cluster each, the rest is filled with
    matrix grains of mean size ``d`` seeded only inside the matrix.  A cell has 6
    faces of area lc^2 and volume lc^3; a face separates cluster from matrix with
    probability 2 w (1 - w), so the total interface density is 12 w (1-w) / lc and
    the x-projection (one third by isotropy) is 4 w (1-w) / lc.  The matrix
    contributes k (1 - w) / d to the *total* density, i.e. (k/2)(1-w)/d to the x
    projection, k being calibrated on pure Voronoi structures.  Hence
        S_x = 4 w (1 - w) / lc + (k/2) (1 - w) / d.
    """
    shape = (n, n, n)
    vol = n ** 3
    nc = max(1, int(round(n / float(lc)))
             ) if lc < n else 1
    s = n / float(nc)
    coords = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).astype(float)
    cell = np.floor(coords / s).astype(np.int64)
    cell[:, :, :, 0] = np.minimum(cell[:, :, :, 0], nc - 1)
    cell[:, :, :, 1] = np.minimum(cell[:, :, :, 1], nc - 1)
    cell[:, :, :, 2] = np.minimum(cell[:, :, :, 2], nc - 1)
    flat_cell = (cell[:, :, :, 0] * nc + cell[:, :, :, 1]) * nc + cell[:, :, :, 2]
    n_cells = nc ** 3
    n_cl = int(round(w * n_cells))
    n_cl = min(max(n_cl, 0), n_cells)
    chosen = rng.choice(n_cells, size=n_cl, replace=False) if n_cl else np.array([], dtype=int)
    in_cluster = np.isin(flat_cell, chosen).reshape(shape)
    labels = np.full(shape, -1, dtype=np.int32)
    if n_cl:
        cid = np.full(n_cells, -1, dtype=np.int32)
        cid[chosen] = np.arange(n_cl, dtype=np.int32)
        labels[in_cluster] = cid[flat_cell[in_cluster]]
    # matrix seeds: only inside the matrix volume
    n_seeds = max(1, int(round((1.0 - w) * vol / max(d, 1.0) ** 3 * 1.4)))
    mat_idx = np.flatnonzero(~in_cluster.reshape(-1))
    pick = rng.choice(mat_idx, size=min(n_seeds, mat_idx.size), replace=False)
    seeds = np.stack(np.unravel_index(pick, shape), -1).astype(float) + 0.5
    mat = voronoi_labels(shape, seeds)
    offset = n_cl
    labels[~in_cluster] = mat[~in_cluster] + offset
    used = np.unique(labels)
    remap = -np.ones(int(labels.max()) + 1, dtype=np.int32)
    remap[used] = np.arange(len(used))
    labels = remap[labels]
    return {"labels": labels, "n_grains": int(labels.max()) + 1, "n_clusters": n_cl,
            "cluster_fraction": float(in_cluster.mean()), "w_target": w,
            "lc": lc, "d": d, "shape": shape, "n_cells": n_cells,
            "sv_cluster_theory": 4.0 * w * (1.0 - w) / lc,
            "sv_matrix_theory": 0.5 * k * (1.0 - w) / d}
