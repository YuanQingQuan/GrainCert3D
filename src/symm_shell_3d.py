"""Symmetry- & texture-invariant 3D multi-slice candidate neural solver and Pair-CRC.

Key design principles
---------------------
1. Representation invariance:
   Every input feature is invariant to crystal point group (cubic O / hexagonal D6)
   and global specimen rotation. Grain IDs are used strictly as local equality keys
   for grain-matched 3D message passing, never as numerical features.
2. Four-slice trajectory + asymmetric persistence:
   For each gap [lo, hi], signed distances and 2D trace curvatures are computed on
   the bracketing sections AND the adjacent outer measured sections (lo_prev, hi_next),
   exposing axial boundary curvature and non-persistent grain birth/death geometry.
3. Five-class equivariant head:
   Predicts P(cand_0), ..., P(cand_3), P(novel_event) over the top-4 candidates plus
   an explicit 3D topological birth/death class.
4. Boundary-stratified Pair-CRC:
   Calibrates pair-level misorientation-gradient reliability separately on
   boundary-active pairs (m_recon >= 5 deg) and interior pairs so interiors never
   subsidize sharp-boundary overconfidence.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy import ndimage as ndi

import crystal as cr
from advected import signed_section_distance
from hexagonal import HEX_SYM_QUATS, disorientation as hex_disorientation, invariant_features as hex_features
from observed import track_orientations, track_sections
from section_flow import cubic_features, reliable_flow


TOPK = 4
N_CAND_FEATS = 19
N_GLOB_FEATS = 7


def laplacian_2d(field: np.ndarray) -> np.ndarray:
    """Discrete 2D Laplacian proxy of local grain-boundary curvature."""
    f = field.astype(np.float32)
    p = np.pad(f, 1, mode="edge")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * f


def extract_gap_tensors(
    measured: np.ndarray,
    available: np.ndarray,
    keep: np.ndarray,
    crystal: str = "cubic",
    ref_lab: np.ndarray | None = None,
    ref_map: dict[int, int] | None = None,
    tracks: np.ndarray | None = None,
    qg: dict[int, np.ndarray] | None = None,
    topk: int = TOPK,
) -> tuple[list[dict], np.ndarray, dict[int, np.ndarray]]:
    """Extract hidden-free 4-slice candidate tensors for every gap in a volume.

    Returns (gap_records, tracks, qg).
    Each gap record holds:
      cand_feats : (D, H, W, K, 16) float32
      glob_feats : (D, H, W, 7) float32
      cand_ids   : (D, H, W, K) int32
      cand_miso  : (D, H, W, K, K) float32 -- pairwise disorientation (deg) among top-K
      support    : (D, H, W) bool
      lo, hi     : int section indices
    If ref_lab and ref_map are provided, also stores ground-truth targets for
    training/scoring ONLY:
      target_cls : (D, H, W) int64 in {0..3, 4=novel}
      valid_tgt  : (D, H, W) bool
      correct1   : (D, H, W) float32
      ref_slice  : (D, H, W) int32
    """
    is_hex = crystal == "hexagonal"
    sym_quats = HEX_SYM_QUATS if is_hex else None
    miso_fn = hex_disorientation if is_hex else cr.misorientation_angle
    flow_feat_fn = hex_features if is_hex else cubic_features

    if tracks is None:
        tracks = track_sections(measured, available, sym_quats=sym_quats)
    if qg is None:
        all_grains = np.unique(tracks[tracks > 0])
        table = track_orientations(measured, tracks, sym_quats=sym_quats)
        qg = {int(g): table[int(g)].astype(np.float32) for g in all_grains if int(g) < len(table)}

    feats_flow = flow_feat_fn(measured)
    ny, nx = measured.shape[1:3]
    grid = np.indices((ny, nx), dtype=np.float32)

    # Precompute 2D SDFs & Laplacians per (section_index, grain) lazily
    sdf_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def get_sdf(sec_idx: int, grain: int) -> tuple[np.ndarray, np.ndarray]:
        key = (sec_idx, int(grain))
        if key not in sdf_cache:
            mask = tracks[sec_idx] == grain
            da = signed_section_distance(mask)
            lap = laplacian_2d(da) if mask.any() else np.zeros_like(da)
            sdf_cache[key] = (da, lap)
        return sdf_cache[key]

    present_per_sec = [set(np.unique(tracks[i][tracks[i] > 0]).tolist()) for i in range(len(keep))]
    area_per_sec = []
    for i in range(len(keep)):
        vals, cnts = np.unique(tracks[i][tracks[i] > 0], return_counts=True)
        area_per_sec.append({int(v): float(c) for v, c in zip(vals, cnts)})
    gap_records = []

    for gi, (lo, hi) in enumerate(zip(keep[:-1], keep[1:])):
        gap = int(hi - lo)
        if gap < 2:
            continue
        prev_idx = max(0, gi - 1)
        next_idx = min(len(keep) - 1, gi + 2)
        has_prev = float(gi > 0)
        has_next = float(gi + 2 < len(keep))

        left, right = tracks[gi], tracks[gi + 1]
        va, vb = available[gi], available[gi + 1]
        flow_a, flow_b = reliable_flow(feats_flow[gi], feats_flow[gi + 1], left > 0, right > 0, gap, grid)
        flow_mag = np.linalg.norm(flow_a, axis=0) + np.linalg.norm(flow_b, axis=0)
        flow_asym = np.linalg.norm(flow_a - flow_b, axis=0)

        grains = np.union1d(left[left > 0], right[right > 0])
        if not len(grains):
            continue

        ng = len(grains)
        da_list, db_list, dprev_list, dnext_list = [], [], [], []
        lapa_list, lapb_list = [], []
        ca_list, cb_list = [], []
        for g in grains:
            da, la = get_sdf(gi, g)
            db, lb = get_sdf(gi + 1, g)
            dp, _ = get_sdf(prev_idx, g)
            dn, _ = get_sdf(next_idx, g)
            da_list.append(da)
            db_list.append(db)
            dprev_list.append(dp)
            dnext_list.append(dn)
            lapa_list.append(la)
            lapb_list.append(lb)
            ca_list.append(np.clip(da, -gap, gap))
            cb_list.append(np.clip(db, -gap, gap))

        pres_l = np.array([1.0 if int(g) in present_per_sec[gi] else 0.0 for g in grains], dtype=np.float32)
        pres_r = np.array([1.0 if int(g) in present_per_sec[gi + 1] else 0.0 for g in grains], dtype=np.float32)
        pres_p = np.array([has_prev if int(g) in present_per_sec[prev_idx] else 0.0 for g in grains], dtype=np.float32)
        pres_n = np.array([has_next if int(g) in present_per_sec[next_idx] else 0.0 for g in grains], dtype=np.float32)

        al = np.array([area_per_sec[gi].get(int(g), 0.0) for g in grains], dtype=np.float32)
        ar = np.array([area_per_sec[gi + 1].get(int(g), 0.0) for g in grains], dtype=np.float32)
        ap = np.array([area_per_sec[prev_idx].get(int(g), 0.0) for g in grains], dtype=np.float32)
        an = np.array([area_per_sec[next_idx].get(int(g), 0.0) for g in grains], dtype=np.float32)
        area_min_g = np.clip(np.log1p(np.minimum(al, ar)) / 6.0, 0.0, 1.0)
        area_ratio_g = np.clip(np.log((ar + 1.0) / (al + 1.0)) / 3.0, -1.0, 1.0)
        area_trend_g = np.clip(
            (np.log1p(ar) - np.log1p(al)) - 0.5 * (np.log1p(an) - np.log1p(ap)) * (has_prev * has_next),
            -1.0, 1.0,
        )

        # Pairwise disorientation lookup matrix among grains in this gap (ng x ng)
        gq = np.stack([qg.get(int(g), np.array([1.0, 0.0, 0.0, 0.0], np.float32)) for g in grains])
        # Compute pairwise disorientation only when needed or vectorized: ng is typically ~20-100
        g_miso = np.zeros((ng, ng), dtype=np.float32)
        if ng > 1:
            ii, jj = np.triu_indices(ng, k=1)
            ang = miso_fn(gq[ii], gq[jj]).astype(np.float32)
            g_miso[ii, jj] = ang
            g_miso[jj, ii] = ang

        depth_count = gap - 1
        cand_feats = np.zeros((depth_count, ny, nx, topk, N_CAND_FEATS), dtype=np.float32)
        glob_feats = np.zeros((depth_count, ny, nx, N_GLOB_FEATS), dtype=np.float32)
        cand_ids = np.zeros((depth_count, ny, nx, topk), dtype=np.int32)
        cand_idx_arr = np.full((depth_count, ny, nx, topk), -1, dtype=np.int32)
        cand_miso = np.zeros((depth_count, ny, nx, topk, topk), dtype=np.float32)
        support = np.zeros((depth_count, ny, nx), dtype=bool)

        gy, gx = np.indices((ny, nx))
        kmax = min(topk, ng)

        for depth in range(1, gap):
            d_i = depth - 1
            t = depth / gap
            coord_a = grid - t * flow_a
            coord_b = grid - (1.0 - t) * flow_b
            va_d = ndi.map_coordinates(va.astype(np.float32), coord_a, order=0, mode="nearest") > 0.5
            vb_d = ndi.map_coordinates(vb.astype(np.float32), coord_b, order=0, mode="nearest") > 0.5
            wa, wb = (1.0 - t) * va_d, t * vb_d
            sup = va_d | vb_d
            support[d_i] = sup

            slab_costs = np.full((ng, ny, nx), np.inf, dtype=np.float32)
            adv_a_all = np.empty((ng, ny, nx), dtype=np.float32)
            adv_b_all = np.empty((ng, ny, nx), dtype=np.float32)
            for idx_g in range(ng):
                pa = ndi.map_coordinates(ca_list[idx_g], coord_a, order=1, mode="nearest")
                pb = ndi.map_coordinates(cb_list[idx_g], coord_b, order=1, mode="nearest")
                adv_a_all[idx_g] = pa
                adv_b_all[idx_g] = pb
                slab_costs[idx_g] = np.where(sup, wa * pa + wb * pb, np.inf)

            order = np.argsort(slab_costs, axis=0)
            c0 = slab_costs[order[0], gy, gx]
            inv_gap = 1.0 / gap
            da_stack = np.stack(da_list)
            db_stack = np.stack(db_list)
            dp_stack = np.stack(dprev_list)
            dn_stack = np.stack(dnext_list)
            la_stack = np.stack(lapa_list)
            lb_stack = np.stack(lapb_list)

            for k in range(kmax):
                idx_k = order[k]
                ck = slab_costs[idx_k, gy, gx]
                fin = np.isfinite(ck) & sup
                cand_ids[d_i, fin, k] = grains[idx_k[fin]]
                cand_idx_arr[d_i, fin, k] = idx_k[fin]
                cf = cand_feats[d_i, :, :, k]
                cf[fin, 0] = np.clip((ck[fin] - c0[fin]) * inv_gap, 0.0, 4.0)
                cf[fin, 1] = np.clip(ck[fin] * inv_gap, -2.0, 2.0)
                cf[fin, 2] = np.clip(adv_a_all[idx_k, gy, gx][fin] * inv_gap, -2.0, 2.0)
                cf[fin, 3] = np.clip(adv_b_all[idx_k, gy, gx][fin] * inv_gap, -2.0, 2.0)
                cf[fin, 4] = np.clip(da_stack[idx_k, gy, gx][fin] * inv_gap, -2.0, 2.0)
                cf[fin, 5] = np.clip(db_stack[idx_k, gy, gx][fin] * inv_gap, -2.0, 2.0)
                cf[fin, 6] = np.clip(dp_stack[idx_k, gy, gx][fin] * inv_gap, -2.0, 2.0) * has_prev
                cf[fin, 7] = np.clip(dn_stack[idx_k, gy, gx][fin] * inv_gap, -2.0, 2.0) * has_next
                cf[fin, 8] = pres_l[idx_k[fin]]
                cf[fin, 9] = pres_r[idx_k[fin]]
                cf[fin, 10] = pres_p[idx_k[fin]]
                cf[fin, 11] = pres_n[idx_k[fin]]
                cf[fin, 12] = np.clip(la_stack[idx_k, gy, gx][fin], -2.0, 2.0)
                cf[fin, 13] = np.clip(lb_stack[idx_k, gy, gx][fin], -2.0, 2.0)
                cf[fin, 14] = np.clip(g_miso[idx_k[fin], order[0][fin]] / 60.0, 0.0, 1.5)
                cf[fin, 15] = 1.0
                cf[fin, 16] = area_min_g[idx_k[fin]]
                cf[fin, 17] = area_ratio_g[idx_k[fin]]
                cf[fin, 18] = area_trend_g[idx_k[fin]]

            # Pairwise disorientation among top-K candidates at each voxel
            for a in range(kmax):
                ia = cand_idx_arr[d_i, :, :, a]
                for b in range(a + 1, kmax):
                    ib = cand_idx_arr[d_i, :, :, b]
                    ok_ab = (ia >= 0) & (ib >= 0)
                    vals = np.zeros((ny, nx), dtype=np.float32)
                    vals[ok_ab] = g_miso[ia[ok_ab], ib[ok_ab]]
                    cand_miso[d_i, :, :, a, b] = vals
                    cand_miso[d_i, :, :, b, a] = vals

            gf = glob_feats[d_i]
            gf[..., 0] = t
            gf[..., 1] = min(depth, gap - depth) * inv_gap
            gf[..., 2] = np.clip(flow_mag * (0.5 * inv_gap), 0.0, 3.0)
            gf[..., 3] = np.clip(flow_asym * inv_gap, 0.0, 3.0)
            gf[..., 4] = va_d.astype(np.float32)
            gf[..., 5] = vb_d.astype(np.float32)
            gf[..., 6] = 0.5 * (has_prev + has_next)

        rec = {
            "cand_feats": cand_feats,
            "glob_feats": glob_feats,
            "cand_ids": cand_ids,
            "cand_miso": cand_miso,
            "support": support,
            "lo": int(lo),
            "hi": int(hi),
        }

        if ref_lab is not None and ref_map is not None:
            ref_sl = ref_lab[lo + 1 : hi]
            valid_tgt = support & (ref_sl > 0) & (cand_ids[..., 0] > 0)
            target_cls = np.full((depth_count, ny, nx), topk, dtype=np.int64)
            # Map cand_ids via ref_map
            mapped = np.full_like(cand_ids, -1)
            uniq_c = np.unique(cand_ids[cand_ids > 0])
            for g in uniq_c:
                mapped[cand_ids == g] = ref_map.get(int(g), -1)
            # Assign lowest-cost matching candidate slot; if none, class 4 (NOVEL_EVENT)
            for k in range(topk - 1, -1, -1):
                hit = valid_tgt & (mapped[..., k] == ref_sl)
                target_cls[hit] = k
            correct1 = (mapped[..., 0] == ref_sl).astype(np.float32)
            rec["target_cls"] = target_cls
            rec["valid_tgt"] = valid_tgt
            rec["correct1"] = correct1
            rec["ref_slice"] = ref_sl.astype(np.int32)

        gap_records.append(rec)

    return gap_records, tracks, qg


class GrainMatchedBlock3D(nn.Module):
    """One 3D grain-matched message-passing + cross-candidate attention block."""

    _OFFSETS = (
        (-1, 0, 0), (1, 0, 0),                        # axial z neighbors (group 0)
        (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),  # cardinal xy (group 1)
    )
    _GROUPS = (0, 0, 1, 1, 1, 1)

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.proj_ax = nn.Linear(dim, dim, bias=False)
        self.proj_card = nn.Linear(dim, dim, bias=False)
        self.proj_win = nn.Linear(dim, dim, bias=False)
        # Fuse self + matched_nbr + nbr_winner + match_counts (2 groups)
        self.fuse = nn.Sequential(
            nn.Linear(dim * 3 + 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj_attn = nn.Linear(dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, h: torch.Tensor, cand_ids: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        """h: (B, D, H, W, K, C), cand_ids: (B, D, H, W, K), cand_valid: (B, D, H, W, K) bool."""
        b, d, ht, wt, k, c = h.shape
        x = self.norm1(h)

        # Pad spatial dims (D, H, W) by 1 on each side
        x_pad = F.pad(x, (0, 0, 0, 0, 1, 1, 1, 1, 1, 1))
        id_pad = F.pad(cand_ids, (0, 0, 1, 1, 1, 1, 1, 1), value=0)

        x_grps = (self.proj_ax(x_pad), self.proj_card(x_pad))
        x_win = self.proj_win(x_pad[..., 0:1, :])

        agg_matched = torch.zeros_like(x)
        agg_winner = torch.zeros_like(x)
        match_counts = torch.zeros(b, d, ht, wt, k, 2, device=h.device, dtype=h.dtype)

        pos_ids = cand_ids > 0
        inv_n = 1.0 / len(self._OFFSETS)
        for (dz, dy, dx), grp in zip(self._OFFSETS, self._GROUPS):
            sz = slice(1 + dz, 1 + dz + d)
            sy = slice(1 + dy, 1 + dy + ht)
            sx = slice(1 + dx, 1 + dx + wt)
            nbr_ids = id_pad[:, sz, sy, sx, :]          # (B, D, H, W, K)
            nbr_x = x_grps[grp][:, sz, sy, sx, :, :]     # (B, D, H, W, K, C)
            match = pos_ids.unsqueeze(-1) & (cand_ids.unsqueeze(-1) == nbr_ids.unsqueeze(-2))
            m_float = match.to(h.dtype)
            agg_matched = agg_matched + torch.matmul(m_float, nbr_x)
            match_counts[..., grp] = match_counts[..., grp] + m_float.sum(dim=-1)
            agg_winner = agg_winner + x_win[:, sz, sy, sx, :, :]

        agg_matched = agg_matched * inv_n
        agg_winner = (agg_winner * inv_n).expand_as(x)
        h = h + self.fuse(torch.cat([x, agg_matched, agg_winner, match_counts * 0.25], dim=-1))

        # Vectorized cross-candidate permutation-equivariant self-attention over K
        x2 = self.norm2(h)
        q, k_t, v = self.qkv(x2).chunk(3, dim=-1)
        q = q.view(b, d, ht, wt, k, self.heads, self.head_dim).transpose(-3, -2)
        k_t = k_t.view(b, d, ht, wt, k, self.heads, self.head_dim).transpose(-3, -2)
        v = v.view(b, d, ht, wt, k, self.heads, self.head_dim).transpose(-3, -2)
        scores = torch.matmul(q, k_t.transpose(-1, -2)) * (self.head_dim ** -0.5)
        key_mask = cand_valid.unsqueeze(-2).unsqueeze(-2)  # (B, D, H, W, 1, 1, K)
        # Keep slot 0 unmasked if all invalid to prevent softmax NaN
        key_mask = key_mask | (~cand_valid.any(dim=-1, keepdim=True)).unsqueeze(-2).unsqueeze(-2)
        scores = scores.masked_fill(~key_mask, -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(-3, -2).reshape(b, d, ht, wt, k, c)
        h = h + self.proj_attn(attn_out)
        h = h + self.ffn(self.norm3(h))
        return h


class SymmShell3DNet(nn.Module):
    """3D grain-matched equivariant neural solver over top-K candidate fields."""

    # 22 grain-size-invariant candidate channels derived on-the-fly from the 19 cached channels
    N_INV_CAND = 22

    def __init__(self, n_cand_feats: int = N_INV_CAND, n_glob_feats: int = N_GLOB_FEATS,
                 dim: int = 48, n_blocks: int = 4, topk: int = TOPK):
        super().__init__()
        self.topk = topk
        self.log_beta = nn.Parameter(torch.tensor(1.4))  # exp(1.4) ~ 4.05 physical cost anchor
        self.encoder = nn.Sequential(
            nn.Linear(n_cand_feats + n_glob_feats, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([GrainMatchedBlock3D(dim, heads=4) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(dim)
        self.cand_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        self.novel_head = nn.Sequential(
            nn.Linear(dim * 2 + n_glob_feats, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

    @staticmethod
    def _invariant_cand_feats(cf: torch.Tensor, gf: torch.Tensor) -> torch.Tensor:
        """Transform raw cached candidate features into grain-size-invariant relative/boundary features."""
        # cf: (B, D, H, W, K, 16)
        cost_rel = cf[..., 0:1]
        c0 = cf[..., 0:1, :]  # winner features for relative differences
        adv_da_rel = cf[..., 2:3] - c0[..., 2:3]
        adv_db_rel = cf[..., 3:4] - c0[..., 3:4]
        raw_da_rel = cf[..., 4:5] - c0[..., 4:5]
        raw_db_rel = cf[..., 5:6] - c0[..., 5:6]
        prev_rel = cf[..., 6:7] - c0[..., 6:7]
        next_rel = cf[..., 7:8] - c0[..., 7:8]
        # Bounded proximity via tanh: saturates deep inside large grains so grain size doesn't leak
        prox_cost = torch.tanh(cf[..., 1:2])
        prox_a = torch.tanh(cf[..., 2:3])
        prox_b = torch.tanh(cf[..., 3:4])
        # Axial 2nd-difference curvature proxy (invariant to grain radius)
        has_both_outer = (gf[..., 6:7] > 0.99).unsqueeze(-2).to(cf.dtype)
        ax_curv = (0.5 * (cf[..., 6:7] + cf[..., 7:8]) - 0.5 * (cf[..., 4:5] + cf[..., 5:6])) * has_both_outer
        return torch.cat([
            cost_rel,
            adv_da_rel, adv_db_rel,
            raw_da_rel, raw_db_rel,
            prev_rel, next_rel,
            prox_cost, prox_a, prox_b,
            ax_curv,
            cf[..., 8:19],  # pres(4), curv(2), miso, valid, area_min, area_ratio, area_trend
        ], dim=-1)

    def forward(self, cand_feats: torch.Tensor, glob_feats: torch.Tensor, cand_ids: torch.Tensor) -> torch.Tensor:
        """Returns logits (B, D, H, W, K+1) over candidates 0..K-1 and class K (novel_event)."""
        cand_valid = cand_ids > 0
        inv_cf = self._invariant_cand_feats(cand_feats, glob_feats)
        g_exp = glob_feats.unsqueeze(-2).expand(*inv_cf.shape[:-1], glob_feats.shape[-1])
        h = self.encoder(torch.cat([inv_cf, g_exp], dim=-1))
        h = h * cand_valid.unsqueeze(-1).to(h.dtype)
        for blk in self.blocks:
            h = blk(h, cand_ids, cand_valid)
        h = self.norm_out(h).float()
        beta = torch.exp(self.log_beta).clamp(0.5, 20.0)
        cand_logits = -beta * cand_feats[..., 0].float() + self.cand_head(h).squeeze(-1)
        cand_logits = cand_logits.masked_fill(~cand_valid, -1e4)

        # Pool valid candidate embeddings for explicit 3D topological birth/death logit
        v_mask = cand_valid.unsqueeze(-1).float()
        denom = v_mask.sum(dim=-2).clamp_min(1.0)
        h_mean = (h * v_mask).sum(dim=-2) / denom
        h_max = h.masked_fill(~cand_valid.unsqueeze(-1), -1e4).max(dim=-2).values
        h_max = torch.where(cand_valid.any(dim=-1, keepdim=True), h_max, torch.zeros_like(h_max))
        novel_logit = self.novel_head(torch.cat([h_mean, h_max, glob_feats.float()], dim=-1))
        return torch.cat([cand_logits, novel_logit], dim=-1)


def compute_pair_reliability(
    probs: np.ndarray,
    pred_k: np.ndarray,
    cand_ids: np.ndarray,
    qg: dict[int, np.ndarray],
    miso_fn,
    support: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact candidate-induced misorientation gradient & Pair-CRC features on in-plane neighbor pairs.

    For every adjacent (+y or +x) hidden pair (u, v) on support:
      m_recon      : symmetry-reduced disorientation between predicted grains at u and v
      p_both       : probs[u, pred_k[u]] * probs[v, pred_k[v]]
      p_grad_agree : sum_{a,b} P_u(a) P_v(b) * 1[|DeltaTheta(c_{u,a}, c_{v,b}) - m_recon| <= 5 deg]
      p_novel_any  : 1 - (1 - P_u(novel)) * (1 - P_v(novel))
      same_grain   : 1 if predicted grain IDs at u and v match else 0
    """
    d, ny, nx, kp1 = probs.shape
    k = kp1 - 1
    pred_gid = np.take_along_axis(cand_ids, pred_k[..., None], axis=-1)[..., 0]
    p_win = np.take_along_axis(probs[..., :k], pred_k[..., None], axis=-1)[..., 0]
    p_nov = probs[..., k]

    # Precompute disorientation matrix across all observed grains in this gap
    uniq_g = np.unique(cand_ids[cand_ids > 0])
    g2i = {int(g): idx for idx, g in enumerate(uniq_g)}
    ng = len(uniq_g)
    g_miso = np.zeros((ng, ng), dtype=np.float32)
    if ng > 1:
        gq = np.stack([qg.get(int(g), np.array([1.0, 0.0, 0.0, 0.0], np.float32)) for g in uniq_g])
        ii, jj = np.triu_indices(ng, k=1)
        ang = miso_fn(gq[ii], gq[jj]).astype(np.float32)
        g_miso[ii, jj] = ang
        g_miso[jj, ii] = ang

    # Map cand_ids -> dense index 0..ng-1 (-1 if invalid)
    c_idx = np.full_like(cand_ids, -1)
    for g, idx in g2i.items():
        c_idx[cand_ids == g] = idx
    win_idx = np.take_along_axis(c_idx, pred_k[..., None], axis=-1)[..., 0]

    out = {"m_recon": [], "p_both": [], "p_grad_agree": [], "p_min": [], "p_novel_any": [],
           "same_grain": [], "u_zyx": [], "v_zyx": [], "m_min_set": [], "m_max_set": []}

    for axis_name, dy, dx in (("y", 1, 0), ("x", 0, 1)):
        su = (slice(None), slice(0, ny - dy), slice(0, nx - dx))
        sv = (slice(None), slice(dy, ny), slice(dx, nx))
        ok = support[su] & support[sv] & (win_idx[su] >= 0) & (win_idx[sv] >= 0)
        if not ok.any():
            continue
        iu, iv = win_idx[su][ok], win_idx[sv][ok]
        m_rec = g_miso[iu, iv]
        pu, pv = probs[su][ok][:, :k], probs[sv][ok][:, :k]
        cu, cv = c_idx[su][ok], c_idx[sv][ok]
        # 4x4 candidate pair outer probability & misorientation
        p_uv = pu[:, :, None] * pv[:, None, :]  # (N, K, K)
        valid_ab = (cu[:, :, None] >= 0) & (cv[:, None, :] >= 0)
        m_ab = np.zeros_like(p_uv)
        m_ab[valid_ab] = g_miso[np.clip(cu[:, :, None].repeat(k, 2)[valid_ab], 0, ng - 1),
                                np.clip(cv[:, None, :].repeat(k, 1)[valid_ab], 0, ng - 1)]
        agree = valid_ab & (np.abs(m_ab - m_rec[:, None, None]) <= 5.0)
        p_agree = (p_uv * agree).sum(axis=(1, 2))
        # Plausible set bounds over candidate pairs with joint mass >= 0.02 or top winner
        plaus = valid_ab & (p_uv >= 0.02)
        m_hi = np.where(plaus, m_ab, -1.0).max(axis=(1, 2))
        m_lo = np.where(plaus, m_ab, 999.0).min(axis=(1, 2))
        m_hi = np.maximum(m_hi, m_rec)
        m_lo = np.minimum(m_lo, m_rec)

        zz, yy, xx = np.nonzero(ok)
        out["m_recon"].append(m_rec)
        out["p_both"].append(p_win[su][ok] * p_win[sv][ok])
        out["p_grad_agree"].append(p_agree)
        out["p_min"].append(np.minimum(p_win[su][ok], p_win[sv][ok]))
        out["p_novel_any"].append(1.0 - (1.0 - p_nov[su][ok]) * (1.0 - p_nov[sv][ok]))
        out["same_grain"].append((pred_gid[su][ok] == pred_gid[sv][ok]).astype(np.float32))
        out["m_min_set"].append(m_lo)
        out["m_max_set"].append(m_hi)
        out["u_zyx"].append(np.stack([zz, yy, xx], axis=1))
        out["v_zyx"].append(np.stack([zz, yy + dy, xx + dx], axis=1))

    return {k_name: np.concatenate(v) if v else np.array([]) for k_name, v in out.items()}
