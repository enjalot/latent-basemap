"""Round 6 — Far-novel outskirt seeding for 7-dataset local surgery (`r6_outskirts_sequence.py`).

Fixes the hubness pile-up bug in R4/R5 where far-novel narrow-domain arrivals (`rxrx1`,
`nct_crc`, `rxrx3`, `gz2`, `nih_cxr`) all collapsed onto the same 1-2 MONET C15 hub centroids
(`Alien planet CGI renders` / `Medical skeleton pain diagrams`) around `[-5.5, -5.0, -8.5]`.

Purely embedding-geometry-driven (zero dataset-name hardcoding):
  1. For each arriving batch's coarse anchors `C_nc` (k_nc x 768 unit vectors), compute:
       - `d_int`: median Euclidean distance from each anchor to its 1-NN sibling in `C_nc`
       - `d1_t0`: median Euclidean distance to its 1-NN in `C15_t0`
       - `d15_t0`: median mean Euclidean distance to its 15-NN in `C15_t0`
       - `far_ratio = median(d15_t0 / d_int)`
  2. Three-way placement rule:
       - Case A (Near-novel, `far_ratio < far_novel_ratio_thr = 2.5`):
         Keep exact R4/R5 `_start_1c` docking beside `C15_t0` + `push_outside_spheres`.
       - Case B (Far-novel matching a prior outskirt island, `far_ratio >= 2.5` and best prior
         outskirt island has `median(d1_prev / d1_t0) < outskirt_pair_prev_ratio_thr = 0.95`):
         Lay out `C_nc` via local 3D PCA (classical MDS on cosine distance), Procrustes-align
         its orientation to its `_start_1c` projection onto the matched island, and dock cleanly
         beside that prior outskirt island on the coastal rim.
       - Case C (Truly far-novel, `far_ratio >= 2.5` and no prior outskirt island beats `C15_t0`):
         Seed as a distinct coastal island on the outskirts of the 3D map (`R_out = R_shell_p95 +
         outskirt_shell_margin`), picking an open angular sector with >= `outskirt_t0_clearance`
         from all existing T0 rooms and maximal angular separation from already-placed outskirt
         islands (with a gentle tie-breaker toward the weak T0 match direction). Lay out `C_nc`
         via local 3D PCA scaled to normal coarse-anchor spacing.
  3. Chaining (`chain_step`), C3 `top_up`, `place_rows_majority_side`, decoupled R5 room-cut
     balancing (`balance_new_rooms`), and exact scoring (`wide15/100/400/2000/10000`, `B15`)
     are identical to Round 5. All 19.33M existing MONET images stay 100% frozen (0.000 movement).

Runs exact float32/float64 math on CPU (`OMP_NUM_THREADS=20`) so it never collides with active
GPU services (`ep-chain.service`, `br-b2-score.service`).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault('OMP_NUM_THREADS', '20')
os.environ.setdefault('MKL_NUM_THREADS', '20')

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    OUT,
    check_disk,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    stability_metrics,
)
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import FORWARD_SEQ
from experiments.local_surgery_20261123.r4_core import (
    compute_fit_all_candidates_stats,
    idx_arr,
    slice_arr,
)
from experiments.local_surgery_20261123.r4_d1_rerun import (
    load_seq_cache,
    load_t0_19m_data,
)
from experiments.local_surgery_20261123.r4_settings import (
    create_frozen_settings,
    load_frozen_settings,
    snapshot_settings_used,
    verify_run_settings,
)
from experiments.local_surgery_20261123.r5_sequence_balanced import (
    R5_DIR,
    R5_FROZEN,
    balance_new_rooms,
)

R6_FROZEN = OUT / 'frozen-settings-r6-outskirts.json'
R6_DIR = OUT / 'r6_outskirts'
R6_END = R6_DIR / 'forward_end_state'

CPU_THREADS = int(os.environ.get('R6_CPU_THREADS', '20'))


# ------------------------------------------------------------------ Exact float32/float64 CPU primitives
def exact_topk_cpu(
    X_or_fn,
    n: int,
    C: np.ndarray,
    k: int = 15,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float32 cosine top-k on CPU matching `exact_topk_gpu` (TF32 off)."""
    Ct = torch.from_numpy(np.ascontiguousarray(C, np.float32))
    m_c = len(C)
    k_eff = min(k, m_c)
    ids = np.empty((n, k_eff), dtype=np.int32)
    sims = np.empty((n, k_eff), dtype=np.float32)
    col_blk = 65536
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        xb = X_or_fn(a, b) if callable(X_or_fn) else np.asarray(X_or_fn[a:b], dtype=np.float32)
        Xt = torch.from_numpy(np.ascontiguousarray(xb, np.float32))
        if m_c <= col_blk:
            sc = Xt @ Ct.T
            v, i = torch.topk(sc, k_eff, dim=1)
            ids[a:b] = i.to(torch.int32).numpy()
            sims[a:b] = v.numpy()
        else:
            best_v = torch.full((b - a, k_eff), -9.0, dtype=torch.float32)
            best_i = torch.zeros((b - a, k_eff), dtype=torch.int32)
            for ca in range(0, m_c, col_blk):
                cb = min(m_c, ca + col_blk)
                sc = Xt @ Ct[ca:cb].T
                kc = min(k_eff, cb - ca)
                v, i = torch.topk(sc, kc, dim=1)
                i = i.to(torch.int32) + ca
                comb_v = torch.cat([best_v, v], dim=1)
                comb_i = torch.cat([best_i, i], dim=1)
                best_v, idx = torch.topk(comb_v, k_eff, dim=1)
                best_i = torch.gather(comb_i, 1, idx)
            ids[a:b] = best_i.numpy()
            sims[a:b] = best_v.numpy()
    return ids, sims


def exact_topk_merged_cpu(
    X_batch: np.ndarray,
    I15_t0: np.ndarray,
    S15_t0: np.ndarray,
    C_added: np.ndarray,
    K0: int,
    k: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge precomputed top-k against C18_t0 with exact CPU search on C_added."""
    if len(C_added) == 0:
        return I15_t0.astype(np.int32).copy(), S15_t0.astype(np.float32).copy()
    k_add = min(k, len(C_added))
    I_add, S_add = exact_topk_cpu(slice_arr(X_batch), len(X_batch), C_added, k=k_add)
    I_add = (I_add + K0).astype(np.int32)
    I_comb = np.concatenate([I15_t0.astype(np.int32), I_add], axis=1)
    S_comb = np.concatenate([S15_t0.astype(np.float32), S_add.astype(np.float32)], axis=1)
    part = np.argpartition(-S_comb, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(len(X_batch))[:, None]
    s_top = S_comb[rows, part]
    i_top = I_comb[rows, part]
    ordk = np.argsort(-s_top, axis=1)
    return i_top[rows, ordk], s_top[rows, ordk]


def cpu_emeans(
    X_arr: np.ndarray,
    k: int,
    seed: int,
    epochs: int = 5,
    batch_size: int = 16384,
) -> np.ndarray:
    """Exact float32 CPU port of `_gpu_emeans` (same RNG, perm, dead re-init, L2 norm)."""
    n, d = X_arr.shape
    k = max(1, min(int(k), int(n)))
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    C0 = np.asarray(X_arr[init_idx], dtype=np.float32)
    C0 /= np.maximum(np.linalg.norm(C0, axis=1, keepdims=True), 1e-12)
    C = torch.from_numpy(C0)
    for _ in range(epochs):
        perm = rng.permutation(n)
        sums = torch.zeros((k, d), dtype=torch.float32)
        cnts = torch.zeros(k, dtype=torch.float32)
        Ct = C.t().contiguous()
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            xb = torch.from_numpy(np.asarray(X_arr[perm[a:b]], dtype=np.float32))
            xb = torch.nn.functional.normalize(xb, dim=1)
            best_i = (xb @ Ct).argmax(dim=1)
            sums.index_add_(0, best_i, xb)
            cnts.index_add_(0, best_i, torch.ones(b - a, dtype=torch.float32))
        alive = cnts > 0
        if alive.any():
            C[alive] = torch.nn.functional.normalize(sums[alive], dim=1)
        dead = (~alive).nonzero(as_tuple=False).squeeze(1)
        if dead.numel() > 0:
            re_idx = rng.choice(n, size=int(dead.numel()), replace=(dead.numel() > n))
            xr = torch.from_numpy(np.asarray(X_arr[re_idx], dtype=np.float32))
            C[dead] = torch.nn.functional.normalize(xr, dim=1)
    return C.numpy()


def build_top_up_children_cpu(
    X_rec: np.ndarray,
    c0_local: np.ndarray,
    k_nf: int,
    C_nf: np.ndarray,
    W_nf: np.ndarray,
    seed: int,
    cell_cap: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU port of `r3_c3_undersupply._build_top_up_children`."""
    cnt = np.bincount(c0_local, minlength=k_nf)
    over = np.flatnonzero(cnt > cell_cap)
    if len(over) == 0:
        return np.zeros((0, C_nf.shape[1]), np.float32), np.zeros((0, 3), np.float64), np.zeros(0, np.int32)

    o = np.argsort(c0_local, kind='stable')
    cs, idxs = c0_local[o], o
    u, starts = np.unique(cs, return_index=True)
    ends = np.r_[starts[1:], len(cs)]
    cell_map = {int(c): idxs[a:b] for c, a, b in zip(u, starts, ends)}

    rng = np.random.default_rng(20263000 + seed)
    ch_vecs, ch_pars = [], []
    for c in over:
        c = int(c)
        loc = cell_map.get(c, None)
        if loc is None or len(loc) < 16:
            continue
        Xc = np.asarray(X_rec[loc], np.float32)
        parts = min(int(np.clip(round(len(loc) / 64.0), 2, 8)), len(loc) // 8)
        if parts < 2:
            continue
        K = Xc[rng.choice(len(Xc), parts, replace=False)].copy()
        K /= np.maximum(np.linalg.norm(K, axis=1, keepdims=True), 1e-12)
        for _ in range(15):
            ass = (Xc @ K.T).argmax(axis=1)
            S = np.zeros_like(K)
            np.add.at(S, ass, Xc)
            nr = np.linalg.norm(S, axis=1)
            lv = nr > 1e-8
            K[lv] = S[lv] / nr[lv, None]
        for v in K:
            ch_vecs.append(v)
            ch_pars.append(c)

    if not ch_vecs:
        return np.zeros((0, C_nf.shape[1]), np.float32), np.zeros((0, 3), np.float64), np.zeros(0, np.int32)

    C_ch = np.asarray(ch_vecs, np.float32)
    par_ch = np.asarray(ch_pars, np.int32)
    par_ch_nf, _ = exact_topk_cpu(C_ch, len(C_ch), C_nf, k=min(15, len(C_nf)))
    for i, p_id in enumerate(par_ch):
        if par_ch_nf[i, 0] != p_id:
            rest = [int(x) for x in par_ch_nf[i] if int(x) != int(p_id)][:par_ch_nf.shape[1] - 1]
            par_ch_nf[i] = [int(p_id)] + rest
    W_ch = chain_step(C_ch, C_nf, W_nf, par_ch_nf, rfrac=0.45, K=min(15, len(C_nf)))
    return C_ch, W_ch, par_ch


def place_rows_majority_side_cpu(
    I15_app: np.ndarray,
    I15_old_only: np.ndarray,
    X_arr: np.ndarray,
    C_next: np.ndarray,
    W_next: np.ndarray,
    is_new_centroid: np.ndarray,
    threads: int = 16,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Exact CPU port of `r4_core.place_rows_majority_side`, also returning `c0_placed`
    (the top-1 centroid on the side that actually placed each row)."""
    n_arr = len(I15_app)
    new_c_ids = np.flatnonzero(is_new_centroid).astype(np.int32)
    if len(new_c_ids) == 0:
        pos = place_rows_ms10(I15_old_only.astype(np.int32), idx_arr(X_arr), W_next, C_next, threads=threads)
        return pos, I15_old_only[:, 0].astype(np.int32), {'choose_new_share': 0.0, 'choose_old_share': 1.0, 'mixed_rows_share': 0.0}

    is_new_15 = is_new_centroid[I15_app]
    n_new = is_new_15.sum(axis=1)
    choose_new = (n_new > 7) | ((n_new == 7) & is_new_15[:, 0])
    mixed_share = float(((n_new > 0) & (n_new < 15)).mean())

    C_new_only = C_next[new_c_ids]
    k_new = min(15, len(C_new_only))
    new_rows = np.flatnonzero(choose_new)
    old_rows = np.flatnonzero(~choose_new)

    pos = np.empty((n_arr, 3), dtype=np.float32)
    c0_placed = np.empty(n_arr, dtype=np.int32)
    if len(old_rows) > 0:
        c0_placed[old_rows] = I15_old_only[old_rows, 0].astype(np.int32)
        if len(new_rows) == 0:
            pos = place_rows_ms10(I15_old_only.astype(np.int32), idx_arr(X_arr), W_next, C_next, threads=threads)
        else:
            pos[old_rows] = place_rows_ms10(
                I15_old_only[old_rows].astype(np.int32),
                lambda s: np.asarray(X_arr[old_rows[np.asarray(s)]], dtype=np.float32),
                W_next,
                C_next,
                threads=threads,
            )
    if len(new_rows) > 0:
        I_new_loc, _ = exact_topk_cpu(
            lambda a, b: np.asarray(X_arr[new_rows[a:b]], dtype=np.float32),
            len(new_rows),
            C_new_only,
            k=k_new,
        )
        I_new_glob = new_c_ids[I_new_loc].astype(np.int32)
        c0_placed[new_rows] = I_new_glob[:, 0]
        pos[new_rows] = place_rows_ms10(
            I_new_glob,
            lambda s: np.asarray(X_arr[new_rows[np.asarray(s)]], dtype=np.float32),
            W_next,
            C_next,
            threads=threads,
        )

    stats = {
        'choose_new_share': round(float(choose_new.mean()), 4),
        'choose_old_share': round(float((~choose_new).mean()), 4),
        'mixed_rows_share': round(mixed_share, 4),
    }
    return pos, c0_placed, stats


def space_rooms_cpu(
    init_centers: np.ndarray,
    radii: np.ndarray,
    scale: float = 1.5,
    gap: float = 1.3,
    fixed_mask: np.ndarray | None = None,
    spring_weight: float = 1.0,
    home_targets: np.ndarray | None = None,
    max_iter: int = 300,
) -> np.ndarray:
    """Exact float64 CPU port of `space_rooms_gpu` (home-spring overlap removal)."""
    pos = torch.from_numpy(np.asarray(init_centers, np.float64)).clone()
    orig = torch.from_numpy(np.asarray(home_targets if home_targets is not None else init_centers, np.float64)).clone()
    rad = torch.from_numpy(np.asarray(radii, np.float64) * scale)
    n = pos.shape[0]
    fm = torch.zeros(n, dtype=torch.bool) if fixed_mask is None else torch.from_numpy(np.asarray(fixed_mask, bool))
    f_i = fm[:, None]
    f_j = fm[None, :]
    min_d = (rad[:, None] + rad[None, :]) * gap
    cap = torch.clamp(rad, min=1e-6) * 0.5
    if spring_weight > 0:
        alpha = 1.0 / (1.0 + 4.0 * spring_weight)
        w = torch.where(f_i & ~f_j, alpha, torch.where(~f_i & f_j, 1.0 - alpha, 0.5))
    else:
        w = torch.full((n, n), 0.5, dtype=torch.float64)
    diag_idx = torch.arange(n)

    for _ in range(max_iter):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = torch.linalg.norm(diff, dim=2)
        dist[diag_idx, diag_idx] = float('inf')
        overlap = min_d - dist
        mask = overlap > 0
        if not bool(mask.any().item()):
            break
        safe_d = torch.where(mask, torch.clamp(dist, min=1e-9), 1.0)
        safe_ov = torch.where(mask, overlap, 0.0)
        scale_ij = (safe_ov / safe_d) * w
        step = (diff * scale_ij[:, :, None]).sum(dim=1)
        max_step = torch.linalg.norm(step, dim=1)
        shrink = torch.where(max_step > cap, cap / torch.clamp(max_step, min=1e-12), 1.0)
        pos = pos + step * shrink[:, None]
        if spring_weight > 0 and bool(fm.any().item()):
            pos[fm] = pos[fm] + spring_weight * 0.25 * (orig[fm] - pos[fm])
    return pos.numpy()


def score_map_cpu(
    coords3d: np.ndarray,
    q_pos: np.ndarray,
    true_top: np.ndarray,
    workers: int = 20,
) -> dict[str, np.ndarray]:
    """Exact 3D Euclidean nearest-neighbor scoring via `cKDTree` (matches `score_map_gpu`)."""
    t0 = time.monotonic()
    nq = len(q_pos)
    ntop = true_top.shape[1]
    K = max(ntop, max(KS))
    tree = cKDTree(np.ascontiguousarray(coords3d, np.float32), leafsize=64)
    q_coords = np.ascontiguousarray(coords3d[q_pos], np.float32)
    # Query K + 1 so excluding self leaves exact K neighbors
    _, raw_idx = tree.query(q_coords, k=K + 1, workers=workers)
    wide = np.zeros((nq, len(KS)), dtype=np.float32)
    b15 = np.zeros(nq, dtype=np.float32)
    r01 = np.zeros(nq, dtype=np.float32)
    top15 = np.zeros((nq, 15), dtype=np.int32)
    for j in range(nq):
        me = int(q_pos[j])
        row = raw_idx[j]
        if row[0] == me:
            nb = row[1:K + 1]
        else:
            nb = row[row != me][:K]
        tb = true_top[j]
        tb_set = set(int(x) for x in tb)
        hit = np.fromiter((int(x) in tb_set for x in nb), dtype=np.float32, count=len(nb))
        c = np.cumsum(hit)
        wide[j] = [float(c[k - 1]) / k for k in KS]
        r01[j] = float(c[ntop - 1]) / ntop
        tb15_set = set(int(x) for x in tb[:15])
        b15[j] = sum(1 for x in nb[:15] if int(x) in tb15_set) / 15.0
        top15[j] = nb[:15]
    log(f'score_map_cpu done in {time.monotonic() - t0:.1f}s (n={len(coords3d):,}, nq={nq:,}, K={K:,})')
    return {'wide': wide, 'b15': b15, 'r01': r01, 'top15': top15}


# ------------------------------------------------------------------ Far-novel outskirt seeding
def _fibonacci_sphere(m: int = 256) -> np.ndarray:
    """Deterministic unit vectors uniformly distributed on S^2."""
    i = np.arange(m, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / m)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)


def _local_3d_pca_layout(
    C_nc: np.ndarray,
    target_nn: float = 0.55,
    rad_min: float = 1.0,
    rad_max: float = 2.8,
) -> tuple[np.ndarray, float]:
    """Lay out `C_nc` (k_nc x 768) in 3D via classical MDS / 3D PCA on unit vectors,
    scaled cleanly so median 1-NN spacing matches `target_nn` with p90 radius in `[rad_min, rad_max]`."""
    k = len(C_nc)
    if k == 1:
        return np.zeros((1, 3), dtype=np.float64), rad_min
    Cc = np.asarray(C_nc, dtype=np.float64) - np.asarray(C_nc, dtype=np.float64).mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Cc, full_matrices=False)
    d_use = min(3, U.shape[1])
    pts = np.zeros((k, 3), dtype=np.float64)
    pts[:, :d_use] = U[:, :d_use] * S[:d_use]
    # Enforce deterministic sign convention on each principal axis
    for ax in range(d_use):
        imax = int(np.argmax(np.abs(pts[:, ax])))
        if pts[imax, ax] < 0:
            pts[:, ax] *= -1.0
    pts -= pts.mean(axis=0, keepdims=True)

    # Compute raw median 1-NN spacing
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn1 = float(np.median(dmat.min(axis=1)))
    if nn1 < 1e-9:
        # Degenerate fallback: tiny Fibonacci ball
        pts = _fibonacci_sphere(k) * rad_min
        return pts, rad_min

    scale = target_nn / nn1
    pts *= scale
    r_p90 = float(np.percentile(np.linalg.norm(pts, axis=1), 90))
    if r_p90 > rad_max:
        pts *= (rad_max / r_p90)
        r_p90 = rad_max
    elif r_p90 < rad_min:
        pts *= (rad_min / max(r_p90, 1e-6))
        r_p90 = rad_min
    return pts, r_p90


def _align_rotation_3d(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes rotation R (det=+1) aligning centered `src` to centered `tgt`."""
    if len(src) < 3:
        return np.eye(3, dtype=np.float64)
    A = src - src.mean(axis=0, keepdims=True)
    B = tgt - tgt.mean(axis=0, keepdims=True)
    if np.linalg.norm(A) < 1e-9 or np.linalg.norm(B) < 1e-9:
        return np.eye(3, dtype=np.float64)
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R


def place_coarse_outskirts(
    C_nc: np.ndarray,
    par_nc_c15: np.ndarray,
    sim_nc_c15: np.ndarray,
    W15_t0: np.ndarray,
    obs_cen: np.ndarray,
    obs_rad: np.ndarray,
    rcen_t0: np.ndarray,
    rrad_t0: np.ndarray,
    rmass_t0: np.ndarray,
    prior_outskirt_islands: list[dict[str, Any]],
    frozen: dict[str, Any],
    tag: str = '',
) -> tuple[np.ndarray, dict[str, Any]]:
    """Purely embedding-similarity-driven coarse-anchor placement with far-novel outskirt seeding."""
    far_ratio_thr = float(frozen['far_novel_ratio_thr'])
    pair_prev_thr = float(frozen['outskirt_pair_prev_ratio_thr'])
    shell_pct = float(frozen['outskirt_shell_pct'])
    shell_margin = float(frozen['outskirt_shell_margin'])
    t0_clearance = float(frozen['outskirt_t0_clearance'])
    target_nn = float(frozen['outskirt_target_nn'])
    rad_min, rad_max = float(frozen['outskirt_radius_clamp'][0]), float(frozen['outskirt_radius_clamp'][1])

    k_nc = len(C_nc)
    # 1. Purely geometric far-novelty diagnostics (no dataset names!)
    d1_t0 = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15[:, 0].astype(np.float64), 0.0))
    d15_t0 = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15.astype(np.float64), 0.0)).mean(axis=1)
    if k_nc > 1:
        S_int = np.asarray(C_nc, np.float32) @ np.asarray(C_nc, np.float32).T
        np.fill_diagonal(S_int, -1.0)
        int_top1 = S_int.max(axis=1).astype(np.float64)
        d_int = np.sqrt(np.maximum(2.0 - 2.0 * int_top1, 1e-6))
        far_ratio = float(np.median(d15_t0 / d_int))
        d1_over_dint = float(np.median(d1_t0 / d_int))
    else:
        int_top1 = np.zeros(k_nc, dtype=np.float64)
        far_ratio = 0.0
        d1_over_dint = 0.0

    u1, c1 = np.unique(par_nc_c15[:, 0], return_counts=True)
    top1_hub_share = float(c1.max() / max(k_nc, 1))
    uniq_top1_ratio = float(len(u1) / max(k_nc, 1))

    diag: dict[str, Any] = {
        'k_nc': int(k_nc),
        'c15_top1_med': round(float(np.median(sim_nc_c15[:, 0])), 4),
        'c15_mean15_med': round(float(np.median(sim_nc_c15.mean(axis=1))), 4),
        'int_top1_med': round(float(np.median(int_top1)), 4),
        'd1_t0_over_d_int': round(d1_over_dint, 3),
        'far_ratio_d15_over_d_int': round(far_ratio, 3),
        'top1_hub_share': round(top1_hub_share, 3),
        'uniq_top1_ratio': round(uniq_top1_ratio, 3),
        'prior_island_ratios': {},
    }

    # Weak/normal 1c target positions (used directly for near-novel; used only as directional hint for outskirts)
    W_1c = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)

    # Case A: Near-novel -> keep exact R4/R5 interior docking!
    if far_ratio < far_ratio_thr:
        W_nc, n_pushed = push_outside_spheres(W_1c, obs_cen, obs_rad, margin=1.2)
        diag.update({
            'placement_mode': 'interior_1c',
            'paired_with': None,
            'pushed_count': int(n_pushed),
            'landing_center': [round(float(x), 3) for x in W_nc.mean(axis=0)],
        })
        return W_nc, diag

    # Far-novel: check similarity to every previously placed outskirt island
    com = np.average(rcen_t0, axis=0, weights=np.maximum(rmass_t0, 1.0))
    r_shell = float(np.percentile(np.linalg.norm(rcen_t0 - com, axis=1), shell_pct))
    R_out = r_shell + shell_margin

    best_isl = None
    best_ratio = float('inf')
    best_cos = -1.0
    for isl in prior_outskirt_islands:
        S_prev = np.asarray(C_nc, np.float32) @ np.asarray(isl['C_nc'], np.float32).T
        top1_p = S_prev.max(axis=1).astype(np.float64)
        d1_p = np.sqrt(np.maximum(2.0 - 2.0 * top1_p, 0.0))
        rat = float(np.median(d1_p / np.maximum(d1_t0, 1e-6)))
        c_med = float(np.median(top1_p))
        diag['prior_island_ratios'][isl['tag']] = {
            'cos_med': round(c_med, 4),
            'd1_prev_over_d1_t0': round(rat, 3),
        }
        if rat < best_ratio:
            best_ratio = rat
            best_cos = c_med
            best_isl = isl

    local_xyz, isl_rad = _local_3d_pca_layout(C_nc, target_nn=target_nn, rad_min=rad_min, rad_max=rad_max)

    # Case B: Far-novel strongly matching a previously placed outskirt island -> dock cleanly beside it!
    if best_isl is not None and best_ratio < pair_prev_thr:
        # Align local 3D orientation to 1c projection onto the matched island's anchors
        S_p = np.asarray(C_nc, np.float32) @ np.asarray(best_isl['C_nc'], np.float32).T
        k_p = min(15, len(best_isl['C_nc']))
        par_p = np.argpartition(-S_p, kth=k_p - 1, axis=1)[:, :k_p]
        sim_p = np.take_along_axis(S_p, par_p, axis=1)
        W_proj = _start_1c(sim_p, par_p, best_isl['W_nc'])
        R_align = _align_rotation_3d(local_xyz, W_proj)
        local_rot = local_xyz @ R_align.T

        # Choose a clean tangential-outward docking offset beside `best_isl`
        base_c = best_isl['center']
        u_rad = base_c - com
        u_rad /= max(float(np.linalg.norm(u_rad)), 1e-9)
        # Build orthonormal tangent frame (t1, t2) perpendicular to u_rad
        ref = np.array([0.0, 0.0, 1.0]) if abs(u_rad[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(u_rad, ref); t1 /= np.linalg.norm(t1)
        t2 = np.cross(u_rad, t1); t2 /= np.linalg.norm(t2)

        dock_dist = float(best_isl['radius']) + isl_rad + 2.2
        best_dock = None
        best_clear = -1e9
        for ang in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False):
            tang = np.cos(ang) * t1 + np.sin(ang) * t2
            # Slightly outward so it stays cleanly on the coastal rim
            cand_c = base_c + dock_dist * (0.94 * tang + 0.34 * u_rad)
            d_obs = np.linalg.norm(obs_cen - cand_c[None, :], axis=1) - obs_rad
            min_cl = float(d_obs.min())
            if min_cl > best_clear:
                best_clear = min_cl
                best_dock = cand_c

        W_nc = best_dock[None, :] + local_rot
        W_nc, n_pushed = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.5)
        u_final = W_nc.mean(axis=0) - com
        u_final /= max(float(np.linalg.norm(u_final)), 1e-9)
        prior_outskirt_islands.append({
            'tag': tag,
            'C_nc': np.asarray(C_nc, np.float32).copy(),
            'W_nc': W_nc.copy(),
            'center': W_nc.mean(axis=0).copy(),
            'dir': u_final,
            'radius': float(isl_rad),
            'paired_with': best_isl['tag'],
        })
        diag.update({
            'placement_mode': 'outskirt_paired',
            'paired_with': best_isl['tag'],
            'best_prev_cos': round(best_cos, 4),
            'best_prev_ratio': round(best_ratio, 3),
            'island_radius': round(float(isl_rad), 3),
            'dock_clearance': round(float(best_clear), 3),
            'pushed_count': int(n_pushed),
            'landing_center': [round(float(x), 3) for x in W_nc.mean(axis=0)],
            'dist_to_com': round(float(np.linalg.norm(W_nc.mean(axis=0) - com)), 2),
        })
        return W_nc, diag

    # Case C: Truly far-novel -> seed on a well-separated open coastal sector on the outskirts!
    U_dirs = _fibonacci_sphere(256)
    cands = com[None, :] + R_out * U_dirs  # (256, 3)
    # Surface clearance from every T0 room (automatically avoids the y=+48 outlier tail!)
    t0_clear = np.empty(len(cands), dtype=np.float64)
    for i in range(len(cands)):
        d_t0 = np.linalg.norm(rcen_t0 - cands[i], axis=1) - rrad_t0
        t0_clear[i] = float(d_t0.min())

    valid = t0_clear >= t0_clearance
    if not valid.any():
        valid = t0_clear >= float(np.percentile(t0_clear, 75))

    # Weak preferred direction from 1c matches (used gently for Island #1 and as a light tie-breaker after)
    pref_vec = W_1c.mean(axis=0) - com
    pn = float(np.linalg.norm(pref_vec))
    u_pref = pref_vec / pn if pn > 1e-6 else np.array([-0.5, -0.5, -0.7]) / np.linalg.norm([-0.5, -0.5, -0.7])
    align_pref = U_dirs @ u_pref  # [-1, 1]

    if len(prior_outskirt_islands) == 0:
        # First outskirt island: nearest clearly open coastal sector in the weak preferred direction
        scores = np.where(valid, 0.70 * align_pref + 0.30 * np.minimum(t0_clear, 10.0) / 10.0, -1e9)
    else:
        # Subsequent outskirt islands: max-min 3D separation from all prior outskirt islands on the clear rim!
        prior_centers = np.array([isl['center'] for isl in prior_outskirt_islands], dtype=np.float64)
        d_prior = np.linalg.norm(cands[:, None, :] - prior_centers[None, :, :], axis=2).min(axis=1)
        scores = np.where(
            valid,
            (d_prior / R_out) + 0.12 * align_pref + 0.08 * np.minimum(t0_clear, 10.0) / 10.0,
            -1e9,
        )

    best_idx = int(np.argmax(scores))
    landing_center = cands[best_idx]
    landing_dir = U_dirs[best_idx]

    W_nc = landing_center[None, :] + local_xyz
    W_nc, n_pushed = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.5)
    prior_outskirt_islands.append({
        'tag': tag,
        'C_nc': np.asarray(C_nc, np.float32).copy(),
        'W_nc': W_nc.copy(),
        'center': W_nc.mean(axis=0).copy(),
        'dir': landing_dir.copy(),
        'radius': float(isl_rad),
        'paired_with': None,
    })
    diag.update({
        'placement_mode': 'outskirt_new_island',
        'paired_with': None,
        'best_prev_cos': round(best_cos, 4) if best_isl is not None else None,
        'best_prev_ratio': round(best_ratio, 3) if best_isl is not None else None,
        'island_radius': round(float(isl_rad), 3),
        't0_surface_clearance': round(float(t0_clear[best_idx]), 3),
        'pushed_count': int(n_pushed),
        'landing_center': [round(float(x), 3) for x in W_nc.mean(axis=0)],
        'dist_to_com': round(float(np.linalg.norm(W_nc.mean(axis=0) - com)), 2),
        'r_shell_p95': round(r_shell, 2),
        'r_out_target': round(R_out, 2),
    })
    return W_nc, diag


def apply_arrival_r6_cpu(
    X_arr: np.ndarray,
    C_cur: np.ndarray,
    W_cur: np.ndarray,
    rad_cur: np.ndarray,
    C15_t0: np.ndarray,
    W15_t0: np.ndarray,
    obs_cen: np.ndarray,
    obs_rad: np.ndarray,
    rcen_t0: np.ndarray,
    rrad_t0: np.ndarray,
    rmass_t0: np.ndarray,
    prior_outskirt_islands: list[dict[str, Any]],
    frozen: dict[str, Any],
    seed: int,
    tag: str,
    I15_t0_pre: np.ndarray,
    S15_t0_pre: np.ndarray,
    K0: int,
    emeans_epochs: int = 5,
) -> dict[str, Any]:
    """Execute one single-batch arrival using `frozen-settings-r6-outskirts.json` on CPU."""
    t_total0 = time.monotonic()
    n_arr = len(X_arr)
    K_prev = len(C_cur)

    novelty_mode = str(frozen['novelty_mode'])
    fit_all_margin = float(frozen['fit_all_margin'])
    min_grp = int(frozen['min_group_size'])
    chain_k = int(frozen['chain_k'])
    chain_rfrac = float(frozen['chain_radius_frac'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])
    maj_side = bool(frozen['majority_side_placement'])
    assert novelty_mode == 'fit_all'

    # 1. Exact top-15 against C_cur = [C18_t0, C_added_so_far]
    t0 = time.monotonic()
    I15_cur, S15_cur = exact_topk_merged_cpu(X_arr, I15_t0_pre, S15_t0_pre, C_cur[K0:], K0, k=chain_k)
    t_scan = time.monotonic() - t0
    cos1_b = np.asarray(S15_cur[:, 0], dtype=np.float32)

    C_nf = np.zeros((0, 768), np.float32)
    W_nf = np.zeros((0, 3), np.float64)
    C_nc = np.zeros((0, 768), np.float32)
    W_nc = np.zeros((0, 3), np.float64)
    kept_nov_mask = np.zeros(n_arr, dtype=bool)
    outskirt_diag = None
    pass1_rpc = 0.0
    c3_fired = False
    k_nf_pass1 = 0
    k_nf_added_c3 = 0
    t_fit_cand = 0.0
    t_filt = 0.0
    t_coarse_place = 0.0
    t_top_up = 0.0

    # 2. Gate-free `fit_all` novelty step (identical to R4/R5)
    if n_arr >= min_grp:
        t0 = time.monotonic()
        k_cand = max(16, int(round(n_arr / 64.0)))
        C_cand = cpu_emeans(X_arr, k_cand, seed=20268000 + seed * 100, epochs=emeans_epochs)
        t_fit_cand = time.monotonic() - t0

        t0 = time.monotonic()
        Ic, Sc = exact_topk_cpu(slice_arr(X_arr), n_arr, C_cand, k=1)
        cnt_beats, mean_gain, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_b, len(C_cand))
        keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= fit_all_margin))
        t_filt = time.monotonic() - t0

        if len(keep_c) > 0:
            C_nf = C_cand[keep_c]
            k_nf_pass1 = len(C_nf)
            km = np.zeros(len(C_cand), bool)
            km[keep_c] = True
            kept_loc = np.flatnonzero(beats & km[Ic[:, 0]]).astype(np.int32)
            kept_nov_mask[kept_loc] = True

    # 3. Coarse anchors + Far-novel outskirt seeding + Chaining + C3 top-up
    if len(C_nf) > 0:
        t0 = time.monotonic()
        kept_loc = np.flatnonzero(kept_nov_mask).astype(np.int32)
        k_nc = max(4, min(len(C_nf), max(8 if len(kept_loc) > 50_000 else 4, int(round(len(C_nf) / 32.0)))))
        C_nc = cpu_emeans(X_arr[kept_loc], k_nc, seed=20268100 + seed * 100, epochs=emeans_epochs)

        par_nf_nc, _ = exact_topk_cpu(C_nf, len(C_nf), C_nc, k=min(chain_k, len(C_nc)))
        par_nc_c15, sim_nc_c15 = exact_topk_cpu(C_nc, len(C_nc), C15_t0, k=chain_k)

        W_nc, outskirt_diag = place_coarse_outskirts(
            C_nc=C_nc,
            par_nc_c15=par_nc_c15,
            sim_nc_c15=sim_nc_c15,
            W15_t0=W15_t0,
            obs_cen=obs_cen,
            obs_rad=obs_rad,
            rcen_t0=rcen_t0,
            rrad_t0=rrad_t0,
            rmass_t0=rmass_t0,
            prior_outskirt_islands=prior_outskirt_islands,
            frozen=frozen,
            tag=tag,
        )
        W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc)))
        t_coarse_place = time.monotonic() - t0

        # C3 undersupply trigger check (`pass1_rpc > c3_thr`)
        t0 = time.monotonic()
        I_n1, S_n1 = exact_topk_cpu(slice_arr(X_arr), n_arr, C_nf, k=1)
        rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_b)
        pass1_rpc = float(len(rec_loc) / max(len(C_nf), 1))
        if pass1_rpc > c3_thr and c3_var == 'top_up' and len(rec_loc) >= min_grp:
            c3_fired = True
            C_ch, W_ch, _ = build_top_up_children_cpu(
                X_arr[rec_loc], I_n1[rec_loc, 0], len(C_nf), C_nf, W_nf,
                seed=seed * 100 + 7, cell_cap=int(c3_thr),
            )
            k_nf_added_c3 = len(C_ch)
            if len(C_ch) > 0:
                C_nf = np.concatenate([C_nf, C_ch], 0)
                W_nf = np.concatenate([W_nf, W_ch], 0)
        t_top_up = time.monotonic() - t0

    C_next = np.concatenate([C_cur, C_nf], 0)
    W_next = np.concatenate([W_cur, W_nf], 0)

    # 4. Exact top-15 against C_next & new centroid radii
    t0 = time.monotonic()
    if len(C_nf) > 0:
        I15_app, _ = exact_topk_merged_cpu(X_arr, I15_cur, S15_cur, C_nf, K_prev, k=chain_k)
        ids_nr, sims_nr = exact_topk_cpu(C_nf, len(C_nf), C_next, k=chain_k + 1)
        idx_a = np.arange(K_prev, len(C_next), dtype=np.int32)
        sm = ids_nr[:, 0] == idx_a
        so = np.where(sm[:, None], sims_nr[:, 1:chain_k + 1], sims_nr[:, :chain_k])
        new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
        rad_next = np.concatenate([rad_cur, new_rad])
    else:
        I15_app = I15_cur
        rad_next = rad_cur
    t_app_search = time.monotonic() - t0

    # 5. Row placement (exact R4/R5 majority-side local frame!)
    t0 = time.monotonic()
    maj_stats = None
    if maj_side and len(C_nf) > 0:
        is_new_c = np.arange(len(C_next), dtype=np.int32) >= K_prev
        pos_arr, c0_placed, maj_stats = place_rows_majority_side_cpu(
            I15_app, I15_cur, X_arr, C_next, W_next, is_new_c, threads=16,
        )
    else:
        pos_arr = place_rows_ms10(I15_app, idx_arr(X_arr), W_next, C_next, threads=16)
        c0_placed = I15_app[:, 0].astype(np.int32)
    t_place_rows = time.monotonic() - t0

    new_share = float((I15_app[:, 0] >= K_prev).mean()) if len(C_nf) > 0 else 0.0
    final_rpc = float((I15_app[:, 0] >= K_prev).sum() / max(len(C_nf), 1)) if len(C_nf) > 0 else 0.0

    return {
        'C_next': C_next, 'W_next': W_next, 'rad_next': rad_next,
        'C_nf': C_nf, 'W_nf': W_nf, 'C_nc': C_nc, 'W_nc': W_nc,
        'I15_app': I15_app, 'I15_cur': I15_cur, 'pos_arr': pos_arr, 'c0_placed': c0_placed,
        'kept_nov_mask': kept_nov_mask,
        'maj_side_stats': maj_stats,
        'outskirt_diag': outskirt_diag,
        'meta': {
            'n_rows': int(n_arr),
            'novelty_mode': novelty_mode,
            'kept_nov_share': round(float(kept_nov_mask.mean()), 4),
            'k_nf_pass1': int(k_nf_pass1),
            'k_nf_final': int(len(C_nf)),
            'k_nf_added_c3': int(k_nf_added_c3),
            'k_nc': int(len(C_nc)),
            'pass1_rpc': round(pass1_rpc, 2),
            'final_rpc': round(final_rpc, 2),
            'c3_fired': bool(c3_fired),
            'new_centroid_share': round(new_share, 4),
            'existing_centroid_share': round(1.0 - new_share, 4),
        },
        'timings': {
            'scan_s': round(t_scan, 2),
            'fit_cand_s': round(t_fit_cand, 2),
            'filt_s': round(t_filt, 2),
            'coarse_place_s': round(t_coarse_place, 2),
            'top_up_s': round(t_top_up, 2),
            'app_search_s': round(t_app_search, 2),
            'place_rows_s': round(t_place_rows, 2),
            'total_s': round(time.monotonic() - t_total0, 2),
        },
    }


def build_r6_settings() -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    changes = {
        'far_novel_outskirts': True,
        'far_novel_ratio_thr': 2.5,
        'outskirt_pair_prev_ratio_thr': 0.95,
        'outskirt_shell_pct': 95.0,
        'outskirt_shell_margin': 5.0,
        'outskirt_t0_clearance': 4.5,
        'outskirt_target_nn': 0.55,
        'outskirt_radius_clamp': [1.0, 2.8],
    }
    provenance = {
        'step': 'R6 far-novel outskirt seeding comparison against R5',
        'created_directly_from': str(R5_FROZEN),
        'rationale': (
            'Purely embedding-geometry-driven outskirt seeding: batches whose coarse anchors '
            'collapse tightly relative to their 15-NN C15_t0 distances (median d15_t0 / d_int >= 2.5) '
            'are classified as far-novel. If a far-novel batch is closer to a prior outskirt island '
            'than to C15_t0 (median d1_prev / d1_t0 < 0.95), it docks beside that island; otherwise '
            'it seeds as a distinct coastal island on an open sector at R_shell_p95 + 5.0 with '
            'local 3D PCA coarse-anchor layout.'
        ),
    }
    return create_frozen_settings(
        base_path=R5_FROZEN,
        out_path=R6_FROZEN,
        changes=changes,
        version='local-surgery-r6-outskirts-20261126',
        provenance=provenance,
    )


def compute_pairwise_separations(reg_centers: dict[str, list[float]], med_r0: float) -> dict[str, dict[str, float]]:
    names = list(FORWARD_SEQ)
    out = {}
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            ca, cb = np.asarray(reg_centers[a], np.float64), np.asarray(reg_centers[b], np.float64)
            d = float(np.linalg.norm(ca - cb))
            out[f'{a}__{b}'] = {'h2_dist': round(d, 2), 'room_radii': round(d / med_r0, 2)}
    return out


def main():
    t0_all = time.monotonic()
    torch.set_num_threads(CPU_THREADS)
    R6_DIR.mkdir(parents=True, exist_ok=True)
    R6_END.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='r6_outskirts')

    _, r6_sha, diff_rows = build_r6_settings()
    frozen, frozen_sha = load_frozen_settings(R6_FROZEN)
    assert frozen_sha == r6_sha
    log(f'R6 wrote {R6_FROZEN.name} (sha256={r6_sha[:16]}...), CPU_THREADS={CPU_THREADS}')

    t0_data = load_t0_19m_data()
    seq_cache = load_seq_cache(t0_data)

    pos_t0 = t0_data['pos_t0']
    N0 = len(pos_t0)
    C18_t0, W18_t0, rad_t0 = t0_data['C18_t0'], t0_data['W18_t0'], t0_data['rad_t0']
    C15_t0, W15_t0 = t0_data['C15_t0'], t0_data['W15_t0']
    K0 = len(C18_t0)
    node_room_t0 = t0_data['node_room_t0']
    c18_mass_t0 = t0_data['c18_mass_t0']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = (
        t0_data['rcen_t0'], t0_data['rrad_t0'], t0_data['rspaced_t0'], t0_data['rmass_t0']
    )
    n_r0 = len(rcen_t0)
    med_r0 = float(np.median(rrad_t0))

    spr = float(frozen['spring_weight'])
    sp_scale = float(frozen['spacing_scale'])
    sp_gap = float(frozen['spacing_gap'])
    target_room_size = int(frozen['target_room_size'])
    dwarf_min = int(frozen['new_room_balance_dwarf_min_rows'])
    giant_max = int(frozen['new_room_balance_giant_max_rows'])
    giant_part = int(frozen['new_room_balance_giant_part_rows'])
    chain_k = int(frozen['chain_k'])

    # Precompute (and cache under r6_outskirts/t0_scan_cache/) exact top-15 of each dataset against C18_t0 ONCE!
    scan_cache_dir = R6_DIR / 't0_scan_cache'
    scan_cache_dir.mkdir(exist_ok=True)
    t0_scans: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds_name in FORWARD_SEQ:
        ip = scan_cache_dir / f'{ds_name}_I15.i32.npy'
        sp = scan_cache_dir / f'{ds_name}_S15.f32.npy'
        if ip.exists() and sp.exists():
            t0_scans[ds_name] = (np.load(ip), np.load(sp))
            log(f'Loaded cached T0 scan for {ds_name}')
        else:
            ts0 = time.monotonic()
            Xd = seq_cache['X_by_ds'][ds_name]
            I15, S15 = exact_topk_cpu(slice_arr(Xd), len(Xd), C18_t0, k=chain_k, chunk=4096)
            np.save(ip, I15)
            np.save(sp, S15)
            t0_scans[ds_name] = (I15, S15)
            log(f'Computed T0 scan for {ds_name} ({len(Xd):,} rows) in {time.monotonic() - ts0:.1f}s')

    # Run 7-dataset forward sequence with outskirt seeding (seed=0 matching R4/R5)
    seed = 0
    C_cur = C18_t0.copy()
    W_cur = W18_t0.copy()
    rad_cur = rad_t0.copy()
    node_room_obs = node_room_t0.copy()  # Unbalanced compact obstacle spheres (matching R5 decoupled design)
    c_mass_cur = c18_mass_t0.copy()
    rcen_obs, rrad_obs, rspaced_obs = rcen_t0.copy(), rrad_t0.copy(), rspaced_t0.copy()

    prior_outskirt_islands: list[dict[str, Any]] = []
    pos_arr_parts = []
    c0_arr_parts = []
    arrived_slices = {}
    arrived_obs_rooms = {}
    steps_log = []
    cur_global = N0

    for step_i, ds_name in enumerate(FORWARD_SEQ, start=1):
        ts_st = time.monotonic()
        X_ds = seq_cache['X_by_ds'][ds_name]
        n_ds = len(X_ds)
        K_prev = len(C_cur)
        n_rooms_prev = len(rcen_obs)

        I15_t0_pre, S15_t0_pre = t0_scans[ds_name]
        arr_out = apply_arrival_r6_cpu(
            X_arr=X_ds,
            C_cur=C_cur,
            W_cur=W_cur,
            rad_cur=rad_cur,
            C15_t0=C15_t0,
            W15_t0=W15_t0,
            obs_cen=rcen_obs,
            obs_rad=rrad_obs,
            rcen_t0=rcen_t0,
            rrad_t0=rrad_t0,
            rmass_t0=rmass_t0,
            prior_outskirt_islands=prior_outskirt_islands,
            frozen=frozen,
            seed=seed,
            tag=ds_name,
            I15_t0_pre=I15_t0_pre,
            S15_t0_pre=S15_t0_pre,
            K0=K0,
            emeans_epochs=5,
        )
        C_cur, W_cur, rad_cur = arr_out['C_next'], arr_out['W_next'], arr_out['rad_next']
        pos_ds = arr_out['pos_arr']
        c0_ds = arr_out['c0_placed']

        c_mass_next = np.zeros(len(C_cur), dtype=np.int64)
        c_mass_next[:K_prev] = c_mass_cur
        np.add.at(c_mass_next, c0_ds, 1)
        c_mass_cur = c_mass_next

        # Compact obstacle rooms (exact R4/R5 logic)
        nr_next = np.full(len(C_cur), -1, dtype=np.int32)
        nr_next[:K_prev] = node_room_obs
        k_new_c = len(C_cur) - K_prev
        if k_new_c > 0:
            nov_mass = int(c_mass_cur[K_prev:].sum())
            kn = max(4, int(round(nov_mass / target_room_size)))
            nl, _ = cut_rooms_kmeans(W_cur[K_prev:], np.maximum(c_mass_cur[K_prev:], 1), kn, seed=seed * 100 + step_i)
            nr_next[K_prev:] = n_rooms_prev + nl
            n_rooms_next = n_rooms_prev + int(nl.max()) + 1
        else:
            n_rooms_next = n_rooms_prev
        node_room_obs = nr_next
        arrived_obs_rooms[ds_name] = (int(n_rooms_prev), int(n_rooms_next))

        rmass_obs, rcen_obs, rrad_obs = room_stats(W_cur, c_mass_cur, node_room_obs, n_rooms_next)
        init_sp = rcen_obs.copy()
        init_sp[:n_rooms_prev] = rspaced_obs
        home_t = init_sp.copy()
        home_t[:n_r0] = rspaced_t0
        fm = np.zeros(n_rooms_next, dtype=bool); fm[:n_r0] = True
        rspaced_obs = space_rooms_cpu(init_sp, rrad_obs, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=home_t)

        arrived_slices[ds_name] = [int(cur_global), int(cur_global + n_ds)]
        cur_global += n_ds
        pos_arr_parts.append(pos_ds)
        c0_arr_parts.append(c0_ds)

        od = arr_out['outskirt_diag']
        log(
            f'R6 step {step_i}/7 ({ds_name:9s}): mode={od["placement_mode"]:19s} '
            f'far_ratio={od["far_ratio_d15_over_d_int"]:5.2f} paired={od["paired_with"]} '
            f'center={od["landing_center"]} k_nf={arr_out["meta"]["k_nf_final"]} '
            f'k_nc={arr_out["meta"]["k_nc"]} obs_rooms+={n_rooms_next - n_rooms_prev} ({time.monotonic() - ts_st:.1f}s)'
        )
        steps_log.append({
            'step': step_i,
            'arrived': ds_name,
            'arrival_meta': arr_out['meta'],
            'outskirt_diag': od,
            'maj_side_stats': arr_out['maj_side_stats'],
            'timings': arr_out['timings'],
            'obs_rooms_added': int(n_rooms_next - n_rooms_prev),
        })

    # Decoupled R5 room-cut balancing (exact `balance_new_rooms` from r5_sequence_balanced.py)
    pos_arr = np.concatenate(pos_arr_parts, axis=0)
    c0_arr = np.concatenate(c0_arr_parts, axis=0)
    K_tot = len(C_cur)

    # Use exact centroid map positions `W_cur` (never distorted by rare cross-island majority-side rows!)
    W_mean_all = W_cur.copy()
    W_mean_all[:K0] = W18_t0

    nr_bal = np.full(K_tot, -1, dtype=np.int32)
    nr_bal[:K0] = node_room_t0
    cur_room = n_r0
    arrived_rooms_bal = {}
    balance_by_ds = {}
    for step_i, ds_name in enumerate(FORWARD_SEQ, start=1):
        ra_o, rb_o = arrived_obs_rooms[ds_name]
        c_ds = np.flatnonzero((node_room_obs >= ra_o) & (node_room_obs < rb_o))
        assert len(c_ds) > 0 and c_ds.min() >= K0
        nl_raw = (node_room_obs[c_ds] - ra_o).astype(np.int32)
        nl_bal, b_info = balance_new_rooms(
            nl_raw,
            W_mean_all[c_ds],
            c_mass_cur[c_ds].astype(np.float64),
            dwarf_min=dwarf_min,
            giant_max=giant_max,
            giant_part=giant_part,
            seed=seed * 1000 + step_i * 17,
        )
        k_ds = int(nl_bal.max()) + 1
        nr_bal[c_ds] = cur_room + nl_bal
        arrived_rooms_bal[ds_name] = [int(cur_room), int(cur_room + k_ds)]
        balance_by_ds[ds_name] = b_info
        log(
            f'R6 balance {step_i}/7 ({ds_name:9s}): {b_info["raw_k"]}->{b_info["final_k"]} rooms '
            f'(min/med/max={b_info["final_min"]}/{b_info["final_median"]}/{b_info["final_max"]})'
        )
        cur_room += k_ds

    n_rooms_r6 = cur_room
    assert (nr_bal >= 0).all()
    row_room_r6 = nr_bal[c0_arr].astype(np.int32)

    rmass_r6, rcen_r6, rrad_r6 = room_stats(W_mean_all, c_mass_cur, nr_bal, n_rooms_r6)
    init_sp_b = rcen_r6.copy()
    init_sp_b[:n_r0] = rspaced_t0
    home_t_b = init_sp_b.copy()
    fm_b = np.zeros(n_rooms_r6, dtype=bool); fm_b[:n_r0] = True
    rspaced_bal_rms = space_rooms_cpu(init_sp_b, rrad_r6, scale=sp_scale, gap=sp_gap, fixed_mask=fm_b, spring_weight=spr, home_targets=home_t_b)
    rspaced_r6 = rspaced_bal_rms.copy()
    rspaced_r6[:n_r0] = rspaced_obs[:n_r0]

    # Exact end-state truth & scoring on CPU (identical queries & truth definition to R5!)
    active_keys = ['monet'] + list(FORWARD_SEQ)
    q_ds_idx = seq_cache['q_ds_idx']
    q_all_vecs = seq_cache['q_all_vecs']
    t0_ids, t0_sims = seq_cache['t0_ids'], seq_cache['t0_sims']

    q_pos_list, q_all_idx_list, q_ds_id_list = [], [], []
    for qi_k, dk in enumerate(active_keys):
        loc_idx, sl_a, sl_b = q_ds_idx[dk]
        g_off = 0 if dk == 'monet' else arrived_slices[dk][0]
        q_pos_list.append(g_off + loc_idx)
        q_all_idx_list.append(np.arange(sl_a, sl_b, dtype=np.int32))
        q_ds_id_list.append(np.full(len(loc_idx), qi_k, dtype=np.int32))
    q_pos_act = np.concatenate(q_pos_list).astype(np.int32)
    q_all_idx = np.concatenate(q_all_idx_list).astype(np.int32)
    q_ds_id = np.concatenate(q_ds_id_list).astype(np.int32)

    X_arr_cat = np.concatenate([seq_cache['X_by_ds'][dk] for dk in FORWARD_SEQ], axis=0)
    n_pres = N0 + len(X_arr_cat)
    n_true = max(10000, int(n_pres * 0.001))
    k_tt = n_true + 1

    t_tt0 = time.monotonic()
    Q = torch.nn.functional.normalize(torch.from_numpy(q_all_vecs[q_all_idx].astype(np.float32)), dim=1)
    bs = torch.from_numpy(t0_sims[q_all_idx, :k_tt].astype(np.float32))
    bi = torch.from_numpy(t0_ids[q_all_idx, :k_tt].astype(np.int32))
    for a in range(0, len(X_arr_cat), 65536):
        b = min(len(X_arr_cat), a + 65536)
        xb = torch.nn.functional.normalize(torch.from_numpy(np.asarray(X_arr_cat[a:b], np.float32)), dim=1)
        sc = Q @ xb.t()
        cs, ci = torch.topk(sc, k=min(k_tt, b - a), dim=1)
        ci = ci.to(torch.int32) + (N0 + a)
        bs, idx = torch.topk(torch.cat([bs, cs], dim=1), k=k_tt, dim=1)
        bi = torch.gather(torch.cat([bi, ci], dim=1), 1, idx)
    ids_np = bi.numpy()
    tt_end = np.empty((len(q_pos_act), n_true), dtype=np.int32)
    for i in range(len(q_pos_act)):
        row = ids_np[i][ids_np[i] != q_pos_act[i]]
        tt_end[i] = row[:n_true]
    log(f'Exact 7-dataset truth computed on CPU in {time.monotonic() - t_tt0:.1f}s (nq={len(q_pos_act)}, n_true={n_true})')

    pos_pres = np.concatenate([pos_t0, pos_arr], axis=0)
    sc_end = score_map_cpu(pos_pres, q_pos_act, tt_end, workers=CPU_THREADS)
    scores_by_ds = {}
    for qi_k, dk in enumerate(active_keys):
        m = q_ds_id == qi_k
        scores_by_ds[dk] = {
            **{f'wide{k}': round(100.0 * float(sc_end['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
            'B15': round(100.0 * float(sc_end['b15'][m].mean()), 2),
        }

    stab_compact = stability_metrics(pos_t0, pos_pres[:N0], rspaced_t0, rrad_t0, rspaced_r6, np.arange(n_r0, dtype=np.int32))
    stab_bal_rms = stability_metrics(pos_t0, pos_pres[:N0], rspaced_t0, rrad_t0, rspaced_bal_rms, np.arange(n_r0, dtype=np.int32))
    assert stab_compact['t0_unmoved_share'] == 1.0, 'Existing MONET rows moved!'

    # Region centers, NN5, and pairwise island separations (R5 vs R6)
    reg_centers_r6 = {}
    reg_monet_nn5_r6 = {}
    t0_tree = cKDTree(rspaced_r6[:n_r0])
    for dk in FORWARD_SEQ:
        ra, rb = arrived_rooms_bal[dk]
        ctr = rspaced_r6[ra:rb].mean(axis=0)
        reg_centers_r6[dk] = ctr.tolist()
        _, nn5 = t0_tree.query(ctr, k=5)
        reg_monet_nn5_r6[dk] = [int(x) for x in nn5]

    sep_r6 = compute_pairwise_separations(reg_centers_r6, med_r0)

    # Load R5 reference for direct before/after comparison
    r5_doc = json.loads((R5_DIR / 'sequence_forward_r5.json').read_text())
    r5_man = json.loads((R5_DIR / 'forward_end_state' / 'arrival_manifest.json').read_text())
    sep_r5 = compute_pairwise_separations(r5_man['region_centers'], med_r0)

    score_cmp = {}
    for dk in active_keys:
        s5 = r5_doc['end_scores_by_dataset'][dk]
        s6 = scores_by_ds[dk]
        score_cmp[dk] = {
            'r5': [s5['wide15'], s5['wide100'], s5['wide400'], s5['wide2000'], s5['wide10000'], s5['B15']],
            'r6': [s6['wide15'], s6['wide100'], s6['wide400'], s6['wide2000'], s6['wide10000'], s6['B15']],
            'delta': [
                round(s6['wide15'] - s5['wide15'], 2),
                round(s6['wide100'] - s5['wide100'], 2),
                round(s6['wide400'] - s5['wide400'], 2),
                round(s6['wide2000'] - s5['wide2000'], 2),
                round(s6['wide10000'] - s5['wide10000'], 2),
                round(s6['B15'] - s5['B15'], 2),
            ],
        }

    settings_used = snapshot_settings_used(
        frozen,
        far_novel_outskirts=True,
        far_novel_ratio_thr=float(frozen['far_novel_ratio_thr']),
        outskirt_pair_prev_ratio_thr=float(frozen['outskirt_pair_prev_ratio_thr']),
        outskirt_shell_pct=float(frozen['outskirt_shell_pct']),
        outskirt_shell_margin=float(frozen['outskirt_shell_margin']),
        outskirt_t0_clearance=float(frozen['outskirt_t0_clearance']),
        outskirt_target_nn=float(frozen['outskirt_target_nn']),
        outskirt_radius_clamp=list(frozen['outskirt_radius_clamp']),
        new_room_balance_enabled=bool(frozen['new_room_balance_enabled']),
        new_room_balance_dwarf_min_rows=dwarf_min,
        new_room_balance_giant_max_rows=giant_max,
        new_room_balance_giant_part_rows=giant_part,
        new_room_balance_scope=str(frozen['new_room_balance_scope']),
        new_room_balance_decoupled_from_obs_spheres=bool(frozen['new_room_balance_decoupled_from_obs_spheres']),
    )

    # Save R6 forward_end_state
    np.save(R6_END / 'node_room.i32.npy', nr_bal)
    np.save(R6_END / 'rmass.i64.npy', rmass_r6.astype(np.int64))
    np.save(R6_END / 'rcen.f64.npy', rcen_r6)
    np.save(R6_END / 'rrad.f64.npy', rrad_r6)
    np.save(R6_END / 'rspaced.f64.npy', rspaced_r6)
    np.save(R6_END / 'pos_arrivals.f32.npy', pos_arr)
    np.save(R6_END / 'c0_arrivals.i32.npy', c0_arr)
    np.save(R6_END / 'row_room_arrivals.i32.npy', row_room_r6)

    touched_per_step = {
        ds_k: sorted(set(int(r) for r in nr_bal[c0_k] if r < n_r0))
        for ds_k, c0_k in zip(FORWARD_SEQ, c0_arr_parts)
    }
    placement_modes = {st['arrived']: st['outskirt_diag']['placement_mode'] for st in steps_log}
    manifest = {
        'order': list(FORWARD_SEQ),
        'seed': int(seed),
        'settings_file': str(R6_FROZEN),
        'settings_sha256': frozen_sha,
        'settings_used': settings_used,
        'n_monet_rows': int(N0),
        'n_monet_rooms': int(n_r0),
        'n_total_rooms': int(n_rooms_r6),
        'arrived_slices': arrived_slices,
        'arrived_rooms': arrived_rooms_bal,
        'balance_by_dataset': balance_by_ds,
        'placement_modes': placement_modes,
        'touched_monet_rooms_by_dataset': touched_per_step,
        'region_centers': reg_centers_r6,
        'region_monet_nn5': reg_monet_nn5_r6,
    }
    verify_run_settings(manifest, R6_FROZEN, context='r6_end_state_manifest')
    (R6_END / 'arrival_manifest.json').write_text(json.dumps(manifest, indent=1))

    doc = {
        'order_name': 'forward',
        'order': list(FORWARD_SEQ),
        'seed': int(seed),
        'mode': 'far_novel_outskirts_with_decoupled_room_balance',
        'wall_s': round(time.monotonic() - t0_all, 1),
        'settings_file': str(R6_FROZEN),
        'settings_sha256': frozen_sha,
        'settings_used': settings_used,
        'steps': steps_log,
        'balance_by_dataset': balance_by_ds,
        'end_scores_by_dataset': scores_by_ds,
        'stability_compact_obs_spheres': stab_compact,
        'stability_balanced_rms_spheres_diagnostic': stab_bal_rms,
        'region_centers_r6': reg_centers_r6,
        'pairwise_separations_r5': sep_r5,
        'pairwise_separations_r6': sep_r6,
        'score_comparison_r6_vs_r5': score_cmp,
    }
    verify_run_settings(doc, R6_FROZEN, context='r6_sequence_doc')
    (R6_DIR / 'sequence_forward_r6.json').write_text(json.dumps(doc, indent=1))
    log_ledger('cpu', 'r6-outskirts-seq', doc['wall_s'])

    log('=== R6 OUTSKIRTS VS R5 SCORE SUMMARY (15 / 100 / 400 / 2000) ===')
    for dk in active_keys:
        c = score_cmp[dk]
        log(f'  {dk:10s}: R5={c["r5"][:4]} -> R6={c["r6"][:4]} | delta={c["delta"][:4]}')
    log('=== FAR-NOVEL PAIRWISE SEPARATIONS (H2 dist / room radii): R5 -> R6 ===')
    fn = ['rxrx1', 'nct_crc', 'rxrx3', 'gz2', 'nih_cxr']
    for i, a in enumerate(fn):
        for b in fn[i + 1:]:
            k = f'{a}__{b}'
            log(f'  {a:8s} <-> {b:8s}: R5={sep_r5[k]["h2_dist"]:5.2f} ({sep_r5[k]["room_radii"]:6.1f}r) -> R6={sep_r6[k]["h2_dist"]:5.2f} ({sep_r6[k]["room_radii"]:6.1f}r)')
    log(f'Stability R6 compact: {stab_compact}')
    log(f'R6 OUTSKIRTS SEQUENCE COMPLETE in {doc["wall_s"]}s!')


if __name__ == '__main__':
    main()
