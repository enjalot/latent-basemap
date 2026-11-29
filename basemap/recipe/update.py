"""Local surgery: adding a batch of rows to an existing map without moving what is on it.

``apply_arrival`` finds the unfamiliar part of a batch, appends centroids for it, places them and
places every arriving row. ``update_rooms`` then cuts rooms for the new centroids and respaces room
spheres with existing rooms held at home. ``config.FROZEN_UPDATE_SETTINGS`` holds the parameters.
"""
from __future__ import annotations

import functools
import time
from typing import Any

import numpy as np

from .centroids import spherical_kmeans_minibatch
from .config import no_lease, snapshot_settings_used
from .place import chain_step, place_rows
from .rooms import balance_new_rooms, cut_rooms_kmeans, push_outside_spheres, room_stats, space_rooms
from .topk import exact_topk


def slice_arr(X: np.ndarray):
    """Reader ``(a, b) -> X[a:b]`` as float32, for ``exact_topk``."""
    def _rd(a: int, b: int) -> np.ndarray:
        return np.asarray(X[a:b], dtype=np.float32)
    return _rd


def idx_arr(X: np.ndarray):
    """Reader ``rows -> X[rows]`` as float32, for ``place_rows``."""
    def _rd(idx: np.ndarray) -> np.ndarray:
        return np.asarray(X[idx], dtype=np.float32)
    return _rd


def compute_ood_ratio(S15: np.ndarray, I15: np.ndarray, centroid_radii: np.ndarray) -> np.ndarray:
    """Novelty signal of the gated mode: a row's mean chord distance to its 15 nearest centroids,
    divided by the mean local radius of those centroids. S15, I15: ``(n, 15)`` cosines and ids;
    centroid_radii ``(K,)``. Returns float32 ``(n,)``. Not used by ``fit_all``.
    Moved from experiments/local_surgery_20261123/surgery_core.py (latent-labs research/campaigns/local-surgery-20261123/report.md, question 3)."""
    dists = np.sqrt(np.maximum(2.0 - 2.0 * S15.astype(np.float64), 0.0))
    q_mean = dists.mean(axis=1)
    loc_scale = centroid_radii[I15].astype(np.float64).mean(axis=1)
    return (q_mean / np.maximum(loc_scale, 1e-9)).astype(np.float32)


def start_1c(sim_nc_c15: np.ndarray, par_nc_c15: np.ndarray, W15_t0: np.ndarray) -> np.ndarray:
    """Start position of new coarse anchors (rule ``1c``): the mean map position of each anchor's most
    similar existing coarsest centroids, weighted by cosine clipped to [0, 1] to the 4th power.
    sim_nc_c15, par_nc_c15: ``(a, 15)`` cosines and ids; W15_t0 ``(k, dim)``. Returns float64 ``(a, dim)``.
    Moved from experiments/local_surgery_20261123/r2_b3_placement.py (``_start_1c``); kept as the
    default over four alternatives on five paired seeds (latent-labs research/campaigns/local-surgery-20261123/r3-c1-learning.md)."""
    w_sim = np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4
    w_sim /= np.maximum(w_sim.sum(axis=1, keepdims=True), 1e-12)
    return np.einsum('nk,nkd->nd', w_sim, W15_t0[par_nc_c15])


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
    """Lay out ``C_nc`` ``(k_nc, d)`` in 3D via classical MDS / 3D PCA on unit vectors, scaled so
    median 1-NN spacing matches ``target_nn`` with p90 radius clamped to ``[rad_min, rad_max]``."""
    k = len(C_nc)
    if k == 1:
        return np.zeros((1, 3), dtype=np.float64), float(rad_min)
    C64 = np.asarray(C_nc, dtype=np.float64)
    Cc = C64 - C64.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Cc, full_matrices=False)
    d_use = min(3, U.shape[1])
    pts = np.zeros((k, 3), dtype=np.float64)
    pts[:, :d_use] = U[:, :d_use] * S[:d_use]
    for ax in range(d_use):
        imax = int(np.argmax(np.abs(pts[:, ax])))
        if pts[imax, ax] < 0:
            pts[:, ax] *= -1.0
    pts -= pts.mean(axis=0, keepdims=True)

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn1 = float(np.median(dmat.min(axis=1)))
    if nn1 < 1e-9:
        pts = _fibonacci_sphere(k) * rad_min
        return pts, float(rad_min)

    pts *= target_nn / nn1
    r_p90 = float(np.percentile(np.linalg.norm(pts, axis=1), 90))
    if r_p90 > rad_max:
        pts *= rad_max / r_p90
        r_p90 = float(rad_max)
    elif r_p90 < rad_min:
        pts *= rad_min / max(r_p90, 1e-6)
        r_p90 = float(rad_min)
    return pts, r_p90


def _align_rotation_3d(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes rotation R (det = +1) aligning centered ``src`` to centered ``tgt``."""
    if len(src) < 3:
        return np.eye(3, dtype=np.float64)
    A = src - src.mean(axis=0, keepdims=True)
    B = tgt - tgt.mean(axis=0, keepdims=True)
    if np.linalg.norm(A) < 1e-9 or np.linalg.norm(B) < 1e-9:
        return np.eye(3, dtype=np.float64)
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    d = -1.0 if float(np.linalg.det(Vt.T @ U.T)) < 0.0 else 1.0
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def _ring_2d(m: int = 256) -> np.ndarray:
    """``m`` deterministic unit vectors evenly spaced on the circle (the plane's stand-in for ``_fibonacci_sphere``)."""
    a = (np.arange(m, dtype=np.float64) + 0.5) * 2.0 * np.pi / m
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def _local_2d_pca_layout(
    C_nc: np.ndarray,
    target_nn: float = 0.55,
    rad_min: float = 1.0,
    rad_max: float = 2.8,
) -> tuple[np.ndarray, float]:
    """``_local_3d_pca_layout`` in the plane: the first two principal axes, same scaling and clamp.
    Moved from research/campaigns/2026-11_recipe/map2d_20261128/surgery2d.py (where it ran with z = 0)."""
    k = len(C_nc)
    if k == 1:
        return np.zeros((1, 2), dtype=np.float64), float(rad_min)
    C64 = np.asarray(C_nc, dtype=np.float64)
    Cc = C64 - C64.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Cc, full_matrices=False)
    d_use = min(2, U.shape[1])
    pts = np.zeros((k, 2), dtype=np.float64)
    pts[:, :d_use] = U[:, :d_use] * S[:d_use]
    for ax in range(d_use):
        imax = int(np.argmax(np.abs(pts[:, ax])))
        if pts[imax, ax] < 0:
            pts[:, ax] *= -1.0
    pts -= pts.mean(axis=0, keepdims=True)
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    nn1 = float(np.median(dmat.min(axis=1)))
    if nn1 < 1e-9:
        return _ring_2d(k) * rad_min, float(rad_min)
    pts *= target_nn / nn1
    r_p90 = float(np.percentile(np.linalg.norm(pts, axis=1), 90))
    if r_p90 > rad_max:
        pts *= rad_max / r_p90
        r_p90 = float(rad_max)
    elif r_p90 < rad_min:
        pts *= rad_min / max(r_p90, 1e-6)
        r_p90 = float(rad_min)
    return pts, r_p90


def _align_rotation_2d(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes rotation (2 x 2, det = +1) aligning centered ``src`` to centered ``tgt``."""
    if len(src) < 3:
        return np.eye(2, dtype=np.float64)
    A = src - src.mean(axis=0, keepdims=True)
    B = tgt - tgt.mean(axis=0, keepdims=True)
    if np.linalg.norm(A) < 1e-9 or np.linalg.norm(B) < 1e-9:
        return np.eye(2, dtype=np.float64)
    U, _, Vt = np.linalg.svd(A.T @ B)
    d = -1.0 if float(np.linalg.det(Vt.T @ U.T)) < 0.0 else 1.0
    return Vt.T @ np.diag([1.0, d]) @ U.T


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
    """Round 6 embedding-geometry coarse-anchor placement with far-novel outskirt seeding.

    Classifies each arrival's coarse anchors ``C_nc`` purely from embedding geometry:
    ``far_ratio = median(d15_t0 / d_int)``, where ``d15_t0`` is each anchor's mean chord distance
    to its 15 nearest T0 coarse centroids and ``d_int`` is its chord distance to its 1-NN sibling in
    ``C_nc``:

    - **Near-novel** (``far_ratio < far_novel_ratio_thr``, default 2.5): keeps exact ``start_1c``
      docking beside ``W15_t0`` + ``push_outside_spheres(margin=1.2)``.
    - **Far-novel matching a prior outskirt island** (``far_ratio >= 2.5`` and best prior island has
      ``median(d1_prev / d1_t0) < outskirt_pair_prev_ratio_thr``, default 0.95): lays out ``C_nc``
      by local 3D PCA, Procrustes-aligns orientation to its ``start_1c`` projection onto the matched
      island, and docks tangentially outward beside that island.
    - **Far-novel new domain** (``far_ratio >= 2.5`` and no prior island beats ``C15_t0``): seeds as
      a distinct coastal island at ``R_shell_p95 + outskirt_shell_margin`` on an open Fibonacci
      sector with >= ``outskirt_t0_clearance`` from all T0 rooms and maximal separation from prior
      outskirt islands.

    Mutates ``prior_outskirt_islands`` in place when an outskirt island is placed.
    Moved from ``research/campaigns/2026-11_recipe/local_surgery_20261123/r6_outskirts_sequence.py``.
    """
    far_ratio_thr = float(frozen['far_novel_ratio_thr'])
    pair_prev_thr = float(frozen['outskirt_pair_prev_ratio_thr'])
    shell_pct = float(frozen['outskirt_shell_pct'])
    shell_margin = float(frozen['outskirt_shell_margin'])
    t0_clearance = float(frozen['outskirt_t0_clearance'])
    target_nn = float(frozen['outskirt_target_nn'])
    rad_min, rad_max = float(frozen['outskirt_radius_clamp'][0]), float(frozen['outskirt_radius_clamp'][1])

    k_nc = len(C_nc)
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

    W_1c = start_1c(sim_nc_c15, par_nc_c15, W15_t0)

    # Case A: Near-novel -> keep exact R4/R5 interior docking.
    if far_ratio < far_ratio_thr:
        W_nc, n_pushed = push_outside_spheres(W_1c, obs_cen, obs_rad, margin=1.2)
        diag.update({
            'placement_mode': 'interior_1c',
            'paired_with': None,
            'pushed_count': int(n_pushed),
            'landing_center': [round(float(x), 3) for x in W_nc.mean(axis=0)],
        })
        return W_nc, diag

    # Far-novel: compare against every previously placed outskirt island.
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

    plane = W15_t0.shape[1] == 2      # a 2D map: ring instead of sphere, 2D layout, docking over the outward half-plane
    layout = _local_2d_pca_layout if plane else _local_3d_pca_layout
    local_xyz, isl_rad = layout(C_nc, target_nn=target_nn, rad_min=rad_min, rad_max=rad_max)

    # Case B: Far-novel strongly matching a previously placed outskirt island -> dock beside it.
    if best_isl is not None and best_ratio < pair_prev_thr:
        S_p = np.asarray(C_nc, np.float32) @ np.asarray(best_isl['C_nc'], np.float32).T
        k_p = min(15, len(best_isl['C_nc']))
        par_p = np.argpartition(-S_p, kth=k_p - 1, axis=1)[:, :k_p]
        sim_p = np.take_along_axis(S_p, par_p, axis=1)
        W_proj = start_1c(sim_p, par_p, best_isl['W_nc'])
        base_c = best_isl['center']
        u_rad = base_c - com
        u_rad /= max(float(np.linalg.norm(u_rad)), 1e-9)
        dock_dist = float(best_isl['radius']) + isl_rad + 2.2
        best_dock = base_c + dock_dist * u_rad
        best_clear = -1e9
        if plane:
            # the plane: sweep the outward half-plane around the matched island (surgery2d.py)
            local_rot = local_xyz @ _align_rotation_2d(local_xyz, W_proj).T
            tang = np.array([-u_rad[1], u_rad[0]])
            cands_b = [base_c + dock_dist * (np.cos(ang) * tang + np.sin(ang) * u_rad) for ang in np.linspace(0.0, np.pi, 36)]
        else:
            R_align = _align_rotation_3d(local_xyz, W_proj)
            local_rot = local_xyz @ R_align.T
            ref = np.array([0.0, 0.0, 1.0]) if abs(u_rad[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            t1 = np.cross(u_rad, ref)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(u_rad, t1)
            t2 /= np.linalg.norm(t2)
            cands_b = [base_c + dock_dist * (0.94 * (np.cos(ang) * t1 + np.sin(ang) * t2) + 0.34 * u_rad)
                       for ang in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)]
        for cand_c in cands_b:
            if len(obs_cen) > 0:
                min_cl = float((np.linalg.norm(obs_cen - cand_c[None, :], axis=1) - obs_rad).min())
            else:
                min_cl = 0.0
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

    # Case C: Truly far-novel -> seed on a well-separated open coastal sector on the outskirts.
    U_dirs = _ring_2d(256) if plane else _fibonacci_sphere(256)
    cands = com[None, :] + R_out * U_dirs
    t0_clear = np.empty(len(cands), dtype=np.float64)
    for i in range(len(cands)):
        d_t0 = np.linalg.norm(rcen_t0 - cands[i], axis=1) - rrad_t0
        t0_clear[i] = float(d_t0.min())

    valid = t0_clear >= t0_clearance
    if not valid.any():
        valid = t0_clear >= float(np.percentile(t0_clear, 75))

    pref_vec = W_1c.mean(axis=0) - com
    pn = float(np.linalg.norm(pref_vec))
    fallback = np.array([-0.7071, -0.7071]) if plane else np.array([-0.5, -0.5, -0.7]) / np.linalg.norm([-0.5, -0.5, -0.7])
    u_pref = pref_vec / pn if pn > 1e-6 else fallback
    align_pref = U_dirs @ u_pref

    if len(prior_outskirt_islands) == 0:
        scores = np.where(valid, 0.70 * align_pref + 0.30 * np.minimum(t0_clear, 10.0) / 10.0, -1e9)
    else:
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


def build_top_up_children(
    X_rec: np.ndarray,
    c0_local: np.ndarray,
    k_nf: int,
    C_nf: np.ndarray,
    W_nf: np.ndarray,
    seed: int,
    cell_cap: int = 100,
    device: str = 'cuda',
    lease=no_lease,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add child centroids under new finest centroids that hold too many rows ("top up").

    X_rec ``(n, d)``: arriving rows recruited by the new finest centroids. c0_local ``(n,)``: the new
    centroid of each. C_nf ``(k_nf, d)``, W_nf ``(k_nf, dim)``: the new finest centroids and positions.
    Every new centroid with more than ``cell_cap`` rows (and at least 16) is split by 15 iterations of
    spherical k-means on its own rows into ``clip(round(rows / 64), 2, 8)`` children (at most rows / 8).
    Children are chained against their 15 nearest new finest centroids with their parent forced to be
    the nearest (radius 0.45).
    Returns ``(C_children float32 (c, d), W_children float64 (c, dim), parent ids int32 (c,))``.
    The update step calls it when the first pass leaves more than 100 rows per new finest centroid.

    Moved from experiments/local_surgery_20261123/r3_c3_undersupply.py (latent-labs research/campaigns/local-surgery-20261123/r3-c3-learning.md).
    """
    cnt = np.bincount(c0_local, minlength=k_nf)
    over = np.flatnonzero(cnt > cell_cap)
    if len(over) == 0:
        return np.zeros((0, C_nf.shape[1]), np.float32), np.zeros((0, W_nf.shape[1]), np.float64), np.zeros(0, np.int32)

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
            ch_vecs.append(v); ch_pars.append(c)

    if not ch_vecs:
        return np.zeros((0, C_nf.shape[1]), np.float32), np.zeros((0, W_nf.shape[1]), np.float64), np.zeros(0, np.int32)

    C_ch = np.asarray(ch_vecs, np.float32)
    par_ch = np.asarray(ch_pars, np.int32)
    # Chain children strictly under their pass-1 new fine neighbors (with parent at col 0!)
    g = lease(f'c3-topup-par-s{seed}')
    try:
        par_ch_nf, _ = exact_topk(C_ch, len(C_ch), C_nf, k=min(15, len(C_nf)), tag='c3-topup-par', device=device)
    finally:
        g.release()
    for i, p_id in enumerate(par_ch):
        if par_ch_nf[i, 0] != p_id:
            rest = [int(x) for x in par_ch_nf[i] if int(x) != int(p_id)][:par_ch_nf.shape[1] - 1]
            par_ch_nf[i] = [int(p_id)] + rest
    W_ch = chain_step(C_ch, C_nf, W_nf, par_ch_nf, rfrac=0.45, K=min(15, len(C_nf)))
    return C_ch, W_ch, par_ch


def compute_fit_all_candidates_stats(
    I_cand: np.ndarray,
    S_cand: np.ndarray,
    cos1_exist: np.ndarray,
    k_cand: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-candidate statistics of the fit-all novelty test.

    I_cand, S_cand: ``(n, >=1)`` top-1 candidate id and cosine of each arriving row. cos1_exist: ``(n,)``
    cosine of each row to its nearest existing finest centroid. k_cand: number of candidates.
    Returns ``(cnt_beats int64 (k_cand,), mean_gain float64 (k_cand,), beats bool (n,))``: a row "beats"
    when its candidate is at least as similar as its nearest existing centroid; ``cnt_beats[j]`` counts
    such rows of candidate j and ``mean_gain[j]`` is their mean cosine gain (0 when none).

    Moved from experiments/local_surgery_20261123/r4_core.py (latent-labs research/campaigns/local-surgery-20261123/r4-d2-learning.md).
    """
    c_ass = I_cand[:, 0].astype(np.int32)
    c_sim = S_cand[:, 0].astype(np.float32)
    cos1 = cos1_exist.astype(np.float32)
    beats = c_sim >= cos1
    gain = (c_sim - cos1).astype(np.float64)
    cnt_beats = np.bincount(c_ass[beats], minlength=k_cand).astype(np.int64)
    sum_gain = np.bincount(c_ass[beats], weights=gain[beats], minlength=k_cand).astype(np.float64)
    mean_gain = np.where(cnt_beats > 0, sum_gain / np.maximum(cnt_beats, 1), 0.0).astype(np.float64)
    return cnt_beats, mean_gain, beats


def place_rows_majority_side(
    I15_app: np.ndarray,
    I15_old_only: np.ndarray,
    X_arr: np.ndarray,
    C_next: np.ndarray,
    W_next: np.ndarray,
    is_new_centroid: np.ndarray,
    tag: str,
    threads: int = 12,
    device: str = 'cuda',
    lease=no_lease,
) -> tuple[np.ndarray, dict[str, float]]:
    """Place arriving rows from one side only: old centroids or new centroids.

    I15_app: ``(n, 15)`` each row's nearest centroids in the appended table ``C_next``. I15_old_only:
    ``(n, 15)`` its nearest among the centroids that existed before. X_arr ``(n, d)`` rows. C_next
    ``(K, d)``, W_next ``(K, 3)``. is_new_centroid: bool ``(K,)``.
    A row whose 15 nearest hold 8 or more new centroids (or 7 with a new one nearest) is placed against
    its 15 nearest new centroids (fewer when fewer exist); every other row against its 15 nearest old
    ones. This removes the stretch of rows placed across the gap between old and new material.
    Returns ``(positions float32 (n, dim), shares dict)``.
    Measured: British Library +0.74 / +2.50 at 100 / 400; far-novel datasets within 0.21; loses
    0.90 / 1.42 / 0.59 at 15 / 100 / 400 when combined with a manual end-of-sequence refit.

    Moved from experiments/local_surgery_20261123/r4_core.py (latent-labs research/campaigns/local-surgery-20261123/r4-d3-learning.md).
    """
    n_arr = len(I15_app)
    new_c_ids = np.flatnonzero(is_new_centroid).astype(np.int32)
    if len(new_c_ids) == 0:
        pos = place_rows(I15_old_only.astype(np.int32), idx_arr(X_arr), W_next, C_next, threads=threads)
        return pos, {'choose_new_share': 0.0, 'choose_old_share': 1.0, 'mixed_rows_share': 0.0}

    is_new_15 = is_new_centroid[I15_app]
    n_new = is_new_15.sum(axis=1)
    choose_new = (n_new > 7) | ((n_new == 7) & is_new_15[:, 0])
    mixed_share = float(((n_new > 0) & (n_new < 15)).mean())

    C_new_only = C_next[new_c_ids]
    k_new = min(15, len(C_new_only))
    new_rows = np.flatnonzero(choose_new)
    old_rows = np.flatnonzero(~choose_new)

    pos = np.empty((n_arr, W_next.shape[1]), dtype=np.float32)
    if len(old_rows) > 0:
        if len(new_rows) == 0:
            pos = place_rows(I15_old_only.astype(np.int32), idx_arr(X_arr), W_next, C_next, threads=threads)
        else:
            pos[old_rows] = place_rows(
                I15_old_only[old_rows].astype(np.int32),
                lambda s: np.asarray(X_arr[old_rows[np.asarray(s)]], dtype=np.float32),
                W_next,
                C_next,
                threads=threads,
            )
    if len(new_rows) > 0:
        g = lease(f'maj-new15-{tag}')
        try:
            I_new_loc, _ = exact_topk(
                lambda a, b: np.asarray(X_arr[new_rows[a:b]], dtype=np.float32),
                len(new_rows),
                C_new_only,
                k=k_new,
                tag=f'maj-new15-{tag}',
                device=device,
            )
        finally:
            g.release()
        I_new_glob = new_c_ids[I_new_loc].astype(np.int32)
        pos[new_rows] = place_rows(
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
    return pos, stats


def apply_arrival(
    X_arr: np.ndarray,
    C_cur: np.ndarray,
    W_cur: np.ndarray,
    rad_cur: np.ndarray,
    C15_t0: np.ndarray,
    W15_t0: np.ndarray,
    obs_cen: np.ndarray,
    obs_rad: np.ndarray,
    frozen: dict[str, Any],
    cos1_p01: float,
    seed: int,
    tag: str,
    I15_cur_pre: np.ndarray | None = None,
    S15_cur_pre: np.ndarray | None = None,
    emeans_epochs: int = 5,
    majority_side_override: bool | None = None,
    old_centroid_cutoff: int | None = None,
    use_subproc_emeans_threshold: int = 500_000,
    big_fit=None,
    device: str = 'cuda',
    lease=no_lease,
    threads: int = 12,
    rcen_t0: np.ndarray | None = None,
    rrad_t0: np.ndarray | None = None,
    rmass_t0: np.ndarray | None = None,
    prior_outskirt_islands: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Add one batch of rows to a map without moving anything already on it.

    X_arr ``(n, d)``: arriving unit vectors (any float dtype; float16 stores work).
    C_cur ``(K, d)``, W_cur ``(K, 3)``: finest centroids and their positions. rad_cur ``(K,)``: each
    centroid's mean chord distance to its 15 nearest (``topk.centroid_radii``; read only by the gated
    mode, extended for new centroids in both modes).
    C15_t0 ``(k, d)``, W15_t0 ``(k, dim)``: the coarsest level's centroids and positions (never extended).
    obs_cen ``(r, dim)``, obs_rad ``(r,)``: centers and radii of all rooms new anchors must stay out of.
    rcen_t0, rrad_t0, rmass_t0: base T0 room centers, radii and masses (for Round 6 outskirt shell
    clearance; default to ``obs_cen``, ``obs_rad``, and uniform weights when omitted).
    prior_outskirt_islands: optional list of previously placed outskirt island dicts (updated in
    place when Round 6 places an outskirt island, so related far-novel arrivals dock beside it).
    frozen: the settings dict (``config.FROZEN_UPDATE_SETTINGS``). cos1_p01: 1st percentile of existing
    rows' cosine to their nearest centroid (gated mode only). seed: integer.
    I15_cur_pre / S15_cur_pre: optional precomputed top-15 of the batch against ``C_cur``.
    big_fit: optional ``(X, k, seed, tag) -> centroids`` used for candidate fits of at least
    ``use_subproc_emeans_threshold`` rows (the campaigns never passed one).

    Steps, with ``novelty_mode = fit_all`` and ``far_novel_outskirts = True`` (Round 6):
      1. Top-15 existing finest centroids of every arriving row.
      2. Candidates: ``max(16, round(n / 64))`` centroids fitted on all arriving rows (spherical
         k-means, ``emeans_epochs`` = 5 passes). A candidate is kept when at least ``min_group_size``
         (30) of its rows are at least as close to it as to their nearest existing centroid and
         those rows' mean cosine gain is at least ``fit_all_margin`` (0.033). Kept candidates are the
         new finest centroids.
      3. New coarse anchors: ``k = max(4, min(k_new_fine, max(8 if rows > 50,000 else 4,
         round(k_new_fine / 32))))`` centroids fitted on the rows of kept candidates. With
         ``far_novel_outskirts = True`` (Round 6), ``place_coarse_outskirts`` checks
         ``far_ratio = median(d15_t0 / d_int)``: near-novel batches (``< 2.5``) dock beside
         ``W15_t0`` via rule ``1c`` and ``push_outside_spheres(margin=1.2)``; far-novel batches
         (``>= 2.5``) either dock beside a matching prior outskirt island (``d1_prev / d1_t0 < 0.95``)
         or seed as a new coastal island at ``R_shell_p95 + 5.0`` via local 3D PCA.
      4. New finest centroids are chained under the new anchors (15 nearest, radius 0.45).
      5. Top up: if rows that prefer a new finest centroid exceed
         ``c3_trigger_rows_per_new_fine`` (100) per new centroid, overfull ones get children.
      6. Every arriving row is placed against 15 centroids of the appended table, one side only when
         ``majority_side_placement``.
    With ``novelty_mode = gated_ood_ratio`` (rounds 1 to 3) step 2 fits candidates only on rows flagged
    by ``cos1 < cos1_p01`` or ``ood_ratio > novelty_ood_ratio_threshold``.

    Existing centroids, their positions and existing rows are not written. Returns a dict:
    ``C_next``, ``W_next``, ``rad_next`` (appended tables), ``C_nf``, ``W_nf`` (new finest), ``C_nc``,
    ``W_nc`` (new anchors), ``I15_app`` (rows' top-15 in the appended table), ``I15_cur``, ``pos_arr``
    float32 ``(n, dim)``, ``kept_nov_mask`` bool ``(n,)``, ``outskirt_diag`` (dict or None),
    ``outskirt_islands`` (list), ``settings_used``, ``maj_side_stats``, ``meta`` (counts and shares)
    and ``timings`` (seconds per stage).
    Not included here: splitting existing cells that a familiar batch overloads (``overload_factor``);
    that step exists only in the Tier 1 experiment scripts (r4_d2_fit_all.py).

    Moved from experiments/local_surgery_20261123/r4_core.py (``apply_arrival_r4``) and
    r6_outskirts_sequence.py (``place_coarse_outskirts``).
    """
    t_total0 = time.monotonic()
    n_arr = len(X_arr)
    dim = int(X_arr.shape[1])
    _topk = functools.partial(exact_topk, device=device)

    def _km(X_sub, k_c, seed, epochs, tag):
        g = lease(tag)
        try:
            return spherical_kmeans_minibatch(X_sub, k_c, seed=seed, epochs=epochs, device=device)
        finally:
            g.release()
    K_prev = len(C_cur)

    # Read EVERY setting explicitly from `frozen`
    novelty_mode = str(frozen['novelty_mode'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    cos1_pct = float(frozen['novelty_cos1_percentile'])
    fit_all_margin = frozen.get('fit_all_margin', None)
    if fit_all_margin is not None:
        fit_all_margin = float(fit_all_margin)
    min_grp = int(frozen['min_group_size'])
    placement_rule = str(frozen['placement_rule'])
    chain_k = int(frozen['chain_k'])
    chain_rfrac = float(frozen['chain_radius_frac'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])
    maj_side = bool(frozen['majority_side_placement']) if majority_side_override is None else bool(majority_side_override)
    far_novel_outskirts = bool(frozen.get('far_novel_outskirts', False))
    islands: list[dict[str, Any]] = [] if prior_outskirt_islands is None else prior_outskirt_islands
    outskirt_diag: dict[str, Any] | None = None

    assert placement_rule == '1c', f'Unexpected placement_rule={placement_rule!r}'
    assert novelty_mode in ('gated_ood_ratio', 'fit_all'), f'Unexpected novelty_mode={novelty_mode!r}'
    if novelty_mode == 'fit_all':
        assert fit_all_margin is not None, 'fit_all requires non-null fit_all_margin'

    # 1. Scan arriving batch against C_cur
    t0 = time.monotonic()
    if I15_cur_pre is not None and S15_cur_pre is not None:
        I15_cur = I15_cur_pre
        S15_cur = S15_cur_pre
    else:
        g = lease(f'r4-{tag}-scan')
        try:
            I15_cur, S15_cur = _topk(slice_arr(X_arr), n_arr, C_cur, k=chain_k, tag=f'r4-{tag}-scan')
        finally:
            g.release()
    t_scan = time.monotonic() - t0
    cos1_b = np.asarray(S15_cur[:, 0], dtype=np.float32)

    C_nf = np.zeros((0, dim), np.float32)
    W_nf = np.zeros((0, W_cur.shape[1]), np.float64)
    C_nc = np.zeros((0, dim), np.float32)
    W_nc = np.zeros((0, W_cur.shape[1]), np.float64)
    kept_nov_mask = np.zeros(n_arr, dtype=bool)
    pass1_rpc = 0.0
    final_rpc = 0.0
    c3_fired = False
    k_nf_pass1 = 0
    k_nf_added_c3 = 0
    raw_flag_rate = 1.0 if novelty_mode == 'fit_all' else 0.0
    t_fit_cand = 0.0
    t_filt = 0.0
    t_coarse_place = 0.0
    t_top_up = 0.0

    def _fit_km(X_sub: np.ndarray, k_c: int, km_seed: int, km_tag: str) -> np.ndarray:
        if len(X_sub) >= use_subproc_emeans_threshold and big_fit is not None:
            return big_fit(X_sub, k_c, km_seed, km_tag)
        return _km(X_sub, k_c, seed=km_seed, epochs=emeans_epochs, tag=km_tag)

    if novelty_mode == 'gated_ood_ratio':
        ood_b = compute_ood_ratio(S15_cur, I15_cur, rad_cur)
        raw_nov = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr)).astype(np.int32)
        raw_flag_rate = float(len(raw_nov) / max(n_arr, 1))
        if len(raw_nov) >= min_grp:
            t0 = time.monotonic()
            k_cand = max(16, int(round(len(raw_nov) / 64.0)))
            C_cand = _fit_km(X_arr[raw_nov], k_cand, 20268000 + seed * 100, f'r4-{tag}-nf1')
            t_fit_cand = time.monotonic() - t0

            t0 = time.monotonic()
            g = lease(f'r4-{tag}-filt')
            try:
                Ic, Sc = _topk(slice_arr(X_arr[raw_nov]), len(raw_nov), C_cand, k=1, tag=f'r4-{tag}-filt')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_b[raw_nov]
            cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt >= min_grp)
            if len(keep_c) < 4:
                keep_c = np.flatnonzero(cnt >= 10)
            t_filt = time.monotonic() - t0

            if len(keep_c) > 0:
                C_nf = C_cand[keep_c]
                k_nf_pass1 = len(C_nf)
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = raw_nov[beats & km[Ic[:, 0]]]
                kept_nov_mask[kept_loc] = True
    else:
        # Gate-free `fit_all` novelty step
        if n_arr >= min_grp:
            t0 = time.monotonic()
            k_cand = max(16, int(round(n_arr / 64.0)))
            C_cand = _fit_km(X_arr, k_cand, 20268000 + seed * 100, f'r4-{tag}-fa-nf1')
            t_fit_cand = time.monotonic() - t0

            t0 = time.monotonic()
            g = lease(f'r4-{tag}-fa-filt')
            try:
                Ic, Sc = _topk(slice_arr(X_arr), n_arr, C_cand, k=1, tag=f'r4-{tag}-fa-filt')
            finally:
                g.release()
            cnt_beats, mean_gain, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_b, len(C_cand))
            keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= fit_all_margin))
            t_filt = time.monotonic() - t0

            if len(keep_c) > 0:
                C_nf = C_cand[keep_c]
                k_nf_pass1 = len(C_nf)
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = np.flatnonzero(beats & km[Ic[:, 0]]).astype(np.int32)
                kept_nov_mask[kept_loc] = True

    if len(C_nf) > 0:
        t0 = time.monotonic()
        kept_loc = np.flatnonzero(kept_nov_mask).astype(np.int32)
        k_nc = max(4, min(len(C_nf), max(8 if len(kept_loc) > 50_000 else 4, int(round(len(C_nf) / 32.0)))))
        C_nc = _km(X_arr[kept_loc], k_nc, seed=20268100 + seed * 100, epochs=emeans_epochs, tag=f'r4-{tag}-nc1')

        g = lease(f'r4-{tag}-par1')
        try:
            par_nf_nc, _ = _topk(C_nf, len(C_nf), C_nc, k=min(chain_k, len(C_nc)), tag=f'r4-{tag}-nfnc')
            par_nc_c15, sim_nc_c15 = _topk(C_nc, len(C_nc), C15_t0, k=min(chain_k, len(C15_t0)), tag=f'r4-{tag}-ncc15')
        finally:
            g.release()
        if far_novel_outskirts:
            _rcen_t0 = obs_cen if rcen_t0 is None else rcen_t0
            _rrad_t0 = obs_rad if rrad_t0 is None else rrad_t0
            _rmass_t0 = np.ones(len(_rcen_t0), dtype=np.float64) if rmass_t0 is None else rmass_t0
            W_nc, outskirt_diag = place_coarse_outskirts(
                C_nc=C_nc,
                par_nc_c15=par_nc_c15,
                sim_nc_c15=sim_nc_c15,
                W15_t0=W15_t0,
                obs_cen=obs_cen,
                obs_rad=obs_rad,
                rcen_t0=_rcen_t0,
                rrad_t0=_rrad_t0,
                rmass_t0=_rmass_t0,
                prior_outskirt_islands=islands,
                frozen=frozen,
                tag=tag,
            )
        else:
            W_nc = start_1c(sim_nc_c15, par_nc_c15, W15_t0)
            W_nc, _ = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.2)
        W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc)))
        t_coarse_place = time.monotonic() - t0

        # C3 undersupply trigger check (`pass1_rpc > c3_thr`)
        t0 = time.monotonic()
        g = lease(f'r4-{tag}-c3chk')
        try:
            I_n1, S_n1 = _topk(slice_arr(X_arr), n_arr, C_nf, k=1, tag=f'r4-{tag}-c3chk')
        finally:
            g.release()
        rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_b)
        pass1_rpc = float(len(rec_loc) / max(len(C_nf), 1))
        if pass1_rpc > c3_thr and c3_var != 'one_pass' and len(rec_loc) >= min_grp:
            c3_fired = True
            X_rec = X_arr[rec_loc]
            if c3_var == 'top_up':
                C_ch, W_ch, _ = build_top_up_children(
                    X_rec, I_n1[rec_loc, 0], len(C_nf), C_nf, W_nf,
                    seed=seed * 100 + 7, cell_cap=int(c3_thr), device=device, lease=lease,
                )
                k_nf_added_c3 = len(C_ch)
                if len(C_ch) > 0:
                    C_nf = np.concatenate([C_nf, C_ch], 0)
                    W_nf = np.concatenate([W_nf, W_ch], 0)
            else:
                raise ValueError(f'Unsupported c3_var={c3_var!r}')
        t_top_up = time.monotonic() - t0

    C_next = np.concatenate([C_cur, C_nf], 0)
    W_next = np.concatenate([W_cur, W_nf], 0)

    t0 = time.monotonic()
    if len(C_nf) > 0:
        g = lease(f'r4-{tag}-app')
        try:
            I15_app, _ = _topk(slice_arr(X_arr), n_arr, C_next, k=chain_k, tag=f'r4-{tag}-app')
            ids_nr, sims_nr = _topk(C_nf, len(C_nf), C_next, k=chain_k + 1, tag=f'r4-{tag}-rad')
        finally:
            g.release()
        idx_a = np.arange(K_prev, len(C_next), dtype=np.int32)
        sm = ids_nr[:, 0] == idx_a
        so = np.where(sm[:, None], sims_nr[:, 1:chain_k + 1], sims_nr[:, :chain_k])
        new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
        rad_next = np.concatenate([rad_cur, new_rad])
    else:
        I15_app = I15_cur
        rad_next = rad_cur
    t_app_search = time.monotonic() - t0

    t0 = time.monotonic()
    maj_stats = None
    if maj_side and len(C_nf) > 0:
        cutoff = K_prev if old_centroid_cutoff is None else int(old_centroid_cutoff)
        is_new_c = np.arange(len(C_next), dtype=np.int32) >= cutoff
        pos_arr, maj_stats = place_rows_majority_side(
            I15_app, I15_cur, X_arr, C_next, W_next, is_new_c, tag=tag, threads=threads, device=device, lease=lease,
        )
    else:
        pos_arr = place_rows(I15_app, idx_arr(X_arr), W_next, C_next, threads=threads)
    t_place_rows = time.monotonic() - t0

    new_share = float((I15_app[:, 0] >= K_prev).mean()) if len(C_nf) > 0 else 0.0
    final_rpc = float((I15_app[:, 0] >= K_prev).sum() / max(len(C_nf), 1)) if len(C_nf) > 0 else 0.0
    r6_overrides: dict[str, Any] = {}
    if 'far_novel_outskirts' in frozen:
        r6_overrides['far_novel_outskirts'] = far_novel_outskirts
        for k in (
            'far_novel_ratio_thr',
            'outskirt_pair_prev_ratio_thr',
            'outskirt_shell_pct',
            'outskirt_shell_margin',
            'outskirt_t0_clearance',
            'outskirt_target_nn',
            'outskirt_radius_clamp',
        ):
            if k in frozen:
                r6_overrides[k] = frozen[k]
    settings_used = snapshot_settings_used(
        frozen,
        novelty_mode=novelty_mode,
        novelty_ood_ratio_threshold=ratio_thr,
        novelty_cos1_percentile=cos1_pct,
        fit_all_margin=fit_all_margin,
        min_group_size=min_grp,
        placement_rule=placement_rule,
        chain_k=chain_k,
        chain_radius_frac=chain_rfrac,
        c3_undersupply_variant=c3_var,
        c3_trigger_rows_per_new_fine=c3_thr,
        majority_side_placement=maj_side,
        **r6_overrides,
    )
    return {
        'C_next': C_next, 'W_next': W_next, 'rad_next': rad_next,
        'C_nf': C_nf, 'W_nf': W_nf, 'C_nc': C_nc, 'W_nc': W_nc,
        'I15_app': I15_app, 'I15_cur': I15_cur, 'pos_arr': pos_arr,
        'kept_nov_mask': kept_nov_mask,
        'outskirt_diag': outskirt_diag,
        'outskirt_islands': islands,
        'settings_used': settings_used,
        'maj_side_stats': maj_stats,
        'meta': {
            'n_rows': int(n_arr),
            'novelty_mode': novelty_mode,
            'raw_flag_rate': round(raw_flag_rate, 4),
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


def update_rooms(W_next: np.ndarray, c0_arr: np.ndarray, K_prev: int, c_mass_cur: np.ndarray, node_room_cur: np.ndarray,
                 rspaced_cur: np.ndarray, rspaced_home: np.ndarray, frozen: dict[str, Any], seed: int, step: int = 1,
                 device: str = 'cuda', lease=no_lease, pos_arr: np.ndarray | None = None) -> dict[str, Any]:
    """Rooms after an arrival: masses, a room cut for the new centroids, room spheres, spacing.

    W_next ``(K, 3)``: positions of the appended centroid table. c0_arr ``(n,)``: nearest centroid of
    each arriving row in that table (``I15_app[:, 0]``). K_prev: centroids before the arrival.
    c_mass_cur ``(K_prev,)`` int64 rows per centroid before; node_room_cur ``(K_prev,)`` room of each.
    rspaced_cur ``(r_prev, dim)``: spaced room centers before this arrival. rspaced_home ``(r0, dim)``:
    spaced centers of the original rooms (ids 0..r0-1) before any update; they are the spring's home.
    step: 1-based position of the arrival in a sequence (enters the k-means seed as
    ``seed * 100 + step``). pos_arr ``(n, dim)``: the arriving rows' positions; when given, the balance
    step locates each new centroid at the mean position of its arriving rows (as round 5 did)
    instead of at the centroid's own position.

      1. Arriving rows are added to their centroid's mass.
      2. New centroids are cut into ``max(4, round(new rows / target_room_size))`` rooms by
         mass-weighted 3D k-means on their positions; new rooms take ids after the existing ones.
      3. ``room_stats`` over all centroids gives every room's mass, center and radius. An existing
         room that received rows changes mass and may change center and radius slightly; its
         centroids and rows do not move.
      4. ``space_rooms`` from the previous spaced centers (new rooms from their raw centers), with
         the original rooms sprung to ``rspaced_home`` (``spacing_scale`` 1.5, ``spacing_gap`` 1.3,
         ``spring_weight`` 1.0).
      5. When ``new_room_balance_enabled``: ``balance_new_rooms`` on the new rooms gives display
         labels (``node_room_display``); steps 3 and 4 keep using the unbalanced rooms.

    Returns a dict: ``c_mass`` int64 ``(K,)``, ``node_room`` int32 ``(K,)``, ``n_rooms``, ``rmass``,
    ``rcen``, ``rrad``, ``rspaced`` (all rooms), ``new_rooms`` ``(first id, end id)``,
    ``node_room_display`` int32 ``(K,)``, ``n_rooms_display`` and ``balance`` (info dict or None).
    Note: ``node_room_display[:K_prev]`` is copied from ``node_room_cur`` (the unbalanced rooms);
    callers maintaining display rooms across multiple sequential arrivals should concatenate onto
    their previous display labels and re-offset ``node_room_display[K_prev:] - new_rooms[0]``
    (as ``basemap.recipe.__main__.step_update`` does).

    Steps 1 to 4 are the loop body of ``run_sequence_one_seed`` in
    experiments/local_surgery_20261123/r4_d1_rerun.py, which that script now calls; step 5 is the call
    made per arrival in r5_sequence_balanced.py, with its seed (``seed * 1000 + step * 17``). There the
    balance was applied once to the saved end state of the seven-arrival sequence, using each new
    centroid's mean arriving-row position and its end-of-sequence mass; here it is applied per
    arrival, which the reports did not measure as such
    (latent-labs research/campaigns/local-surgery-20261123/r4-report.md, r5-interiors-learning.md).
    """
    spr = float(frozen['spring_weight'])
    sp_scale = float(frozen['spacing_scale'])
    sp_gap = float(frozen['spacing_gap'])
    target_room_size = int(frozen['target_room_size'])
    K_next = len(W_next)
    n_rooms_prev = len(rspaced_cur)
    n_r0 = len(rspaced_home)

    c_mass_next = np.zeros(K_next, np.int64)
    c_mass_next[:K_prev] = c_mass_cur
    np.add.at(c_mass_next, c0_arr, 1)
    c_mass_cur = c_mass_next

    nr_next = np.full(K_next, -1, np.int32)
    nr_next[:K_prev] = node_room_cur
    k_new_c = K_next - K_prev
    if k_new_c > 0:
        nov_mass = int(c_mass_cur[K_prev:].sum())
        kn = max(4, int(round(nov_mass / target_room_size)))
        nl, _ = cut_rooms_kmeans(W_next[K_prev:], np.maximum(c_mass_cur[K_prev:], 1), kn, seed=seed * 100 + step)
        nr_next[K_prev:] = n_rooms_prev + nl
        n_rooms_next = n_rooms_prev + int(nl.max()) + 1
    else:
        n_rooms_next = n_rooms_prev
    node_room_cur = nr_next

    rmass_cur, rcen_cur, rrad_cur = room_stats(W_next, c_mass_cur, node_room_cur, n_rooms_next)
    init_sp = rcen_cur.copy()
    init_sp[:n_rooms_prev] = rspaced_cur
    home_t = init_sp.copy()
    home_t[:n_r0] = rspaced_home
    fm = np.zeros(n_rooms_next, bool); fm[:n_r0] = True
    g = lease('space-rooms')
    try:
        rspaced = space_rooms(init_sp, rrad_cur, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=home_t, device=device)
    finally:
        g.release()

    node_room_display = node_room_cur.copy()
    n_rooms_display = n_rooms_next
    bal_info = None
    if k_new_c > 0 and bool(frozen.get('new_room_balance_enabled', False)):
        assert str(frozen['new_room_balance_scope']) == 'same_arrival_only'
        W_bal = np.asarray(W_next[K_prev:], np.float64).copy()
        # Under Round 6 outskirts, keep exact centroid positions W_next so rare cross-island
        # majority-side rows cannot pull a new centroid's balance center off its island.
        if pos_arr is not None and not bool(frozen.get('far_novel_outskirts', False)):
            arr_mass = np.bincount(c0_arr, minlength=K_next).astype(np.float64)[K_prev:]
            nz = arr_mass > 0
            for j in range(W_bal.shape[1]):
                s_j = np.bincount(c0_arr, weights=np.asarray(pos_arr[:, j], np.float64), minlength=K_next)[K_prev:]
                W_bal[nz, j] = s_j[nz] / arr_mass[nz]
        nl_bal, bal_info = balance_new_rooms(
            (node_room_cur[K_prev:] - n_rooms_prev).astype(np.int32),
            W_bal,
            c_mass_cur[K_prev:].astype(np.float64),
            dwarf_min=int(frozen['new_room_balance_dwarf_min_rows']),
            giant_max=int(frozen['new_room_balance_giant_max_rows']),
            giant_part=int(frozen['new_room_balance_giant_part_rows']),
            seed=seed * 1000 + step * 17,
        )
        node_room_display[K_prev:] = n_rooms_prev + nl_bal
        n_rooms_display = n_rooms_prev + int(nl_bal.max()) + 1

    return {
        'c_mass': c_mass_cur, 'node_room': node_room_cur, 'n_rooms': int(n_rooms_next),
        'rmass': rmass_cur, 'rcen': rcen_cur, 'rrad': rrad_cur, 'rspaced': rspaced,
        'new_rooms': (int(n_rooms_prev), int(n_rooms_next)),
        'node_room_display': node_room_display, 'n_rooms_display': int(n_rooms_display), 'balance': bal_info,
    }
