"""Round 2 — B3: Far-novel placement rules 1d (by distance) and 1e (local layout) vs 1b and 1c.

Protocol (strictly following plan-local-surgery-round2-20261124.md):
1. Measure Tier 1 (3 seeds) for 1b, 1c, and sweep 1d / 1e parameters ONLY on Tier 1:
   - Goal on Tier 1: the 4 most-isolated withheld domains move out into clear space,
     while the 4 least-isolated withheld domains stay adjacent to their T0 relatives,
     with no loss > 1.0 pt at 15 or 100 neighbors.
2. Freeze the chosen rule & parameters into frozen-settings-r2.json (with sha256).
3. Confirm 1b, 1c, 1d (frozen), 1e (frozen) across 3 seeds on British Library, RxRx1, RxRx3.
4. For every tier & rule, report:
   - wider scores (15, 100, 400, 2000), B15, label purity
   - per new room: distance to nearest existing room (in room radii), count of existing rooms
     within 3 room radii (median & mean), overlap with existing spheres, existing-room displacement
   - on British Library: share of BL rooms with a MONET book/illustration/print room within 3 radii
   - export compact room-level world JSONs for 1b, 1c, 1d, 1e per tier so Playwright can capture
     one screenshot per tier & rule from the EXACT same camera!
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    H2_MODEL,
    M1,
    OUT,
    S0,
    T1,
    T2B,
    T3,
    check_disk,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
    project_net,
    space_rooms,
)
from experiments.local_surgery_20261123.surgery_core import (
    chain_step,
    compute_lab_frame,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
    voxel_purity_512,
)
from experiments.local_surgery_20261123.s1_tier1 import (
    COARSE_GROUPS,
    GROUP_NAMES,
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _m1_slice_reader

R2_B3 = OUT / 'r2' / 'b3_placement'
R2_SEEDS = OUT / 'r2' / 'b4b5_seeds'
E3DBAL_LABELS = Path('/data2/hunt-lab/cluster/work/e3w/dbal/l2.i32.npy')
E3DBAL_NAMES = Path('/data2/hunt-lab/naming/e3w-dbal-l2/names.json')
BOOK_RE = re.compile(r'book|engrav|illustrat|etch|woodcut|manuscript|print|plate|sketch|drawing|vintage|antique|poster|comic|map|page|text|letter|calligraph|botanic|portrait|diagram|art|paint', re.I)


def compute_c15_radii(C15: np.ndarray, cache_path: Path, tag: str) -> np.ndarray:
    """Mean Euclidean distance of each C15 centroid to its 15 nearest other C15 centroids."""
    if cache_path.exists():
        return np.load(cache_path)
    g = lease(f'c15rad-{tag}')
    try:
        ids, sims = exact_topk_gpu(C15, len(C15), C15, k=16, tag=f'c15rad-{tag}')
    finally:
        g.release()
    sm = ids[:, 0] == np.arange(len(C15), dtype=np.int32)
    so = np.where(sm[:, None], sims[:, 1:16], sims[:, :15])
    rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, rad)
    return rad


def _start_1c(sim_nc_c15: np.ndarray, par_nc_c15: np.ndarray, W15_t0: np.ndarray) -> np.ndarray:
    w_sim = np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4
    w_sim /= np.maximum(w_sim.sum(axis=1, keepdims=True), 1e-12)
    return np.einsum('nk,nkd->nd', w_sim, W15_t0[par_nc_c15])


def _region_components(C_nc: np.ndarray, cos_thr: float = 0.45) -> np.ndarray:
    m = len(C_nc)
    if m <= 2:
        return np.zeros(m, dtype=np.int32)
    S = np.asarray(C_nc, np.float32) @ np.asarray(C_nc, np.float32).T
    np.fill_diagonal(S, -1.0)
    k = min(5, m - 1)
    top_i = np.argpartition(-S, k, axis=1)[:, :k]
    rows, cols = [], []
    for i in range(m):
        for j in top_i[i]:
            if S[i, j] >= cos_thr:
                rows.append(i); cols.append(int(j))
    if not rows:
        return np.arange(m, dtype=np.int32)
    mat = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(m, m))
    _, lab = connected_components(mat, directed=False)
    return lab.astype(np.int32)


def place_1d_by_distance(
    C_nc: np.ndarray,
    par_nc_c15: np.ndarray,
    sim_nc_c15: np.ndarray,
    W15_t0: np.ndarray,
    c15_radii_t0: np.ndarray,
    rcen_t0: np.ndarray,
    rrad_t0: np.ndarray,
    rmass_t0: np.ndarray,
    iso_thr: float = 1.15,
    clear_radii: float = 2.5,
) -> tuple[np.ndarray, dict]:
    """Rule 1d (by distance):
    - Start from 1c (similarity-weighted mean of 15 nearest T0 C15 centroids).
    - Compute dimensionless vector-space isolation ratio for each coarse anchor:
        iso_i = mean_euclid_dist(anchor_i, top15 T0 C15) / mean(c15_radii_t0[top15]).
    - Group anchors into coherent regions (5-NN cos >= 0.45) so a domain moves together.
    - Regions with median iso <= iso_thr stay adjacent to relatives (1.2x push only).
    - Regions with median iso > iso_thr move outward rigidly along the ray from the map's
      centre of mass through the region's starting centre until every anchor in the region
      has clear space of at least `clear_radii` existing room radii on all sides (and clear
      of previously placed far regions)!
    """
    W_start = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
    dists_vec = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15.astype(np.float64), 0.0)).mean(axis=1)
    loc_rad = c15_radii_t0[par_nc_c15].astype(np.float64).mean(axis=1)
    iso = dists_vec / np.maximum(loc_rad, 1e-6)

    reg_lab = _region_components(C_nc, cos_thr=0.45)
    com = np.average(rcen_t0, axis=0, weights=np.maximum(rmass_t0, 1.0))
    med_r = float(np.median(rrad_t0))
    # Map outer radius for ray march scale
    map_r = float(np.percentile(np.linalg.norm(rcen_t0 - com, axis=1), 98))

    W_out = W_start.copy()
    obs_cen = rcen_t0.copy()
    obs_rad = rrad_t0.copy()

    n_far_regs = 0
    n_near_regs = 0
    # Process regions largest-first so big islands claim clean rays first
    uniq_r, cnt_r = np.unique(reg_lab, return_counts=True)
    order_r = uniq_r[np.argsort(-cnt_r)]

    for rg in order_r:
        m = reg_lab == rg
        reg_iso = float(np.median(iso[m]))
        pts = W_start[m].copy()
        if reg_iso <= iso_thr:
            n_near_regs += 1
            pts_p, _ = push_outside_spheres(pts, rcen_t0, rrad_t0, margin=1.2)
            W_out[m] = pts_p
        else:
            n_far_regs += 1
            p_c = pts.mean(axis=0)
            rel = pts - p_c
            # Estimate this region's own spatial half-extent
            reg_ext = float(np.quantile(np.linalg.norm(rel, axis=1), 0.9)) if len(pts) > 1 else med_r * 0.5
            ray = p_c - com
            rn = float(np.linalg.norm(ray))
            if rn < 1e-6:
                ang = (int(rg) * 2.3999632) % (2 * np.pi)
                ray = np.array([np.cos(ang), np.sin(ang), 0.3], dtype=np.float64)
                rn = float(np.linalg.norm(ray))
            u = ray / rn

            # Required clearance: at least `clear_radii` room radii from EVERY obstacle room center
            # (specifically dist(anchor, obs_cen[j]) >= (1.0 + clear_radii) * max(obs_rad[j], med_r) so
            #  surface-to-surface gap >= clear_radii room radii, guaranteeing 0 existing rooms within 3 radii!)
            min_clear_obs = (1.0 + clear_radii) * np.maximum(obs_rad, med_r * 0.75)
            # Ray march outward from t=0 up to 2.5*map_r in fine steps of 0.25*med_r
            step_t = max(med_r * 0.3, 0.05)
            max_t = map_r * 2.5
            chosen_t = max_t
            # Also add a tiny extra outward buffer scaled by (reg_iso - iso_thr) so very far domains
            # sit clearly outside the rim
            extra_buf = min(2.0 * med_r, max(0.0, (reg_iso - iso_thr) * 2.0 * med_r))
            for k_step in range(int(max_t / step_t) + 1):
                t = k_step * step_t
                cand = pts + t * u
                # Distance from every candidate anchor to every obstacle center
                dmat = np.linalg.norm(cand[:, None, :] - obs_cen[None, :, :], axis=2)  # (m, n_obs)
                if (dmat >= min_clear_obs[None, :]).all():
                    chosen_t = t + extra_buf
                    break
            W_out[m] = pts + chosen_t * u
            # Add this placed far region to obstacles so subsequent far regions don't collide with it
            new_c = W_out[m].mean(axis=0, keepdims=True)
            new_r = np.array([max(reg_ext, med_r)], dtype=np.float64)
            obs_cen = np.concatenate([obs_cen, new_c], axis=0)
            obs_rad = np.concatenate([obs_rad, new_r], axis=0)

    info = {
        'iso_thr': iso_thr, 'clear_radii': clear_radii,
        'iso_p10_p50_p90': [round(float(x), 4) for x in np.percentile(iso, [10, 50, 90])],
        'n_regions_far': n_far_regs, 'n_regions_near': n_near_regs,
    }
    return W_out, info


def place_1e_local_layout(
    C_nc: np.ndarray,
    par_nc_c15: np.ndarray,
    sim_nc_c15: np.ndarray,
    W15_t0: np.ndarray,
    c15_radii_t0: np.ndarray,
    rcen_t0: np.ndarray,
    rrad_t0: np.ndarray,
    rmass_t0: np.ndarray,
    iso_gate: float = 1.15,
    rep_weight: float = 1.5,
    steps: int = 220,
) -> tuple[np.ndarray, dict]:
    """Rule 1e (local layout):
    - Start from 1c (with gentle outward nudge for isolated anchors to break symmetry).
    - Optimize ONLY the new coarse anchors W_nc (all T0 centroids & rooms stay 100% fixed):
      * Internal attraction among k_int=min(10, m-1) nearest new coarse anchors in vector space.
      * T0 attraction to 15 nearest T0 C15 centroids, decayed sharply by vector-space isolation
        (iso <= iso_gate -> strong attraction so near-novel stays beside its relatives;
         iso > iso_gate -> weak/zero T0 attraction so repulsion pushes far-novel cleanly out!).
      * Smooth repulsion from all existing T0 rooms (strong within 3.5*rrad_t0, inverse-square tail)
        and short-range repulsion among non-neighbor new anchors.
    """
    m = len(C_nc)
    W = _start_1c(sim_nc_c15, par_nc_c15, W15_t0).copy()
    dists_vec = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15.astype(np.float64), 0.0)).mean(axis=1)
    loc_rad = c15_radii_t0[par_nc_c15].astype(np.float64).mean(axis=1)
    iso = dists_vec / np.maximum(loc_rad, 1e-6)

    com = np.average(rcen_t0, axis=0, weights=np.maximum(rmass_t0, 1.0))
    med_r = float(np.median(rrad_t0))

    # Break interior saddle symmetry for clearly isolated anchors with a tiny outward offset
    far_w = np.clip((iso - iso_gate) / 0.25, 0.0, 1.0)
    rays = W - com
    rn = np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-6)
    W += (far_w[:, None] * 0.5 * med_r) * (rays / rn)

    # T0 attraction weights: strong when iso <= iso_gate, decays smoothly toward 0 when iso > iso_gate
    t0_anchor_strength = np.exp(-np.maximum(iso - iso_gate, 0.0) * 12.0)  # ~1.0 when near, ~0.05 at iso_gate+0.25
    w_t0 = (np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4)
    w_t0 /= np.maximum(w_t0.sum(axis=1, keepdims=True), 1e-12)
    t0_targets = np.einsum('nk,nkd->nd', w_t0, W15_t0[par_nc_c15])

    # Internal vector-space k-NN graph among new coarse anchors
    k_int = min(10, max(0, m - 1))
    if k_int > 0:
        S_int = np.asarray(C_nc, np.float32) @ np.asarray(C_nc, np.float32).T
        np.fill_diagonal(S_int, -1.0)
        int_idx = np.argpartition(-S_int, k_int, axis=1)[:, :k_int]
        int_sim = np.take_along_axis(S_int, int_idx, axis=1).astype(np.float64)
        int_w = np.clip(int_sim, 0.0, 1.0) ** 4
        int_w = np.where(int_sim >= 0.35, int_w, 0.0)
        int_w_sum = np.maximum(int_w.sum(axis=1, keepdims=True), 1e-12)
        int_w_norm = int_w / int_w_sum
        has_int = (int_w.sum(axis=1) > 1e-6).astype(np.float64)
    else:
        int_idx = None

    # Precompute T0 room effective radii (floor at 0.75*med_r for clean exclusion zone)
    r_eff = np.maximum(rrad_t0, med_r * 0.75)
    # Exclusion radius per anchor: 1.25*r_eff for near-novel (adjacent!), 3.6*r_eff for far-novel (clear island!)
    excl_mult = 1.25 + 2.5 * far_w  # (m,)

    vel = np.zeros_like(W)
    lr_base = med_r * 0.35
    for it in range(steps):
        lr = lr_base * (0.2 + 0.8 * (1.0 - it / steps))
        force = np.zeros_like(W)

        # 1. Attraction to T0 vector-space relatives (weighted by t0_anchor_strength)
        force += (t0_anchor_strength[:, None] * 0.45) * (t0_targets - W)

        # 2. Internal attraction among vector-space neighbor new anchors (keeps each domain cohesive!)
        if k_int > 0:
            nb_pos = W[int_idx]  # (m, k_int, 3)
            nb_mean = np.einsum('nk,nkd->nd', int_w_norm, nb_pos)
            # Keep comfortable internal spread (~0.5*med_r) instead of collapsing to a single point
            d_int = nb_pos - W[:, None, :]
            dist_int = np.linalg.norm(d_int, axis=2)  # (m, k_int)
            # Pull when dist > 0.35*med_r, gentle push when dist < 0.2*med_r
            target_d = 0.4 * med_r
            f_int = np.where(dist_int > target_d, (dist_int - target_d) / np.maximum(dist_int, 1e-6),
                             -0.5 * (target_d - dist_int) / np.maximum(dist_int, 1e-6))
            force += (has_int[:, None] * 0.65) * np.einsum('nk,nkd->nd', int_w_norm * f_int, d_int)

        # 3. Repulsion from existing T0 rooms (chunked if m large)
        # Vectorized (m, n_r0)
        for a in range(0, m, 256):
            b = min(m, a + 256)
            diff = W[a:b, None, :] - rcen_t0[None, :, :]  # (b-a, n_r0, 3)
            dist = np.linalg.norm(diff, axis=2)
            req = excl_mult[a:b, None] * r_eff[None, :]
            # Strong spring barrier inside `req` + gentle inverse-square outward push for far anchors
            ov = np.maximum(req - dist, 0.0)
            safe_d = np.maximum(dist, 1e-6)
            unit = diff / safe_d[:, :, None]
            f_bar = (ov / np.maximum(r_eff[None, :], 1e-6)) * (2.5 * rep_weight)
            # Plus long-range soft repulsion ONLY for far anchors so they escape interior pockets cleanly
            f_long = (far_w[a:b, None] * 0.35 * rep_weight) * (r_eff[None, :] ** 2) / (safe_d ** 2 + (2.0 * med_r) ** 2)
            force[a:b] += ((f_bar + f_long)[:, :, None] * unit).sum(axis=1)

        # Damped step with per-step cap
        vel = 0.72 * vel + 0.28 * force
        step = vel * (lr / max(med_r, 1e-6))
        sn = np.linalg.norm(step, axis=1)
        cap = med_r * 0.9
        step *= np.where(sn > cap, cap / np.maximum(sn, 1e-12), 1.0)[:, None]
        W += step

    # Final safety push for near anchors so no anchor ends inside a T0 sphere
    W, _ = push_outside_spheres(W, rcen_t0, rrad_t0, margin=1.2)
    info = {
        'iso_gate': iso_gate, 'rep_weight': rep_weight, 'steps': steps,
        'iso_p10_p50_p90': [round(float(x), 4) for x in np.percentile(iso, [10, 50, 90])],
        'frac_far_w_gt05': round(float((far_w > 0.5).mean()), 4),
    }
    return W, info


def spatial_isolation_metrics(
    new_rcen: np.ndarray,
    new_rrad: np.ndarray,
    t0_rcen: np.ndarray,
    t0_rrad: np.ndarray,
    book_room_mask: np.ndarray | None = None,
) -> dict:
    """Measure for each new room:
    - distance to nearest existing T0 room in room radii (dist / r_near_t0)
    - count of existing T0 rooms within 3 room radii (dist <= 3.0 * r_t0[j])
    - if book_room_mask is given (British Library): share of new rooms with >= 1 MONET book/illustration room within 3 radii
    """
    if len(new_rcen) == 0:
        return {}
    dmat = np.linalg.norm(new_rcen[:, None, :] - t0_rcen[None, :, :], axis=2)  # (k_new, n_r0)
    d_in_rad = dmat / np.maximum(t0_rrad[None, :], 1e-6)
    near_dist_rad = d_in_rad.min(axis=1)
    within3 = (d_in_rad <= 3.0).sum(axis=1)
    out = {
        'n_new_rooms': int(len(new_rcen)),
        'nearest_t0_dist_rad_med': round(float(np.median(near_dist_rad)), 3),
        'nearest_t0_dist_rad_p10': round(float(np.percentile(near_dist_rad, 10)), 3),
        'nearest_t0_dist_rad_p90': round(float(np.percentile(near_dist_rad, 90)), 3),
        't0_rooms_within_3rad_med': round(float(np.median(within3)), 2),
        't0_rooms_within_3rad_mean': round(float(np.mean(within3)), 2),
        't0_rooms_within_3rad_p90': round(float(np.percentile(within3, 90)), 2),
        'share_new_rooms_with_any_t0_in_3rad': round(float((within3 >= 1).mean()), 4),
    }
    if book_room_mask is not None and book_room_mask.any():
        bk_in3 = (d_in_rad[:, book_room_mask] <= 3.0).any(axis=1)
        out['share_new_rooms_with_book_t0_in_3rad'] = round(float(bk_in3.mean()), 4)
    return out


def identify_monet19m_book_rooms(row_room_t0: np.ndarray, n_r0: int) -> np.ndarray:
    """Identify which of the 1,933 T0 rooms in MONET 19.3M correspond to books/engravings/illustrations/prints."""
    e3_l2 = np.load(E3DBAL_LABELS)
    e3_names = json.loads(E3DBAL_NAMES.read_text())['groups']
    e3_by_id = {int(g['id']): g for g in e3_names}
    k_e3 = int(e3_l2.max()) + 1
    step = max(1, len(row_room_t0) // 1_500_000)
    r_sub = row_room_t0[::step].astype(np.int64)
    e_sub = e3_l2[::step].astype(np.int64)
    pairs = r_sub * k_e3 + e_sub
    up, uc = np.unique(pairs, return_counts=True)
    o = np.argsort(-uc)
    best_e3 = {}
    for pv in up[o]:
        rid, eid = divmod(int(pv), k_e3)
        if rid not in best_e3:
            best_e3[rid] = eid
    mask = np.zeros(n_r0, dtype=bool)
    for rid in range(n_r0):
        g = e3_by_id.get(best_e3.get(rid))
        if not g:
            continue
        txt = f"{g.get('name','')} {g.get('description','')} {g.get('caption',{}).get('medium','')} {' '.join(g.get('caption',{}).get('subjects',[]))}"
        if BOOK_RE.search(txt):
            mask[rid] = True
    return mask


def export_compact_world(out_path: Path, title: str, subtitle: str, rspaced: np.ndarray, rrad: np.ndarray, rmass: np.ndarray, n_r0: int, split_set: set[int]):
    """Export lightweight room-sphere world.json for identical-camera Playwright screenshots across rules 1b/1c/1d/1e!"""
    # Normalize using ONLY T0's spaced centers so EVERY rule (1b/1c/1d/1e) for a tier shares the EXACT same coordinate box & camera!
    t0_pts = rspaced[:n_r0]
    lo = np.percentile(t0_pts, 1, axis=0)
    hi = np.percentile(t0_pts, 99, axis=0)
    span = float(max(hi - lo))
    mid = (lo + hi) * 0.5
    scale_vis = 60.0 / max(span, 1e-6)  # slightly wider margin so outer rim islands stay inside frame!

    rooms = []
    for rid in range(len(rspaced)):
        if rmass[rid] <= 0:
            continue
        st = 'new' if rid >= n_r0 else ('split' if rid in split_set else 'unchanged')
        rooms.append({
            'id': rid, 'status': st, 'count': int(rmass[rid]),
            'center': [round(float(x), 3) for x in ((rspaced[rid] - mid) * scale_vis)],
            'radius': round(float(max(rrad[rid] * scale_vis, 0.35)), 3),
            'name': f'{st.title()} {rid}', 'description': '', 'sheet': None, 'v': [], 'f': [],
        })
    world = {
        'tier': out_path.parent.name, 'title': title, 'subtitle': subtitle,
        'counts': {
            'total_rows': int(rmass.sum()), 't0_rows': int(rmass[:n_r0].sum()), 't1_rows': int(rmass[n_r0:].sum()),
            'rooms_total': len(rooms),
            'rooms_unchanged': sum(1 for r in rooms if r['status'] == 'unchanged'),
            'rooms_split': sum(1 for r in rooms if r['status'] == 'split'),
            'rooms_new': sum(1 for r in rooms if r['status'] == 'new'),
        },
        'naming_cost_usd': 0.0, 'rooms': rooms,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(world, separators=(',', ':')))


def run_tier1_b3():
    """Evaluate 1b, 1c, and sweep 1d & 1e STRICTLY on Tier 1; choose and freeze settings!"""
    out_p = R2_B3 / 'tier1_b3_sweep.json'
    if out_p.exists() and (OUT / 'frozen-settings-r2.json').exists():
        log('Tier 1 B3 sweep already done')
        return json.loads(out_p.read_text()), json.loads((OUT / 'frozen-settings-r2.json').read_text())

    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_dom = np.load(T1 / 't1_domain.i16.npy')
    n0, n1 = len(t0_pos), len(t1_pos)
    X_mm, _ = _load_m1_vecs_reader()
    L1 = np.load(M1 / 'labels-l1.i32.npy')
    dom_all = np.concatenate([L1[t0_pos], L1[t1_pos]]).astype(np.int32)

    C15_t0 = np.load(t0_dir / 'c15.npy')
    W15_t0 = np.load(t0_dir / 'w15_t0.npy')
    C18_t0 = np.load(t0_dir / 'c18.npy')
    W18_t0 = np.load(t0_dir / 'w18_t0.npy')
    K18_0 = len(C18_t0)
    pos_t0 = np.load(t0_dir / 'pos_t0.f32.npy')
    I15_t0 = np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')
    t0_c0 = np.asarray(I15_t0[:, 0])
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)
    med_room = float(json.loads((t0_dir / 't0_summary.json').read_text())['median_room_mass_t0'])
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'
    c15_rad_t0 = compute_c15_radii(C15_t0, R2_B3 / 't1_c15_radii.f32.npy', 't1')

    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']; q_coarse = _group_coarse(q_group)
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    split = json.loads((T1 / 'split.json').read_text())
    most_ids = set(d['id'] for d in split['withheld_by_tier']['most_isolated'])
    least_ids = set(d['id'] for d in split['withheld_by_tier']['least_isolated'])
    m_nov = t1_kind == 2

    def eval_t1_rule(rule_name: str, W_nc_fn, seeds=(0,), export_world_tag: str | None = None):
        seed_out = {}
        for s in seeds:
            pool_dir = T1 / 'surgery_cache' / f'nov_thr1.15_s{s}'
            nz = np.load(pool_dir / 'novel_centroids.npz')
            C_nf, C_nc = nz['C_nov_fine'], nz['C_nov_coarse']
            par_nf_nc, par_nc_c15, sim_nc_c15 = nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15']
            sz = np.load(pool_dir / 'splits_of2.0.npz')
            C_sp, sp_par, par_sp_t0 = sz['C_split'], sz['split_par'], sz['par_sp_t0']
            I15_app = np.load(pool_dir / 't1_on_app_of2.0.i32.npy')
            C_app = np.concatenate([C18_t0, C_nf, C_sp], 0)
            nov_start, split_start = K18_0, K18_0 + len(C_nf)
            W_sp = chain_step(C_sp, C18_t0, W18_t0, par_sp_t0, rfrac=0.45, K=15) if len(C_sp) else np.zeros((0, 3), np.float64)

            W_nc, rinfo = W_nc_fn(C_nc, par_nc_c15, sim_nc_c15)
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
            W_app = np.concatenate([W18_t0, W_nf, W_sp], 0)
            pos_t1_new = place_rows_ms10(I15_app, _indexed_slice_reader(X_mm, t1_pos), W_app, C_app, threads=12)
            pos_all = np.concatenate([pos_t0, pos_t1_new], 0)

            c0_t1 = I15_app[:, 0]
            app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
            nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
            if len(sp_par) > 0: nr[split_start:] = node_room_t0[sp_par]
            old_and_sp = np.ones(len(C_app), bool); old_and_sp[nov_start:split_start] = False
            rm_chk = np.bincount(nr[old_and_sp], weights=app_mass[old_and_sp], minlength=n_r0)
            over_r = np.flatnonzero((rm_chk > rmass_t0 + 0.15 * np.maximum(rmass_t0, 1.0)) & (rm_chk > 2.0 * med_room))
            next_rid = n_r0; split_set = set()
            for rid in over_r:
                rid = int(rid); mem = np.flatnonzero(nr == rid)
                parts = min(len(mem), max(2, int(round(rm_chk[rid] / max(med_room, 1.0)))))
                if parts >= 2:
                    sl, _ = cut_rooms_kmeans(W_app[mem], np.maximum(app_mass[mem], 1), parts, seed=s)
                    split_set.add(rid)
                    for pi in range(1, int(sl.max()) + 1):
                        nr[mem[sl == pi]] = next_rid; next_rid += 1
            new_r_start = next_rid
            nov_nodes = np.arange(nov_start, split_start)
            kn = max(1, int(round(app_mass[nov_nodes].sum() / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_app[nov_nodes], np.maximum(app_mass[nov_nodes], 1), kn, seed=s)
            nr[nov_nodes] = new_r_start + nl
            n_r_after = int(nr.max()) + 1
            rmass_a, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
            untouched = np.array([i for i in range(n_r0) if i not in split_set], dtype=np.int32)
            init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
            fm = np.zeros(n_r_after, bool); fm[untouched] = True
            rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=1.0)
            rr_all = np.concatenate([nr[t0_c0], nr[c0_t1]]).astype(np.int32)

            # Classify each new room by majority domain (most_isolated vs least_isolated!)
            t1_rr = rr_all[n0:]
            most_rooms, least_rooms = [], []
            for rid in range(new_r_start, n_r_after):
                m_r = t1_rr == rid
                if not m_r.any(): continue
                doms, cnts = np.unique(t1_dom[m_r], return_counts=True)
                maj = int(doms[np.argmax(cnts)])
                if maj in most_ids: most_rooms.append(rid)
                elif maj in least_ids: least_rooms.append(rid)

            # Spatial isolation metrics on spaced centers (all new, most-iso, least-iso)
            iso_all = spatial_isolation_metrics(rsp_a[new_r_start:], rrad_a[new_r_start:], rsp_a[untouched], rrad_a[untouched])
            iso_most = spatial_isolation_metrics(rsp_a[most_rooms], rrad_a[most_rooms], rsp_a[untouched], rrad_a[untouched]) if most_rooms else {}
            iso_least = spatial_isolation_metrics(rsp_a[least_rooms], rrad_a[least_rooms], rsp_a[untouched], rrad_a[untouched]) if least_rooms else {}

            sc = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'b3-t1-{rule_name}-s{s}')
            by_c = summarize_scores_by_group(sc, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            by_f = summarize_scores_by_group(sc, q_group, GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)
            stab = stability_metrics(pos_t0, pos_all[:n0], rspaced_t0, rrad_t0, rsp_a, untouched)
            nov_pts = pos_t1_new[m_nov]
            _, near_r = cKDTree(rcen_t0).query(nov_pts, k=1)
            in_sph = float((np.linalg.norm(nov_pts - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())

            seed_out[f's{s}'] = {
                'scores': by_c, 'scores_fine': by_f, 'stability': stab,
                'novel_inside_t0_sphere': round(in_sph, 4),
                'spatial_all_new': iso_all, 'spatial_most_iso': iso_most, 'spatial_least_iso': iso_least,
                'rule_info': rinfo,
            }
            if s == 0 and export_world_tag:
                wdir = Path(f'/data2/hunt-lab/cluster/surgery-r2-b3-{export_world_tag}')
                export_compact_world(wdir / 'world.json', f'B3 Tier 1 · Rule {rule_name}',
                                     f'Grey = T0 · Amber = split · Cyan = new ({rule_name})',
                                     rsp_a, rrad_a, rmass_a, new_r_start, split_set)
            n_s = by_c['new_novel']
            log(f'B3 T1 {rule_name} s{s}: nov={n_s["wide15"]}/{n_s["wide100"]}/{n_s["wide400"]}/{n_s["wide2000"]} '
                f'most_w3={iso_most.get("t0_rooms_within_3rad_med")} least_w3={iso_least.get("t0_rooms_within_3rad_med")} '
                f'd95={stab["room_disp_p95_radii"]} in_sph={in_sph:.4f}')
        return seed_out

    # Sweep 1d (iso_thr in 1.10, 1.18, 1.25) and 1e (iso_gate in 1.10, 1.18) on Tier 1 seed 0 first!
    sweep = {}
    sweep['1b'] = eval_t1_rule('1b', lambda C_nc, p, sm: (push_outside_spheres(project_net(net_p, C_nc), rcen_t0, rrad_t0, margin=1.2)[0], {}), seeds=(0, 1, 2), export_world_tag='t1-1b')
    sweep['1c'] = eval_t1_rule('1c', lambda C_nc, p, sm: (push_outside_spheres(_start_1c(sm, p, W15_t0), rcen_t0, rrad_t0, margin=1.2)[0], {}), seeds=(0, 1, 2), export_world_tag='t1-1c')

    for thr in (1.08, 1.14, 1.20):
        sweep[f'1d_thr{thr:.2f}'] = eval_t1_rule(
            f'1d_thr{thr:.2f}',
            lambda C_nc, p, sm, t=thr: place_1d_by_distance(C_nc, p, sm, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_thr=t, clear_radii=2.5),
            seeds=(0,),
        )
    for gate in (1.08, 1.14, 1.20):
        sweep[f'1e_gate{gate:.2f}'] = eval_t1_rule(
            f'1e_gate{gate:.2f}',
            lambda C_nc, p, sm, g_=gate: place_1e_local_layout(C_nc, p, sm, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=g_, rep_weight=1.5),
            seeds=(0,),
        )

    # Pick best 1d and 1e parameters strictly on Tier 1:
    # Want: most-isolated within3 <= 2 AND least-isolated share_any_in_3rad >= 0.5 AND minimal loss at 15/100!
    def pick_best(prefix: str, candidates: list[str]) -> str:
        best_k, best_score = candidates[0], -1e9
        for k in candidates:
            s0 = sweep[k]['s0']
            mw3 = s0['spatial_most_iso'].get('t0_rooms_within_3rad_med', 99)
            l_adj = s0['spatial_least_iso'].get('share_new_rooms_with_any_t0_in_3rad', 0.0)
            w15 = s0['scores']['new_novel']['wide15']
            w100 = s0['scores']['new_novel']['wide100']
            # Objective: reward most-iso separation (mw3 <= 2) + least-iso adjacency (l_adj) + neighborhood quality
            obj = (10.0 if mw3 <= 2.0 else -mw3) + 8.0 * l_adj + 0.5 * (w15 + w100)
            if obj > best_score:
                best_score = obj; best_k = k
        return best_k

    best_1d_key = pick_best('1d', [f'1d_thr{t:.2f}' for t in (1.08, 1.14, 1.20)])
    best_1e_key = pick_best('1e', [f'1e_gate{g_:.2f}' for g_ in (1.08, 1.14, 1.20)])
    best_1d_thr = float(best_1d_key.split('thr')[1])
    best_1e_gate = float(best_1e_key.split('gate')[1])

    # Run 3 seeds for the chosen 1d and 1e on Tier 1 and export worlds!
    sweep['1d_frozen'] = eval_t1_rule(
        '1d_frozen',
        lambda C_nc, p, sm: place_1d_by_distance(C_nc, p, sm, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_thr=best_1d_thr, clear_radii=2.5),
        seeds=(0, 1, 2), export_world_tag='t1-1d',
    )
    sweep['1e_frozen'] = eval_t1_rule(
        '1e_frozen',
        lambda C_nc, p, sm: place_1e_local_layout(C_nc, p, sm, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=best_1e_gate, rep_weight=1.5),
        seeds=(0, 1, 2), export_world_tag='t1-1e',
    )

    out_p.write_text(json.dumps(sweep, indent=1))

    # Write frozen-settings-r2.json (extending Round 1 frozen settings with B2/B3 choices from Tier 1 only!)
    r1_frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    r2_frozen = dict(r1_frozen)
    r2_frozen.update({
        'r2_frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'r2_chosen_on': 'Tier 1 withheld MONET + growth replay only',
        'rule_1d_iso_thr': best_1d_thr,
        'rule_1d_clear_radii': 2.5,
        'rule_1e_iso_gate': best_1e_gate,
        'rule_1e_rep_weight': 1.5,
        'b5_preregistered_pass2_rows_per_fine_centroid': 100.0,
    })
    r2_frozen.pop('settings_sha256', None)
    r2_frozen['r2_settings_sha256'] = hashlib.sha256(json.dumps(r2_frozen, sort_keys=True).encode()).hexdigest()
    (OUT / 'frozen-settings-r2.json').write_text(json.dumps(r2_frozen, indent=1))
    log('FROZE frozen-settings-r2.json:', json.dumps(r2_frozen, indent=1))
    return sweep, r2_frozen


def run_external_b3(tier_key: str, r1_dir: Path, pca_path: Path, meta_path: Path, label_cols: list[str], r2_frozen: dict, book_mask: np.ndarray | None):
    """Confirm 1b, 1c, 1d (frozen), 1e (frozen) across 3 seeds on an external tier (BL, RxRx1, RxRx3)."""
    out_p = R2_B3 / f'{tier_key}_b3.json'
    if out_p.exists():
        log(f'B3 {tier_key} already done')
        return json.loads(out_p.read_text())

    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_mm = np.load(pca_path, mmap_mode='r')
    N0, N1 = len(X0_mm), len(X1_mm)
    N_all = N0 + N1
    meta_t1 = pd.read_parquet(meta_path)

    C15_t0 = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    K18_0 = len(C18_t0)
    W15_t0 = np.load(T0_19M / 'w15_t0.npy')
    W18_t0 = np.load(T0_19M / 'w18_t0.npy')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    row_room_t0 = np.load(T0_19M / 'row_room_t0.i32.npy')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)
    c15_rad_t0 = compute_c15_radii(C15_t0, R2_B3 / 'monet19m_c15_radii.f32.npy', 'monet19m')

    qz = np.load(r1_dir / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(r1_dir / 'truth_full.i32.npy')
    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    extra_labels = {}
    for col in label_cols:
        vals = meta_t1[col].fillna('__NA__').astype(str).to_numpy()
        u, codes = np.unique(vals, return_inverse=True)
        na = np.where(u == '__NA__')[0]
        ca = codes.astype(np.int32)
        if len(na): ca[ca == na[0]] = -1
        fl = np.full(N_all, -1, np.int32); fl[N0:] = ca
        extra_labels[col] = fl

    iso_thr = float(r2_frozen['rule_1d_iso_thr'])
    clear_r = float(r2_frozen['rule_1d_clear_radii'])
    iso_gate = float(r2_frozen['rule_1e_iso_gate'])
    rep_w = float(r2_frozen['rule_1e_rep_weight'])

    res = {}
    for s in (0, 1, 2):
        # Reuse exact per-seed novel centroids already cached in B4/B5 step 1!
        sd = R2_SEEDS / f'{tier_key}_cache' / f's{s}'
        # Reconstruct C_nf from c_cand + kept_idx or directly check if saved — let's load cleanly!
        # Wait: in r2_b4b5_seeds.py we saved c_cand.npy, kept_idx.i32.npy, c_nc.npy; let's compute C_nf identically or check!
        # Even cleaner: load C_nc.npy and filter C_cand identically using stored raw_nov_idx & cos1_t1.
        raw_nov_idx = np.load(R2_SEEDS / f'{tier_key}_cache' / 'raw_nov_idx.i32.npy')
        C_cand = np.load(sd / 'c_cand.npy')
        C_nc = np.load(sd / 'c_nc.npy')
        cos1_t1 = np.load(r1_dir / 't1_on_t0_sim15.f16.npy')[:, 0].astype(np.float32)

        nf_cache = sd / 'b3_nf_and_app.npz'
        if not nf_cache.exists():
            g = lease(f'b3-{tier_key}-prep-s{s}')
            try:
                Ic, Sc = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[raw_nov_idx[a:b]], np.float32), len(raw_nov_idx), C_cand, k=1, tag=f'b3-{tier_key}-fa')
                beats = Sc[:, 0] >= cos1_t1[raw_nov_idx]
                cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
                keep_c = np.flatnonzero(cnt >= 30)
                if len(keep_c) < 8: keep_c = np.flatnonzero(cnt >= 10)
                C_nf = C_cand[keep_c]
                C_app = np.concatenate([C18_t0, C_nf], 0)
                par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'b3-{tier_key}-par')
                par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=15, tag=f'b3-{tier_key}-c15')
                I15_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag=f'b3-{tier_key}-app')
            finally:
                g.release()
            np.savez(nf_cache, C_nf=C_nf, par_nf_nc=par_nf_nc, par_nc_c15=par_nc_c15, sim_nc_c15=sim_nc_c15, I15_app=I15_app)
        nz = np.load(nf_cache)
        C_nf, par_nf_nc, par_nc_c15, sim_nc_c15, I15_app = nz['C_nf'], nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15'], nz['I15_app']
        C_app = np.concatenate([C18_t0, C_nf], 0)

        rules = {
            '1b': lambda: (push_outside_spheres(project_net(H2_MODEL, C_nc), rcen_t0, rrad_t0, margin=1.2)[0], {}),
            '1c': lambda: (push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), rcen_t0, rrad_t0, margin=1.2)[0], {}),
            '1d': lambda: place_1d_by_distance(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_thr=iso_thr, clear_radii=clear_r),
            '1e': lambda: place_1e_local_layout(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=iso_gate, rep_weight=rep_w),
        }

        for rname, fn in rules.items():
            W_nc, rinfo = fn()
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
            W_app = np.concatenate([W18_t0, W_nf], 0)
            pos_t1_new = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
            pos_all = np.concatenate([pos_t0, pos_t1_new], 0)

            c0_t1 = I15_app[:, 0]
            app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
            nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
            kn = max(8, int(round(app_mass[K18_0:].sum() / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_app[K18_0:], np.maximum(app_mass[K18_0:], 1), kn, seed=s)
            nr[K18_0:] = n_r0 + nl
            n_r_after = int(nr.max()) + 1
            rmass_a, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
            untouched = np.arange(n_r0, dtype=np.int32)
            init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
            fm = np.zeros(n_r_after, bool); fm[untouched] = True
            rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=1.0)
            rr_all = np.concatenate([row_room_t0, nr[c0_t1].astype(np.int32)])

            sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'b3-{tier_key}-{rname}-s{s}')
            by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
            nm = q_group == 1
            for col, larr in extra_labels.items():
                ql, nl_ = larr[q_pos[nm]], larr[sc['top15'][nm]]
                v = ql >= 0
                if v.any(): by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)
            stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, untouched)
            _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
            in_sph = float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())
            sp_iso = spatial_isolation_metrics(rsp_a[n_r0:], rrad_a[n_r0:], rsp_a[untouched], rrad_a[untouched], book_room_mask=book_mask)

            res[f'{rname}_s{s}'] = {
                'rule': rname, 'seed': s, 'scores': by_g, 'stability': stab,
                'novel_in_new_rooms': round(float((rr_all[N0:] >= n_r0).mean()), 4),
                'novel_inside_t0_sphere': round(in_sph, 4),
                'spatial': sp_iso, 'rule_info': rinfo,
            }
            if s == 0:
                wdir = Path(f'/data2/hunt-lab/cluster/surgery-r2-b3-{tier_key}-{rname}')
                export_compact_world(wdir / 'world.json', f'B3 {tier_key} · Rule {rname}',
                                     f'Grey = MONET 19.3M · Cyan = new {tier_key} ({rname})',
                                     rsp_a, rrad_a, rmass_a, n_r0, set())
            ns = by_g['new_novel']
            log(f'B3 {tier_key} {rname} s{s}: nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]} '
                f'w3_med={sp_iso["t0_rooms_within_3rad_med"]} near_med={sp_iso["nearest_t0_dist_rad_med"]} '
                f'bk3={sp_iso.get("share_new_rooms_with_book_t0_in_3rad")} d95={stab["room_disp_p95_radii"]} in_sph={in_sph:.4f}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def main():
    R2_B3.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='r2_b3')
    t0 = time.monotonic()

    t1_res, r2_frozen = run_tier1_b3()
    row_room_t0 = np.load(T0_19M / 'row_room_t0.i32.npy')
    n_r0 = len(np.load(T0_19M / 'rooms_t0.npz')['rcen'])
    book_mask = identify_monet19m_book_rooms(row_room_t0, n_r0)
    log(f'Identified {int(book_mask.sum())}/{n_r0} MONET 19.3M rooms as book/illustration/print/art')

    bl = run_external_b3('t2b_bl', T2B, S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', ['subset'], r2_frozen, book_mask)
    r1 = run_external_b3('t3_rxrx1', T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', ['cell_type', 'sirna_id', 'well_type'], r2_frozen, None)
    r3 = run_external_b3('t3_rxrx3', T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', ['perturbation_type', 'well_type_label', 'treatment', 'gene'], r2_frozen, None)

    (R2_B3 / 'b3_summary.json').write_text(json.dumps({
        'wall_s': round(time.monotonic() - t0, 1), 'frozen_r2': r2_frozen,
        'book_rooms_count': int(book_mask.sum()),
        't1': t1_res, 't2b_bl': bl, 't3_rxrx1': r1, 't3_rxrx3': r3,
    }, indent=1))
    log(f'B3 ALL TIERS COMPLETE in {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
