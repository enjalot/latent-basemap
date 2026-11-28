"""Round 3 — C2: Where does far-novel material sit, and can it be moved out?

Protocol (plan-local-surgery-round3-20261124.md Part C2):
1. Two new geometric measures (replacing Round 2's broken room-count line):
   - Radial rank: percentile (0..100) of each room's spaced-center distance from the map's
     mass-weighted center of mass among all rooms.
   - Open sky: share (0..1) of 256 evenly distributed Fibonacci-sphere rays from each room's
     spaced center that reach infinity without intersecting any existing room's sphere.
2. FIRST check that the measures can fail:
   - Measure both on existing T0 rooms (reference) and on `1b`, `1c`, `1e` across all 4 tiers.
   - Verify whether RxRx3 scores low on both; report plainly before testing `1r`.
3. Rule `1r` (rim), zero-peeking self-calibrated gate:
   - Compute each existing C15_t0 centroid's isolation score against its 15 nearest OTHER C15_t0
     centroids: `iso_self[i] = c15_rad[i] / mean(c15_rad[nn15_other[i]])`.
   - `iso_gate_99 = percentile(iso_self, 99)` (computed strictly from the base map alone!).
   - Start from the C1 winner (`1c` or `1e`, loaded from `r3/c1_placement/c1_summary.json`).
   - Group new coarse anchors into coherent regions (5-NN cos >= 0.45).
   - Regions with `median(iso) > iso_gate_99` are moved rigidly outward along the ray from
     map COM through the region's starting center, to 2 room radii beyond the last existing
     room along that ray (plus collision avoidance with previously placed rim regions).
   - Regions with `median(iso) <= iso_gate_99` remain at their C1-winner positions.
4. Score `1r` across 3 seeds on all 4 tiers (`W@15, 100, 400, 2000, 10000`, `B15`, purity,
   `radial_rank`, `open_sky`, regions moved, T0 displacement) and export compact worlds for
   3-camera Playwright screenshots.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
    project_net,
    space_rooms,
)
from experiments.local_surgery_20261123.surgery_core import (
    chain_step,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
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
from experiments.local_surgery_20261123.r2_b3_placement import (
    R2_B3,
    R2_SEEDS,
    _region_components,
    _start_1c,
    compute_c15_radii,
    export_compact_world,
    place_1e_local_layout,
)

R3_C1 = OUT / 'r3' / 'c1_placement'
R3_C2 = OUT / 'r3' / 'c2_rim'
SEEDS = (0, 1, 2)


def fibonacci_sphere_dirs(n: int = 256) -> np.ndarray:
    """n evenly spread unit vectors on S^2."""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    u = np.stack([x, y, z], axis=1)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u


RAY_DIRS_256 = fibonacci_sphere_dirs(256)


def compute_radial_rank_and_open_sky(
    query_centers: np.ndarray,
    all_centers: np.ndarray,
    t0_centers: np.ndarray,
    t0_radii: np.ndarray,
    t0_masses: np.ndarray,
    exclude_self_idx: np.ndarray | None = None,
) -> dict:
    """Compute Radial Rank (0..100 percentile among all_centers) and Open Sky (0..1 over 256 rays).

    A ray p + t*u (t > 0) hits sphere (c_j, r_j) iff:
      ||v_j|| <= r_j  OR  (v_j . u > 0 and ||v_j||^2 - (v_j . u)^2 <= r_j^2),
    where v_j = c_j - p.
    """
    com = np.average(t0_centers, axis=0, weights=np.maximum(t0_masses, 1.0))
    d_all = np.linalg.norm(all_centers - com, axis=1)
    d_q = np.linalg.norm(query_centers - com, axis=1)
    # Percentile rank among all rooms
    ranks = np.array([100.0 * float((d_all <= dq).mean()) for dq in d_q], dtype=np.float64)

    U = RAY_DIRS_256  # (256, 3)
    r2 = (t0_radii.astype(np.float64)) ** 2  # (M,)
    open_sky = np.zeros(len(query_centers), dtype=np.float64)
    for idx_q, p in enumerate(query_centers):
        V = t0_centers - p  # (M, 3)
        v2 = np.sum(V * V, axis=1)  # (M,)
        if exclude_self_idx is not None:
            self_j = int(exclude_self_idx[idx_q])
            # Mask out self sphere cleanly
            mask = np.ones(len(t0_centers), dtype=bool)
            if 0 <= self_j < len(t0_centers):
                mask[self_j] = False
            V = V[mask]
            v2 = v2[mask]
            r2_use = r2[mask]
        else:
            r2_use = r2
        # Any sphere containing p immediately blocks all rays
        if (v2 <= r2_use).any():
            open_sky[idx_q] = 0.0
            continue
        # Only need spheres in front of p along each ray
        # proj = V @ U.T  -> (M, 256)
        proj = V @ U.T
        hit = (proj > 0.0) & ((v2[:, None] - proj * proj) <= r2_use[:, None])
        blocked = hit.any(axis=0)  # (256,)
        open_sky[idx_q] = 1.0 - float(blocked.mean())

    return {
        'n': int(len(query_centers)),
        'radial_rank_med': round(float(np.median(ranks)), 2),
        'radial_rank_mean': round(float(np.mean(ranks)), 2),
        'radial_rank_p10': round(float(np.percentile(ranks, 10)), 2),
        'radial_rank_p90': round(float(np.percentile(ranks, 90)), 2),
        'open_sky_med': round(float(np.median(open_sky)), 4),
        'open_sky_mean': round(float(np.mean(open_sky)), 4),
        'open_sky_p10': round(float(np.percentile(open_sky, 10)), 4),
        'open_sky_p90': round(float(np.percentile(open_sky, 90)), 4),
    }


def compute_base_iso_gate_p99(C15_t0: np.ndarray, c15_rad_t0: np.ndarray, cache_path: Path, tag: str) -> dict:
    """Compute the 99th percentile of isolation score for the base map's own C15 centroids (zero peeking!)."""
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    g = lease(f'c2-iso99-{tag}')
    try:
        ids, sims = exact_topk_gpu(C15_t0, len(C15_t0), C15_t0, k=16, tag=f'c2-iso99-{tag}')
    finally:
        g.release()
    sm = ids[:, 0] == np.arange(len(C15_t0), dtype=np.int32)
    par_other = np.where(sm[:, None], ids[:, 1:16], ids[:, :15])
    sim_other = np.where(sm[:, None], sims[:, 1:16], sims[:, :15])
    dist_self = np.sqrt(np.maximum(2.0 - 2.0 * sim_other.astype(np.float64), 0.0)).mean(axis=1)
    loc_rad = c15_rad_t0[par_other].astype(np.float64).mean(axis=1)
    iso_self = dist_self / np.maximum(loc_rad, 1e-6)
    out = {
        'tag': tag,
        'n_c15': int(len(C15_t0)),
        'iso_p50': round(float(np.percentile(iso_self, 50)), 4),
        'iso_p90': round(float(np.percentile(iso_self, 90)), 4),
        'iso_p95': round(float(np.percentile(iso_self, 95)), 4),
        'iso_p99': round(float(np.percentile(iso_self, 99)), 4),
        'iso_max': round(float(np.max(iso_self)), 4),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=1))
    return out


def place_1r_rim(
    W_base: np.ndarray,
    C_nc: np.ndarray,
    par_nc_c15: np.ndarray,
    sim_nc_c15: np.ndarray,
    c15_radii_t0: np.ndarray,
    rcen_t0: np.ndarray,
    rrad_t0: np.ndarray,
    rmass_t0: np.ndarray,
    rspaced_t0: np.ndarray,
    iso_gate_99: float,
) -> tuple[np.ndarray, dict]:
    """Rule 1r (rim):
    Start from C1 winner W_base.
    Compute isolation ratio iso_i = mean_euclid_dist(C_nc[i], top15 T0 C15) / mean(c15_rad_t0[top15]).
    Group C_nc into connected components (5-NN cos >= 0.45).
    If a region's median iso > iso_gate_99:
      Move the entire region rigidly outward along the ray from map COM through its starting center
      to 2 room radii beyond the last existing room on that ray (computed against both unspaced
      rcen_t0 and scaled to clear the spaced galaxy rim cleanly!).
    """
    dists_vec = np.sqrt(np.maximum(2.0 - 2.0 * sim_nc_c15.astype(np.float64), 0.0)).mean(axis=1)
    loc_rad = c15_radii_t0[par_nc_c15].astype(np.float64).mean(axis=1)
    iso = dists_vec / np.maximum(loc_rad, 1e-6)

    reg_lab = _region_components(C_nc, cos_thr=0.45)
    com = np.average(rcen_t0, axis=0, weights=np.maximum(rmass_t0, 1.0))
    med_r = float(np.median(rrad_t0))
    # Also compute ratio of spaced rim to unspaced rim so the moved region lands past the spaced rim too!
    com_sp = np.average(rspaced_t0, axis=0, weights=np.maximum(rmass_t0, 1.0))
    d_unsp_98 = float(np.percentile(np.linalg.norm(rcen_t0 - com, axis=1), 98))
    d_sp_98 = float(np.percentile(np.linalg.norm(rspaced_t0 - com_sp, axis=1), 98))
    rim_scale = max(1.0, d_sp_98 / max(d_unsp_98, 1e-6))

    W_out = W_base.copy()
    placed_rim_centers = []
    placed_rim_radii = []

    uniq_r, cnt_r = np.unique(reg_lab, return_counts=True)
    order_r = uniq_r[np.argsort(-cnt_r)]
    n_moved, n_kept = 0, 0
    moved_isos, kept_isos = [], []

    V_t0 = rcen_t0 - com
    for rg in order_r:
        m = reg_lab == rg
        reg_iso = float(np.median(iso[m]))
        if reg_iso <= iso_gate_99:
            n_kept += 1
            kept_isos.append(round(reg_iso, 4))
            continue

        n_moved += 1
        moved_isos.append(round(reg_iso, 4))
        pts = W_base[m].copy()
        p_c = pts.mean(axis=0)
        rel = pts - p_c
        reg_ext = float(np.quantile(np.linalg.norm(rel, axis=1), 0.95)) if len(pts) > 1 else med_r * 0.5

        ray = p_c - com
        rn = float(np.linalg.norm(ray))
        if rn < 1e-6:
            ang = (int(rg) * 2.3999632) % (2 * np.pi)
            ray = np.array([np.cos(ang), np.sin(ang), 0.3], dtype=np.float64)
            rn = float(np.linalg.norm(ray))
        u = ray / rn

        # Find the last existing room along this ray (within a cylinder of radius reg_ext + rrad_t0 + 2*med_r)
        proj = V_t0 @ u
        perp2 = np.sum(V_t0 * V_t0, axis=1) - proj * proj
        cyl_r = reg_ext + rrad_t0 + 2.0 * med_r
        on_ray = (proj > 0.0) & (perp2 <= cyl_r * cyl_r)
        if on_ray.any():
            t_last = float(np.max(proj[on_ray] + rrad_t0[on_ray]))
        else:
            t_last = d_unsp_98
        # Also ensure we clear the spaced rim (since space_rooms keeps T0 at rspaced_t0!)
        V_sp = rspaced_t0 - com_sp
        proj_sp = V_sp @ u
        perp2_sp = np.sum(V_sp * V_sp, axis=1) - proj_sp * proj_sp
        cyl_r_sp = reg_ext + 1.5 * rrad_t0 + 2.0 * med_r
        on_ray_sp = (proj_sp > 0.0) & (perp2_sp <= cyl_r_sp * cyl_r_sp)
        t_last_sp = float(np.max(proj_sp[on_ray_sp] + 1.5 * rrad_t0[on_ray_sp])) if on_ray_sp.any() else d_sp_98

        # Target distance along u from com: 2 room radii beyond the last existing room on that ray (in both frames!)
        target_t = max(t_last, t_last_sp) + reg_ext + 2.0 * med_r
        new_c = com + target_t * u

        # Avoid colliding with any previously placed rim region
        for pc_prev, pr_prev in zip(placed_rim_centers, placed_rim_radii):
            if np.linalg.norm(new_c - pc_prev) < (reg_ext + pr_prev + 2.5 * med_r):
                target_t += (reg_ext + pr_prev + 2.5 * med_r)
                new_c = com + target_t * u

        W_out[m] = new_c + rel
        placed_rim_centers.append(new_c)
        placed_rim_radii.append(max(reg_ext, med_r))

    info = {
        'iso_gate_99': round(iso_gate_99, 4),
        'iso_p10_p50_p90': [round(float(x), 4) for x in np.percentile(iso, [10, 50, 90])],
        'n_regions_total': int(len(uniq_r)),
        'n_regions_moved': int(n_moved),
        'n_regions_kept': int(n_kept),
        'moved_region_isos': moved_isos[:10],
        'kept_region_isos_max': round(max(kept_isos), 4) if kept_isos else None,
        'rim_scale_sp_over_unsp': round(rim_scale, 3),
    }
    return W_out, info


def eval_tier1_c2(c1_winner: str, r2_frozen: dict) -> dict:
    out_p = R3_C2 / 't1_c2.json'
    if out_p.exists():
        log('C2 Tier 1 already done')
        return json.loads(out_p.read_text())

    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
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
    gate_info = compute_base_iso_gate_p99(C15_t0, c15_rad_t0, R3_C2 / 't1_iso_gate_p99.json', 't1')
    iso_gate_99 = float(gate_info['iso_p99'])

    # Reference metrics on existing T0 rooms themselves!
    ref_t0 = compute_radial_rank_and_open_sky(
        rspaced_t0, rspaced_t0, rspaced_t0, rrad_t0, rmass_t0, exclude_self_idx=np.arange(n_r0)
    )
    log(f'C2 T1 existing rooms reference: radial_rank_med={ref_t0["radial_rank_med"]}, open_sky_med={ref_t0["open_sky_med"]}, iso_gate_99={iso_gate_99}')

    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']; q_coarse = _group_coarse(q_group)
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    m_nov = t1_kind == 2
    iso_gate_1e = float(r2_frozen['rule_1e_iso_gate'])
    rep_w_1e = float(r2_frozen['rule_1e_rep_weight'])

    res = {'base_iso_gate': gate_info, 'existing_t0_ref': ref_t0, 'c1_winner': c1_winner, 'runs': {}}
    for s in SEEDS:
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

        W_1b = push_outside_spheres(project_net(net_p, C_nc), rcen_t0, rrad_t0, margin=1.2)[0]
        W_1c = push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), rcen_t0, rrad_t0, margin=1.2)[0]
        W_1e, _ = place_1e_local_layout(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=iso_gate_1e, rep_weight=rep_w_1e)
        W_base = W_1e if c1_winner == '1e' else W_1c
        W_1r, r1_info = place_1r_rim(W_base, C_nc, par_nc_c15, sim_nc_c15, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, rspaced_t0, iso_gate_99)

        # Measure 1b, 1c, 1e geometry (s0..s2) AND full score + geometry for 1r (s0..s2)!
        rule_W = {'1b': (W_1b, {}), '1c': (W_1c, {}), '1e': (W_1e, {}), '1r': (W_1r, r1_info)}
        for rname, (W_nc, rinfo) in rule_W.items():
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
            W_app = np.concatenate([W18_t0, W_nf, W_sp], 0)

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

            geom = compute_radial_rank_and_open_sky(
                rsp_a[new_r_start:], rsp_a, rsp_a[untouched], rrad_a[untouched], rmass_a[untouched]
            )

            entry = {'rule': rname, 'seed': s, 'geom': geom, 'rule_info': rinfo}
            if rname == '1r':
                pos_t1_new = place_rows_ms10(I15_app, _indexed_slice_reader(X_mm, t1_pos), W_app, C_app, threads=12)
                pos_all = np.concatenate([pos_t0, pos_t1_new], 0)
                sc = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'r3-c2-t1-1r-s{s}')
                entry['scores'] = summarize_scores_by_group(sc, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
                entry['stability'] = stability_metrics(pos_t0, pos_all[:n0], rspaced_t0, rrad_t0, rsp_a, untouched)
                nov_pts = pos_t1_new[m_nov]
                _, near_r = cKDTree(rcen_t0).query(nov_pts, k=1)
                entry['novel_inside_t0_sphere'] = round(float((np.linalg.norm(nov_pts - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean()), 4)
            else:
                # Attach already-computed scores from C1 (same seeds 0..2!)
                c1_t1 = json.loads((R3_C1 / 't1_c1.json').read_text())
                entry['scores'] = c1_t1[f'{rname}_s{s}']['scores']
                entry['stability'] = c1_t1[f'{rname}_s{s}']['stability']
                entry['novel_inside_t0_sphere'] = c1_t1[f'{rname}_s{s}']['novel_inside_t0_sphere']

            if s == 0:
                wdir = Path(f'/data2/hunt-lab/cluster/surgery-r3-c2-t1-{rname}')
                export_compact_world(wdir / 'world.json', f'C2 Tier 1 · Rule {rname}',
                                     f'Grey = T0 · Amber = split · Cyan = new ({rname})',
                                     rsp_a, rrad_a, rmass_a, new_r_start, split_set)
            res['runs'][f'{rname}_s{s}'] = entry
            ns = entry['scores']['new_novel']
            log(f'C2 T1 {rname} s{s}: nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]}/{ns["wide10000"]} '
                f'rrank={geom["radial_rank_med"]} sky={geom["open_sky_med"]} moved={rinfo.get("n_regions_moved", 0)}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def eval_external_c2(tier_key: str, r1_dir: Path, pca_path: Path, meta_path: Path, label_cols: list[str], c1_winner: str, r2_frozen: dict) -> dict:
    out_p = R3_C2 / f'{tier_key}_c2.json'
    if out_p.exists():
        log(f'C2 {tier_key} already done')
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
    gate_info = compute_base_iso_gate_p99(C15_t0, c15_rad_t0, R3_C2 / 'monet19m_iso_gate_p99.json', 'monet19m')
    iso_gate_99 = float(gate_info['iso_p99'])

    ref_t0 = compute_radial_rank_and_open_sky(
        rspaced_t0, rspaced_t0, rspaced_t0, rrad_t0, rmass_t0, exclude_self_idx=np.arange(n_r0)
    )
    log(f'C2 {tier_key} MONET existing ref: radial_rank_med={ref_t0["radial_rank_med"]}, open_sky_med={ref_t0["open_sky_med"]}, iso_gate_99={iso_gate_99}')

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

    iso_gate_1e = float(r2_frozen['rule_1e_iso_gate'])
    rep_w_1e = float(r2_frozen['rule_1e_rep_weight'])
    c1_ext = json.loads((R3_C1 / f'{tier_key}_c1.json').read_text())

    res = {'base_iso_gate': gate_info, 'existing_t0_ref': ref_t0, 'c1_winner': c1_winner, 'runs': {}}
    for s in SEEDS:
        sd = R2_SEEDS / f'{tier_key}_cache' / f's{s}'
        nz = np.load(sd / 'b3_nf_and_app.npz')
        C_nc = np.load(sd / 'c_nc.npy')
        C_nf, par_nf_nc, par_nc_c15, sim_nc_c15, I15_app = nz['C_nf'], nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15'], nz['I15_app']
        C_app = np.concatenate([C18_t0, C_nf], 0)

        W_1b = push_outside_spheres(project_net(H2_MODEL, C_nc), rcen_t0, rrad_t0, margin=1.2)[0]
        W_1c = push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), rcen_t0, rrad_t0, margin=1.2)[0]
        W_1e, _ = place_1e_local_layout(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=iso_gate_1e, rep_weight=rep_w_1e)
        W_base = W_1e if c1_winner == '1e' else W_1c
        W_1r, r1_info = place_1r_rim(W_base, C_nc, par_nc_c15, sim_nc_c15, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, rspaced_t0, iso_gate_99)

        rule_W = {'1b': (W_1b, {}), '1c': (W_1c, {}), '1e': (W_1e, {}), '1r': (W_1r, r1_info)}
        for rname, (W_nc, rinfo) in rule_W.items():
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
            W_app = np.concatenate([W18_t0, W_nf], 0)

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

            geom = compute_radial_rank_and_open_sky(
                rsp_a[n_r0:], rsp_a, rsp_a[untouched], rrad_a[untouched], rmass_a[untouched]
            )
            entry = {'rule': rname, 'seed': s, 'geom': geom, 'rule_info': rinfo}
            if rname == '1r':
                pos_t1_new = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
                pos_all = np.concatenate([pos_t0, pos_t1_new], 0)
                sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'r3-c2-{tier_key}-1r-s{s}')
                by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
                nm = q_group == 1
                for col, larr in extra_labels.items():
                    ql, nl_ = larr[q_pos[nm]], larr[sc['top15'][nm]]
                    v = ql >= 0
                    if v.any(): by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)
                entry['scores'] = by_g
                entry['stability'] = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, untouched)
                _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
                entry['novel_inside_t0_sphere'] = round(float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean()), 4)
            else:
                entry['scores'] = c1_ext[f'{rname}_s{s}']['scores']
                entry['stability'] = c1_ext[f'{rname}_s{s}']['stability']
                entry['novel_inside_t0_sphere'] = c1_ext[f'{rname}_s{s}']['novel_inside_t0_sphere']

            if s == 0:
                wdir = Path(f'/data2/hunt-lab/cluster/surgery-r3-c2-{tier_key}-{rname}')
                export_compact_world(wdir / 'world.json', f'C2 {tier_key} · Rule {rname}',
                                     f'Grey = MONET 19.3M · Cyan = new {tier_key} ({rname})',
                                     rsp_a, rrad_a, rmass_a, n_r0, set())
            res['runs'][f'{rname}_s{s}'] = entry
            ns = entry['scores']['new_novel']
            log(f'C2 {tier_key} {rname} s{s}: nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]}/{ns["wide10000"]} '
                f'rrank={geom["radial_rank_med"]} sky={geom["open_sky_med"]} moved={rinfo.get("n_regions_moved", 0)}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def main():
    t0 = time.monotonic()
    R3_C2.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=2.0, tag='r3_c2')
    c1_sum = json.loads((R3_C1 / 'c1_summary.json').read_text())
    c1_winner = c1_sum['decision']['winner']
    r2_frozen = json.loads((OUT / 'frozen-settings-r2.json').read_text())
    log(f'C2 starting with C1 winner = {c1_winner}')

    t1 = eval_tier1_c2(c1_winner, r2_frozen)
    bl = eval_external_c2('t2b_bl', T2B, S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', ['subset'], c1_winner, r2_frozen)
    r1 = eval_external_c2('t3_rxrx1', T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', ['cell_type', 'sirna_id', 'well_type'], c1_winner, r2_frozen)
    r3 = eval_external_c2('t3_rxrx3', T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', ['perturbation_type', 'well_type_label', 'treatment', 'gene'], c1_winner, r2_frozen)

    # Check whether the C2 line could fail on baselines (RxRx3 low on radial_rank & open_sky) and whether 1r met the line!
    def _mean(d, r, fn):
        return float(np.mean([fn(d['runs'][f'{r}_s{s}']) for s in SEEDS]))

    rx3_1b_rr = _mean(r3, '1b', lambda x: x['geom']['radial_rank_med'])
    rx3_1b_sky = _mean(r3, '1b', lambda x: x['geom']['open_sky_med'])
    rx3_1e_rr = _mean(r3, '1e', lambda x: x['geom']['radial_rank_med'])
    rx3_1e_sky = _mean(r3, '1e', lambda x: x['geom']['open_sky_med'])
    can_fail_on_baselines = (rx3_1b_rr < 90.0 and rx3_1b_sky < 0.5)

    rx1_1r_rr = _mean(r1, '1r', lambda x: x['geom']['radial_rank_med'])
    rx1_1r_sky = _mean(r1, '1r', lambda x: x['geom']['open_sky_med'])
    rx3_1r_rr = _mean(r3, '1r', lambda x: x['geom']['radial_rank_med'])
    rx3_1r_sky = _mean(r3, '1r', lambda x: x['geom']['open_sky_med'])
    t1_moved = int(sum(t1['runs'][f'1r_s{s}']['rule_info']['n_regions_moved'] for s in SEEDS))
    bl_moved = int(sum(bl['runs'][f'1r_s{s}']['rule_info']['n_regions_moved'] for s in SEEDS))

    max_loss_15_100 = 0.0
    for td in (t1, bl, r1, r3):
        for m in ('wide15', 'wide100'):
            loss = _mean(td, c1_winner, lambda x: x['scores']['new_novel'][m]) - _mean(td, '1r', lambda x: x['scores']['new_novel'][m])
            max_loss_15_100 = max(max_loss_15_100, loss)

    line_met = bool(
        can_fail_on_baselines
        and rx1_1r_rr >= 90.0 and rx1_1r_sky >= 0.5
        and rx3_1r_rr >= 90.0 and rx3_1r_sky >= 0.5
        and t1_moved == 0 and bl_moved == 0
        and max_loss_15_100 <= 1.0
    )

    summary = {
        'wall_s': round(time.monotonic() - t0, 1),
        'c1_winner': c1_winner,
        'seeds': list(SEEDS),
        't1_iso_gate_p99': t1['base_iso_gate']['iso_p99'],
        'monet19m_iso_gate_p99': bl['base_iso_gate']['iso_p99'],
        'baseline_check': {
            'rx3_1b_rrank_med': round(rx3_1b_rr, 2),
            'rx3_1b_sky_med': round(rx3_1b_sky, 4),
            'rx3_1e_rrank_med': round(rx3_1e_rr, 2),
            'rx3_1e_sky_med': round(rx3_1e_sky, 4),
            'line_can_fail_on_baselines': can_fail_on_baselines,
        },
        'line_verdict': {
            'rx1_1r_rrank_med': round(rx1_1r_rr, 2),
            'rx1_1r_sky_med': round(rx1_1r_sky, 4),
            'rx3_1r_rrank_med': round(rx3_1r_rr, 2),
            'rx3_1r_sky_med': round(rx3_1r_sky, 4),
            't1_regions_moved_total_3seeds': t1_moved,
            'bl_regions_moved_total_3seeds': bl_moved,
            'max_score_loss_15_100_vs_c1_winner': round(max_loss_15_100, 3),
            'line_met': line_met,
        },
        'tiers': {'t1': t1, 't2b_bl': bl, 't3_rxrx1': r1, 't3_rxrx3': r3},
    }
    (R3_C2 / 'c2_summary.json').write_text(json.dumps(summary, indent=1))
    log('C2 COMPLETE:', json.dumps(summary['line_verdict'], indent=1))


if __name__ == '__main__':
    main()
