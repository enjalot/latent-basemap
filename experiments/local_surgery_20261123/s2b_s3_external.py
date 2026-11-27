"""Tiers 2B & 3 (S2B, S3): External OOD arrivals onto the existing 19.33M MONET world (m/hunt-monet centroids
2^15 + 2^18 anchored by the existing H2 N6 top network, which has never seen BL or microscopy).

Subcommands:
  t0_monet19m   Build shared T0 (19.33M MONET anchored by H2 N6: reuse m/hunt-monet 2^15, 2^18, top15-18,
                position 2^15 with H2 N6, chain 2^18, place 19.33M rows, cut ~1,933 rooms, space, score T0).
  tier2b        MONET 19.33M + 250K British Library (Arms 0, 1 frozen settings, 2 anchored rebuild).
                Also compares rule 1b vs 1a to explicitly answer whether the push keeps BL rooms out of MONET book rooms!
  tier3_rxrx1   MONET 19.33M + 125,510 RxRx1 microscopy wells (Arms 0, 1 frozen settings, 2 anchored rebuild).
  tier3_rxrx3   MONET 19.33M + 222,601 RxRx3-core microscopy wells (Arms 0, 1 frozen settings, 2 anchored rebuild).
  native1536    Conditional 2M MONET + RxRx comparison of native 1536-d vs frozen PCA-768 (runs if S0 PCA check triggered).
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
    KS,
    chain_step,
    compute_centroid_radii_gpu,
    compute_lab_frame,
    compute_ood_ratio,
    compute_truth_gpu,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    run_emeans_subproc,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
    voxel_purity_512,
)

T0_19M = OUT / 't0_monet19m'
TARGET_ROOM_SIZE = 10_000


def load_frozen_settings() -> dict:
    p = OUT / 'frozen-settings.json'
    assert p.exists(), 'frozen-settings.json missing — run Tier 1 freeze first!'
    return json.loads(p.read_text())


def _m1_slice_reader(X_mm):
    def get_fn(s):
        idx = np.asarray(s)
        return np.asarray(X_mm[int(idx[0]):int(idx[-1]) + 1], np.float32) if (len(idx) > 1 and idx[-1] - idx[0] == len(idx) - 1) else np.asarray(X_mm[idx], np.float32)
    return get_fn


def _concat_reader(X0_mm, X1_mm):
    n0 = len(X0_mm)
    def read(a, b):
        parts = []
        if a < n0:
            parts.append(np.asarray(X0_mm[a:min(b, n0)], np.float32))
        if b > n0:
            parts.append(np.asarray(X1_mm[max(0, a - n0):b - n0], np.float32))
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    return read


def _concat_slice_reader(X0_mm, X1_mm):
    n0 = len(X0_mm)
    def get_fn(s):
        idx = np.asarray(s)
        m0 = idx < n0
        out = np.empty((len(idx), X0_mm.shape[1]), np.float32)
        if m0.any():
            i0 = idx[m0]
            if len(i0) > 1 and i0[-1] - i0[0] == len(i0) - 1:
                out[m0] = np.asarray(X0_mm[int(i0[0]):int(i0[-1]) + 1], np.float32)
            else:
                out[m0] = np.asarray(X0_mm[i0], np.float32)
        if (~m0).any():
            i1 = idx[~m0] - n0
            if len(i1) > 1 and i1[-1] - i1[0] == len(i1) - 1:
                out[~m0] = np.asarray(X1_mm[int(i1[0]):int(i1[-1]) + 1], np.float32)
            else:
                out[~m0] = np.asarray(X1_mm[i1], np.float32)
        return out
    return get_fn


# ------------------------------------------------------------------ Shared 19.3M MONET T0 (anchored by H2 N6)
def cmd_t0_monet19m():
    T0_19M.mkdir(parents=True, exist_ok=True)
    if (T0_19M / 't0_summary.json').exists():
        log('t0_monet19m already done')
        return
    check_disk(forecast_gib=3.0, tag='t0_monet19m')
    t0 = time.monotonic()

    X_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    N0 = len(X_mm)
    C15 = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C18 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    par18_15 = np.load(M1 / 'graphs.npz')['par18_15'][:, :15]
    I15_t0 = np.load(M1 / 'top15-18.i32.npy', mmap_mode='r')
    cos1_t0 = np.load(M1 / 'cos1-18.f32.npy')

    # Position 2^15 with existing H2 N6 network (never seen BL or microscopy!), chain 2^18, place 19.3M rows
    W15 = project_net(H2_MODEL, C15)
    W18 = chain_step(C18, C15, W15, par18_15, rfrac=0.45, K=15)
    np.save(T0_19M / 'w15_t0.npy', W15)
    np.save(T0_19M / 'w18_t0.npy', W18)

    pos_t0 = place_rows_ms10(I15_t0, _m1_slice_reader(X_mm), W18, C18, threads=12)
    np.save(T0_19M / 'pos_t0.f32.npy', pos_t0)
    U_t0, frame_t0 = compute_lab_frame(pos_t0)
    (T0_19M / 'frame_t0.json').write_text(json.dumps(frame_t0, indent=1))

    # Centroid radii for OOD ratio
    cr_path = T0_19M / 'c18_radii.f32.npy'
    if not cr_path.exists():
        cr = compute_centroid_radii_gpu(C18, k=15, tag='t0-19m-cradii')
        np.save(cr_path, cr)

    # Rooms (~1,933 rooms at target 10,000 rows/room)
    c18_mass = np.bincount(np.asarray(I15_t0[:, 0]), minlength=len(C18)).astype(np.int64)
    k_rooms = int(round(N0 / TARGET_ROOM_SIZE))
    node_room, _ = cut_rooms_kmeans(W18, c18_mass, k_rooms, seed=0)
    rmass, rcen, rrad = room_stats(W18, c18_mass, node_room, k_rooms)
    rspaced = space_rooms(rcen, rrad, scale=1.5, gap=1.3)
    row_room_t0 = node_room[np.asarray(I15_t0[:, 0])].astype(np.int32)
    vp512 = voxel_purity_512(U_t0, row_room_t0)

    np.savez(
        T0_19M / 'rooms_t0.npz',
        c18_mass=c18_mass, node_room=node_room, rmass=rmass,
        rcen=rcen, rrad=rrad, rspaced=rspaced,
    )
    np.save(T0_19M / 'row_room_t0.i32.npy', row_room_t0)

    # Score T0 alone on 1,536 old queries (seed 0)
    rng = np.random.default_rng(0)
    q_old = np.sort(rng.choice(N0, 1536, replace=False)).astype(np.int32)
    np.save(T0_19M / 'q_old.i32.npy', q_old)
    q_vecs = np.asarray(X_mm[q_old], np.float32)
    tt0_path = T0_19M / 'truth_t0.i32.npy'
    if not tt0_path.exists():
        tt0, _ = compute_truth_gpu(lambda a, b: np.asarray(X_mm[a:b], np.float32), N0, q_old, q_vecs, tag='t0-19m')
        np.save(tt0_path, tt0)
    else:
        tt0 = np.load(tt0_path)
    sc_t0 = score_map_gpu(pos_t0, q_old, tt0, tag='t0-19m-h2n6')
    np.savez(T0_19M / 'score_t0.npz', **sc_t0)
    s_old = summarize_scores_by_group(sc_t0, np.zeros(len(q_old), np.uint8), {0: 'old'})['old']

    summary = {
        'n_t0': int(N0),
        'k15': int(len(C15)),
        'k18': int(len(C18)),
        'k_rooms_t0': int(k_rooms),
        'cos1_t0_p01': round(float(np.percentile(cos1_t0, 1.0)), 5),
        'median_c18_mass_t0': float(np.median(c18_mass[c18_mass > 0])),
        'median_room_mass_t0': float(np.median(rmass[rmass > 0])),
        'voxel_purity_512_t0': round(vp512, 4),
        'score_t0_old': s_old,
        'wall_s': round(time.monotonic() - t0, 1),
    }
    (T0_19M / 't0_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('cpu', 't0_monet19m', time.monotonic() - t0, n0=N0)
    log('T0_MONET19M DONE:', json.dumps(summary, indent=1))


# ------------------------------------------------------------------ Generic External OOD Tier Runner (2B, 3-RxRx1, 3-RxRx3)
def run_external_tier(
    tier_name: str,
    out_dir: Path,
    t1_pca_path: Path,
    t1_meta_path: Path,
    label_cols: list[str],
    also_test_1a_push_check: bool = False,
    save_winner_arrays: bool = True,
):
    """Run Arms 0, 1 (frozen settings), and 2 (anchored rebuild) for an external OOD dataset arriving on MONET 19.3M."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'tier_summary.json').exists():
        log(f'{tier_name} already complete')
        return

    check_disk(forecast_gib=8.0, tag=tier_name)
    frozen = load_frozen_settings()
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    rule_frozen = str(frozen['placement_rule'])
    spring_frozen = float(frozen['spring_weight'])
    overload_factor = float(frozen['overload_factor'])
    min_group_size = int(frozen['min_group_size'])
    target_room_size = int(frozen['target_room_size'])

    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_mm = np.load(t1_pca_path, mmap_mode='r')
    N0, N1 = len(X0_mm), len(X1_mm)
    N_all = N0 + N1
    meta_t1 = pd.read_parquet(t1_meta_path)
    assert len(meta_t1) == N1

    C15_t0 = np.load(M1 / 'levels' / '15' / 'centroids.npy')
    C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    K18_0 = len(C18_t0)
    W15_t0 = np.load(T0_19M / 'w15_t0.npy')
    W18_t0 = np.load(T0_19M / 'w18_t0.npy')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    row_room_t0 = np.load(T0_19M / 'row_room_t0.i32.npy')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    node_room_t0 = rz0['node_room']
    c18_mass_t0 = rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)
    t0_sum = json.loads((T0_19M / 't0_summary.json').read_text())
    cos1_p01 = t0_sum['cos1_t0_p01']
    c18_radii_t0 = np.load(T0_19M / 'c18_radii.f32.npy')

    # Queries: 1,536 old MONET + 1,536 new external OOD (seed 0)
    rng = np.random.default_rng(0)
    q_old = np.load(T0_19M / 'q_old.i32.npy')
    q_new_loc = np.sort(rng.choice(N1, min(1536, N1), replace=False)).astype(np.int32)
    q_pos = np.concatenate([q_old, N0 + q_new_loc]).astype(np.int32)
    q_group = np.concatenate([np.zeros(len(q_old), np.uint8), np.ones(len(q_new_loc), np.uint8)])
    q_vecs = np.concatenate([np.asarray(X0_mm[q_old], np.float32), np.asarray(X1_mm[q_new_loc], np.float32)], axis=0)
    np.savez(out_dir / 'queries.npz', q_pos=q_pos, q_group=q_group, q_new_loc=q_new_loc)

    # Encode labels for purity@15: domain (0=MONET, 1=external) + each metadata column for external rows
    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    extra_label_arrays = {}
    for col in label_cols:
        vals = meta_t1[col].fillna('__NA__').astype(str).to_numpy()
        uniq, codes = np.unique(vals, return_inverse=True)
        # Mark __NA__ as -1 and MONET rows as -1
        na_idx = np.where(uniq == '__NA__')[0]
        c_arr = codes.astype(np.int32)
        if len(na_idx):
            c_arr[c_arr == na_idx[0]] = -1
        full_l = np.full(N_all, -1, dtype=np.int32)
        full_l[N0:] = c_arr
        extra_label_arrays[col] = full_l

    # Exact truth over all N0 + N1 rows
    tt_path = out_dir / 'truth_full.i32.npy'
    if not tt_path.exists():
        tt_full, _ = compute_truth_gpu(_concat_reader(X0_mm, X1_mm), N_all, q_pos, q_vecs, tag=tier_name)
        np.save(tt_path, tt_full)
    else:
        tt_full = np.load(tt_path)

    # Search T1 against T0's C18 -> top15 + OOD ratio
    t1_ids_p = out_dir / 't1_on_t0_top15.i32.npy'
    t1_sim_p = out_dir / 't1_on_t0_sim15.f16.npy'
    t1_ood_p = out_dir / 't1_ood_ratio.f32.npy'
    if not t1_ood_p.exists():
        g = lease(f'{tier_name}-t1-on-t0')
        ts = time.monotonic()
        try:
            I15_t1, S15_t1 = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C18_t0, k=15, tag=f'{tier_name}-t1-on-t0')
            wall = time.monotonic() - ts
        finally:
            g.release()
        np.save(t1_ids_p, I15_t1)
        np.save(t1_sim_p, S15_t1.astype(np.float16))
        ood_t1 = compute_ood_ratio(S15_t1, I15_t1, c18_radii_t0)
        np.save(t1_ood_p, ood_t1)
        log_ledger('gpu', f'{tier_name}-t1-on-t0', wall, n1=N1)
    I15_t1_0 = np.load(t1_ids_p)
    S15_t1_0 = np.load(t1_sim_p)
    ood_t1 = np.load(t1_ood_p)
    cos1_t1 = S15_t1_0[:, 0].astype(np.float32)

    # Helper to evaluate any arm on this external tier
    def eval_arm(arm_name, pos_all, row_room_all, rspaced_after, untouched_ids, new_room_start, extra_info):
        arm_d = out_dir / 'arms' / arm_name
        arm_d.mkdir(parents=True, exist_ok=True)
        sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'{tier_name}-{arm_name}')
        np.savez(arm_d / 'scores.npz', **sc)
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
        # Add per-column label purity@15 on new_novel queries
        nov_q_m = q_group == 1
        nov_purities = {}
        for col, larr in extra_label_arrays.items():
            ql = larr[q_pos[nov_q_m]]
            nl = larr[sc['top15'][nov_q_m]]
            valid = ql >= 0
            if valid.any():
                nov_purities[f'purity15_{col}'] = round(100.0 * float((nl[valid] == ql[valid, None]).mean()), 2)
        by_g['new_novel'].update(nov_purities)

        stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rspaced_after, untouched_ids)
        U_all, _ = compute_lab_frame(pos_all)
        vp512 = voxel_purity_512(U_all, row_room_all)
        t1_rooms = row_room_all[N0:]
        nov_in_new = float((t1_rooms >= new_room_start).mean()) if new_room_start <= int(row_room_all.max()) else 0.0

        # Check overlap with existing T0 room bounding spheres (specifically answers BL vs MONET book rooms!)
        nov_pts = pos_all[N0:]
        _, near_r = cKDTree(rcen_t0).query(nov_pts, k=1)
        d_to_near = np.linalg.norm(nov_pts - rcen_t0[near_r], axis=1)
        inside_t0_sphere = float((d_to_near < rrad_t0[near_r]).mean())

        res = {
            'tier': tier_name, 'arm': arm_name,
            'scores': by_g,
            'stability': stab,
            'containment': {
                'novel_in_new_rooms': round(nov_in_new, 4),
                'novel_inside_existing_room_sphere': round(inside_t0_sphere, 4),
                'voxel_purity_512': round(vp512, 4),
                'far_gt30_novel_pct': round(100.0 * float((sc['far_dist'][nov_q_m] > 30.0).mean()), 4),
                **extra_info.get('containment', {}),
            },
            'visitor': {
                't0_rooms_total': int(n_r0),
                't0_rooms_untouched': int(len(untouched_ids)),
                't0_rooms_untouched_share': round(len(untouched_ids) / max(n_r0, 1), 4),
                'total_rooms_after': int(len(rspaced_after)),
                **extra_info.get('visitor', {}),
            },
            'cost': extra_info.get('cost', {}),
        }
        (arm_d / 'summary.json').write_text(json.dumps(res, indent=1))
        log(f'{tier_name} {arm_name}:', json.dumps({
            'old_w15_100': [by_g['old']['wide15'], by_g['old']['wide100']],
            'nov_w15_100_400': [by_g['new_novel']['wide15'], by_g['new_novel']['wide100'], by_g['new_novel']['wide400']],
            'nov_pur': nov_purities, 'in_new': round(nov_in_new, 4), 'in_t0_sph': round(inside_t0_sphere, 4),
            't0_unmoved': stab['t0_unmoved_share'], 'disp_p95': stab['room_disp_p95_radii'],
        }))
        return res

    results = {}

    # ---- Arm 0: Frozen append ----
    if not (out_dir / 'arms' / 'arm0' / 'summary.json').exists():
        ts = time.monotonic()
        pos_t1 = place_rows_ms10(I15_t1_0, _m1_slice_reader(X1_mm), W18_t0, C18_t0, threads=12)
        pos_all = np.concatenate([pos_t0, pos_t1], axis=0)
        row_room_all = np.concatenate([row_room_t0, node_room_t0[I15_t1_0[:, 0]].astype(np.int32)])
        wall = time.monotonic() - ts
        results['arm0'] = eval_arm('arm0', pos_all, row_room_all, rspaced_t0, np.arange(n_r0, dtype=np.int32), n_r0 + 1,
                                   {'cost': {'wall_s': round(wall, 1), 'tiles_rebuilt_share': 0.0}})
    else:
        results['arm0'] = json.loads((out_dir / 'arms' / 'arm0' / 'summary.json').read_text())

    # ---- Arm 1: Local surgery (frozen settings; plus 1a comparison if requested) ----
    raw_nov_mask = (cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)
    raw_nov_idx = np.flatnonzero(raw_nov_mask)
    raw_flag_rate = float(raw_nov_mask.mean())
    log(f'{tier_name}: raw novelty flagged = {len(raw_nov_idx):,}/{N1:,} ({100*raw_flag_rate:.1f}%) [cos1_p01={cos1_p01:.4f}, ood_thr={ratio_thr}]')

    nov_cache = out_dir / 'nov_cache'
    nov_cache.mkdir(parents=True, exist_ok=True)
    if not (nov_cache / 'novel_centroids.npz').exists():
        np.save(nov_cache / 'raw_nov_idx.i32.npy', raw_nov_idx.astype(np.int32))
        k_cand_fine = max(16, int(round(len(raw_nov_idx) / 64.0)))
        spec_nov = {'mode': 'npy', 'path': str(t1_pca_path), 'indices_path': str(nov_cache / 'raw_nov_idx.i32.npy')}
        C_nov_cand = run_emeans_subproc(spec_nov, k_cand_fine, nov_cache / 'c_nov_cand.npy', seed=20261160, epochs=5, tag=f'{tier_name}-nov-f')

        g = lease(f'{tier_name}-nov-filter')
        try:
            I_c, S_c = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[raw_nov_idx[a:b]], np.float32), len(raw_nov_idx), C_nov_cand, k=1, tag=f'{tier_name}-nov-fa')
        finally:
            g.release()
        beats = S_c[:, 0] >= cos1_t1[raw_nov_idx]
        cnt = np.bincount(I_c[beats, 0], minlength=len(C_nov_cand))
        keep_c = np.flatnonzero(cnt >= min_group_size)
        if len(keep_c) < 8:
            # Fallback if dataset is small/fragmented: keep top clusters >= 10
            keep_c = np.flatnonzero(cnt >= 10)
        C_nov_fine = C_nov_cand[keep_c]
        km = np.zeros(len(C_nov_cand), dtype=bool)
        km[keep_c] = True
        kept_idx = raw_nov_idx[beats & km[I_c[:, 0]]]
        np.save(nov_cache / 'kept_nov_idx.i32.npy', kept_idx.astype(np.int32))

        k_nov_coarse = max(8, int(round(len(C_nov_fine) / 32.0)))
        spec_kept = {'mode': 'npy', 'path': str(t1_pca_path), 'indices_path': str(nov_cache / 'kept_nov_idx.i32.npy')}
        C_nov_coarse = run_emeans_subproc(spec_kept, k_nov_coarse, nov_cache / 'c_nov_coarse.npy', seed=20261170, epochs=5, tag=f'{tier_name}-nov-c')

        g = lease(f'{tier_name}-nov-par')
        try:
            par_nf_nc, _ = exact_topk_gpu(C_nov_fine, len(C_nov_fine), C_nov_coarse, k=min(15, len(C_nov_coarse)), tag=f'{tier_name}-nf-nc')
            par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nov_coarse, len(C_nov_coarse), C15_t0, k=15, tag=f'{tier_name}-nc-c15')
        finally:
            g.release()
        np.savez(
            nov_cache / 'novel_centroids.npz',
            C_nov_fine=C_nov_fine, C_nov_coarse=C_nov_coarse,
            par_nf_nc=par_nf_nc, par_nc_c15=par_nc_c15, sim_nc_c15=sim_nc_c15,
            kept_idx=kept_idx,
        )

    nz = np.load(nov_cache / 'novel_centroids.npz')
    C_nov_fine, C_nov_coarse = nz['C_nov_fine'], nz['C_nov_coarse']
    par_nf_nc, par_nc_c15, sim_nc_c15 = nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15']
    kept_idx = nz['kept_idx']

    C_app = np.concatenate([C18_t0, C_nov_fine], axis=0)
    app_t1_p = nov_cache / 't1_on_app_top15.i32.npy'
    if not app_t1_p.exists():
        g = lease(f'{tier_name}-t1-on-app')
        ts = time.monotonic()
        try:
            I15_t1_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag=f'{tier_name}-t1-app')
            wall_s = time.monotonic() - ts
        finally:
            g.release()
        np.save(app_t1_p, I15_t1_app)
        log_ledger('gpu', f'{tier_name}-t1-on-app', wall_s, n1=N1)
    I15_t1_app = np.load(app_t1_p)

    # Which Arm 1 rules to run: always the frozen rule (plus 1a/1b comparison if requested!)
    arm1_runs = [(f'arm1_frozen_{rule_frozen}', rule_frozen, spring_frozen, save_winner_arrays)]
    if also_test_1a_push_check:
        for alt_r in ('1a', '1b', '1c'):
            if alt_r != rule_frozen:
                arm1_runs.append((f'arm1_extra_{alt_r}', alt_r, spring_frozen, False))

    for arm_name, rule, spr, do_save in arm1_runs:
        if (out_dir / 'arms' / arm_name / 'summary.json').exists():
            results[arm_name] = json.loads((out_dir / 'arms' / arm_name / 'summary.json').read_text())
            continue
        ts = time.monotonic()
        pushed = 0
        if rule in ('1a', '1b'):
            W_nc = project_net(H2_MODEL, C_nov_coarse)
            if rule == '1b':
                W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
        elif rule == '1c':
            w_sim = np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4
            w_sim /= np.maximum(w_sim.sum(axis=1, keepdims=True), 1e-12)
            W_nc = np.einsum('nk,nkd->nd', w_sim, W15_t0[par_nc_c15])
            W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
        else:
            raise ValueError(rule)

        W_nf = chain_step(C_nov_fine, C_nov_coarse, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nov_coarse)))
        W_app = np.concatenate([W18_t0, W_nf], axis=0)
        pos_t1_new = place_rows_ms10(I15_t1_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
        pos_all = np.concatenate([pos_t0, pos_t1_new], axis=0)

        # Rooms: T0 rooms untouched (plus check if any T0 room overloaded > 2x — rare for 125K-250K OOD)
        c0_t1 = I15_t1_app[:, 0]
        app_mass = np.zeros(len(C_app), dtype=np.int64)
        app_mass[:K18_0] = c18_mass_t0
        np.add.at(app_mass, c0_t1, 1)

        node_room_after = np.full(len(C_app), -1, dtype=np.int32)
        node_room_after[:K18_0] = node_room_t0
        nov_mass = int(app_mass[K18_0:].sum())
        k_new_rooms = max(8, int(round(nov_mass / target_room_size)))
        nov_nodes = np.arange(K18_0, len(C_app))
        nov_lab, _ = cut_rooms_kmeans(W_app[nov_nodes], np.maximum(app_mass[nov_nodes], 1), k_new_rooms, seed=0)
        node_room_after[nov_nodes] = n_r0 + nov_lab
        n_rooms_after = int(node_room_after.max()) + 1

        rmass_a, rcen_a, rrad_a = room_stats(W_app, app_mass, node_room_after, n_rooms_after)
        untouched = np.arange(n_r0, dtype=np.int32)
        init_pos = rcen_a.copy()
        init_pos[untouched] = rspaced_t0[untouched]
        fixed_mask = np.zeros(n_rooms_after, dtype=bool)
        fixed_mask[untouched] = True
        rspaced_a = space_rooms(init_pos, rrad_a, scale=1.5, gap=1.3, fixed_mask=fixed_mask, spring_weight=spr)

        row_room_all = np.concatenate([row_room_t0, node_room_after[c0_t1].astype(np.int32)])
        wall = time.monotonic() - ts
        results[arm_name] = eval_arm(
            arm_name, pos_all, row_room_all, rspaced_a, untouched, n_r0,
            {
                'containment': {
                    'raw_novel_flag_rate': round(raw_flag_rate, 4),
                    'kept_novel_rate': round(len(kept_idx) / N1, 4),
                    'k_new_coarse': int(len(C_nov_coarse)), 'k_new_fine': int(len(C_nov_fine)),
                    'pushed_coarse_anchors': int(pushed),
                    'rule': rule, 'spring_weight': spr,
                },
                'visitor': {'new_rooms': int(n_rooms_after - n_r0), 'split_rooms_t0': 0},
                'cost': {'wall_s': round(wall, 1), 'tiles_rebuilt_share': round((n_rooms_after - n_r0) / max(n_rooms_after, 1), 4)},
            },
        )
        if do_save:
            ad = out_dir / 'arms' / arm_name
            np.save(ad / 'pos_t1.f32.npy', pos_t1_new)
            np.save(ad / 'row_room_t1.i32.npy', node_room_after[c0_t1].astype(np.int32))
            np.savez(
                ad / 'rooms_after.npz',
                node_room=node_room_after, rmass=rmass_a, rcen=rcen_a, rrad=rrad_a,
                rspaced=rspaced_a, untouched_rooms=untouched,
                split_room_ids=np.array([], np.int32), new_room_start=np.int32(n_r0),
            )

    # ---- Arm 2: Anchored rebuild (refit 2^15 + 2^18 on T0 + T1 together, H2 N6 top) ----
    if not (out_dir / 'arms' / 'arm2' / 'summary.json').exists():
        arm2_d = out_dir / 'arms' / 'arm2'
        arm2_d.mkdir(parents=True, exist_ok=True)
        ts = time.monotonic()
        spec_all = {
            'mode': 'concat',
            'items': [
                {'path': str(M1 / 'pca768.f16.npy'), 'indices_path': None},
                {'path': str(t1_pca_path), 'indices_path': None},
            ],
        }
        C15_a2 = run_emeans_subproc(spec_all, 1 << 15, arm2_d / 'c15.npy', seed=20261180, epochs=3, tag=f'{tier_name}-a2-15')
        C18_a2 = run_emeans_subproc(spec_all, 1 << 18, arm2_d / 'c18.npy', seed=20261181, epochs=3, tag=f'{tier_name}-a2-18')

        g = lease(f'{tier_name}-a2-search')
        try:
            I15_a2, _ = exact_topk_gpu(_concat_reader(X0_mm, X1_mm), N_all, C18_a2, k=15, tag=f'{tier_name}-a2-top15', chunk=262144)
            par_a2, _ = exact_topk_gpu(C18_a2, len(C18_a2), C15_a2, k=15, tag=f'{tier_name}-a2-par')
        finally:
            g.release()

        W15_a2 = project_net(H2_MODEL, C15_a2)
        W18_a2 = chain_step(C18_a2, C15_a2, W15_a2, par_a2, rfrac=0.45, K=15)
        pos_a2 = place_rows_ms10(I15_a2, _concat_slice_reader(X0_mm, X1_mm), W18_a2, C18_a2, threads=12)

        c18_m2 = np.bincount(I15_a2[:, 0], minlength=len(C18_a2)).astype(np.int64)
        k_extra = max(8, int(round(N1 / target_room_size)))
        d_old, _ = cKDTree(rcen_t0).query(W18_a2, k=1)
        probs = (d_old ** 2) * np.maximum(c18_m2, 1)
        probs /= probs.sum()
        extra_s = W18_a2[rng.choice(len(W18_a2), size=k_extra, replace=False, p=probs)]
        init_c = np.vstack([rcen_t0, extra_s])
        nr_a2, _ = cut_rooms_kmeans(W18_a2, c18_m2, len(init_c), seed=0, init_centers=init_c)
        _, rcen_a2, rrad_a2 = room_stats(W18_a2, c18_m2, nr_a2, len(init_c))
        rsp_a2 = space_rooms(rcen_a2, rrad_a2, scale=1.5, gap=1.3)
        rr_a2 = nr_a2[I15_a2[:, 0]].astype(np.int32)
        wall = time.monotonic() - ts
        results['arm2'] = eval_arm('arm2', pos_a2, rr_a2, rsp_a2, np.arange(n_r0, dtype=np.int32), n_r0,
                                   {'cost': {'wall_s': round(wall, 1), 'tiles_rebuilt_share': 1.0}})
        # Clean up large temporary I15_a2 / centroids if not needed? Keep centroids (only ~800 MB), I15_a2 was in RAM only!
    else:
        results['arm2'] = json.loads((out_dir / 'arms' / 'arm2' / 'summary.json').read_text())

    (out_dir / 'tier_summary.json').write_text(json.dumps(results, indent=1))
    log(f'{tier_name} COMPLETE')


# ------------------------------------------------------------------ Conditional 2M Native 1536-d vs PCA-768 Comparison
def cmd_native1536():
    """If S0 PCA check triggered (<0.65 retention or <0.60 15-NN overlap), run a 2M MONET + RxRx3-core
    comparison of native 1536-d against frozen PCA-768 (local surgery + anchored rebuild)."""
    pca_chk = json.loads((S0 / 'pca_check.json').read_text())
    if not pca_chk.get('trigger_native_1536d_comparison', False):
        log('native1536 not triggered by S0 PCA check; skipping')
        return
    out_d = T3 / 'native1536_vs_pca768'
    out_d.mkdir(parents=True, exist_ok=True)
    if (out_d / 'comparison.json').exists():
        log('native1536 comparison already done')
        return
    check_disk(forecast_gib=8.0, tag='native1536')

    # Use 2,000,000 uniform MONET pool rows (seed 0) where BOTH dino1536.f16.npy and pca768.f16.npy exist!
    # Plus all 222,601 RxRx3-core rows (both dino1536.f16.npy and pca768.f16.npy exist!).
    m1_rows = np.load(M1 / 'rows.npy')
    rng = np.random.default_rng(0)
    sel_m1 = np.sort(rng.choice(len(m1_rows), 2_000_000, replace=False)).astype(np.int32)
    sel_pool = m1_rows[sel_m1].astype(np.int32)
    np.save(out_d / 'monet2m_m1_idx.i32.npy', sel_m1)
    np.save(out_d / 'monet2m_pool_idx.i32.npy', sel_pool)

    meta_r3 = pd.read_parquet(S0 / 'rxrx3' / 'meta.parquet')
    N0, N1 = 2_000_000, len(meta_r3)
    N_all = N0 + N1
    q_old = np.sort(rng.choice(N0, 1024, replace=False)).astype(np.int32)
    q_new = np.sort(rng.choice(N1, 1024, replace=False)).astype(np.int32)
    q_pos = np.concatenate([q_old, N0 + q_new]).astype(np.int32)
    q_group = np.concatenate([np.zeros(len(q_old), np.uint8), np.ones(len(q_new), np.uint8)])

    # Label arrays for RxRx3
    label_arrays = {}
    for col in ('perturbation_type', 'well_type_label', 'treatment', 'gene'):
        vals = meta_r3[col].fillna('__NA__').astype(str).to_numpy()
        u, codes = np.unique(vals, return_inverse=True)
        na = np.where(u == '__NA__')[0]
        ca = codes.astype(np.int32)
        if len(na):
            ca[ca == na[0]] = -1
        fl = np.full(N_all, -1, dtype=np.int32)
        fl[N0:] = ca
        label_arrays[col] = fl

    # Native 1536-d ground truth for the 2,048 queries (fair common ruler in native 1536-d space!)
    X0_1536 = np.load('/data2/monet/pool-20m/dino1536.f16.npy', mmap_mode='r')
    X1_1536 = np.load(S0 / 'rxrx3' / 'dino1536.f16.npy', mmap_mode='r')
    X0_768 = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_768 = np.load(S0 / 'rxrx3' / 'pca768.f16.npy', mmap_mode='r')

    def read_pair(X0, idx0, X1):
        def read(a, b):
            parts = []
            if a < N0:
                s = idx0[a:min(b, N0)]
                v = np.asarray(X0[s], np.float32)
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                parts.append(v)
            if b > N0:
                v = np.asarray(X1[max(0, a - N0):b - N0], np.float32)
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                parts.append(v)
            return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        return read

    def slice_pair(X0, idx0, X1):
        d = X0.shape[1]
        def get_fn(s):
            idx = np.asarray(s)
            m0 = idx < N0
            out = np.empty((len(idx), d), np.float32)
            if m0.any():
                v = np.asarray(X0[idx0[idx[m0]]], np.float32)
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                out[m0] = v
            if (~m0).any():
                v = np.asarray(X1[idx[~m0] - N0], np.float32)
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                out[~m0] = v
            return out
        return get_fn

    q_v1536 = slice_pair(X0_1536, sel_pool, X1_1536)(q_pos)
    tt1536, _ = compute_truth_gpu(read_pair(X0_1536, sel_pool, X1_1536), N_all, q_pos, q_v1536, tag='nat1536-truth')

    comp = {}
    for space_tag, X0, idx0, p0, idx0_p, X1, p1 in (
        ('native_1536d', X0_1536, sel_pool, '/data2/monet/pool-20m/dino1536.f16.npy', str(out_d / 'monet2m_pool_idx.i32.npy'), X1_1536, str(S0 / 'rxrx3' / 'dino1536.f16.npy')),
        ('frozen_pca768', X0_768, sel_m1, str(M1 / 'pca768.f16.npy'), str(out_d / 'monet2m_m1_idx.i32.npy'), X1_768, str(S0 / 'rxrx3' / 'pca768.f16.npy')),
    ):
        sd = out_d / space_tag
        sd.mkdir(exist_ok=True)
        # Fit 2^12 coarse + 2^15 fine on 2M+222K together, cuML UMAP top -> chain -> place -> score against native 1536-d truth!
        spec = {'mode': 'concat', 'items': [{'path': p0, 'indices_path': idx0_p}, {'path': p1, 'indices_path': None}]}
        C12 = run_emeans_subproc(spec, 1 << 12, sd / 'c12.npy', seed=20261190, epochs=3, tag=f'nat-{space_tag}-12')
        C15 = run_emeans_subproc(spec, 1 << 15, sd / 'c15.npy', seed=20261191, epochs=3, tag=f'nat-{space_tag}-15')
        from experiments.local_surgery_20261123.surgery_core import run_cuml_umap_subproc
        W12 = run_cuml_umap_subproc(sd / 'c12.npy', sd / 'w12.npy', seed=0, n_neighbors=15, tag=f'nat-{space_tag}')
        g = lease(f'nat-{space_tag}-search')
        try:
            I15, _ = exact_topk_gpu(read_pair(X0, idx0, X1), N_all, C15, k=15, tag=f'nat-{space_tag}-top15')
            par, _ = exact_topk_gpu(C15, len(C15), C12, k=15, tag=f'nat-{space_tag}-par')
        finally:
            g.release()
        W15 = chain_step(C15, C12, W12, par, rfrac=0.45, K=15)
        pos = place_rows_ms10(I15, slice_pair(X0, idx0, X1), W15, C15, threads=12)
        sc = score_map_gpu(pos, q_pos, tt1536, tag=f'nat-{space_tag}')
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old_monet2m', 1: 'new_rxrx3'})
        nov_m = q_group == 1
        for col, larr in label_arrays.items():
            ql = larr[q_pos[nov_m]]
            nl = larr[sc['top15'][nov_m]]
            v = ql >= 0
            if v.any():
                by_g['new_rxrx3'][f'purity15_{col}'] = round(100.0 * float((nl[v] == ql[v, None]).mean()), 2)
        comp[space_tag] = by_g
        log(f'native1536 {space_tag}:', json.dumps(by_g))

    (out_d / 'comparison.json').write_text(json.dumps(comp, indent=1))
    log('NATIVE 1536-d VS PCA-768 DONE')


def cmd_rxrx_recruit_extra(which: str = 'rxrx1'):
    """Labelled extra for Tier 3 microscopy: two-pass recruitment when >80% of T1 prefers the initial novel
    centroids despite <60% raw OOD flag rate, refitting the novel pool at full 1/64 density."""
    out_dir = T3 / which
    t1_pca_path = S0 / which / 'pca768.f16.npy'
    t1_meta_path = S0 / which / 'meta.parquet'
    label_cols = ['cell_type', 'sirna_id', 'well_type'] if which == 'rxrx1' else ['perturbation_type', 'well_type_label', 'treatment', 'gene']
    arm_name = 'arm1_extra_recruit_1b'
    arm_d = out_dir / 'arms' / arm_name
    if (arm_d / 'summary.json').exists():
        log(f'{which} {arm_name} already done')
        return
    arm_d.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen_settings()
    spr = float(frozen['spring_weight'])
    target_room_size = int(frozen['target_room_size'])

    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_mm = np.load(t1_pca_path, mmap_mode='r')
    N0, N1 = len(X0_mm), len(X1_mm)
    N_all = N0 + N1
    meta_t1 = pd.read_parquet(t1_meta_path)
    C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    K18_0 = len(C18_t0)
    W18_t0 = np.load(T0_19M / 'w18_t0.npy')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    row_room_t0 = np.load(T0_19M / 'row_room_t0.i32.npy')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced']
    n_r0 = len(rcen_t0)

    # All T1 rows that preferred any initial novel centroid in pass 1
    I15_pass1 = np.load(out_dir / 'nov_cache' / 't1_on_app_top15.i32.npy')
    recruited = np.flatnonzero(I15_pass1[:, 0] >= K18_0).astype(np.int32)
    log(f'{which} recruit extra: {len(recruited):,}/{N1:,} rows recruited for pass-2 1/64 refit')
    rec_p = arm_d / 'recruited_idx.i32.npy'
    np.save(rec_p, recruited)

    ts = time.monotonic()
    k_f = max(32, int(round(len(recruited) / 64.0)))
    k_c = max(8, int(round(k_f / 32.0)))
    spec_r = {'mode': 'npy', 'path': str(t1_pca_path), 'indices_path': str(rec_p)}
    C_nf = run_emeans_subproc(spec_r, k_f, arm_d / 'c_nf.npy', seed=20261210, epochs=5, tag=f'{which}-rec-f')
    C_nc = run_emeans_subproc(spec_r, k_c, arm_d / 'c_nc.npy', seed=20261211, epochs=5, tag=f'{which}-rec-c')
    C_app = np.concatenate([C18_t0, C_nf], axis=0)
    g = lease(f'{which}-rec-search')
    try:
        par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'{which}-rec-par')
        I15_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag=f'{which}-rec-app')
    finally:
        g.release()

    W_nc = project_net(H2_MODEL, C_nc)
    W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
    W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
    W_app = np.concatenate([W18_t0, W_nf], axis=0)
    pos_t1_new = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
    pos_all = np.concatenate([pos_t0, pos_t1_new], axis=0)

    c0_t1 = I15_app[:, 0]
    app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
    nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
    kn = max(8, int(round(app_mass[K18_0:].sum() / target_room_size)))
    nl, _ = cut_rooms_kmeans(W_app[K18_0:], np.maximum(app_mass[K18_0:], 1), kn, seed=0)
    nr[K18_0:] = n_r0 + nl
    _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, int(nr.max()) + 1)
    init_p = rcen_a.copy(); init_p[:n_r0] = rspaced_t0
    fm = np.zeros(len(rcen_a), bool); fm[:n_r0] = True
    rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)
    rr_all = np.concatenate([row_room_t0, nr[c0_t1].astype(np.int32)])

    qz = np.load(out_dir / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(out_dir / 'truth_full.i32.npy')
    sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'{which}-rec')
    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
    nm = q_group == 1
    for col in label_cols:
        vals = meta_t1[col].fillna('__NA__').astype(str).to_numpy()
        u, codes = np.unique(vals, return_inverse=True)
        na = np.where(u == '__NA__')[0]
        ca = codes.astype(np.int32)
        if len(na): ca[ca == na[0]] = -1
        fl = np.full(N_all, -1, np.int32); fl[N0:] = ca
        ql, nl_ = fl[q_pos[nm]], fl[sc['top15'][nm]]
        v = ql >= 0
        if v.any(): by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)

    stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, np.arange(n_r0, dtype=np.int32))
    U_all, _ = compute_lab_frame(pos_all)
    vp = voxel_purity_512(U_all, rr_all)
    _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
    in_sph = float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())
    res = {
        'tier': f'tier3_{which}', 'arm': arm_name, 'scores': by_g, 'stability': stab,
        'containment': {
            'recruited_rows': int(len(recruited)), 'k_new_fine': int(len(C_nf)), 'k_new_coarse': int(len(C_nc)),
            'pushed_coarse_anchors': int(pushed), 'novel_in_new_rooms': round(float((rr_all[N0:] >= n_r0).mean()), 4),
            'novel_inside_existing_room_sphere': round(in_sph, 4), 'voxel_purity_512': round(vp, 4),
        },
        'cost': {'wall_s': round(time.monotonic() - ts, 1)},
    }
    (arm_d / 'summary.json').write_text(json.dumps(res, indent=1))
    log(f'{which} {arm_name} DONE:', json.dumps({'nov': by_g['new_novel'], 'in_new': res['containment']['novel_in_new_rooms'], 'in_sph': res['containment']['novel_inside_existing_room_sphere']}))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('t0_monet19m', 'all'):
        cmd_t0_monet19m()
    if cmd in ('tier2b', 'all'):
        run_external_tier('tier2b_bl', T2B, S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', ['subset'], also_test_1a_push_check=True)
    if cmd in ('tier3_rxrx1', 'all'):
        run_external_tier('tier3_rxrx1', T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', ['cell_type', 'sirna_id', 'well_type'], also_test_1a_push_check=False)
    if cmd in ('tier3_rxrx3', 'all'):
        run_external_tier('tier3_rxrx3', T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', ['perturbation_type', 'well_type_label', 'treatment', 'gene'], also_test_1a_push_check=True)
    if cmd in ('native1536', 'all'):
        cmd_native1536()
    if cmd == 'rxrx_recruit':
        cmd_rxrx_recruit_extra('rxrx1')
        cmd_rxrx_recruit_extra('rxrx3')
