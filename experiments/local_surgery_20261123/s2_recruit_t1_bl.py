"""Step 2 (user follow-up): Run the two-pass recruitment extra (arm1_extra_recruit_1b) on Tier 1
and Tier 2B (British Library) so we can decide whether two-pass recruitment should replace the
frozen single-pass recipe across all tiers.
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
    run_emeans_subproc,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
    voxel_purity_512,
)
from experiments.local_surgery_20261123.s1_tier1 import (
    TARGET_ROOM_SIZE,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
    eval_tier1_arm,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _m1_slice_reader, load_frozen_settings


def run_tier1_recruit():
    """Two-pass recruitment on Tier 1: recruit all T1 rows whose pass-1 nearest centroid in C_app
    is a novel centroid (id in [K18_0, K18_0 + K_nov_pass1)), refit novel fine (1/64) and coarse (1/32)
    centroids on that recruited pool, keep overloaded T0 splits, place with rule 1b + spr=1.0."""
    name = 'arm1_extra_recruit_1b'
    arm_dir = T1 / 'arms' / name
    if (arm_dir / 'summary.json').exists():
        log('tier1 recruit already done')
        return
    arm_dir.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='t1_recruit')

    t_wall0 = time.monotonic()
    gpu_s = 0.0
    frozen = load_frozen_settings()
    spr = float(frozen['spring_weight'])
    overload_factor = float(frozen['overload_factor'])
    min_group_size = int(frozen['min_group_size'])

    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    n0, n1 = len(t0_pos), len(t1_pos)
    X_mm, _ = _load_m1_vecs_reader()

    C18_t0 = np.load(t0_dir / 'c18.npy')
    W18_t0 = np.load(t0_dir / 'w18_t0.npy')
    K18_0 = len(C18_t0)
    pos_t0 = np.load(t0_dir / 'pos_t0.f32.npy')
    I15_t0 = np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)
    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    med_room = t0_sum['median_room_mass_t0']

    # Pass-1 capture from frozen thr=1.15 cache
    pool_dir = T1 / 'surgery_cache' / 'nov_thr1.15_s0'
    nz1 = np.load(pool_dir / 'novel_centroids.npz')
    k_nov_p1 = len(nz1['C_nov_fine'])
    sz1 = np.load(pool_dir / 'splits_of2.0.npz')
    C_split, split_par, par_sp_t0, over_cells = sz1['C_split'], sz1['split_par'], sz1['par_sp_t0'], sz1['over_cells']

    I15_t1_p1 = np.load(pool_dir / 't1_on_app_of2.0.i32.npy', mmap_mode='r')
    c0_p1 = np.asarray(I15_t1_p1[:, 0])
    # Rows recruited by pass-1 novel centroids (strictly excluding T0 and split children)
    rec_mask = (c0_p1 >= K18_0) & (c0_p1 < K18_0 + k_nov_p1)
    rec_t1_idx = np.flatnonzero(rec_mask)
    rec_m1_idx = t1_pos[rec_t1_idx]
    fam_ff = float(rec_mask[t1_kind < 2].mean())
    nov_rec = float(rec_mask[t1_kind == 2].mean())
    log(f'T1 recruit: {len(rec_t1_idx):,}/{n1:,} rows (nov={nov_rec:.4f}, fam_ff={fam_ff:.4f})')

    rec_m1_p = arm_dir / 'rec_m1_idx.i32.npy'
    np.save(rec_m1_p, rec_m1_idx)
    k_f = max(32, int(round(len(rec_t1_idx) / 64.0)))
    k_c = max(8, int(round(k_f / 32.0)))
    spec_r = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(rec_m1_p)}
    C_nf = run_emeans_subproc(spec_r, k_f, arm_dir / 'c_nf.npy', seed=20261220, epochs=3, tag='t1-rec-f')
    C_nc = run_emeans_subproc(spec_r, k_c, arm_dir / 'c_nc.npy', seed=20261221, epochs=3, tag='t1-rec-c')

    C_app = np.concatenate([C18_t0, C_nf, C_split], axis=0)
    nov_start = K18_0
    split_start = K18_0 + len(C_nf)

    g = lease('t1-rec-search')
    ts = time.monotonic()
    try:
        par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag='t1-rec-par')
        I15_t1_app, _ = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), n1, C_app, k=15, tag='t1-rec-app', chunk=262144)
        gpu_s += time.monotonic() - ts
    finally:
        g.release()

    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'
    W_nc = project_net(net_p, C_nc)
    W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
    W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
    W_sp = chain_step(C_split, C18_t0, W18_t0, par_sp_t0, rfrac=0.45, K=15) if len(C_split) > 0 else np.zeros((0, 3))
    W_app = np.concatenate([W18_t0, W_nf, W_sp], axis=0)

    pos_t1_new = place_rows_ms10(I15_t1_app, _indexed_slice_reader(X_mm, t1_pos), W_app, C_app, threads=12)
    pos_all = np.concatenate([pos_t0, pos_t1_new], axis=0)

    c0_all = np.concatenate([np.asarray(I15_t0[:, 0]), I15_t1_app[:, 0]])
    app_mass = np.bincount(c0_all, minlength=len(C_app)).astype(np.int64)
    node_room_after = np.full(len(C_app), -1, np.int32)
    node_room_after[:K18_0] = node_room_t0
    if len(split_par) > 0:
        node_room_after[split_start:] = node_room_t0[split_par]

    t0_sp_m = np.zeros(len(C_app), bool); t0_sp_m[:K18_0] = True; t0_sp_m[split_start:] = True
    rmass_old_after = np.bincount(node_room_after[t0_sp_m], weights=app_mass[t0_sp_m], minlength=n_r0)
    grew = rmass_old_after > rmass_t0 + 0.25 * np.maximum(rmass_t0, 1.0)
    over_rooms = np.flatnonzero(grew & (rmass_old_after > overload_factor * med_room))
    over_set = set(int(x) for x in over_rooms)
    untouched = np.array([r for r in range(n_r0) if r not in over_set], np.int32)
    next_rid = n_r0
    split_rids = list(over_rooms.astype(int))
    for r_id in over_rooms:
        r_id = int(r_id)
        mem = np.flatnonzero(node_room_after == r_id)
        parts = min(len(mem), max(2, int(round(rmass_old_after[r_id] / max(med_room, 1.0)))))
        if parts >= 2:
            sl, _ = cut_rooms_kmeans(W_app[mem], np.maximum(app_mass[mem], 1), parts, seed=0)
            for p_i in range(1, int(sl.max()) + 1):
                node_room_after[mem[sl == p_i]] = next_rid
                split_rids.append(next_rid)
                next_rid += 1
    new_start = next_rid
    nov_nodes = np.arange(nov_start, split_start)
    kn = max(2, int(round(int(app_mass[nov_nodes].sum()) / TARGET_ROOM_SIZE)))
    nl, _ = cut_rooms_kmeans(W_app[nov_nodes], np.maximum(app_mass[nov_nodes], 1), kn, seed=0)
    node_room_after[nov_nodes] = new_start + nl
    n_after = int(node_room_after.max()) + 1

    _, rcen_a, rrad_a = room_stats(W_app, app_mass, node_room_after, n_after)
    init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
    fm = np.zeros(n_after, bool); fm[untouched] = True
    rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)
    rr_all = node_room_after[c0_all].astype(np.int32)
    wall = time.monotonic() - t_wall0

    res = eval_tier1_arm(
        name, pos_all, rr_all, rsp_a, untouched, n_r0, new_start,
        extra={
            'containment': {
                'recruited_rows': int(len(rec_t1_idx)), 'recruited_novel_rate': round(nov_rec, 4),
                'familiar_false_flag': round(fam_ff, 5), 'k_new_fine': int(len(C_nf)),
                'k_new_coarse': int(len(C_nc)), 'pushed_coarse_anchors': int(pushed),
                'rule': '1b', 'spring_weight': spr,
            },
            'visitor': {'split_rooms_t0': int(len(over_rooms)), 'split_rooms_after': len(split_rids), 'new_rooms': int(n_after - new_start)},
            'cost': {'wall_s': round(wall, 1), 'gpu_s': round(gpu_s, 1), 'tiles_rebuilt_share': round((len(split_rids) + (n_after - new_start)) / max(n_after, 1), 4)},
        },
    )
    # Merge into t1/all_summaries.json so build-data.py includes it!
    all_p = T1 / 'all_summaries.json'
    all_d = json.loads(all_p.read_text())
    all_d[name] = res
    all_p.write_text(json.dumps(all_d, indent=1))
    log('Tier 1 recruit added to all_summaries.json')


def run_tier2b_recruit():
    """Two-pass recruitment extra on Tier 2B (MONET 19.33M + BL 250K)."""
    arm_name = 'arm1_extra_recruit_1b'
    arm_d = T2B / 'arms' / arm_name
    if (arm_d / 'summary.json').exists():
        log('tier2b recruit already done')
        return
    arm_d.mkdir(parents=True, exist_ok=True)
    frozen = load_frozen_settings()
    spr = float(frozen['spring_weight'])
    target_room_size = int(frozen['target_room_size'])

    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_mm = np.load(S0 / 'bl250k' / 'pca768.f16.npy', mmap_mode='r')
    N0, N1 = len(X0_mm), len(X1_mm)
    N_all = N0 + N1
    meta_t1 = pd.read_parquet(S0 / 'bl250k' / 'meta.parquet')
    C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    K18_0 = len(C18_t0)
    W18_t0 = np.load(T0_19M / 'w18_t0.npy')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    row_room_t0 = np.load(T0_19M / 'row_room_t0.i32.npy')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced']
    n_r0 = len(rcen_t0)

    I15_p1 = np.load(T2B / 'nov_cache' / 't1_on_app_top15.i32.npy')
    recruited = np.flatnonzero(I15_p1[:, 0] >= K18_0).astype(np.int32)
    log(f'Tier 2B BL recruit: {len(recruited):,}/{N1:,} rows ({100*len(recruited)/N1:.1f}%)')
    rec_p = arm_d / 'recruited_idx.i32.npy'
    np.save(rec_p, recruited)

    ts = time.monotonic()
    k_f = max(32, int(round(len(recruited) / 64.0)))
    k_c = max(8, int(round(k_f / 32.0)))
    spec_r = {'mode': 'npy', 'path': str(S0 / 'bl250k' / 'pca768.f16.npy'), 'indices_path': str(rec_p)}
    C_nf = run_emeans_subproc(spec_r, k_f, arm_d / 'c_nf.npy', seed=20261222, epochs=5, tag='bl-rec-f')
    C_nc = run_emeans_subproc(spec_r, k_c, arm_d / 'c_nc.npy', seed=20261223, epochs=5, tag='bl-rec-c')
    C_app = np.concatenate([C18_t0, C_nf], axis=0)
    g = lease('bl-rec-search')
    try:
        par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag='bl-rec-par')
        I15_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag='bl-rec-app')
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

    qz = np.load(T2B / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(T2B / 'truth_full.i32.npy')
    sc = score_map_gpu(pos_all, q_pos, tt_full, tag='bl-rec')
    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
    nm = q_group == 1
    _, codes = np.unique(meta_t1['subset'].astype(str).to_numpy(), return_inverse=True)
    fl = np.full(N_all, -1, np.int32); fl[N0:] = codes.astype(np.int32)
    by_g['new_novel']['purity15_subset'] = round(100.0 * float((fl[sc['top15'][nm]] == fl[q_pos[nm]][:, None]).mean()), 2)

    stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, np.arange(n_r0, dtype=np.int32))
    U_all, _ = compute_lab_frame(pos_all)
    vp = voxel_purity_512(U_all, rr_all)
    _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
    in_sph = float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())
    res = {
        'tier': 'tier2b_bl', 'arm': arm_name, 'scores': by_g, 'stability': stab,
        'containment': {
            'recruited_rows': int(len(recruited)), 'k_new_fine': int(len(C_nf)), 'k_new_coarse': int(len(C_nc)),
            'pushed_coarse_anchors': int(pushed), 'novel_in_new_rooms': round(float((rr_all[N0:] >= n_r0).mean()), 4),
            'novel_inside_existing_room_sphere': round(in_sph, 4), 'voxel_purity_512': round(vp, 4),
        },
        'visitor': {'t0_rooms_total': n_r0, 't0_rooms_untouched': n_r0, 't0_rooms_untouched_share': 1.0, 'total_rooms_after': len(rsp_a), 'new_rooms': int(len(rsp_a) - n_r0), 'split_rooms_t0': 0},
        'cost': {'wall_s': round(time.monotonic() - ts, 1), 'tiles_rebuilt_share': round((len(rsp_a) - n_r0) / max(len(rsp_a), 1), 4)},
    }
    (arm_d / 'summary.json').write_text(json.dumps(res, indent=1))
    ts_p = T2B / 'tier_summary.json'
    ts_d = json.loads(ts_p.read_text())
    ts_d[arm_name] = res
    ts_p.write_text(json.dumps(ts_d, indent=1))
    log('Tier 2B recruit DONE:', json.dumps({'nov': by_g['new_novel'], 'in_new': res['containment']['novel_in_new_rooms'], 'in_sph': res['containment']['novel_inside_existing_room_sphere']}))


if __name__ == '__main__':
    run_tier1_recruit()
    run_tier2b_recruit()
