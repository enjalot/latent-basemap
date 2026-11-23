"""Optional Tier 2A (S2A): SigLIP 2 pilot (2.0M MONET SigLIP 2 + 1.08M British Library SigLIP 2, 1152-d, no PCA).
Runs only after S4 if time remains. Uses frozen-settings.json unchanged, with levels 2^12 (4,096) and 2^15 (32,768)
and a small top network trained on T0's 2^12 centroids (~5-10 GPU-minutes).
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
    MONET_SIGLIP,
    OUT,
    T2A,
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
from experiments.local_surgery_20261123.s1_tier1 import train_top_network

BL_SIGLIP_SUB = Path('/data/latent-basemap/substrates/bl-siglip2-1m/substrate.f16.npy')
BL_SIGLIP_META = Path('/data/latent-basemap/substrates/bl-siglip2-1m/rows.parquet')
TARGET_ROOM_SIZE = 5_000  # ~400 rooms at 2M MONET -> ~216 new rooms for 1.08M BL


def main():
    T2A.mkdir(parents=True, exist_ok=True)
    if (T2A / 'tier_summary.json').exists():
        log('S2A already done')
        return
    check_disk(forecast_gib=4.0, tag='s2a')
    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    rule = str(frozen['placement_rule'])
    spr = float(frozen['spring_weight'])
    min_grp = int(frozen['min_group_size'])

    X0 = np.load(MONET_SIGLIP, mmap_mode='r')   # (2008321, 1152) f32 unit
    X1 = np.load(BL_SIGLIP_SUB, mmap_mode='r')  # (1080814, 1152) f16 unit
    N0, N1 = len(X0), len(X1)
    N_all = N0 + N1
    meta_bl = pd.read_parquet(BL_SIGLIP_META)

    def read_x0(a, b):
        return np.asarray(X0[a:b], np.float32)

    def read_x1(a, b):
        v = np.asarray(X1[a:b], np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return v

    def read_all(a, b):
        parts = []
        if a < N0: parts.append(read_x0(a, min(b, N0)))
        if b > N0: parts.append(read_x1(max(0, a - N0), b - N0))
        return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]

    def slice_x0(s): return np.asarray(X0[np.asarray(s)], np.float32)
    def slice_x1(s):
        v = np.asarray(X1[np.asarray(s)], np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return v
    def slice_all(s):
        idx = np.asarray(s); m0 = idx < N0
        out = np.empty((len(idx), 1152), np.float32)
        if m0.any(): out[m0] = slice_x0(idx[m0])
        if (~m0).any(): out[~m0] = slice_x1(idx[~m0] - N0)
        return out

    # 1. T0: 2^12 (4096) coarse + 2^15 (32768) fine on 2M MONET SigLIP 2
    t0_d = T2A / 't0'
    t0_d.mkdir(exist_ok=True)
    spec_t0 = {'mode': 'npy', 'path': str(MONET_SIGLIP), 'indices_path': None}
    C12 = run_emeans_subproc(spec_t0, 1 << 12, t0_d / 'c12.npy', seed=20261201, epochs=3, tag='t2a-t0-12')
    C15 = run_emeans_subproc(spec_t0, 1 << 15, t0_d / 'c15.npy', seed=20261202, epochs=3, tag='t2a-t0-15')
    net_p = train_top_network(C12, t0_d / 'net-t0', tag='t2a-net0', width=1024, updates=50_000, seed=42)

    g = lease('t2a-t0-search')
    try:
        I15_t0, S15_t0 = exact_topk_gpu(read_x0, N0, C15, k=15, tag='t2a-t0-top15')
        par_t0, _ = exact_topk_gpu(C15, len(C15), C12, k=15, tag='t2a-t0-par')
        I15_t1_0, S15_t1_0 = exact_topk_gpu(read_x1, N1, C15, k=15, tag='t2a-t1-on-t0')
    finally:
        g.release()
    cr = compute_centroid_radii_gpu(C15, k=15, tag='t2a-cradii')
    cos1_p01 = float(np.percentile(S15_t0[:, 0], 1.0))
    ood_t1 = compute_ood_ratio(S15_t1_0, I15_t1_0, cr)

    W12 = project_net(net_p, C12)
    W15 = chain_step(C15, C12, W12, par_t0, rfrac=0.45, K=15)
    pos_t0 = place_rows_ms10(I15_t0, slice_x0, W15, C15, threads=12)
    c15_mass = np.bincount(I15_t0[:, 0], minlength=len(C15)).astype(np.int64)
    k_r0 = int(round(N0 / TARGET_ROOM_SIZE))
    nr0, _ = cut_rooms_kmeans(W15, c15_mass, k_r0, seed=0)
    _, rcen0, rrad0 = room_stats(W15, c15_mass, nr0, k_r0)
    rsp0 = space_rooms(rcen0, rrad0, scale=1.5, gap=1.3)
    rr0 = nr0[I15_t0[:, 0]].astype(np.int32)

    # Queries + exact truth
    rng = np.random.default_rng(0)
    q_old = np.sort(rng.choice(N0, 1536, replace=False)).astype(np.int32)
    q_new = np.sort(rng.choice(N1, 1536, replace=False)).astype(np.int32)
    q_pos = np.concatenate([q_old, N0 + q_new]).astype(np.int32)
    q_group = np.concatenate([np.zeros(len(q_old), np.uint8), np.ones(len(q_new), np.uint8)])
    q_vecs = slice_all(q_pos)
    tt_t0, _ = compute_truth_gpu(read_x0, N0, q_old, q_vecs[:len(q_old)], tag='t2a-t0')
    tt_full, _ = compute_truth_gpu(read_all, N_all, q_pos, q_vecs, tag='t2a-full')
    sc_t0 = score_map_gpu(pos_t0, q_old, tt_t0, tag='t2a-t0-score')
    s_t0_old = summarize_scores_by_group(sc_t0, np.zeros(len(q_old), np.uint8), {0: 'old'})['old']

    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    _, sub_codes = np.unique(meta_bl['subset'].astype(str).to_numpy(), return_inverse=True)
    sub_labels = np.full(N_all, -1, np.int32)
    sub_labels[N0:] = sub_codes.astype(np.int32)

    def eval_a(aname, pos_all, rr_all, rsp_a, new_start, ex):
        sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f't2a-{aname}')
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
        nm = q_group == 1
        ql, nl = sub_labels[q_pos[nm]], sub_labels[sc['top15'][nm]]
        by_g['new_novel']['purity15_subset'] = round(100.0 * float((nl == ql[:, None]).mean()), 2)
        stab = stability_metrics(pos_t0, pos_all[:N0], rsp0, rrad0, rsp_a, np.arange(k_r0, dtype=np.int32))
        U_all, _ = compute_lab_frame(pos_all)
        vp = voxel_purity_512(U_all, rr_all)
        in_new = float((rr_all[N0:] >= new_start).mean()) if new_start <= int(rr_all.max()) else 0.0
        return {'arm': aname, 'scores': by_g, 'stability': stab, 'containment': {'novel_in_new_rooms': round(in_new, 4), 'voxel_purity_512': round(vp, 4), **ex}}

    results = {'t0_old': s_t0_old}

    # Arm 0
    pos_t1_0 = place_rows_ms10(I15_t1_0, slice_x1, W15, C15, threads=12)
    results['arm0'] = eval_a('arm0', np.concatenate([pos_t0, pos_t1_0]), np.concatenate([rr0, nr0[I15_t1_0[:, 0]].astype(np.int32)]), rsp0, k_r0 + 1, {})

    # Arm 1 (frozen settings)
    raw_nov = np.flatnonzero((S15_t1_0[:, 0] < cos1_p01) | (ood_t1 > ratio_thr))
    np.save(T2A / 'raw_nov_idx.i32.npy', raw_nov.astype(np.int32))
    k_cf = max(16, int(round(len(raw_nov) / 64.0)))
    C_nf_cand = run_emeans_subproc({'mode': 'npy', 'path': str(BL_SIGLIP_SUB), 'indices_path': str(T2A / 'raw_nov_idx.i32.npy')}, k_cf, T2A / 'c_nf_cand.npy', seed=20261203, epochs=3, tag='t2a-nf')
    g = lease('t2a-filter')
    try:
        Ic, Sc = exact_topk_gpu(lambda a, b: slice_x1(raw_nov[a:b]), len(raw_nov), C_nf_cand, k=1, tag='t2a-fa')
    finally:
        g.release()
    beats = Sc[:, 0] >= S15_t1_0[raw_nov, 0]
    cnt = np.bincount(Ic[beats, 0], minlength=len(C_nf_cand))
    keep = np.flatnonzero(cnt >= min_grp)
    C_nf = C_nf_cand[keep]
    km = np.zeros(len(C_nf_cand), bool); km[keep] = True
    kept = raw_nov[beats & km[Ic[:, 0]]]
    np.save(T2A / 'kept_nov_idx.i32.npy', kept.astype(np.int32))
    k_nc = max(8, int(round(len(C_nf) / 32.0)))
    C_nc = run_emeans_subproc({'mode': 'npy', 'path': str(BL_SIGLIP_SUB), 'indices_path': str(T2A / 'kept_nov_idx.i32.npy')}, k_nc, T2A / 'c_nc.npy', seed=20261204, epochs=3, tag='t2a-nc')

    C_app = np.concatenate([C15, C_nf], axis=0)
    g = lease('t2a-app-search')
    try:
        par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag='t2a-p1')
        par_nc_c12, sim_nc_c12 = exact_topk_gpu(C_nc, len(C_nc), C12, k=15, tag='t2a-p2')
        I15_t1_app, _ = exact_topk_gpu(read_x1, N1, C_app, k=15, tag='t2a-t1-app')
    finally:
        g.release()

    if rule in ('1a', '1b'):
        W_nc = project_net(net_p, C_nc)
        if rule == '1b': W_nc, _ = push_outside_spheres(W_nc, rcen0, rrad0, margin=1.2)
    else:
        ws = np.clip(sim_nc_c12.astype(np.float64), 0.0, 1.0) ** 4
        ws /= np.maximum(ws.sum(axis=1, keepdims=True), 1e-12)
        W_nc = np.einsum('nk,nkd->nd', ws, W12[par_nc_c12])
        W_nc, _ = push_outside_spheres(W_nc, rcen0, rrad0, margin=1.2)
    W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
    W_app = np.concatenate([W15, W_nf], axis=0)
    pos_t1_1 = place_rows_ms10(I15_t1_app, slice_x1, W_app, C_app, threads=12)
    app_m = np.zeros(len(C_app), np.int64); app_m[:len(C15)] = c15_mass; np.add.at(app_m, I15_t1_app[:, 0], 1)
    nr_a = np.full(len(C_app), -1, np.int32); nr_a[:len(C15)] = nr0
    kn = max(8, int(round(app_m[len(C15):].sum() / TARGET_ROOM_SIZE)))
    nl, _ = cut_rooms_kmeans(W_app[len(C15):], np.maximum(app_m[len(C15):], 1), kn, seed=0)
    nr_a[len(C15):] = k_r0 + nl
    _, rcen_a, rrad_a = room_stats(W_app, app_m, nr_a, int(nr_a.max()) + 1)
    init_p = rcen_a.copy(); init_p[:k_r0] = rsp0
    fm = np.zeros(len(rcen_a), bool); fm[:k_r0] = True
    rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)
    results['arm1'] = eval_a('arm1', np.concatenate([pos_t0, pos_t1_1]), np.concatenate([rr0, nr_a[I15_t1_app[:, 0]].astype(np.int32)]), rsp_a, k_r0, {'raw_flag_rate': round(len(raw_nov) / N1, 4)})

    # Arm 2 (anchored rebuild)
    spec_all = {'mode': 'concat', 'items': [{'path': str(MONET_SIGLIP), 'indices_path': None}, {'path': str(BL_SIGLIP_SUB), 'indices_path': None}]}
    C12_2 = run_emeans_subproc(spec_all, 1 << 12, T2A / 'a2_c12.npy', seed=20261205, epochs=3, tag='t2a-a2-12')
    C15_2 = run_emeans_subproc(spec_all, 1 << 15, T2A / 'a2_c15.npy', seed=20261206, epochs=3, tag='t2a-a2-15')
    g = lease('t2a-a2-search')
    try:
        I15_2, _ = exact_topk_gpu(read_all, N_all, C15_2, k=15, tag='t2a-a2-top15')
        par_2, _ = exact_topk_gpu(C15_2, len(C15_2), C12_2, k=15, tag='t2a-a2-par')
    finally:
        g.release()
    W12_2 = project_net(net_p, C12_2)
    W15_2 = chain_step(C15_2, C12_2, W12_2, par_2, rfrac=0.45, K=15)
    pos_2 = place_rows_ms10(I15_2, slice_all, W15_2, C15_2, threads=12)
    m2 = np.bincount(I15_2[:, 0], minlength=len(C15_2)).astype(np.int64)
    ke = max(8, int(round(N1 / TARGET_ROOM_SIZE)))
    d_o, _ = cKDTree(rcen0).query(W15_2, k=1)
    pr = (d_o ** 2) * np.maximum(m2, 1); pr /= pr.sum()
    ic = np.vstack([rcen0, W15_2[rng.choice(len(W15_2), ke, replace=False, p=pr)]])
    nr2, _ = cut_rooms_kmeans(W15_2, m2, len(ic), seed=0, init_centers=ic)
    _, rcen2, rrad2 = room_stats(W15_2, m2, nr2, len(ic))
    rsp2 = space_rooms(rcen2, rrad2, scale=1.5, gap=1.3)
    results['arm2'] = eval_a('arm2', pos_2, nr2[I15_2[:, 0]].astype(np.int32), rsp2, k_r0, {})

    (T2A / 'tier_summary.json').write_text(json.dumps(results, indent=1))
    log('S2A COMPLETE:', json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
