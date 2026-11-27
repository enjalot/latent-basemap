"""Round 3 — C1: Placement decided properly (5 paired seeds of 1b, 1c, 1e across all 4 DINOv2 tiers).

Protocol (plan-local-surgery-round3-20261124.md Part C1):
- 5 paired seeds (s0, s1, s2, s3, s4) of `1b`, `1c`, and `1e` (Round 2's frozen 1e settings:
  iso_gate=1.14, rep_weight=1.5) on Tier 1, British Library, RxRx1, and RxRx3.
- Seeds 0, 1, 2 reuse the exact paired results already stored in `r2/b3_placement/` (read-only).
- Seeds 3, 4 build fresh paired centroid caches under `r3/c1_placement/caches/` using the exact
  same pipeline as Round 1/2, and score `1b`, `1c`, `1e` identically.
- Fixed decision rule:
    * `1c` is the default.
    * `1e` replaces `1c` iff `1e` beats `1c` by more than the paired seed spread (half-range
      `(max - min) / 2` of the 5 paired differences `d_s = score_1e(s) - score_1c(s)`) at 100
      or 400 neighbors on at least 2 of the 4 tiers AND loses on none (by more than spread).
    * `1b` is retired if both `1c` and `1e` beat `1b` by more than the paired seed spread on
      at least 2 tiers.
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
    run_emeans_subproc,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
)
from experiments.local_surgery_20261123.s1_tier1 import (
    COARSE_GROUPS,
    GROUP_NAMES,
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _m1_slice_reader
from experiments.local_surgery_20261123.r2_b3_placement import (
    R2_B3,
    _start_1c,
    compute_c15_radii,
    place_1e_local_layout,
)

R3_C1 = OUT / 'r3' / 'c1_placement'
CACHES = R3_C1 / 'caches'
NEW_SEEDS = (3, 4)
ALL_SEEDS = (0, 1, 2, 3, 4)


def run_tier1_c1(r2_frozen: dict) -> dict:
    out_p = R3_C1 / 't1_c1.json'
    if out_p.exists():
        log('C1 Tier 1 already done')
        return json.loads(out_p.read_text())

    # Load s0..s2 read-only from r2/b3_placement/b3_summary.json
    b3 = json.loads((R2_B3 / 'b3_summary.json').read_text())['t1']
    res = {}
    for rule, b3_key in (('1b', '1b'), ('1c', '1c'), ('1e', '1e_frozen')):
        for s in (0, 1, 2):
            src = b3[b3_key][f's{s}']
            res[f'{rule}_s{s}'] = {
                'rule': rule, 'seed': s, 'source': 'r2_b3_readonly',
                'scores': src['scores'], 'scores_fine': src['scores_fine'],
                'stability': src['stability'],
                'novel_inside_t0_sphere': src['novel_inside_t0_sphere'],
            }

    # Run s3, s4 identically on Tier 1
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
    I15_t1_0 = np.load(T1 / 't1_on_t0_top15.i32.npy', mmap_mode='r')
    S15_t1_0 = np.load(T1 / 't1_on_t0_sim15.f16.npy', mmap_mode='r')
    ood_t1 = np.load(T1 / 't1_ood_ratio.f32.npy')
    cos1_t1 = np.asarray(S15_t1_0[:, 0], np.float32)

    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)
    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    med_room = float(t0_sum['median_room_mass_t0'])
    med_c18 = float(t0_sum['median_c18_mass_t0'])
    cos1_p01 = float(t0_sum['cos1_t0_p01'])
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'
    c15_rad_t0 = compute_c15_radii(C15_t0, R2_B3 / 't1_c15_radii.f32.npy', 't1')

    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']; q_coarse = _group_coarse(q_group)
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    m_nov = t1_kind == 2

    ratio_thr = 1.15
    overload_factor = 2.0
    min_group_size = 30
    iso_gate = float(r2_frozen['rule_1e_iso_gate'])
    rep_w = float(r2_frozen['rule_1e_rep_weight'])

    raw_nov_mask = (cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)
    raw_nov_idx = np.flatnonzero(raw_nov_mask).astype(np.int32)
    nov_m1_idx = t1_pos[raw_nov_idx]

    for s in NEW_SEEDS:
        pool_dir = CACHES / f't1_s{s}'
        pool_dir.mkdir(parents=True, exist_ok=True)
        raw_p = pool_dir / 'raw_nov_m1_idx.i32.npy'
        if not (pool_dir / 'novel_centroids.npz').exists():
            np.save(raw_p, nov_m1_idx)
            k_cand_fine = max(8, int(round(len(raw_nov_idx) / 64.0)))
            spec_nov = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_p)}
            C_nov_cand = run_emeans_subproc(spec_nov, k_cand_fine, pool_dir / 'c_nov_cand.npy', seed=20261130 + s, epochs=3, tag=f'r3-t1-nov-f-s{s}')
            g = lease(f'r3-t1-filt-s{s}')
            try:
                I_cand, S_cand = exact_topk_gpu(_indexed_reader(X_mm, nov_m1_idx), len(nov_m1_idx), C_nov_cand, k=1, tag=f'r3-t1-fa-s{s}')
            finally:
                g.release()
            c_ass, c_sim = I_cand[:, 0], S_cand[:, 0]
            beats_t0 = c_sim >= cos1_t1[raw_nov_idx]
            cnt_cand = np.bincount(c_ass[beats_t0], minlength=len(C_nov_cand))
            keep_c = np.flatnonzero(cnt_cand >= min_group_size)
            C_nov_fine = C_nov_cand[keep_c]
            km = np.zeros(len(C_nov_cand), bool); km[keep_c] = True
            kept_nov_t1_idx = raw_nov_idx[beats_t0 & km[c_ass]]
            kept_p = pool_dir / 'kept_nov_m1_idx.i32.npy'
            np.save(kept_p, t1_pos[kept_nov_t1_idx])
            k_nov_coarse = max(8, int(round(len(C_nov_fine) / 32.0)))
            spec_k = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(kept_p)}
            C_nov_coarse = run_emeans_subproc(spec_k, k_nov_coarse, pool_dir / 'c_nov_coarse.npy', seed=20261140 + s, epochs=3, tag=f'r3-t1-nov-c-s{s}')
            g = lease(f'r3-t1-par-s{s}')
            try:
                par_nf_nc, _ = exact_topk_gpu(C_nov_fine, len(C_nov_fine), C_nov_coarse, k=min(15, len(C_nov_coarse)), tag='r3-t1-nfnc')
                par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nov_coarse, len(C_nov_coarse), C15_t0, k=15, tag='r3-t1-ncc15')
            finally:
                g.release()
            np.savez(
                pool_dir / 'novel_centroids.npz',
                C_nov_fine=C_nov_fine, C_nov_coarse=C_nov_coarse,
                par_nf_nc=par_nf_nc, par_nc_c15=par_nc_c15, sim_nc_c15=sim_nc_c15,
                kept_nov_t1_idx=kept_nov_t1_idx,
            )

        nz = np.load(pool_dir / 'novel_centroids.npz')
        C_nf, C_nc = nz['C_nov_fine'], nz['C_nov_coarse']
        par_nf_nc, par_nc_c15, sim_nc_c15 = nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15']
        kept_nov_t1_idx = nz['kept_nov_t1_idx']
        is_kept_nov = np.zeros(n1, bool); is_kept_nov[kept_nov_t1_idx] = True

        split_cache = pool_dir / 'splits_of2.0.npz'
        if not split_cache.exists():
            non_nov_c0 = np.asarray(I15_t1_0[~is_kept_nov, 0])
            add_c18 = np.bincount(non_nov_c0, minlength=K18_0)
            mass_after = c18_mass_t0 + add_c18
            over_cells = np.flatnonzero((add_c18 > 0) & (mass_after > overload_factor * med_c18) & (add_c18 >= 0.25 * np.maximum(c18_mass_t0, 1)))
            t1_c0 = np.asarray(I15_t1_0[:, 0])
            is_ov = np.zeros(K18_0, bool); is_ov[over_cells] = True
            over_t0_idx = np.flatnonzero(is_ov[t0_c0])
            over_t1_idx = np.flatnonzero((~is_kept_nov) & is_ov[t1_c0])
            o0 = np.argsort(t0_c0[over_t0_idx], kind='stable')
            o1 = np.argsort(t1_c0[over_t1_idx], kind='stable')
            c0_s, idx0_s = t0_c0[over_t0_idx][o0], over_t0_idx[o0]
            c1_s, idx1_s = t1_c0[over_t1_idx][o1], over_t1_idx[o1]
            u0, s0_i = np.unique(c0_s, return_index=True); e0 = np.r_[s0_i[1:], len(c0_s)]
            map0 = {int(c): idx0_s[a:b] for c, a, b in zip(u0, s0_i, e0)}
            u1, s1_i = np.unique(c1_s, return_index=True); e1 = np.r_[s1_i[1:], len(c1_s)]
            map1 = {int(c): idx1_s[a:b] for c, a, b in zip(u1, s1_i, e1)}

            rng = np.random.default_rng(20261150 + s)
            all_m1 = np.concatenate([t0_pos[over_t0_idx], t1_pos[over_t1_idx]])
            u_m1, inv_m1 = np.unique(all_m1, return_inverse=True)
            X_over = np.asarray(X_mm[u_m1], np.float32) if len(u_m1) else np.zeros((0, 768), np.float32)
            pos_in_ov0 = np.full(n0, -1, np.int32); pos_in_ov0[over_t0_idx] = inv_m1[:len(over_t0_idx)]
            pos_in_ov1 = np.full(n1, -1, np.int32); pos_in_ov1[over_t1_idx] = inv_m1[len(over_t0_idx):]
            split_vecs, split_pars = [], []
            for c in over_cells:
                c = int(c)
                loc = np.concatenate([pos_in_ov0[map0[c]] if c in map0 else np.empty(0, np.int32),
                                      pos_in_ov1[map1[c]] if c in map1 else np.empty(0, np.int32)])
                if len(loc) < 8: continue
                Xc = X_over[loc]
                parts = min(int(np.clip(round(len(loc) / max(med_c18, 1.0)), 2, 4)), len(loc) // 2)
                if parts < 2: continue
                K_init = Xc[rng.choice(len(Xc), parts, replace=False)].copy()
                K_init /= np.maximum(np.linalg.norm(K_init, axis=1, keepdims=True), 1e-12)
                for _ in range(15):
                    ass = (Xc @ K_init.T).argmax(axis=1)
                    S = np.zeros_like(K_init); np.add.at(S, ass, Xc)
                    nr = np.linalg.norm(S, axis=1); lv = nr > 1e-8
                    K_init[lv] = S[lv] / nr[lv, None]
                for v_c in K_init:
                    split_vecs.append(v_c); split_pars.append(c)
            C_sp = np.asarray(split_vecs, np.float32) if split_vecs else np.zeros((0, 768), np.float32)
            sp_par = np.asarray(split_pars, np.int32)
            if len(C_sp):
                g = lease(f'r3-t1-sppar-s{s}')
                try:
                    par_sp_t0, _ = exact_topk_gpu(C_sp, len(C_sp), C18_t0, k=15, tag='r3-t1-sppar')
                finally:
                    g.release()
                for i_sp, p_id in enumerate(sp_par):
                    if par_sp_t0[i_sp, 0] != p_id:
                        par_sp_t0[i_sp] = [p_id] + [x for x in par_sp_t0[i_sp] if x != p_id][:14]
            else:
                par_sp_t0 = np.zeros((0, 15), np.int32)
            np.savez(split_cache, C_split=C_sp, split_par=sp_par, par_sp_t0=par_sp_t0)

        sz = np.load(split_cache)
        C_sp, sp_par, par_sp_t0 = sz['C_split'], sz['split_par'], sz['par_sp_t0']
        C_app = np.concatenate([C18_t0, C_nf, C_sp], 0)
        app_p = pool_dir / 't1_on_app_of2.0.i32.npy'
        if not app_p.exists():
            g = lease(f'r3-t1-app-s{s}')
            try:
                I15_app, _ = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), n1, C_app, k=15, tag=f'r3-t1-app-s{s}')
            finally:
                g.release()
            np.save(app_p, I15_app)
        I15_app = np.load(app_p)
        nov_start, split_start = K18_0, K18_0 + len(C_nf)
        W_sp = chain_step(C_sp, C18_t0, W18_t0, par_sp_t0, rfrac=0.45, K=15) if len(C_sp) else np.zeros((0, 3), np.float64)

        rules = {
            '1b': lambda: push_outside_spheres(project_net(net_p, C_nc), rcen_t0, rrad_t0, margin=1.2)[0],
            '1c': lambda: push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), rcen_t0, rrad_t0, margin=1.2)[0],
            '1e': lambda: place_1e_local_layout(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=iso_gate, rep_weight=rep_w)[0],
        }
        for rname, fn in rules.items():
            W_nc = fn()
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
            _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
            untouched = np.array([i for i in range(n_r0) if i not in split_set], dtype=np.int32)
            init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
            fm = np.zeros(n_r_after, bool); fm[untouched] = True
            rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=1.0)

            sc = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'r3-c1-t1-{rname}-s{s}')
            by_c = summarize_scores_by_group(sc, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            by_f = summarize_scores_by_group(sc, q_group, GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)
            stab = stability_metrics(pos_t0, pos_all[:n0], rspaced_t0, rrad_t0, rsp_a, untouched)
            nov_pts = pos_t1_new[m_nov]
            _, near_r = cKDTree(rcen_t0).query(nov_pts, k=1)
            in_sph = float((np.linalg.norm(nov_pts - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())

            res[f'{rname}_s{s}'] = {
                'rule': rname, 'seed': s, 'source': 'r3_c1',
                'scores': by_c, 'scores_fine': by_f, 'stability': stab,
                'novel_inside_t0_sphere': round(in_sph, 4),
            }
            ns = by_c['new_novel']
            log(f'C1 T1 {rname} s{s}: nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]} B15={ns["B15"]} d95={stab["room_disp_p95_radii"]}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def run_external_c1(tier_key: str, tier_id: int, r1_dir: Path, pca_path: Path, meta_path: Path, label_cols: list[str], r2_frozen: dict) -> dict:
    out_p = R3_C1 / f'{tier_key}_c1.json'
    if out_p.exists():
        log(f'C1 {tier_key} already done')
        return json.loads(out_p.read_text())

    # Load s0..s2 read-only from r2/b3_placement/{tier_key}_b3.json
    b3_raw = json.loads((R2_B3 / f'{tier_key}_b3.json').read_text())
    res = {}
    for rule in ('1b', '1c', '1e'):
        for s in (0, 1, 2):
            src = b3_raw[f'{rule}_s{s}']
            res[f'{rule}_s{s}'] = {
                'rule': rule, 'seed': s, 'source': 'r2_b3_readonly',
                'scores': src['scores'], 'stability': src['stability'],
                'novel_in_new_rooms': src['novel_in_new_rooms'],
                'novel_inside_t0_sphere': src['novel_inside_t0_sphere'],
            }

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
    cos1_p01 = float(json.loads((T0_19M / 't0_summary.json').read_text())['cos1_t0_p01'])
    c15_rad_t0 = compute_c15_radii(C15_t0, R2_B3 / 'monet19m_c15_radii.f32.npy', 'monet19m')

    S15_t1_0 = np.load(r1_dir / 't1_on_t0_sim15.f16.npy')
    ood_t1 = np.load(r1_dir / 't1_ood_ratio.f32.npy')
    cos1_t1 = S15_t1_0[:, 0].astype(np.float32)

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

    iso_gate = float(r2_frozen['rule_1e_iso_gate'])
    rep_w = float(r2_frozen['rule_1e_rep_weight'])
    raw_nov_idx = np.flatnonzero((cos1_t1 < cos1_p01) | (ood_t1 > 1.15)).astype(np.int32)

    for s in NEW_SEEDS:
        sd = CACHES / f'{tier_key}_s{s}'
        sd.mkdir(parents=True, exist_ok=True)
        raw_p = sd / 'raw_nov_idx.i32.npy'
        nf_cache = sd / 'c1_nf_and_app.npz'
        if not nf_cache.exists():
            np.save(raw_p, raw_nov_idx)
            k_cand_f = max(16, int(round(len(raw_nov_idx) / 64.0)))
            spec_raw = {'mode': 'npy', 'path': str(pca_path), 'indices_path': str(raw_p)}
            C_cand = run_emeans_subproc(spec_raw, k_cand_f, sd / 'c_cand.npy', seed=20262000 + tier_id * 100 + s, epochs=5, tag=f'r3-{tier_key}-p1f-s{s}')
            g = lease(f'r3-{tier_key}-p1filt-s{s}')
            try:
                Ic, Sc = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[raw_nov_idx[a:b]], np.float32), len(raw_nov_idx), C_cand, k=1, tag=f'r3-{tier_key}-fa-s{s}')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_t1[raw_nov_idx]
            cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt >= 30)
            if len(keep_c) < 8: keep_c = np.flatnonzero(cnt >= 10)
            C_nf = C_cand[keep_c]
            km = np.zeros(len(C_cand), bool); km[keep_c] = True
            kept_idx = raw_nov_idx[beats & km[Ic[:, 0]]]
            kept_p = sd / 'kept_idx.i32.npy'
            np.save(kept_p, kept_idx)
            k_nc = max(8, int(round(len(C_nf) / 32.0)))
            spec_k = {'mode': 'npy', 'path': str(pca_path), 'indices_path': str(kept_p)}
            C_nc = run_emeans_subproc(spec_k, k_nc, sd / 'c_nc.npy', seed=20262030 + tier_id * 100 + s, epochs=5, tag=f'r3-{tier_key}-p1c-s{s}')
            C_app = np.concatenate([C18_t0, C_nf], 0)
            g = lease(f'r3-{tier_key}-p1search-s{s}')
            try:
                par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'r3-{tier_key}-par')
                par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=15, tag=f'r3-{tier_key}-c15')
                I15_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag=f'r3-{tier_key}-app')
            finally:
                g.release()
            np.savez(nf_cache, C_nf=C_nf, C_nc=C_nc, par_nf_nc=par_nf_nc, par_nc_c15=par_nc_c15, sim_nc_c15=sim_nc_c15, I15_app=I15_app)

        nz = np.load(nf_cache)
        C_nf, C_nc = nz['C_nf'], nz['C_nc']
        par_nf_nc, par_nc_c15, sim_nc_c15, I15_app = nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15'], nz['I15_app']
        C_app = np.concatenate([C18_t0, C_nf], 0)

        rules = {
            '1b': lambda: push_outside_spheres(project_net(H2_MODEL, C_nc), rcen_t0, rrad_t0, margin=1.2)[0],
            '1c': lambda: push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), rcen_t0, rrad_t0, margin=1.2)[0],
            '1e': lambda: place_1e_local_layout(C_nc, par_nc_c15, sim_nc_c15, W15_t0, c15_rad_t0, rcen_t0, rrad_t0, rmass_t0, iso_gate=iso_gate, rep_weight=rep_w)[0],
        }
        for rname, fn in rules.items():
            W_nc = fn()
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
            _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
            untouched = np.arange(n_r0, dtype=np.int32)
            init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
            fm = np.zeros(n_r_after, bool); fm[untouched] = True
            rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=1.0)
            rr_all = np.concatenate([row_room_t0, nr[c0_t1].astype(np.int32)])

            sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'r3-c1-{tier_key}-{rname}-s{s}')
            by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
            nm = q_group == 1
            for col, larr in extra_labels.items():
                ql, nl_ = larr[q_pos[nm]], larr[sc['top15'][nm]]
                v = ql >= 0
                if v.any(): by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)
            stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, untouched)
            _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
            in_sph = float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())

            res[f'{rname}_s{s}'] = {
                'rule': rname, 'seed': s, 'source': 'r3_c1',
                'scores': by_g, 'stability': stab,
                'novel_in_new_rooms': round(float((rr_all[N0:] >= n_r0).mean()), 4),
                'novel_inside_t0_sphere': round(in_sph, 4),
            }
            ns = by_g['new_novel']
            log(f'C1 {tier_key} {rname} s{s}: nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]} B15={ns["B15"]} in_sph={in_sph:.4f}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def compute_paired_decision(tiers_data: dict) -> dict:
    """Apply fixed C1 decision rule from plan-local-surgery-round3-20261124.md."""
    metrics = ('wide15', 'wide100', 'wide400', 'wide2000', 'B15')
    paired = {}
    for tkey, td in tiers_data.items():
        paired[tkey] = {'means': {}, 'diffs': {}}
        for r in ('1b', '1c', '1e'):
            paired[tkey]['means'][r] = {}
            for m in metrics:
                vals = [float(td[f'{r}_s{s}']['scores']['new_novel'][m]) for s in ALL_SEEDS]
                paired[tkey]['means'][r][m] = {
                    'mean': round(float(np.mean(vals)), 3),
                    'min': round(float(np.min(vals)), 3),
                    'max': round(float(np.max(vals)), 3),
                    'half_range': round(float((np.max(vals) - np.min(vals)) / 2.0), 3),
                    'per_seed': [round(v, 3) for v in vals],
                }
        for pair_name, ra, rb in (('1e_minus_1c', '1e', '1c'), ('1c_minus_1b', '1c', '1b'), ('1e_minus_1b', '1e', '1b')):
            paired[tkey]['diffs'][pair_name] = {}
            for m in metrics:
                ds = [float(td[f'{ra}_s{s}']['scores']['new_novel'][m]) - float(td[f'{rb}_s{s}']['scores']['new_novel'][m]) for s in ALL_SEEDS]
                mean_d = float(np.mean(ds))
                hr_d = float((np.max(ds) - np.min(ds)) / 2.0)
                paired[tkey]['diffs'][pair_name][m] = {
                    'mean': round(mean_d, 3),
                    'min': round(float(np.min(ds)), 3),
                    'max': round(float(np.max(ds)), 3),
                    'half_range': round(hr_d, 3),
                    'per_seed': [round(v, 3) for v in ds],
                    'beats_beyond_spread': bool(mean_d > hr_d and min(ds) > 0),
                    'loses_beyond_spread': bool(mean_d < -hr_d and max(ds) < 0),
                    # Strict literal check: |mean| > half_range
                    'gt_half_range': bool(mean_d > hr_d),
                    'lt_neg_half_range': bool(mean_d < -hr_d),
                }

    # Evaluate fixed decision rule:
    # 1e replaces 1c iff 1e beats 1c by more than paired seed spread at 100 or 400 on >=2 tiers AND loses on none.
    e_wins_tiers, e_loses_tiers = [], []
    c_beats_b_tiers, e_beats_b_tiers = [], []
    for tkey in ('t1', 't2b_bl', 't3_rxrx1', 't3_rxrx3'):
        d_ec = paired[tkey]['diffs']['1e_minus_1c']
        if d_ec['wide100']['gt_half_range'] or d_ec['wide400']['gt_half_range']:
            e_wins_tiers.append(tkey)
        if d_ec['wide100']['lt_neg_half_range'] or d_ec['wide400']['lt_neg_half_range']:
            e_loses_tiers.append(tkey)
        d_cb = paired[tkey]['diffs']['1c_minus_1b']
        if d_cb['wide100']['gt_half_range'] or d_cb['wide400']['gt_half_range']:
            c_beats_b_tiers.append(tkey)
        d_eb = paired[tkey]['diffs']['1e_minus_1b']
        if d_eb['wide100']['gt_half_range'] or d_eb['wide400']['gt_half_range']:
            e_beats_b_tiers.append(tkey)

    winner = '1e' if (len(e_wins_tiers) >= 2 and len(e_loses_tiers) == 0) else '1c'
    retire_1b = (len(c_beats_b_tiers) >= 2 and len(e_beats_b_tiers) >= 2)
    return {
        'paired': paired,
        'decision': {
            'winner': winner,
            'retire_1b': retire_1b,
            '1e_beats_1c_tiers_100_or_400': e_wins_tiers,
            '1e_loses_to_1c_tiers_100_or_400': e_loses_tiers,
            '1c_beats_1b_tiers_100_or_400': c_beats_b_tiers,
            '1e_beats_1b_tiers_100_or_400': e_beats_b_tiers,
        },
    }


def main():
    t0 = time.monotonic()
    R3_C1.mkdir(parents=True, exist_ok=True)
    CACHES.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='r3_c1')
    r2_frozen = json.loads((OUT / 'frozen-settings-r2.json').read_text())

    t1 = run_tier1_c1(r2_frozen)
    bl = run_external_c1('t2b_bl', 1, T2B, S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', ['subset'], r2_frozen)
    r1 = run_external_c1('t3_rxrx1', 2, T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', ['cell_type', 'sirna_id', 'well_type'], r2_frozen)
    r3 = run_external_c1('t3_rxrx3', 3, T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', ['perturbation_type', 'well_type_label', 'treatment', 'gene'], r2_frozen)

    tiers_data = {'t1': t1, 't2b_bl': bl, 't3_rxrx1': r1, 't3_rxrx3': r3}
    dec = compute_paired_decision(tiers_data)
    summary = {
        'wall_s': round(time.monotonic() - t0, 1),
        'seeds': list(ALL_SEEDS),
        'rules': ['1b', '1c', '1e'],
        'r2_frozen_1e': {'iso_gate': r2_frozen['rule_1e_iso_gate'], 'rep_weight': r2_frozen['rule_1e_rep_weight']},
        **dec,
    }
    (R3_C1 / 'c1_summary.json').write_text(json.dumps(summary, indent=1))
    log('C1 COMPLETE:', json.dumps(summary['decision'], indent=1))


if __name__ == '__main__':
    main()
