"""Round 2 — B4 step 1 (1b vs 1c, 3 seeds on all 4 DINOv2 tiers) and B5 step 1 (1-pass vs 2-pass, 3 seeds on BL, RxRx1, RxRx3).

All Round 1 directories are read-only; outputs write strictly under
/data2/latent-basemap-research/local-surgery-20261123/r2/b4b5_seeds/.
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
    log_ledger,
    project_net,
    space_rooms,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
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
    COARSE_GROUPS,
    GROUP_NAMES,
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _m1_slice_reader

R2_SEEDS = OUT / 'r2' / 'b4b5_seeds'
SEEDS = (0, 1, 2)


def run_tier1_seeds():
    """B4 step 1 on Tier 1: 1b vs 1c across seeds 0, 1, 2 at frozen spring_weight=1.0."""
    out_p = R2_SEEDS / 'tier1_1b_vs_1c_seeds.json'
    if out_p.exists():
        log('tier1 seeds already done')
        return json.loads(out_p.read_text())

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
    row_room_t0 = np.load(t0_dir / 'row_room_t0.i32.npy')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    node_room_t0 = rz0['node_room']
    c18_mass_t0 = rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced'], rz0['rmass']
    n_r0 = len(rcen_t0)
    med_room = float(json.loads((t0_dir / 't0_summary.json').read_text())['median_room_mass_t0'])
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'

    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']
    q_coarse = _group_coarse(q_group)
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    split = json.loads((T1 / 'split.json').read_text())
    least_ids = [d['id'] for d in split['withheld_by_tier']['least_isolated']]
    m_nov = t1_kind == 2
    m_least = np.isin(t1_dom, least_ids)
    t0_c0 = np.asarray(I15_t0[:, 0])

    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    spr = float(frozen['spring_weight'])
    overload_factor = float(frozen['overload_factor'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])

    res = {}
    for s in SEEDS:
        # Read-only reuse of Round 1's per-seed novel & split centroids (already built with exact seeds 0, 1, 2!)
        pool_dir = T1 / 'surgery_cache' / f'nov_thr{ratio_thr:.2f}_s{s}'
        assert (pool_dir / 'novel_centroids.npz').exists(), f'Missing {pool_dir}'
        nz = np.load(pool_dir / 'novel_centroids.npz')
        C_nov_fine, C_nov_coarse = nz['C_nov_fine'], nz['C_nov_coarse']
        par_nf_nc, par_nc_c15, sim_nc_c15 = nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15']
        kept_nov_t1_idx = nz['kept_nov_t1_idx']

        sz = np.load(pool_dir / f'splits_of{overload_factor:.1f}.npz')
        C_split, split_par, par_sp_t0 = sz['C_split'], sz['split_par'], sz['par_sp_t0']
        I15_t1_app = np.load(pool_dir / f't1_on_app_of{overload_factor:.1f}.i32.npy')
        C_app = np.concatenate([C18_t0, C_nov_fine, C_split], axis=0)
        nov_start = K18_0
        split_start = K18_0 + len(C_nov_fine)
        W_sp = chain_step(C_split, C18_t0, W18_t0, par_sp_t0, rfrac=0.45, K=15) if len(C_split) else np.zeros((0, 3), np.float64)

        is_kept_nov = np.zeros(n1, dtype=bool)
        is_kept_nov[kept_nov_t1_idx] = True
        fam_ff = float(is_kept_nov[t1_kind < 2].mean())

        for rule in ('1b', '1c'):
            key = f'{rule}_s{s}'
            ts = time.monotonic()
            if rule == '1b':
                W_nc = project_net(net_p, C_nov_coarse)
                W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
            else:
                w_sim = np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4
                w_sim /= np.maximum(w_sim.sum(axis=1, keepdims=True), 1e-12)
                W_nc = np.einsum('nk,nkd->nd', w_sim, W15_t0[par_nc_c15])
                W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)

            W_nf = chain_step(C_nov_fine, C_nov_coarse, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nov_coarse)))
            W_app = np.concatenate([W18_t0, W_nf, W_sp], axis=0)
            pos_t1_new = place_rows_ms10(I15_t1_app, _indexed_slice_reader(X_mm, t1_pos), W_app, C_app, threads=12)
            pos_all = np.concatenate([pos_t0, pos_t1_new], axis=0)

            c0_t1 = I15_t1_app[:, 0]
            app_mass = np.zeros(len(C_app), dtype=np.int64)
            app_mass[:K18_0] = c18_mass_t0
            np.add.at(app_mass, c0_t1, 1)

            node_room_after = np.full(len(C_app), -1, dtype=np.int32)
            node_room_after[:K18_0] = node_room_t0
            if len(split_par) > 0:
                node_room_after[split_start:] = node_room_t0[split_par]

            # Split overloaded rooms
            old_and_sp = np.ones(len(C_app), dtype=bool)
            old_and_sp[nov_start:split_start] = False
            rmass_check = np.bincount(node_room_after[old_and_sp], weights=app_mass[old_and_sp], minlength=n_r0)
            over_rooms = np.flatnonzero((rmass_check > rmass_t0 + 0.15 * np.maximum(rmass_t0, 1.0)) & (rmass_check > overload_factor * med_room))
            next_rid = n_r0
            split_t0_set = set()
            for rid in over_rooms:
                rid = int(rid)
                mem = np.flatnonzero(node_room_after == rid)
                parts = min(len(mem), max(2, int(round(rmass_check[rid] / max(med_room, 1.0)))))
                if parts >= 2:
                    sl, _ = cut_rooms_kmeans(W_app[mem], np.maximum(app_mass[mem], 1), parts, seed=s)
                    split_t0_set.add(rid)
                    for pi in range(1, int(sl.max()) + 1):
                        node_room_after[mem[sl == pi]] = next_rid
                        next_rid += 1
            new_room_start = next_rid
            nov_nodes = np.arange(nov_start, split_start)
            nov_mass = int(app_mass[nov_nodes].sum())
            k_new_r = max(1, int(round(nov_mass / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_app[nov_nodes], np.maximum(app_mass[nov_nodes], 1), k_new_r, seed=s)
            node_room_after[nov_nodes] = new_room_start + nl
            n_rooms_after = int(node_room_after.max()) + 1

            _, rcen_a, rrad_a = room_stats(W_app, app_mass, node_room_after, n_rooms_after)
            untouched = np.array([i for i in range(n_r0) if i not in split_t0_set], dtype=np.int32)
            init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
            fm = np.zeros(n_rooms_after, bool); fm[untouched] = True
            rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)

            row_room_all = np.concatenate([node_room_after[t0_c0], node_room_after[c0_t1]]).astype(np.int32)
            sc = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'r2-t1-{key}')
            by_c = summarize_scores_by_group(sc, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            by_f = summarize_scores_by_group(sc, q_group, GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)
            stab = stability_metrics(pos_t0, pos_all[:n0], rspaced_t0, rrad_t0, rsp_a, untouched)
            U_all, _ = compute_lab_frame(pos_all)
            vp512 = voxel_purity_512(U_all, row_room_all)

            t1_rr = row_room_all[n0:]
            nov_pts = pos_t1_new[m_nov]
            _, near_r = cKDTree(rcen_t0).query(nov_pts, k=1)
            in_sph = float((np.linalg.norm(nov_pts - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())
            rows_per_nf = float(nov_mass / max(len(C_nov_fine), 1))

            res[key] = {
                'rule': rule, 'seed': s, 'scores': by_c, 'scores_fine': by_f, 'stability': stab,
                'containment': {
                    'novel_in_new_rooms': round(float((t1_rr[m_nov] >= new_room_start).mean()), 4),
                    'least_iso_in_new_rooms': round(float((t1_rr[m_least] >= new_room_start).mean()), 4),
                    'novel_inside_t0_sphere': round(in_sph, 4),
                    'familiar_false_flag': round(fam_ff, 4),
                    'k_new_fine': int(len(C_nov_fine)), 'k_new_coarse': int(len(C_nov_coarse)),
                    'rows_per_new_fine': round(rows_per_nf, 2),
                    'pushed_anchors': int(pushed), 'voxel_purity_512': round(vp512, 4),
                },
                'wall_s': round(time.monotonic() - ts, 1),
            }
            log(f'T1 {key}: nov={by_c["new_novel"]["wide15"]}/{by_c["new_novel"]["wide100"]}/{by_c["new_novel"]["wide400"]}/{by_c["new_novel"]["wide2000"]} '
                f'B15={by_c["new_novel"]["B15"]} in_sph={in_sph:.4f} d95={stab["room_disp_p95_radii"]}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def run_external_tier_seeds(tier_key: str, tier_id: int, r1_dir: Path, pca_path: Path, meta_path: Path, label_cols: list[str]):
    """Run 3 seeds of (1b 1-pass, 1c 1-pass, 1b 2-pass recruit) on an external tier."""
    out_p = R2_SEEDS / f'{tier_key}_seeds.json'
    if out_p.exists():
        log(f'{tier_key} seeds already done')
        return json.loads(out_p.read_text())

    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    spr = float(frozen['spring_weight'])
    min_grp = int(frozen['min_group_size'])
    target_room_size = int(frozen['target_room_size'])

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
    rcen_t0, rrad_t0, rspaced_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced']
    n_r0 = len(rcen_t0)
    cos1_p01 = float(json.loads((T0_19M / 't0_summary.json').read_text())['cos1_t0_p01'])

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
        if len(na):
            ca[ca == na[0]] = -1
        fl = np.full(N_all, -1, np.int32)
        fl[N0:] = ca
        extra_labels[col] = fl

    raw_nov_mask = (cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)
    raw_nov_idx = np.flatnonzero(raw_nov_mask).astype(np.int32)
    cache_dir = R2_SEEDS / f'{tier_key}_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_p = cache_dir / 'raw_nov_idx.i32.npy'
    np.save(raw_p, raw_nov_idx)

    def eval_variant(tag: str, pos_t1_new: np.ndarray, W_app: np.ndarray, C_app: np.ndarray, c0_t1: np.ndarray, seed: int, extra_cont: dict):
        pos_all = np.concatenate([pos_t0, pos_t1_new], axis=0)
        app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
        nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
        nov_mass = int(app_mass[K18_0:].sum())
        kn = max(8, int(round(nov_mass / target_room_size)))
        nl, _ = cut_rooms_kmeans(W_app[K18_0:], np.maximum(app_mass[K18_0:], 1), kn, seed=seed)
        nr[K18_0:] = n_r0 + nl
        n_r_after = int(nr.max()) + 1
        _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
        untouched = np.arange(n_r0, dtype=np.int32)
        init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
        fm = np.zeros(n_r_after, bool); fm[untouched] = True
        rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)
        rr_all = np.concatenate([row_room_t0, nr[c0_t1].astype(np.int32)])

        sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'r2-{tier_key}-{tag}')
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
        nm = q_group == 1
        for col, larr in extra_labels.items():
            ql, nl_ = larr[q_pos[nm]], larr[sc['top15'][nm]]
            v = ql >= 0
            if v.any():
                by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)
        stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, untouched)
        U_all, _ = compute_lab_frame(pos_all)
        vp = voxel_purity_512(U_all, rr_all)
        _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
        in_sph = float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())
        return {
            'scores': by_g, 'stability': stab,
            'containment': {
                'novel_in_new_rooms': round(float((rr_all[N0:] >= n_r0).mean()), 4),
                'novel_inside_t0_sphere': round(in_sph, 4),
                'voxel_purity_512': round(vp, 4),
                'new_rooms': int(n_r_after - n_r0),
                **extra_cont,
            },
        }

    res = {}
    for s in SEEDS:
        sd = cache_dir / f's{s}'
        sd.mkdir(exist_ok=True)
        # Pass 1 centroids with seed s
        k_cand_f = max(16, int(round(len(raw_nov_idx) / 64.0)))
        spec_raw = {'mode': 'npy', 'path': str(pca_path), 'indices_path': str(raw_p)}
        C_cand = run_emeans_subproc(spec_raw, k_cand_f, sd / 'c_cand.npy', seed=20262000 + tier_id * 100 + s, epochs=5, tag=f'r2-{tier_key}-p1f-s{s}')
        g = lease(f'r2-{tier_key}-p1filt-s{s}')
        try:
            Ic, Sc = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[raw_nov_idx[a:b]], np.float32), len(raw_nov_idx), C_cand, k=1, tag=f'r2-{tier_key}-fa-s{s}')
        finally:
            g.release()
        beats = Sc[:, 0] >= cos1_t1[raw_nov_idx]
        cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
        keep_c = np.flatnonzero(cnt >= min_grp)
        if len(keep_c) < 8:
            keep_c = np.flatnonzero(cnt >= 10)
        C_nf = C_cand[keep_c]
        km = np.zeros(len(C_cand), bool); km[keep_c] = True
        kept_idx = raw_nov_idx[beats & km[Ic[:, 0]]]
        kept_p = sd / 'kept_idx.i32.npy'
        np.save(kept_p, kept_idx)

        k_nc = max(8, int(round(len(C_nf) / 32.0)))
        spec_k = {'mode': 'npy', 'path': str(pca_path), 'indices_path': str(kept_p)}
        C_nc = run_emeans_subproc(spec_k, k_nc, sd / 'c_nc.npy', seed=20262030 + tier_id * 100 + s, epochs=5, tag=f'r2-{tier_key}-p1c-s{s}')

        C_app = np.concatenate([C18_t0, C_nf], axis=0)
        g = lease(f'r2-{tier_key}-p1search-s{s}')
        try:
            par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'r2-{tier_key}-p1par-s{s}')
            par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=15, tag=f'r2-{tier_key}-p1c15-s{s}')
            I15_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag=f'r2-{tier_key}-p1app-s{s}')
        finally:
            g.release()

        recruited = np.flatnonzero(I15_app[:, 0] >= K18_0).astype(np.int32)
        rows_per_nf_p1 = float(len(recruited) / max(len(C_nf), 1))

        # 1b and 1c (pass 1)
        for rule in ('1b', '1c'):
            ts = time.monotonic()
            if rule == '1b':
                W_nc = project_net(H2_MODEL, C_nc)
                W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
            else:
                w_sim = np.clip(sim_nc_c15.astype(np.float64), 0.0, 1.0) ** 4
                w_sim /= np.maximum(w_sim.sum(axis=1, keepdims=True), 1e-12)
                W_nc = np.einsum('nk,nkd->nd', w_sim, W15_t0[par_nc_c15])
                W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
            W_app = np.concatenate([W18_t0, W_nf], axis=0)
            pos_t1_new = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
            r_out = eval_variant(f'{rule}_s{s}', pos_t1_new, W_app, C_app, I15_app[:, 0], s, {
                'pass': 1, 'rule': rule, 'seed': s, 'k_new_fine': int(len(C_nf)), 'k_new_coarse': int(len(C_nc)),
                'recruited_rows': int(len(recruited)), 'rows_per_new_fine': round(rows_per_nf_p1, 2),
                'pushed_anchors': int(pushed), 'wall_s': round(time.monotonic() - ts, 1),
            })
            res[f'{rule}_p1_s{s}'] = r_out
            n_sc = r_out['scores']['new_novel']
            log(f'{tier_key} {rule}_p1_s{s}: nov={n_sc["wide15"]}/{n_sc["wide100"]}/{n_sc["wide400"]}/{n_sc["wide2000"]} '
                f'B15={n_sc["B15"]} rpc={rows_per_nf_p1:.1f} in_sph={r_out["containment"]["novel_inside_t0_sphere"]}')

        # Pass 2 recruitment (1b, seed s)
        ts = time.monotonic()
        rec_p = sd / 'recruited_idx.i32.npy'
        np.save(rec_p, recruited)
        k_f2 = max(32, int(round(len(recruited) / 64.0)))
        k_c2 = max(8, int(round(k_f2 / 32.0)))
        spec_r = {'mode': 'npy', 'path': str(pca_path), 'indices_path': str(rec_p)}
        C_nf2 = run_emeans_subproc(spec_r, k_f2, sd / 'c_nf2.npy', seed=20262060 + tier_id * 100 + s, epochs=5, tag=f'r2-{tier_key}-p2f-s{s}')
        C_nc2 = run_emeans_subproc(spec_r, k_c2, sd / 'c_nc2.npy', seed=20262080 + tier_id * 100 + s, epochs=5, tag=f'r2-{tier_key}-p2c-s{s}')
        C_app2 = np.concatenate([C18_t0, C_nf2], axis=0)
        g = lease(f'r2-{tier_key}-p2search-s{s}')
        try:
            par2, _ = exact_topk_gpu(C_nf2, len(C_nf2), C_nc2, k=min(15, len(C_nc2)), tag=f'r2-{tier_key}-p2par-s{s}')
            I15_app2, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app2, k=15, tag=f'r2-{tier_key}-p2app-s{s}')
        finally:
            g.release()
        W_nc2 = project_net(H2_MODEL, C_nc2)
        W_nc2, pushed2 = push_outside_spheres(W_nc2, rcen_t0, rrad_t0, margin=1.2)
        W_nf2 = chain_step(C_nf2, C_nc2, W_nc2, par2, rfrac=0.45, K=min(15, len(C_nc2)))
        W_app2 = np.concatenate([W18_t0, W_nf2], axis=0)
        pos_t1_p2 = place_rows_ms10(I15_app2, _m1_slice_reader(X1_mm), W_app2, C_app2, threads=12)
        r_p2 = eval_variant(f'1b_p2_s{s}', pos_t1_p2, W_app2, C_app2, I15_app2[:, 0], s, {
            'pass': 2, 'rule': '1b', 'seed': s, 'k_new_fine': int(len(C_nf2)), 'k_new_coarse': int(len(C_nc2)),
            'recruited_rows': int(len(recruited)), 'pass1_rows_per_new_fine': round(rows_per_nf_p1, 2),
            'pushed_anchors': int(pushed2), 'wall_s': round(time.monotonic() - ts, 1),
        })
        res[f'1b_p2_s{s}'] = r_p2
        n_sc2 = r_p2['scores']['new_novel']
        log(f'{tier_key} 1b_p2_s{s}: nov={n_sc2["wide15"]}/{n_sc2["wide100"]}/{n_sc2["wide400"]}/{n_sc2["wide2000"]} '
            f'B15={n_sc2["B15"]} kf2={len(C_nf2)} in_sph={r_p2["containment"]["novel_inside_t0_sphere"]}')

    out_p.write_text(json.dumps(res, indent=1))
    return res


def main():
    R2_SEEDS.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=2.0, tag='r2_b4b5_seeds')
    t0 = time.monotonic()

    t1 = run_tier1_seeds()
    bl = run_external_tier_seeds('t2b_bl', 1, T2B, S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', ['subset'])
    r1 = run_external_tier_seeds('t3_rxrx1', 2, T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', ['cell_type', 'sirna_id', 'well_type'])
    r3 = run_external_tier_seeds('t3_rxrx3', 3, T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', ['perturbation_type', 'well_type_label', 'treatment', 'gene'])

    summary = {'wall_s': round(time.monotonic() - t0, 1), 'tier1': t1, 't2b_bl': bl, 't3_rxrx1': r1, 't3_rxrx3': r3}
    (R2_SEEDS / 'all_seeds_summary.json').write_text(json.dumps(summary, indent=1))
    log(f'B4/B5 SEEDS COMPLETE in {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
