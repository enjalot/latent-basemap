"""Round 4 — D2: Gate-free novelty step (`fit-all`) — Tier 1 margin selection, all-familiar test,
external & sequence confirmation, timing & 34M familiar scaling.

Subcommands:
  --stage t1       1) Gated `r4a` 3-seed baseline on Tier 1 (+ 500K all-familiar batch)
                   2) `fit-all` margin sweep on Tier 1 (seed 0, coarse + 0.001 refinement)
                   3) Freeze `frozen-settings-r4b.json` via `r4_settings.create_frozen_settings`
                   4) Full 3-seed Tier 1 evaluation + doubled-domain check + 3-seed 500K all-familiar check
  --stage confirm  Confirm `frozen-settings-r4b.json` (3 seeds each) vs gated `r4a`:
                   - British Library 250K, RxRx1, RxRx3 (both gated r4a & fit-all r4b)
                   - Three holdouts alone (`nct_crc`, `gz2`, `nih_cxr`) vs D1 gated r4a & arm2_ft
                   - Both 7-dataset sequences (Forward & Reverse, 3 seeds) vs D1 gated r4a
                   - Timing breakdown & scaling to a 34M familiar batch
  --stage all      Run `t1` then `confirm`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    M1,
    OUT,
    S0,
    T1,
    T2B,
    T3,
    check_disk,
    check_kernel,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
    compute_ood_ratio,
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
    _group_coarse,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r3_c3_undersupply import _build_top_up_children
from experiments.local_surgery_20261123.r3_c4_whole_recipe import _gpu_emeans, exact_topk_merged_t1, space_rooms_gpu
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import FORWARD_SEQ, HOLDOUTS, _dataset_paths
from experiments.local_surgery_20261123.r4_core import (
    apply_arrival_r4,
    c5_bucket_scores,
    compute_fit_all_candidates_stats,
    idx_arr,
    slice_arr,
)
from experiments.local_surgery_20261123.r4_d1_rerun import (
    R4_D1,
    aggregate_sequence_3seed,
    load_seq_cache,
    load_t0_19m_data,
    run_holdout_alone,
    run_sequence_one_seed,
)
from experiments.local_surgery_20261123.r4_settings import (
    R4A_FROZEN,
    R4B_FROZEN,
    create_frozen_settings,
    load_frozen_settings,
    snapshot_settings_used,
    verify_run_settings,
)

R4_D2 = OUT / 'r4' / 'd2_fit_all'
SEEDS = (0, 1, 2)


def load_tier1_shared() -> dict[str, Any]:
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_domain = np.load(T1 / 't1_domain.i16.npy')
    X_mm, _ = _load_m1_vecs_reader()
    log('D2 T1: preloading X_t1 (3.77M x 768 f16 ~5.4 GiB) into RAM...')
    X_t1 = np.asarray(X_mm[t1_pos], dtype=np.float16)
    L1 = np.load(M1 / 'labels-l1.i32.npy')
    dom_all = np.concatenate([L1[t0_pos], L1[t1_pos]]).astype(np.int32)
    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']
    q_coarse = _group_coarse(q_group)
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    return {
        'X_mm': X_mm, 'X_t1': X_t1,
        't0_pos': t0_pos, 't1_pos': t1_pos, 't1_kind': t1_kind, 't1_domain': t1_domain,
        'dom_all': dom_all,
        'C15_t0': np.load(t0_dir / 'c15.npy').astype(np.float32),
        'W15_t0': np.load(t0_dir / 'w15_t0.npy').astype(np.float64),
        'C18_t0': np.load(t0_dir / 'c18.npy').astype(np.float32),
        'W18_t0': np.load(t0_dir / 'w18_t0.npy').astype(np.float64),
        'pos_t0': np.load(t0_dir / 'pos_t0.f32.npy'),
        't0_c0': np.asarray(np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')[:, 0]),
        'I15_t1_0': np.load(T1 / 't1_on_t0_top15.i32.npy'),
        'S15_t1_0': np.load(T1 / 't1_on_t0_sim15.f16.npy'),
        'ood_t1': np.load(T1 / 't1_ood_ratio.f32.npy'),
        'node_room_t0': rz0['node_room'].astype(np.int32),
        'c18_mass_t0': rz0['c18_mass'].astype(np.int64),
        'rcen_t0': rz0['rcen'].copy(), 'rrad_t0': rz0['rrad'].copy(),
        'rspaced_t0': rz0['rspaced'].copy(), 'rmass_t0': rz0['rmass'].copy(),
        'med_room': float(t0_sum['median_room_mass_t0']),
        'med_c18': float(t0_sum['median_c18_mass_t0']),
        'cos1_p01': float(t0_sum['cos1_t0_p01']),
        'q_group': q_group, 'q_coarse': q_coarse, 'q_concat_pos': q_concat_pos, 'tt_full': tt_full,
        'doubled_ids': [int(x['id']) for x in json.loads((T1 / 'split.json').read_text())['doubled']],
    }


def run_tier1_one_seed(
    sh: dict[str, Any],
    frozen_path: Path,
    frozen: dict[str, Any],
    frozen_sha: str,
    seed: int,
    cache_dir: Path,
    tag_prefix: str,
    C_cand_pre: np.ndarray | None = None,
    Ic_pre: np.ndarray | None = None,
    Sc_pre: np.ndarray | None = None,
    fit_cand_s_pre: float | None = None,
    filt_s_pre: float | None = None,
) -> dict[str, Any]:
    """Run one complete Tier 1 surgery trial (novelty + 1c + top_up + overload cell splits + room cut/space + score)."""
    t_all0 = time.monotonic()
    X_mm, X_t1 = sh['X_mm'], sh['X_t1']
    t0_pos, t1_pos, t1_kind, t1_domain = sh['t0_pos'], sh['t1_pos'], sh['t1_kind'], sh['t1_domain']
    n0, n1 = len(t0_pos), len(t1_pos)
    C15_t0, W15_t0 = sh['C15_t0'], sh['W15_t0']
    C18_t0, W18_t0 = sh['C18_t0'], sh['W18_t0']
    K18_0 = len(C18_t0)
    pos_t0, t0_c0 = sh['pos_t0'], sh['t0_c0']
    I15_t1_0, S15_t1_0 = sh['I15_t1_0'], sh['S15_t1_0']
    cos1_t1 = np.asarray(S15_t1_0[:, 0], dtype=np.float32)
    ood_t1 = sh['ood_t1']
    node_room_t0, c18_mass_t0 = sh['node_room_t0'], sh['c18_mass_t0']
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = sh['rcen_t0'], sh['rrad_t0'], sh['rspaced_t0'], sh['rmass_t0']
    n_r0 = len(rcen_t0)
    med_room, med_c18, cos1_p01 = sh['med_room'], sh['med_c18'], sh['cos1_p01']

    novelty_mode = str(frozen['novelty_mode'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    fit_all_margin = None if frozen.get('fit_all_margin') is None else float(frozen['fit_all_margin'])
    min_grp = int(frozen['min_group_size'])
    overload_factor = float(frozen['overload_factor'])
    chain_k = int(frozen['chain_k'])
    chain_rfrac = float(frozen['chain_radius_frac'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])
    spr = float(frozen['spring_weight'])
    sp_scale = float(frozen['spacing_scale'])
    sp_gap = float(frozen['spacing_gap'])
    target_room_size = int(frozen['target_room_size'])

    cache_dir.mkdir(parents=True, exist_ok=True)
    C_nf = np.zeros((0, 768), np.float32)
    W_nf = np.zeros((0, 3), np.float64)
    C_nc = np.zeros((0, 768), np.float32)
    W_nc = np.zeros((0, 3), np.float64)
    is_kept_nov = np.zeros(n1, dtype=bool)
    k_nf_pass1 = 0
    k_nf_added_c3 = 0
    pass1_rpc = 0.0
    c3_fired = False
    raw_flag_rate = 1.0

    if novelty_mode == 'gated_ood_ratio':
        raw_mask = (cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)
        raw_idx = np.flatnonzero(raw_mask).astype(np.int32)
        raw_flag_rate = float(len(raw_idx) / n1)
        t0 = time.monotonic()
        raw_p = cache_dir / f'{tag_prefix}_raw_m1_s{seed}.i32.npy'
        np.save(raw_p, t1_pos[raw_idx])
        k_cand = max(16, int(round(len(raw_idx) / 64.0)))
        cp = cache_dir / f'{tag_prefix}_cand_s{seed}.npy'
        cp.unlink(missing_ok=True)
        C_cand = run_emeans_subproc(
            {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_p)},
            k_cand, cp, seed=20261130 + seed, epochs=3, tag=f'{tag_prefix}-t1-nf-s{seed}',
        )
        t_fit_cand = time.monotonic() - t0
        raw_p.unlink(missing_ok=True)
        cp.unlink(missing_ok=True)
        cp.with_suffix('.spec.json').unlink(missing_ok=True)
        cp.with_suffix('.fit.json').unlink(missing_ok=True)

        t0 = time.monotonic()
        g = lease(f'{tag_prefix}-t1-filt-s{seed}')
        try:
            Ic, Sc = exact_topk_gpu(slice_arr(X_t1[raw_idx]), len(raw_idx), C_cand, k=1, tag=f'{tag_prefix}-t1-filt')
        finally:
            g.release()
        beats = Sc[:, 0] >= cos1_t1[raw_idx]
        cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
        keep_c = np.flatnonzero(cnt >= min_grp)
        t_filt = time.monotonic() - t0

        if len(keep_c) > 0:
            C_nf = C_cand[keep_c]
            k_nf_pass1 = len(C_nf)
            km = np.zeros(len(C_cand), bool); km[keep_c] = True
            kept_loc = raw_idx[beats & km[Ic[:, 0]]]
            is_kept_nov[kept_loc] = True
    else:
        assert fit_all_margin is not None
        if C_cand_pre is not None and Ic_pre is not None and Sc_pre is not None:
            C_cand, Ic, Sc = C_cand_pre, Ic_pre, Sc_pre
            t_fit_cand = float(fit_cand_s_pre or 0.0)
            t_filt = float(filt_s_pre or 0.0)
        else:
            t0 = time.monotonic()
            k_cand = max(16, int(round(n1 / 64.0)))
            cp = cache_dir / f'{tag_prefix}_fa_cand_s{seed}.npy'
            cp.unlink(missing_ok=True)
            C_cand = run_emeans_subproc(
                {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(T1 / 't1_pos.i32.npy')},
                k_cand, cp, seed=20261130 + seed, epochs=3, tag=f'{tag_prefix}-t1-fa-s{seed}',
            )
            t_fit_cand = time.monotonic() - t0
            cp.unlink(missing_ok=True)
            cp.with_suffix('.spec.json').unlink(missing_ok=True)
            cp.with_suffix('.fit.json').unlink(missing_ok=True)

            t0 = time.monotonic()
            g = lease(f'{tag_prefix}-t1-fa-filt-s{seed}')
            try:
                Ic, Sc = exact_topk_gpu(slice_arr(X_t1), n1, C_cand, k=1, tag=f'{tag_prefix}-t1-fa-filt')
            finally:
                g.release()
            t_filt = time.monotonic() - t0

        cnt_beats, mean_gain, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_t1, len(C_cand))
        keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= fit_all_margin))
        if len(keep_c) > 0:
            C_nf = C_cand[keep_c]
            k_nf_pass1 = len(C_nf)
            km = np.zeros(len(C_cand), bool); km[keep_c] = True
            kept_loc = np.flatnonzero(beats & km[Ic[:, 0]]).astype(np.int32)
            is_kept_nov[kept_loc] = True

    t0 = time.monotonic()
    if len(C_nf) > 0:
        kept_loc = np.flatnonzero(is_kept_nov).astype(np.int32)
        k_nc = max(8, min(len(C_nf), int(round(len(C_nf) / 32.0))))
        C_nc = _gpu_emeans(X_t1[kept_loc], k_nc, seed=20261140 + seed, epochs=3, tag=f'{tag_prefix}-t1-nc-s{seed}')
        g = lease(f'{tag_prefix}-t1-par-s{seed}')
        try:
            par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(chain_k, len(C_nc)), tag=f'{tag_prefix}-nfnc')
            par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=chain_k, tag=f'{tag_prefix}-ncc15')
        finally:
            g.release()
        W_nc = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
        W_nc, _ = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
        W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc)))

        # C3 undersupply check
        g = lease(f'{tag_prefix}-t1-c3-s{seed}')
        try:
            I_n1, S_n1 = exact_topk_gpu(slice_arr(X_t1), n1, C_nf, k=1, tag=f'{tag_prefix}-c3chk')
        finally:
            g.release()
        rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_t1)
        pass1_rpc = float(len(rec_loc) / max(len(C_nf), 1))
        if pass1_rpc > c3_thr and c3_var == 'top_up' and len(rec_loc) >= min_grp:
            c3_fired = True
            C_ch, W_ch, _ = _build_top_up_children(X_t1[rec_loc], I_n1[rec_loc, 0], len(C_nf), C_nf, W_nf, seed=seed * 100 + 7, cell_cap=int(c3_thr))
            k_nf_added_c3 = len(C_ch)
            if len(C_ch) > 0:
                C_nf = np.concatenate([C_nf, C_ch], 0)
                W_nf = np.concatenate([W_nf, W_ch], 0)
    t_coarse_c3 = time.monotonic() - t0

    # Overload splits of existing T0 cells for non-novel rows
    t0 = time.monotonic()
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

    rng = np.random.default_rng(20261150 + seed)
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
            nr_ = np.linalg.norm(S, axis=1); lv = nr_ > 1e-8
            K_init[lv] = S[lv] / nr_[lv, None]
        for v_c in K_init:
            split_vecs.append(v_c); split_pars.append(c)
    C_sp = np.asarray(split_vecs, np.float32) if split_vecs else np.zeros((0, 768), np.float32)
    sp_par = np.asarray(split_pars, np.int32)
    if len(C_sp):
        g = lease(f'{tag_prefix}-t1-sppar-s{seed}')
        try:
            par_sp_t0, _ = exact_topk_gpu(C_sp, len(C_sp), C18_t0, k=chain_k, tag=f'{tag_prefix}-sppar')
        finally:
            g.release()
        for i_sp, p_id in enumerate(sp_par):
            if par_sp_t0[i_sp, 0] != p_id:
                par_sp_t0[i_sp] = [p_id] + [x for x in par_sp_t0[i_sp] if x != p_id][:chain_k - 1]
        W_sp = chain_step(C_sp, C18_t0, W18_t0, par_sp_t0, rfrac=chain_rfrac, K=chain_k)
    else:
        W_sp = np.zeros((0, 3), np.float64)
    t_splits = time.monotonic() - t0

    # Assemble appended table and merge top-15 against C_added (fast exact merge with cached T0 top-15!)
    nov_start, split_start = K18_0, K18_0 + len(C_nf)
    C_added = np.concatenate([C_nf, C_sp], 0) if (len(C_nf) or len(C_sp)) else np.zeros((0, 768), np.float32)
    C_app = np.concatenate([C18_t0, C_added], 0)
    W_app = np.concatenate([W18_t0, W_nf, W_sp], 0)

    t0 = time.monotonic()
    I15_app, _ = exact_topk_merged_t1(X_t1, I15_t1_0, S15_t1_0, C_added, K18_0, tag=f'{tag_prefix}-t1-app-s{seed}')
    pos_t1_new = place_rows_ms10(I15_app, idx_arr(X_t1), W_app, C_app, threads=12)
    pos_all = np.concatenate([pos_t0, pos_t1_new], 0)
    t_place = time.monotonic() - t0

    # Rooms + home spacing
    c0_t1 = I15_app[:, 0]
    app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
    nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
    if len(sp_par) > 0:
        nr[split_start:] = node_room_t0[sp_par]
    old_and_sp = np.ones(len(C_app), bool); old_and_sp[nov_start:split_start] = False
    rm_chk = np.bincount(nr[old_and_sp], weights=app_mass[old_and_sp], minlength=n_r0)
    over_r = np.flatnonzero((rm_chk > rmass_t0 + 0.15 * np.maximum(rmass_t0, 1.0)) & (rm_chk > overload_factor * med_room))
    next_rid = n_r0; split_set = set()
    for rid in over_r:
        rid = int(rid); mem = np.flatnonzero(nr == rid)
        parts = min(len(mem), max(2, int(round(rm_chk[rid] / max(med_room, 1.0)))))
        if parts >= 2:
            sl, _ = cut_rooms_kmeans(W_app[mem], np.maximum(app_mass[mem], 1), parts, seed=seed)
            split_set.add(rid)
            for pi in range(1, int(sl.max()) + 1):
                nr[mem[sl == pi]] = next_rid; next_rid += 1
    new_r_start = next_rid
    n_new_rooms = 0
    if len(C_nf) > 0:
        nov_nodes = np.arange(nov_start, split_start)
        nov_mass_sum = int(app_mass[nov_nodes].sum())
        if nov_mass_sum > 0:
            kn = max(1, int(round(nov_mass_sum / target_room_size)))
            nl, _ = cut_rooms_kmeans(W_app[nov_nodes], np.maximum(app_mass[nov_nodes], 1), kn, seed=seed)
            nr[nov_nodes] = new_r_start + nl
            n_new_rooms = int(nl.max()) + 1
    n_r_after = int(nr.max()) + 1
    _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
    untouched = np.array([i for i in range(n_r0) if i not in split_set], dtype=np.int32)
    init_sp = rcen_a.copy(); init_sp[:n_r0] = rspaced_t0
    home_t = init_sp.copy()
    fm = np.zeros(n_r_after, bool); fm[untouched] = True
    rspaced_a = space_rooms_gpu(init_sp, rrad_a, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=home_t)

    # Exact share metrics on Tier 1
    on_new_c = (c0_t1 >= nov_start) & (c0_t1 < split_start)
    on_split_c = c0_t1 >= split_start
    m_fam = t1_kind < 2
    m_fam_reg = t1_kind == 0
    m_fam_dbl = t1_kind == 1
    m_nov = t1_kind == 2

    # Doubled-domain audit: per doubled domain, share on old/split vs new centroids, and any new rooms dominated by doubled domains
    row_room_t1 = nr[c0_t1]
    dbl_new_room_maj = 0
    for rid_new in range(new_r_start, new_r_start + n_new_rooms):
        rm_m = row_room_t1 == rid_new
        if rm_m.any() and float((t1_kind[rm_m] == 1).mean()) >= 0.5:
            dbl_new_room_maj += 1
    dbl_by_dom = {}
    for did in sh['doubled_ids']:
        dm = (t1_kind == 1) & (t1_domain == did)
        dbl_by_dom[str(did)] = {
            'n_rows': int(dm.sum()),
            'on_old_or_split_share': round(float((~on_new_c[dm]).mean()), 4),
            'on_split_share': round(float(on_split_c[dm].mean()), 4),
            'on_new_centroid_share': round(float(on_new_c[dm].mean()), 4),
        }

    sc = score_map_gpu(pos_all, sh['q_concat_pos'], sh['tt_full'], tag=f'{tag_prefix}-t1-sc-s{seed}')
    by_c = summarize_scores_by_group(sc, sh['q_coarse'], COARSE_GROUPS, labels=sh['dom_all'], q_pos=sh['q_concat_pos'])
    by_f = summarize_scores_by_group(sc, sh['q_group'], GROUP_NAMES, labels=sh['dom_all'], q_pos=sh['q_concat_pos'])
    stab = stability_metrics(pos_t0, pos_all[:n0], rspaced_t0, rrad_t0, rspaced_a, untouched)
    assert stab['t0_unmoved_share'] == 1.0

    final_rpc = float(on_new_c.sum() / max(len(C_nf), 1)) if len(C_nf) else 0.0
    settings_used = snapshot_settings_used(
        frozen,
        novelty_mode=novelty_mode,
        novelty_ood_ratio_threshold=ratio_thr,
        fit_all_margin=fit_all_margin,
        min_group_size=min_grp,
        overload_factor=overload_factor,
        chain_k=chain_k,
        chain_radius_frac=chain_rfrac,
        c3_undersupply_variant=c3_var,
        c3_trigger_rows_per_new_fine=c3_thr,
        spring_weight=spr,
        spacing_scale=sp_scale,
        spacing_gap=sp_gap,
        target_room_size=target_room_size,
    )
    out = {
        'seed': int(seed),
        'settings_file': str(frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': settings_used,
        'scores': by_c,
        'scores_fine': by_f,
        'stability': stab,
        'shares': {
            'raw_flag_rate': round(raw_flag_rate, 4),
            'fam_all_on_new': round(float(on_new_c[m_fam].mean()), 4),
            'fam_reg_on_new': round(float(on_new_c[m_fam_reg].mean()), 4),
            'fam_dbl_on_new': round(float(on_new_c[m_fam_dbl].mean()), 4),
            'fam_dbl_on_split': round(float(on_split_c[m_fam_dbl].mean()), 4),
            'withheld_on_new': round(float(on_new_c[m_nov].mean()), 4),
            'all_t1_on_new': round(float(on_new_c.mean()), 4),
        },
        'counts': {
            'k_nf_pass1': int(k_nf_pass1),
            'k_nf_final': int(len(C_nf)),
            'k_nf_added_c3': int(k_nf_added_c3),
            'k_nc': int(len(C_nc)),
            'k_split_cells': int(len(C_sp)),
            'overloaded_old_cells': int(len(over_cells)),
            'split_old_rooms': int(len(split_set)),
            'new_rooms_created': int(n_new_rooms),
            'doubled_majority_new_rooms': int(dbl_new_room_maj),
            'pass1_rpc': round(pass1_rpc, 2),
            'final_rpc': round(final_rpc, 2),
            'c3_fired': bool(c3_fired),
        },
        'doubled_domains': dbl_by_dom,
        'timings': {
            'fit_cand_s': round(t_fit_cand, 2),
            'filt_s': round(t_filt, 2),
            'coarse_c3_s': round(t_coarse_c3, 2),
            'splits_s': round(t_splits, 2),
            'place_s': round(t_place, 2),
            'total_s': round(time.monotonic() - t_all0, 2),
        },
    }
    verify_run_settings(out, frozen_path, context=f'{tag_prefix}_t1_s{seed}')
    return out


def run_all_familiar_500k_check(
    sh: dict[str, Any],
    frozen_path: Path,
    frozen: dict[str, Any],
    frozen_sha: str,
    seeds: tuple[int, ...] = SEEDS,
    tag_prefix: str = 'd2_fam500k',
) -> dict[str, Any]:
    """Draw 500K rows strictly from existing domains (`t1_kind < 2`) and run novelty detection + room creation."""
    fam_idx = np.flatnonzero(sh['t1_kind'] < 2)
    rng_draw = np.random.default_rng(42)
    draw_loc = np.sort(rng_draw.choice(fam_idx, size=500_000, replace=False)).astype(np.int32)
    X_fam = sh['X_t1'][draw_loc]
    cos1_fam = np.asarray(sh['S15_t1_0'][draw_loc, 0], dtype=np.float32)
    ood_fam = sh['ood_t1'][draw_loc]
    cos1_p01 = sh['cos1_p01']

    novelty_mode = str(frozen['novelty_mode'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    fit_all_margin = None if frozen.get('fit_all_margin') is None else float(frozen['fit_all_margin'])
    min_grp = int(frozen['min_group_size'])
    target_room_size = int(frozen['target_room_size'])

    runs = {}
    for s in seeds:
        t0 = time.monotonic()
        if novelty_mode == 'gated_ood_ratio':
            raw_m = (cos1_fam < cos1_p01) | (ood_fam > ratio_thr)
            raw_loc = np.flatnonzero(raw_m).astype(np.int32)
            raw_flag = float(len(raw_loc) / len(X_fam))
            t_f0 = time.monotonic()
            if len(raw_loc) >= min_grp:
                k_cand = max(16, int(round(len(raw_loc) / 64.0)))
                C_cand = _gpu_emeans(X_fam[raw_loc], k_cand, seed=20269500 + s, epochs=3, tag=f'{tag_prefix}-g-s{s}')
                t_fit = time.monotonic() - t_f0
                t_fl0 = time.monotonic()
                g = lease(f'{tag_prefix}-gf-s{s}')
                try:
                    Ic, Sc = exact_topk_gpu(slice_arr(X_fam[raw_loc]), len(raw_loc), C_cand, k=1, tag=f'{tag_prefix}-gf')
                finally:
                    g.release()
                beats = Sc[:, 0] >= cos1_fam[raw_loc]
                cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
                keep_c = np.flatnonzero(cnt >= min_grp)
                t_filt = time.monotonic() - t_fl0
            else:
                k_cand, t_fit, t_filt = 0, 0.0, 0.0
                C_cand = np.zeros((0, 768), np.float32)
                keep_c = np.zeros(0, np.int64)
        else:
            raw_flag = 1.0
            k_cand = max(16, int(round(len(X_fam) / 64.0)))
            t_f0 = time.monotonic()
            C_cand = _gpu_emeans(X_fam, k_cand, seed=20269500 + s, epochs=3, tag=f'{tag_prefix}-fa-s{s}')
            t_fit = time.monotonic() - t_f0
            t_fl0 = time.monotonic()
            g = lease(f'{tag_prefix}-faf-s{s}')
            try:
                Ic, Sc = exact_topk_gpu(slice_arr(X_fam), len(X_fam), C_cand, k=1, tag=f'{tag_prefix}-faf')
            finally:
                g.release()
            cnt_beats, mean_gain, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_fam, len(C_cand))
            keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= float(fit_all_margin)))
            t_filt = time.monotonic() - t_fl0

        k_kept = int(len(keep_c))
        if k_kept > 0:
            C_nf = C_cand[keep_c]
            g = lease(f'{tag_prefix}-chk-s{s}')
            try:
                _, S_n = exact_topk_gpu(slice_arr(X_fam), len(X_fam), C_nf, k=1, tag=f'{tag_prefix}-chk')
            finally:
                g.release()
            on_new = S_n[:, 0] >= cos1_fam
            n_on_new = int(on_new.sum())
            new_rooms = max(1, int(round(n_on_new / target_room_size))) if n_on_new > 0 else 0
        else:
            n_on_new = 0
            new_rooms = 0

        rec = {
            'seed': int(s),
            'n_rows': 500_000,
            'raw_flag_rate': round(raw_flag, 4),
            'k_cand': int(k_cand),
            'k_kept_centroids': k_kept,
            'rows_on_new_centroids': n_on_new,
            'fam_on_new_share': round(n_on_new / 500_000.0, 5),
            'new_rooms_created': int(new_rooms),
            'fit_cand_s': round(t_fit, 2),
            'filt_s': round(t_filt, 2),
            'total_s': round(time.monotonic() - t0, 2),
            'settings_file': str(frozen_path),
            'settings_sha256': frozen_sha,
            'settings_used': snapshot_settings_used(
                frozen,
                novelty_mode=novelty_mode,
                novelty_ood_ratio_threshold=ratio_thr,
                fit_all_margin=fit_all_margin,
                min_group_size=min_grp,
                target_room_size=target_room_size,
            ),
        }
        verify_run_settings(rec, frozen_path, context=f'{tag_prefix}_s{s}')
        runs[f's{s}'] = rec
        log(f'{tag_prefix} s{s}: k_kept={k_kept} rows_on_new={n_on_new} ({100*rec["fam_on_new_share"]:.3f}%) new_rooms={new_rooms} fit={t_fit:.1f}s')

    return {
        'n_rows': 500_000,
        'seeds': list(seeds),
        'settings_file': str(frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': runs[f's{seeds[0]}']['settings_used'],
        'runs': runs,
        'zero_new_rooms_all_seeds': all(runs[f's{s}']['new_rooms_created'] == 0 for s in seeds),
        'max_new_rooms': max(runs[f's{s}']['new_rooms_created'] for s in seeds),
        'mean_fam_on_new_share': round(float(np.mean([runs[f's{s}']['fam_on_new_share'] for s in seeds])), 5),
        'mean_fit_cand_s': round(float(np.mean([runs[f's{s}']['fit_cand_s'] for s in seeds])), 2),
    }


def run_stage_t1() -> dict[str, Any]:
    out_p = R4_D2 / 't1_selection_summary.json'
    if out_p.exists() and R4B_FROZEN.exists():
        doc = json.loads(out_p.read_text())
        verify_run_settings(doc['gated_r4a_runs']['s0'], R4A_FROZEN, context='d2_t1_r4a')
        verify_run_settings(doc['fit_all_r4b_runs']['s0'], R4B_FROZEN, context='d2_t1_r4b')
        log('D2 Stage 1 (Tier 1) already done & verified')
        return doc

    R4_D2.mkdir(parents=True, exist_ok=True)
    cache_dir = R4_D2 / 't1_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    check_kernel()
    check_disk(forecast_gib=5.0, tag='r4_d2_t1')

    f4a, sha4a = load_frozen_settings(R4A_FROZEN)
    sh = load_tier1_shared()
    X_t1 = sh['X_t1']
    n1 = len(X_t1)
    cos1_t1 = np.asarray(sh['S15_t1_0'][:, 0], dtype=np.float32)
    t1_kind = sh['t1_kind']
    m_fam = t1_kind < 2
    m_fam_reg = t1_kind == 0
    m_fam_dbl = t1_kind == 1
    m_nov = t1_kind == 2

    # 1. Gated r4a baseline on Tier 1 (3 seeds) + 500K all-familiar batch (reuse verified diagnostic if present)
    diag004_p = R4_D2 / 't1_agg5pct_0p004_diagnostic.json'
    if diag004_p.exists():
        d_prev = json.loads(diag004_p.read_text())
        for s in SEEDS:
            verify_run_settings(d_prev['gated_r4a_runs'][f's{s}'], R4A_FROZEN, context=f'd2_reuse_r4a_s{s}')
            verify_run_settings(d_prev['all_familiar_500k_gated']['runs'][f's{s}'], R4A_FROZEN, context=f'd2_reuse_fam_r4a_s{s}')
        gated_runs = d_prev['gated_r4a_runs']
        fam500k_gated = d_prev['all_familiar_500k_gated']
        log('D2 T1: reused verified gated_r4a_runs and all_familiar_500k_gated from prior r4a run')
    else:
        gated_runs = {}
        for s in SEEDS:
            gated_runs[f's{s}'] = run_tier1_one_seed(sh, R4A_FROZEN, f4a, sha4a, seed=s, cache_dir=cache_dir, tag_prefix='d2_gated')
            gns = gated_runs[f's{s}']['scores']['new_novel']
            gsh = gated_runs[f's{s}']['shares']
            log(f'D2 T1 gated r4a s{s}: nov={gns["wide15"]}/{gns["wide100"]}/{gns["wide400"]} '
                f'fam_new={100*gsh["fam_all_on_new"]:.2f}% wit_new={100*gsh["withheld_on_new"]:.2f}% '
                f'fit={gated_runs[f"s{s}"]["timings"]["fit_cand_s"]}s')
        fam500k_gated = run_all_familiar_500k_check(sh, R4A_FROZEN, f4a, sha4a, seeds=SEEDS, tag_prefix='d2_fam500k_gated')

    # 2. Fit-all candidate centroids on ALL Tier 1 rows (seed 0) and sweep margin!
    t0_fc = time.monotonic()
    k_cand = max(16, int(round(n1 / 64.0)))
    cp0 = cache_dir / 'fa_cand_s0.npy'
    if not cp0.exists():
        C_cand_s0 = run_emeans_subproc(
            {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(T1 / 't1_pos.i32.npy')},
            k_cand, cp0, seed=20261130 + 0, epochs=3, tag='d2-t1-fa-s0',
        )
        t_fit_cand_s0 = time.monotonic() - t0_fc
    else:
        C_cand_s0 = np.load(cp0)
        fit_meta = json.loads(cp0.with_suffix('.fit.json').read_text()) if cp0.with_suffix('.fit.json').exists() else {}
        t_fit_cand_s0 = float(fit_meta.get('wall_s', 0.0))

    t0_fl = time.monotonic()
    g = lease('d2-t1-fa-filt-s0')
    try:
        Ic_s0, Sc_s0 = exact_topk_gpu(slice_arr(X_t1), n1, C_cand_s0, k=1, tag='d2-t1-fa-filt-s0')
    finally:
        g.release()
    t_filt_s0 = time.monotonic() - t0_fl

    cnt_beats, mean_gain, _ = compute_fit_all_candidates_stats(Ic_s0, Sc_s0, cos1_t1, len(C_cand_s0))
    min_grp = int(f4a['min_group_size'])

    def eval_margin(m: float) -> dict[str, Any]:
        keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= m))
        if len(keep_c) == 0:
            return {
                'margin': round(float(m), 4), 'k_kept': 0,
                'fam_all_on_new': 0.0, 'fam_reg_on_new': 0.0, 'fam_dbl_on_new': 0.0,
                'withheld_on_new': 0.0, 'pass1_rpc_est': 0.0,
            }
        C_nf_m = C_cand_s0[keep_c]
        g_m = lease(f'd2-sweep-{m:.3f}')
        try:
            _, S_nf = exact_topk_gpu(slice_arr(X_t1), n1, C_nf_m, k=1, tag=f'd2-sweep-{m:.3f}')
        finally:
            g_m.release()
        on_new = S_nf[:, 0] >= cos1_t1
        return {
            'margin': round(float(m), 4),
            'k_kept': int(len(keep_c)),
            'fam_all_on_new': round(float(on_new[m_fam].mean()), 5),
            'fam_reg_on_new': round(float(on_new[m_fam_reg].mean()), 5),
            'fam_dbl_on_new': round(float(on_new[m_fam_dbl].mean()), 5),
            'withheld_on_new': round(float(on_new[m_nov].mean()), 5),
            'pass1_rpc_est': round(float(on_new.sum() / len(keep_c)), 2),
        }

    coarse_grid = [0.000, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.060, 0.070, 0.080, 0.100, 0.120]
    curve_by_m = {}
    for m in coarse_grid:
        row = eval_margin(m)
        curve_by_m[row['margin']] = row
        log(f'D2 sweep margin={m:.3f}: k_kept={row["k_kept"]:5d} fam_new={100*row["fam_all_on_new"]:5.2f}% '
            f'(reg={100*row["fam_reg_on_new"]:5.2f}% dbl={100*row["fam_dbl_on_new"]:5.2f}%) wit_new={100*row["withheld_on_new"]:5.2f}%')

    # Refine to 0.001 resolution around first margin where BOTH fam_all < 5% AND fam_dbl < 5%
    # (so the three doubled domains are handled as splits of existing cells, not hidden behind the
    # 89.4%-weighted regular-familiar average). Also record the aggregate-only <5% crossing for full disclosure.
    first_agg = next((m for m in coarse_grid if curve_by_m[round(m, 4)]['fam_all_on_new'] < 0.05), None)
    if first_agg is not None and first_agg > 0.0:
        lo_a = max(0.0, first_agg - 0.005)
        for step_k in range(1, 5):
            mf = round(lo_a + step_k * 0.001, 4)
            if mf not in curve_by_m:
                curve_by_m[mf] = eval_margin(mf)

    first_pass = next(
        (m for m in coarse_grid if curve_by_m[round(m, 4)]['fam_all_on_new'] < 0.05 and curve_by_m[round(m, 4)]['fam_dbl_on_new'] < 0.05),
        None,
    )
    if first_pass is None:
        for m in [0.140, 0.160, 0.180, 0.200, 0.250]:
            row = eval_margin(m)
            curve_by_m[row['margin']] = row
            if row['fam_all_on_new'] < 0.05 and row['fam_dbl_on_new'] < 0.05 and first_pass is None:
                first_pass = m
                break
    assert first_pass is not None, 'No margin achieved < 5% familiar & doubled leakage on Tier 1!'
    if first_pass > 0.0:
        lo_m = max(0.0, first_pass - 0.005)
        for step_k in range(1, 5):
            mf = round(lo_m + step_k * 0.001, 4)
            if mf not in curve_by_m:
                row = eval_margin(mf)
                curve_by_m[mf] = row
                log(f'D2 refine margin={mf:.3f}: k_kept={row["k_kept"]:5d} fam_new={100*row["fam_all_on_new"]:5.2f}% dbl_new={100*row["fam_dbl_on_new"]:5.2f}% wit_new={100*row["withheld_on_new"]:5.2f}%')

    curve = [curve_by_m[k] for k in sorted(curve_by_m.keys())]
    chosen_row = next(r for r in curve if r['fam_all_on_new'] < 0.05 and r['fam_dbl_on_new'] < 0.05)
    chosen_margin = float(chosen_row['margin'])
    log(f'D2 CHOSEN MARGIN on Tier 1: {chosen_margin:.4f} (fam_new={100*chosen_row["fam_all_on_new"]:.2f}%, dbl_new={100*chosen_row["fam_dbl_on_new"]:.2f}%, wit_new={100*chosen_row["withheld_on_new"]:.2f}%)')

    # 3. Freeze frozen-settings-r4b.json programmatically from frozen-settings-r4a.json!
    f4b, sha4b, diff_a_to_b = create_frozen_settings(
        base_path=R4A_FROZEN,
        out_path=R4B_FROZEN,
        changes={
            'novelty_mode': 'fit_all',
            'fit_all_margin': chosen_margin,
        },
        version='round4b-fit-all-20261125',
        provenance={
            'step': 'D2 Tier 1 margin selection (plan-local-surgery-round4-20261125.md)',
            'selection_rule': (
                'Smallest margin on Tier 1 (0.001 resolution) where < 5% of BOTH aggregate familiar rows '
                'AND doubled-domain familiar rows end on new centroids (aggregate-only <5% gave 0.004, '
                'which left 34.1% of doubled-domain rows on new centroids and 1 stray room on 500K all-familiar).'
            ),
            'selected_margin': chosen_margin,
            't1_s0_fam_all_on_new': chosen_row['fam_all_on_new'],
            't1_s0_fam_dbl_on_new': chosen_row['fam_dbl_on_new'],
            't1_s0_withheld_on_new': chosen_row['withheld_on_new'],
        },
    )
    log(f'D2 froze {R4B_FROZEN.name} (sha256={sha4b[:16]}...) with fit_all_margin={chosen_margin}')

    # 4. Full 3-seed Tier 1 evaluation under frozen-settings-r4b.json
    fa_runs = {}
    for s in SEEDS:
        if s == 0:
            fa_runs['s0'] = run_tier1_one_seed(
                sh, R4B_FROZEN, f4b, sha4b, seed=0, cache_dir=cache_dir, tag_prefix='d2_fitall',
                C_cand_pre=C_cand_s0, Ic_pre=Ic_s0, Sc_pre=Sc_s0, fit_cand_s_pre=t_fit_cand_s0, filt_s_pre=t_filt_s0,
            )
            cp0.unlink(missing_ok=True)
            cp0.with_suffix('.spec.json').unlink(missing_ok=True)
            cp0.with_suffix('.fit.json').unlink(missing_ok=True)
        else:
            fa_runs[f's{s}'] = run_tier1_one_seed(sh, R4B_FROZEN, f4b, sha4b, seed=s, cache_dir=cache_dir, tag_prefix='d2_fitall')
        fns = fa_runs[f's{s}']['scores']['new_novel']
        fsh = fa_runs[f's{s}']['shares']
        log(f'D2 T1 fit-all r4b s{s}: nov={fns["wide15"]}/{fns["wide100"]}/{fns["wide400"]} '
            f'fam_new={100*fsh["fam_all_on_new"]:.2f}% wit_new={100*fsh["withheld_on_new"]:.2f}% '
            f'dbl_new={100*fsh["fam_dbl_on_new"]:.2f}% fit={fa_runs[f"s{s}"]["timings"]["fit_cand_s"]}s')

    # 5. All-familiar 500K batch check (3 seeds) under frozen-settings-r4b.json
    fam500k_fa = run_all_familiar_500k_check(sh, R4B_FROZEN, f4b, sha4b, seeds=SEEDS, tag_prefix='d2_fam500k_fitall')

    # Aggregate Tier 1 comparison & line check
    def _agg_t1(runs_d):
        return {
            'nov_wide15': round(float(np.mean([runs_d[f's{s}']['scores']['new_novel']['wide15'] for s in SEEDS])), 2),
            'nov_wide100': round(float(np.mean([runs_d[f's{s}']['scores']['new_novel']['wide100'] for s in SEEDS])), 2),
            'nov_wide400': round(float(np.mean([runs_d[f's{s}']['scores']['new_novel']['wide400'] for s in SEEDS])), 2),
            'nov_wide2000': round(float(np.mean([runs_d[f's{s}']['scores']['new_novel']['wide2000'] for s in SEEDS])), 2),
            'nov_B15': round(float(np.mean([runs_d[f's{s}']['scores']['new_novel']['B15'] for s in SEEDS])), 2),
            'fam_wide15': round(float(np.mean([runs_d[f's{s}']['scores']['new_familiar']['wide15'] for s in SEEDS])), 2),
            'fam_wide100': round(float(np.mean([runs_d[f's{s}']['scores']['new_familiar']['wide100'] for s in SEEDS])), 2),
            'fam_dbl_wide100': round(float(np.mean([runs_d[f's{s}']['scores_fine']['new_familiar_doubled']['wide100'] for s in SEEDS])), 2),
            'old_wide15': round(float(np.mean([runs_d[f's{s}']['scores']['old']['wide15'] for s in SEEDS])), 2),
            'old_wide100': round(float(np.mean([runs_d[f's{s}']['scores']['old']['wide100'] for s in SEEDS])), 2),
            'fam_all_on_new': round(float(np.mean([runs_d[f's{s}']['shares']['fam_all_on_new'] for s in SEEDS])), 4),
            'fam_reg_on_new': round(float(np.mean([runs_d[f's{s}']['shares']['fam_reg_on_new'] for s in SEEDS])), 4),
            'fam_dbl_on_new': round(float(np.mean([runs_d[f's{s}']['shares']['fam_dbl_on_new'] for s in SEEDS])), 4),
            'withheld_on_new': round(float(np.mean([runs_d[f's{s}']['shares']['withheld_on_new'] for s in SEEDS])), 4),
            'pass1_rpc': round(float(np.mean([runs_d[f's{s}']['counts']['pass1_rpc'] for s in SEEDS])), 2),
            'c3_fires': int(sum(int(runs_d[f's{s}']['counts']['c3_fired']) for s in SEEDS)),
            'new_rooms_mean': round(float(np.mean([runs_d[f's{s}']['counts']['new_rooms_created'] for s in SEEDS])), 1),
            'split_cells_mean': round(float(np.mean([runs_d[f's{s}']['counts']['k_split_cells'] for s in SEEDS])), 1),
            'doubled_maj_new_rooms_max': max(runs_d[f's{s}']['counts']['doubled_majority_new_rooms'] for s in SEEDS),
            'fit_cand_s_mean': round(float(np.mean([runs_d[f's{s}']['timings']['fit_cand_s'] for s in SEEDS])), 2),
            'filt_s_mean': round(float(np.mean([runs_d[f's{s}']['timings']['filt_s'] for s in SEEDS])), 2),
            'total_s_mean': round(float(np.mean([runs_d[f's{s}']['timings']['total_s'] for s in SEEDS])), 2),
        }

    g_agg = _agg_t1(gated_runs)
    f_agg = _agg_t1(fa_runs)
    d15 = round(f_agg['nov_wide15'] - g_agg['nov_wide15'], 2)
    d100 = round(f_agg['nov_wide100'] - g_agg['nov_wide100'], 2)
    d400 = round(f_agg['nov_wide400'] - g_agg['nov_wide400'], 2)
    t1_lines = {
        'fam_under_5pct': bool(f_agg['fam_all_on_new'] < 0.05),
        'withheld_ge_90pct': bool(f_agg['withheld_on_new'] >= 0.90),
        'scores_within_0p5_of_gated': bool(d15 >= -0.5 and d100 >= -0.5 and d400 >= -0.5),
        'deltas_vs_gated_15_100_400': [d15, d100, d400],
        'doubled_on_old_or_split_share': round(1.0 - f_agg['fam_dbl_on_new'], 4),
        'doubled_maj_new_rooms_max': int(f_agg['doubled_maj_new_rooms_max']),
        'doubled_handled_as_splits_gt90pct': bool(f_agg['fam_dbl_on_new'] < 0.10),
        'all_familiar_500k_zero_new_rooms': bool(fam500k_fa['zero_new_rooms_all_seeds']),
    }
    t1_lines['all_t1_lines_met'] = bool(
        t1_lines['fam_under_5pct']
        and t1_lines['withheld_ge_90pct']
        and t1_lines['scores_within_0p5_of_gated']
        and t1_lines['doubled_handled_as_splits_gt90pct']
        and t1_lines['all_familiar_500k_zero_new_rooms']
    )

    doc = {
        'r4a_file': str(R4A_FROZEN), 'r4a_sha256': sha4a,
        'r4b_file': str(R4B_FROZEN), 'r4b_sha256': sha4b,
        'diff_r4a_to_r4b': diff_a_to_b,
        'margin_curve_t1_s0': curve,
        'chosen_margin': chosen_margin,
        'gated_r4a_runs': gated_runs,
        'fit_all_r4b_runs': fa_runs,
        'gated_r4a_agg': g_agg,
        'fit_all_r4b_agg': f_agg,
        'all_familiar_500k_gated': fam500k_gated,
        'all_familiar_500k_fit_all': fam500k_fa,
        't1_lines': t1_lines,
    }
    out_p.write_text(json.dumps(doc, indent=1))
    log('D2 STAGE 1 (TIER 1) COMPLETE:', json.dumps(t1_lines, indent=1))
    return doc


def run_external_tier_pair(
    name: str,
    tier_dir: Path,
    pca_path: Path,
    meta_path: Path,
    lcol: str,
    arm2_ref: dict[str, Any],
    t0_data: dict[str, Any],
    f4a: dict[str, Any], sha4a: str,
    f4b: dict[str, Any], sha4b: str,
) -> dict[str, Any]:
    out_p = R4_D2 / 'external' / f'{name}_summary.json'
    if out_p.exists():
        doc = json.loads(out_p.read_text())
        verify_run_settings(doc['gated_r4a']['runs']['s0'], R4A_FROZEN, context=f'd2_ext_{name}_r4a')
        verify_run_settings(doc['fit_all_r4b']['runs']['s0'], R4B_FROZEN, context=f'd2_ext_{name}_r4b')
        log(f'D2 external {name} already done & verified')
        return doc

    out_p.parent.mkdir(parents=True, exist_ok=True)
    X1 = np.asarray(np.load(pca_path, mmap_mode='r'), dtype=np.float16)
    N0, N1 = len(t0_data['pos_t0']), len(X1)
    N_all = N0 + N1
    meta = pd.read_parquet(meta_path)
    vals = meta[lcol].fillna('__NA__').astype(str).to_numpy()
    _, codes = np.unique(vals, return_inverse=True)
    full_lab = np.full(N_all, -1, dtype=np.int32)
    full_lab[N0:] = codes.astype(np.int32)
    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])

    qz = np.load(tier_dir / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(tier_dir / 'truth_full.i32.npy')
    I15_t1_0 = np.load(tier_dir / 't1_on_t0_top15.i32.npy')
    S15_t1_0 = np.load(tier_dir / 't1_on_t0_sim15.f16.npy')

    C18_t0, W18_t0, rad_t0 = t0_data['C18_t0'], t0_data['W18_t0'], t0_data['rad_t0']
    C15_t0, W15_t0 = t0_data['C15_t0'], t0_data['W15_t0']
    K18_0 = len(C18_t0)
    pos_t0 = t0_data['pos_t0']
    node_room_t0, c18_mass_t0 = t0_data['node_room_t0'], t0_data['c18_mass_t0']
    rcen_t0, rrad_t0, rspaced_t0 = t0_data['rcen_t0'], t0_data['rrad_t0'], t0_data['rspaced_t0']
    n_r0 = len(rcen_t0)
    cos1_p01 = t0_data['cos1_p01']

    def _run_arm(arm_tag: str, fpath: Path, fdoc: dict, fsha: str) -> dict[str, Any]:
        spr = float(fdoc['spring_weight'])
        sp_scale = float(fdoc['spacing_scale'])
        sp_gap = float(fdoc['spacing_gap'])
        target_room_size = int(fdoc['target_room_size'])
        runs = {}
        for s in SEEDS:
            check_kernel()
            arr_out = apply_arrival_r4(
                X1, C18_t0, W18_t0, rad_t0, C15_t0, W15_t0, rcen_t0, rrad_t0,
                fdoc, cos1_p01, seed=s, tag=f'd2-{name}-{arm_tag}-s{s}',
                I15_cur_pre=I15_t1_0, S15_cur_pre=S15_t1_0,
            )
            C_app, W_app = arr_out['C_next'], arr_out['W_next']
            c0_t1 = arr_out['I15_app'][:, 0]
            app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
            nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
            nov_mass = int(app_mass[K18_0:].sum())
            if len(C_app) > K18_0 and nov_mass > 0:
                kn = max(4, int(round(nov_mass / target_room_size)))
                nl, _ = cut_rooms_kmeans(W_app[K18_0:], np.maximum(app_mass[K18_0:], 1), kn, seed=s)
                nr[K18_0:] = n_r0 + nl
                n_rooms_a = n_r0 + int(nl.max()) + 1
            else:
                n_rooms_a = n_r0
            _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_rooms_a)
            init_sp = rcen_a.copy(); init_sp[:n_r0] = rspaced_t0
            fm = np.zeros(n_rooms_a, bool); fm[:n_r0] = True
            rspaced_a = space_rooms_gpu(init_sp, rrad_a, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=init_sp.copy())
            pos_all = np.concatenate([pos_t0, arr_out['pos_arr']], 0)
            sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'd2-{name}-{arm_tag}-sc-s{s}')
            by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
            nov_q = q_group == 1
            by_g['new_novel'][f'purity15_{lcol}'] = round(100.0 * float((full_lab[sc['top15'][nov_q]] == full_lab[q_pos[nov_q], None]).mean()), 2)
            stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rspaced_a, np.arange(n_r0, dtype=np.int32))
            assert stab['t0_unmoved_share'] == 1.0
            rec = {
                'seed': int(s),
                'scores': by_g, 'stability': stab,
                'arrival_meta': arr_out['meta'],
                'new_rooms_created': int(n_rooms_a - n_r0),
                'timings': arr_out['timings'],
                'settings_file': str(fpath),
                'settings_sha256': fsha,
                'settings_used': snapshot_settings_used(
                    fdoc,
                    **{**arr_out['settings_used'], 'spring_weight': spr, 'spacing_scale': sp_scale, 'spacing_gap': sp_gap, 'target_room_size': target_room_size},
                ),
            }
            verify_run_settings(rec, fpath, context=f'd2_ext_{name}_{arm_tag}_s{s}')
            runs[f's{s}'] = rec
            ns = by_g['new_novel']
            log(f'D2 {name} {arm_tag} s{s}: W15/100/400={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]} '
                f'new_sh={arr_out["meta"]["new_centroid_share"]:.4f} rpc1={arr_out["meta"]["pass1_rpc"]} '
                f'c3={arr_out["meta"]["c3_fired"]} rooms={rec["new_rooms_created"]} fit={arr_out["timings"]["fit_cand_s"]}s')

        means = {
            m: round(float(np.mean([runs[f's{s}']['scores']['new_novel'][m] for s in SEEDS])), 2)
            for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'B15', f'purity15_{lcol}')
        }
        return {
            'settings_file': str(fpath), 'settings_sha256': fsha,
            'settings_used': runs['s0']['settings_used'],
            'runs': runs, 'means': means,
            'new_centroid_share_mean': round(float(np.mean([runs[f's{s}']['arrival_meta']['new_centroid_share'] for s in SEEDS])), 4),
            'pass1_rpc_mean': round(float(np.mean([runs[f's{s}']['arrival_meta']['pass1_rpc'] for s in SEEDS])), 2),
            'c3_fires': int(sum(int(runs[f's{s}']['arrival_meta']['c3_fired']) for s in SEEDS)),
            'new_rooms_mean': round(float(np.mean([runs[f's{s}']['new_rooms_created'] for s in SEEDS])), 1),
            'fit_cand_s_mean': round(float(np.mean([runs[f's{s}']['timings']['fit_cand_s'] for s in SEEDS])), 2),
            'total_s_mean': round(float(np.mean([runs[f's{s}']['timings']['total_s'] for s in SEEDS])), 2),
        }

    g_res = _run_arm('r4a_gated', R4A_FROZEN, f4a, sha4a)
    f_res = _run_arm('r4b_fitall', R4B_FROZEN, f4b, sha4b)
    doc = {
        'dataset': name, 'n_rows': int(N1), 'label_col': lcol,
        'arm2_ref': arm2_ref,
        'gated_r4a': g_res,
        'fit_all_r4b': f_res,
    }
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def run_stage_confirm(t1_doc: dict[str, Any]) -> dict[str, Any]:
    check_kernel()
    check_disk(forecast_gib=5.0, tag='r4_d2_confirm')
    t0_all = time.monotonic()

    f4a, sha4a = load_frozen_settings(R4A_FROZEN)
    f4b, sha4b = load_frozen_settings(R4B_FROZEN)
    t0_data = load_t0_19m_data()

    # Load read-only arm2 references for BL, RxRx1, RxRx3
    b4_ref = json.loads((OUT / 'r2' / 'b4_midrange' / 'b4_step23_summary.json').read_text())['bl_arm2_ft']['scores']['new_novel']
    rx1_ref = json.loads((T3 / 'rxrx1' / 'tier_summary.json').read_text())['arm2']['scores']['new_novel']
    rx3_ref = json.loads((T3 / 'rxrx3' / 'tier_summary.json').read_text())['arm2']['scores']['new_novel']

    ext_res = {}
    ext_specs = [
        ('bl250k', T2B, S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', 'subset', b4_ref),
        ('rxrx1', T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', 'cell_type', rx1_ref),
        ('rxrx3', T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', 'perturbation_type', rx3_ref),
    ]
    for name, tdir, pca_p, meta_p, lcol, a2ref in ext_specs:
        ext_res[name] = run_external_tier_pair(name, tdir, pca_p, meta_p, lcol, a2ref, t0_data, f4a, sha4a, f4b, sha4b)

    # Holdouts alone (fit-all r4b, 3 seeds) compared against D1 gated r4a
    hold_res = {}
    for name in HOLDOUTS:
        hold_res[name] = run_holdout_alone(
            name, R4B_FROZEN, f4b, sha4b, t0_data, R4_D2,
            run_tag_prefix='d2_fa', seeds=SEEDS, include_arm0=False,
        )

    # Both 7-dataset sequences (fit-all r4b, 3 seeds each) compared against D1 gated r4a
    seq_cache = load_seq_cache(t0_data)
    fwd_runs, rev_runs = {}, {}
    for s in SEEDS:
        fwd_runs[f's{s}'] = run_sequence_one_seed(
            'forward', FORWARD_SEQ, s, R4B_FROZEN, f4b, sha4b, t0_data, seq_cache,
            R4_D2 / 'sequences' / f'forward_s{s}.json', run_tag_prefix='d2_fa',
        )
        rev_runs[f's{s}'] = run_sequence_one_seed(
            'reverse', tuple(reversed(FORWARD_SEQ)), s, R4B_FROZEN, f4b, sha4b, t0_data, seq_cache,
            R4_D2 / 'sequences' / f'reverse_s{s}.json', run_tag_prefix='d2_fa',
        )
    seq_agg = aggregate_sequence_3seed(fwd_runs, rev_runs, t0_data, seeds=SEEDS)

    # Evaluate D2 lines across Tier 1, 5 far-novel datasets alone, and sequences!
    far_novel_checks = {}
    for name in ('rxrx1', 'rxrx3'):
        fa = ext_res[name]['fit_all_r4b']
        a2_15 = float(ext_res[name]['arm2_ref']['wide15'])
        gap15 = round(fa['means']['wide15'] - a2_15, 2)
        far_novel_checks[name] = {
            'new_centroid_share': fa['new_centroid_share_mean'],
            'ge_90pct_new': bool(fa['new_centroid_share_mean'] >= 0.90),
            'wide15': fa['means']['wide15'],
            'arm2_wide15': a2_15,
            'gap15_vs_arm2': gap15,
            'within_2pt_at_15': bool(gap15 >= -2.0),
            'met': bool(fa['new_centroid_share_mean'] >= 0.90 and gap15 >= -2.0),
        }
    for name in HOLDOUTS:
        hr = hold_res[name]
        new_sh = round(float(np.mean([hr['recipe_runs'][f's{s}']['arrival_meta']['new_centroid_share'] for s in SEEDS])), 4)
        gap15 = float(hr['line_check']['gap15_vs_arm2_ft'])
        far_novel_checks[name] = {
            'new_centroid_share': new_sh,
            'ge_90pct_new': bool(new_sh >= 0.90),
            'wide15': hr['recipe_means']['wide15'],
            'arm2_wide15': hr['arm2_ft']['scores']['new_novel']['wide15'],
            'gap15_vs_arm2': gap15,
            'within_2pt_at_15': bool(gap15 >= -2.0),
            'met': bool(new_sh >= 0.90 and gap15 >= -2.0),
        }

    # Scaling calculation to a 34M familiar batch (using measured Tier 1 3.77M & R3 C6 19.3M k=262k e-means)
    t1_g_fit = float(t1_doc['gated_r4a_agg']['fit_cand_s_mean'])
    t1_f_fit = float(t1_doc['fit_all_r4b_agg']['fit_cand_s_mean'])
    t1_g_filt = float(t1_doc['gated_r4a_agg']['filt_s_mean'])
    t1_f_filt = float(t1_doc['fit_all_r4b_agg']['filt_s_mean'])
    fam500_g_fit = float(t1_doc['all_familiar_500k_gated']['mean_fit_cand_s'])
    fam500_f_fit = float(t1_doc['all_familiar_500k_fit_all']['mean_fit_cand_s'])
    # R3 C6 measured 19.4M rows x k=262,144 (3 epochs) = 155.1 s in _emeans_worker.py
    # 34M familiar batch: k_cand = round(34M / 64) = 531,250 (~2.03x k, 1.75x N -> ~3.55x dot-product FLOPs -> ~550 s ~ 9.2 min for emeans + ~120 s for exact top-1 filter!)
    # Compare gated on 34M familiar: ~1-3% raw flag rate -> ~0.34-1.02M rows, k ~ 5K-16K -> ~5-15 s!
    scale_34m = {
        'basis_t1_3p77m_gated_fit_plus_filt_s': round(t1_g_fit + t1_g_filt, 2),
        'basis_t1_3p77m_fitall_fit_plus_filt_s': round(t1_f_fit + t1_f_filt, 2),
        't1_fitall_overhead_s': round((t1_f_fit + t1_f_filt) - (t1_g_fit + t1_g_filt), 2),
        'basis_fam500k_gated_fit_s': fam500_g_fit,
        'basis_fam500k_fitall_fit_s': fam500_f_fit,
        'basis_r3_19p4m_k262k_emeans_s': 155.1,
        'n_familiar_34m': 34_000_000,
        'k_cand_34m': 531_250,
        'est_34m_fitall_emeans_s': round(155.1 * (34.0 / 19.43) * (531250 / 262144), 1),
        'est_34m_fitall_filt_s': round(t1_f_filt * (34.0 / 3.7737) * (531250 / 58965), 1),
        'est_34m_gated_fit_plus_filt_s_at_2pct_flag': round(fam500_g_fit * (34.0 / 0.5) * 0.02 + 10.0, 1),
        'note': (
            'For 34M familiar rows, fit-all fits k=531,250 candidate centroids (all discarded!) taking ~9.2 min '
            'GPU e-means + ~2-4 min exact top-1 filtering (~11-13 min GPU total vs ~15-30 s for gated at ~2% flag rate; '
            'plus 531K x 768 fp32 = 1.63 GiB centroid VRAM, which still fits cleanly inside the 26 GiB GPU cap).'
        ),
    }

    all_far_met = all(v['met'] for v in far_novel_checks.values())
    t1_met = bool(t1_doc['t1_lines']['all_t1_lines_met'])
    seq_met = bool(seq_agg['order_line_met_le_2pt'] and seq_agg['non_interference_met'])
    adopt_fit_all = bool(t1_met and all_far_met and seq_met)

    d1_sum = json.loads((R4_D1 / 'd1_summary.json').read_text())
    verify_run_settings(d1_sum, R4A_FROZEN, context='d2_confirm_d1_ref')

    summary = {
        'step': 'D2',
        'settings_file': str(R4B_FROZEN),
        'settings_sha256': sha4b,
        'settings_used': hold_res[HOLDOUTS[0]]['settings_used'],
        'r4a_file': str(R4A_FROZEN),
        'r4a_sha256': sha4a,
        'wall_s': round(time.monotonic() - t0_all, 1),
        't1_selection': t1_doc,
        'external': ext_res,
        'holdouts_alone': hold_res,
        'sequences_agg': seq_agg,
        'far_novel_checks': far_novel_checks,
        'scaling_34m_familiar': scale_34m,
        'verdict': {
            't1_lines_met': t1_met,
            'far_novel_all_met': all_far_met,
            'sequences_order_and_non_interference_met': seq_met,
            'adopt_fit_all': adopt_fit_all,
            'recommended_settings_for_d3': str(R4B_FROZEN if adopt_fit_all else R4A_FROZEN),
        },
    }
    verify_run_settings(summary, R4B_FROZEN, context='d2_summary')
    (R4_D2 / 'd2_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r4-d2-confirm', summary['wall_s'], adopt_fit_all=adopt_fit_all)
    log('D2 CONFIRM COMPLETE:', json.dumps(summary['verdict'], indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['t1', 'confirm', 'all'], default='all')
    args = ap.parse_args()
    t1_doc = run_stage_t1()
    if args.stage in ('confirm', 'all'):
        run_stage_confirm(t1_doc)


if __name__ == '__main__':
    main()
