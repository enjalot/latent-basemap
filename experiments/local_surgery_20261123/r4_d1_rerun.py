"""Round 4 — D1: Rerun holdouts alone and 7-dataset sequences (3 seeds each) at intended threshold (1.15 / 2.0).

Loads `frozen-settings-r4a.json` via `r4_settings.load_frozen_settings`, logs `settings_file`,
`settings_sha256`, and `settings_used` on every run, and verifies them with `verify_run_settings`.

Scope:
  1. Each holdout alone (`nct_crc`, `gz2`, `nih_cxr`) onto 19.33M MONET, 3 seeds (`s0, s1, s2`):
     - `arm0` (frozen append — recomputed cleanly on exact same truth)
     - `r4a_recipe` (`frozen-settings-r4a.json`, 3 seeds)
     - `arm2_ft` (read-only reference from R3 `r3/c6_holdouts/alone/{name}/alone_summary.json`,
       since anchored rebuild is independent of novelty threshold / overload factor)
  2. Seven-dataset sequence in BOTH Forward and Reverse orders, 3 seeds (`s0, s1, s2`):
     - Reuses exact `r3/c6_holdouts/seq_truth_cache/t0_top21001_*.npy` (read-only)
     - Reports worst loss of an earlier arrival and Forward vs Reverse spread (`|Fwd - Rev|`)
       at 15, 100, 400 alongside Round 3's 1.35 run.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    M1,
    OUT,
    check_disk,
    check_kernel,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    cut_rooms_kmeans,
    place_rows_ms10,
    room_stats,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M
from experiments.local_surgery_20261123.r3_c2_rim import compute_radial_rank_and_open_sky
from experiments.local_surgery_20261123.r3_c4_whole_recipe import space_rooms_gpu
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import (
    FORWARD_SEQ,
    HOLDOUTS,
    R3_C6,
    _dataset_paths,
)
from experiments.local_surgery_20261123.r4_core import (
    apply_arrival_r4,
    c5_bucket_scores,
    idx_arr,
    slice_arr,
)
from experiments.local_surgery_20261123.r4_settings import (
    R4A_FROZEN,
    load_frozen_settings,
    snapshot_settings_used,
    verify_run_settings,
)

R4_D1 = OUT / 'r4' / 'd1_rerun'
SEEDS = (0, 1, 2)


def load_t0_19m_data() -> dict[str, Any]:
    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    return {
        'X0_mm': X0_mm,
        'q_old': np.load(T0_19M / 'q_old.i32.npy'),
        'C15_t0': np.load(M1 / 'levels' / '15' / 'centroids.npy').astype(np.float32),
        'W15_t0': np.load(T0_19M / 'w15_t0.npy').astype(np.float64),
        'C18_t0': np.load(M1 / 'levels' / '18' / 'centroids.npy').astype(np.float32),
        'W18_t0': np.load(T0_19M / 'w18_t0.npy').astype(np.float64),
        'rad_t0': np.load(T0_19M / 'c18_radii.f32.npy').astype(np.float32),
        'pos_t0': np.load(T0_19M / 'pos_t0.f32.npy'),
        'node_room_t0': rz0['node_room'].astype(np.int32),
        'c18_mass_t0': rz0['c18_mass'].astype(np.int64),
        'rcen_t0': rz0['rcen'].copy(),
        'rrad_t0': rz0['rrad'].copy(),
        'rspaced_t0': rz0['rspaced'].copy(),
        'rmass_t0': rz0['rmass'].copy(),
        'cos1_p01': float(json.loads((T0_19M / 't0_summary.json').read_text())['cos1_t0_p01']),
    }


def load_seq_cache(t0_data: dict[str, Any]) -> dict[str, Any]:
    X0_mm = t0_data['X0_mm']
    q_old = t0_data['q_old']
    X_by_ds = {}
    q_ds_idx = {}
    q_vec_parts = []
    cur_q = 0
    q_ds_idx['monet'] = (q_old, cur_q, cur_q + len(q_old))
    q_vec_parts.append(np.asarray(X0_mm[q_old], np.float32))
    cur_q += len(q_old)
    rng_q = np.random.default_rng(2026)
    for dk in FORWARD_SEQ:
        pca_p, _, _ = _dataset_paths(dk)
        Xd = np.asarray(np.load(pca_p, mmap_mode='r'), dtype=np.float16)
        X_by_ds[dk] = Xd
        ql = np.sort(rng_q.choice(len(Xd), min(1024, len(Xd)), replace=False)).astype(np.int32)
        q_ds_idx[dk] = (ql, cur_q, cur_q + len(ql))
        q_vec_parts.append(np.asarray(Xd[ql], np.float32))
        cur_q += len(ql)
    q_all_vecs = np.concatenate(q_vec_parts, axis=0)
    tdir = R3_C6 / 'seq_truth_cache'
    t0_ids = np.load(tdir / 't0_top21001_ids.i32.npy')
    t0_sims = np.load(tdir / 't0_top21001_sims.f32.npy')
    return {
        'X_by_ds': X_by_ds,
        'q_ds_idx': q_ds_idx,
        'q_all_vecs': q_all_vecs,
        't0_ids': t0_ids,
        't0_sims': t0_sims,
    }


def run_holdout_alone(
    name: str,
    frozen_path: Path,
    frozen: dict[str, Any],
    frozen_sha: str,
    t0_data: dict[str, Any],
    out_dir: Path,
    run_tag_prefix: str = 'd1',
    seeds: tuple[int, ...] = SEEDS,
    include_arm0: bool = True,
) -> dict[str, Any]:
    ddir = out_dir / 'alone' / name
    out_p = ddir / 'alone_summary.json'
    if out_p.exists():
        doc = json.loads(out_p.read_text())
        verify_run_settings(doc, frozen_path, context=f'{run_tag_prefix}_alone_{name}')
        log(f'{run_tag_prefix} alone {name} already done & verified')
        return doc
    ddir.mkdir(parents=True, exist_ok=True)
    t0_s = time.monotonic()

    pca_p, meta_p, lcol = _dataset_paths(name)
    X0_mm = t0_data['X0_mm']
    X1 = np.asarray(np.load(pca_p, mmap_mode='r'), dtype=np.float16)
    N0, N1 = len(X0_mm), len(X1)
    N_all = N0 + N1
    meta = pd.read_parquet(meta_p)

    q_old = t0_data['q_old']
    rng = np.random.default_rng(0)
    q_new_loc = np.sort(rng.choice(N1, min(1536, N1), replace=False)).astype(np.int32)
    q_pos = np.concatenate([q_old, N0 + q_new_loc]).astype(np.int32)
    q_group = np.concatenate([np.zeros(len(q_old), np.uint8), np.ones(len(q_new_loc), np.uint8)])

    # Reuse exact read-only truth and arm2_ft rebuild from Round 3 C6 (independent of surgery settings)
    r3_alone = json.loads((R3_C6 / 'alone' / name / 'alone_summary.json').read_text())
    tt_full = np.load(R3_C6 / 'alone' / name / 'truth_full.i32.npy')

    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    vals = meta[lcol].fillna('__NA__').astype(str).to_numpy()
    _, codes = np.unique(vals, return_inverse=True)
    full_lab = np.full(N_all, -1, dtype=np.int32)
    full_lab[N0:] = codes.astype(np.int32)

    C18_t0, W18_t0, rad_t0 = t0_data['C18_t0'], t0_data['W18_t0'], t0_data['rad_t0']
    C15_t0, W15_t0 = t0_data['C15_t0'], t0_data['W15_t0']
    K18_0 = len(C18_t0)
    pos_t0 = t0_data['pos_t0']
    node_room_t0, c18_mass_t0 = t0_data['node_room_t0'], t0_data['c18_mass_t0']
    rcen_t0, rrad_t0, rspaced_t0 = t0_data['rcen_t0'], t0_data['rrad_t0'], t0_data['rspaced_t0']
    n_r0 = len(rcen_t0)
    cos1_p01 = t0_data['cos1_p01']
    spr = float(frozen['spring_weight'])
    sp_scale = float(frozen['spacing_scale'])
    sp_gap = float(frozen['spacing_gap'])
    target_room_size = int(frozen['target_room_size'])

    def _summarize(pos_all, rspaced_a, rcen_a, rrad_a, new_room_start, tag):
        sc = score_map_gpu(pos_all, q_pos, tt_full, tag=tag)
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
        nov_q = q_group == 1
        ql = full_lab[q_pos[nov_q]]
        nl = full_lab[sc['top15'][nov_q]]
        by_g['new_novel'][f'purity15_{lcol}'] = round(100.0 * float((nl == ql[:, None]).mean()), 2)
        stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rspaced_a, np.arange(n_r0, dtype=np.int32))
        split = c5_bucket_scores(sc, q_group, tt_full, N0, target_gid=1)
        geom = None
        if len(rspaced_a) > new_room_start:
            geom = compute_radial_rank_and_open_sky(
                rspaced_a[new_room_start:], rspaced_a,
                rspaced_a[:n_r0], rrad_a[:n_r0], t0_data['rmass_t0'],
            )
        return {'scores': by_g, 'stability': stab, 'query_split': split, 'geom_c2': geom}

    # Pre-scan X1 against C18_t0 ONCE for arm0 and all 3 seeds (exact, deterministic)
    g = lease(f'{run_tag_prefix}-{name}-scan0')
    try:
        I15_t1_0, S15_t1_0 = exact_topk_gpu(slice_arr(X1), N1, C18_t0, k=int(frozen['chain_k']), tag=f'{run_tag_prefix}-{name}-scan0')
    finally:
        g.release()

    if include_arm0:
        pos_a0 = place_rows_ms10(I15_t1_0, idx_arr(X1), W18_t0, C18_t0, threads=12)
        res_arm0 = _summarize(np.concatenate([pos_t0, pos_a0], 0), rspaced_t0, rcen_t0, rrad_t0, n_r0 + 1, f'{run_tag_prefix}-{name}-arm0')
    else:
        res_arm0 = r3_alone['arm0']

    runs = {}
    for s in seeds:
        check_kernel()
        arr_out = apply_arrival_r4(
            X1, C18_t0, W18_t0, rad_t0, C15_t0, W15_t0, rcen_t0, rrad_t0,
            frozen, cos1_p01, seed=s, tag=f'{run_tag_prefix}-{name}-s{s}',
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
        home_t = init_sp.copy()
        fm = np.zeros(n_rooms_a, bool); fm[:n_r0] = True
        rspaced_a = space_rooms_gpu(init_sp, rrad_a, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=home_t)
        ev = _summarize(np.concatenate([pos_t0, arr_out['pos_arr']], 0), rspaced_a, rcen_a, rrad_a, n_r0, f'{run_tag_prefix}-{name}-s{s}')
        assert ev['stability']['t0_unmoved_share'] == 1.0
        ev['arrival_meta'] = arr_out['meta']
        ev['new_rooms_created'] = int(n_rooms_a - n_r0)
        ev['timings'] = arr_out['timings']
        ev['settings_file'] = str(frozen_path)
        ev['settings_sha256'] = frozen_sha
        ev['settings_used'] = snapshot_settings_used(
            frozen,
            **{**arr_out['settings_used'], 'spring_weight': spr, 'spacing_scale': sp_scale, 'spacing_gap': sp_gap, 'target_room_size': target_room_size},
        )
        verify_run_settings(ev, frozen_path, context=f'{run_tag_prefix}_alone_{name}_s{s}')
        runs[f's{s}'] = ev
        ns = ev['scores']['new_novel']
        log(f'{run_tag_prefix} alone {name} s{s}: W15/100/400={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]} '
            f'flag={arr_out["meta"]["raw_flag_rate"]:.3f} rpc1={arr_out["meta"]["pass1_rpc"]} c3={arr_out["meta"]["c3_fired"]} '
            f'exist_sh={arr_out["meta"]["existing_centroid_share"]:.4f} ({arr_out["timings"]["total_s"]}s)')

    means = {
        m: round(float(np.mean([runs[f's{s}']['scores']['new_novel'][m] for s in seeds])), 2)
        for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', f'purity15_{lcol}')
    }
    old_means = {
        m: round(float(np.mean([runs[f's{s}']['scores']['old'][m] for s in seeds])), 2)
        for m in ('wide15', 'wide100', 'wide400')
    }
    res_arm2_ft = r3_alone['arm2_ft']
    gap15_vs_a2 = round(means['wide15'] - res_arm2_ft['scores']['new_novel']['wide15'], 2)
    doc = {
        'dataset': name,
        'n_rows': int(N1),
        'label_col': lcol,
        'seeds': list(seeds),
        'wall_s': round(time.monotonic() - t0_s, 1),
        'settings_file': str(frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': runs[f's{seeds[0]}']['settings_used'],
        'arm0': res_arm0,
        'recipe_runs': runs,
        'recipe_means': means,
        'old_means': old_means,
        'arm2_ft': res_arm2_ft,
        'arm2_ft_source': str(R3_C6 / 'alone' / name / 'alone_summary.json'),
        'line_check': {
            'gap15_vs_arm2_ft': gap15_vs_a2,
            'within_2pt_at_15': bool(gap15_vs_a2 >= -2.0),
            'old_within_0p5_at_15_100': bool(
                abs(old_means['wide15'] - res_arm0['scores']['old']['wide15']) <= 0.5
                and abs(old_means['wide100'] - res_arm0['scores']['old']['wide100']) <= 0.5
            ),
            't0_all_unmoved': all(runs[f's{s}']['stability']['t0_unmoved_share'] == 1.0 for s in seeds),
        },
    }
    verify_run_settings(doc, frozen_path, context=f'{run_tag_prefix}_alone_{name}')
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def run_sequence_one_seed(
    order_name: str,
    order_list: tuple[str, ...],
    seed: int,
    frozen_path: Path,
    frozen: dict[str, Any],
    frozen_sha: str,
    t0_data: dict[str, Any],
    seq_cache: dict[str, Any],
    out_path: Path,
    run_tag_prefix: str = 'd1',
    save_end_state_dir: Path | None = None,
) -> dict[str, Any]:
    if out_path.exists() and (save_end_state_dir is None or (save_end_state_dir / 'arrival_manifest.json').exists()):
        doc = json.loads(out_path.read_text())
        verify_run_settings(doc, frozen_path, context=f'{run_tag_prefix}_seq_{order_name}_s{seed}')
        log(f'{run_tag_prefix} seq {order_name} s{seed} already done & verified')
        return doc

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0_s = time.monotonic()
    N0 = len(t0_data['pos_t0'])
    C_cur = t0_data['C18_t0'].copy()
    W_cur = t0_data['W18_t0'].copy()
    rad_cur = t0_data['rad_t0'].copy()
    C15_t0, W15_t0 = t0_data['C15_t0'], t0_data['W15_t0']
    pos_t0 = t0_data['pos_t0']
    node_room_cur = t0_data['node_room_t0'].copy()
    c_mass_cur = t0_data['c18_mass_t0'].copy()
    rcen_t0, rrad_t0, rspaced_t0 = t0_data['rcen_t0'], t0_data['rrad_t0'], t0_data['rspaced_t0']
    n_r0 = len(rcen_t0)
    rcen_cur, rrad_cur, rspaced_cur = rcen_t0.copy(), rrad_t0.copy(), rspaced_t0.copy()
    med_r0 = float(np.median(rrad_t0))
    cos1_p01 = t0_data['cos1_p01']
    spr = float(frozen['spring_weight'])
    sp_scale = float(frozen['spacing_scale'])
    sp_gap = float(frozen['spacing_gap'])
    target_room_size = int(frozen['target_room_size'])

    pos_arr_parts = []
    c0_arr_parts = []
    row_room_arr_parts = []
    X_arr_parts = []
    arrived_slices = {}
    arrived_rooms = {}
    arrived_order = []
    cur_global = N0

    q_ds_idx = seq_cache['q_ds_idx']
    q_all_vecs = seq_cache['q_all_vecs']
    t0_ids, t0_sims = seq_cache['t0_ids'], seq_cache['t0_sims']
    steps_out = []
    last_settings_used = None

    for step_i, ds_name in enumerate(order_list, start=1):
        check_kernel()
        ts_st = time.monotonic()
        X_ds = seq_cache['X_by_ds'][ds_name]
        n_ds = len(X_ds)
        K_prev = len(C_cur)
        n_rooms_prev = len(rcen_cur)

        arr_out = apply_arrival_r4(
            X_ds, C_cur, W_cur, rad_cur, C15_t0, W15_t0,
            rcen_cur, rrad_cur, frozen, cos1_p01, seed=seed,
            tag=f'{run_tag_prefix}-seq-{order_name}-s{seed}-{step_i}-{ds_name}',
        )
        C_cur, W_cur, rad_cur = arr_out['C_next'], arr_out['W_next'], arr_out['rad_next']
        pos_ds = arr_out['pos_arr']
        c0_ds = arr_out['I15_app'][:, 0]
        last_settings_used = snapshot_settings_used(
            frozen,
            **{**arr_out['settings_used'], 'spring_weight': spr, 'spacing_scale': sp_scale, 'spacing_gap': sp_gap, 'target_room_size': target_room_size},
        )

        c_mass_next = np.zeros(len(C_cur), np.int64)
        c_mass_next[:K_prev] = c_mass_cur
        np.add.at(c_mass_next, c0_ds, 1)
        c_mass_cur = c_mass_next

        nr_next = np.full(len(C_cur), -1, np.int32)
        nr_next[:K_prev] = node_room_cur
        k_new_c = len(C_cur) - K_prev
        if k_new_c > 0:
            nov_mass = int(c_mass_cur[K_prev:].sum())
            kn = max(4, int(round(nov_mass / target_room_size)))
            nl, _ = cut_rooms_kmeans(W_cur[K_prev:], np.maximum(c_mass_cur[K_prev:], 1), kn, seed=seed * 100 + step_i)
            nr_next[K_prev:] = n_rooms_prev + nl
            n_rooms_next = n_rooms_prev + int(nl.max()) + 1
        else:
            n_rooms_next = n_rooms_prev
        node_room_cur = nr_next
        arrived_rooms[ds_name] = (int(n_rooms_prev), int(n_rooms_next))

        rmass_cur, rcen_cur, rrad_cur = room_stats(W_cur, c_mass_cur, node_room_cur, n_rooms_next)
        init_sp = rcen_cur.copy()
        init_sp[:n_rooms_prev] = rspaced_cur
        home_t = init_sp.copy()
        home_t[:n_r0] = rspaced_t0
        fm = np.zeros(n_rooms_next, bool); fm[:n_r0] = True
        rspaced_cur = space_rooms_gpu(init_sp, rrad_cur, scale=sp_scale, gap=sp_gap, fixed_mask=fm, spring_weight=spr, home_targets=home_t)

        arrived_slices[ds_name] = (int(cur_global), int(cur_global + n_ds))
        cur_global += n_ds
        arrived_order.append(ds_name)
        pos_arr_parts.append(pos_ds)
        c0_arr_parts.append(c0_ds)
        row_room_arr_parts.append(node_room_cur[c0_ds].astype(np.int32))
        X_arr_parts.append(X_ds)

        active_keys = ['monet'] + arrived_order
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

        X_arr_cat = np.concatenate(X_arr_parts, axis=0)
        n_pres_step = N0 + len(X_arr_cat)
        n_true_step = max(10000, int(n_pres_step * 0.001))
        nq_act = len(q_pos_act)
        k_tt = n_true_step + 1
        g = lease(f'{run_tag_prefix}-seq-tt-{order_name}-s{seed}-{step_i}')
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            device = torch.device('cuda')
            Q = torch.from_numpy(q_all_vecs[q_all_idx].astype(np.float32)).to(device)
            Q = torch.nn.functional.normalize(Q, dim=1)
            best_s = torch.from_numpy(t0_sims[q_all_idx, :k_tt].astype(np.float32)).to(device)
            best_i = torch.from_numpy(t0_ids[q_all_idx, :k_tt].astype(np.int32)).to(device)
            chunk = 131072
            for a in range(0, len(X_arr_cat), chunk):
                b = min(len(X_arr_cat), a + chunk)
                xb = torch.from_numpy(np.asarray(X_arr_cat[a:b], np.float32)).to(device)
                xb = torch.nn.functional.normalize(xb, dim=1)
                sc = Q @ xb.t()
                kc = min(k_tt, b - a)
                cs, ci = torch.topk(sc, k=kc, dim=1)
                ci = ci.to(torch.int32) + (N0 + a)
                comb_s = torch.cat([best_s, cs], dim=1)
                comb_i = torch.cat([best_i, ci], dim=1)
                best_s, idx = torch.topk(comb_s, k=k_tt, dim=1)
                best_i = torch.gather(comb_i, 1, idx)
            ids_np = best_i.cpu().numpy()
            del Q, best_s, best_i
            torch.cuda.empty_cache()
        finally:
            g.release()
        tt_step = np.empty((nq_act, n_true_step), dtype=np.int32)
        for i in range(nq_act):
            row = ids_np[i][ids_np[i] != q_pos_act[i]]
            tt_step[i] = row[:n_true_step]

        pos_pres = np.concatenate([pos_t0] + pos_arr_parts, axis=0)
        sc_step = score_map_gpu(pos_pres, q_pos_act, tt_step, tag=f'{run_tag_prefix}-seq-sc-{order_name}-s{seed}-{step_i}')
        scores_by_ds = {}
        for qi_k, dk in enumerate(active_keys):
            m = q_ds_id == qi_k
            scores_by_ds[dk] = {
                **{f'wide{k}': round(100.0 * float(sc_step['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
                'B15': round(100.0 * float(sc_step['b15'][m].mean()), 2),
            }

        stab = stability_metrics(pos_t0, pos_pres[:N0], rspaced_t0, rrad_t0, rspaced_cur, np.arange(n_r0, dtype=np.int32))
        assert stab['t0_unmoved_share'] == 1.0

        reg_centers = {}
        reg_monet_nn5 = {}
        t0_tree = cKDTree(rspaced_cur[:n_r0])
        for dk in arrived_order:
            ra, rb = arrived_rooms[dk]
            if rb > ra:
                ctr = rspaced_cur[ra:rb].mean(axis=0)
                reg_centers[dk] = ctr.tolist()
                _, nn5 = t0_tree.query(ctr, k=5)
                reg_monet_nn5[dk] = [int(x) for x in nn5]
            else:
                reg_centers[dk] = None
                reg_monet_nn5[dk] = []

        dist_to_earlier = {}
        if reg_centers[ds_name] is not None:
            c_new = np.asarray(reg_centers[ds_name])
            for prev_ds in arrived_order[:-1]:
                if reg_centers[prev_ds] is not None:
                    dist_to_earlier[prev_ds] = round(float(np.linalg.norm(c_new - np.asarray(reg_centers[prev_ds])) / med_r0), 2)

        t0_hit_rooms = sorted(set(int(r) for r in node_room_cur[c0_ds] if r < n_r0))
        rec = {
            'step': step_i,
            'arrived': ds_name,
            'arrival_meta': arr_out['meta'],
            'timings': arr_out['timings'],
            'rooms_added': int(n_rooms_next - n_rooms_prev),
            'rooms_total': int(n_rooms_next),
            'monet_rooms_receiving_rows': int(len(t0_hit_rooms)),
            'scores_by_dataset': scores_by_ds,
            'stability_vs_r0': stab,
            'dist_to_earlier_regions_rad': dist_to_earlier,
            'region_centers': reg_centers,
            'region_monet_nn5': reg_monet_nn5,
            'wall_s': round(time.monotonic() - ts_st, 1),
        }
        steps_out.append(rec)
        ds_s = scores_by_ds[ds_name]
        log(f'{run_tag_prefix} seq [{order_name} s{seed}] {step_i}/7 ({ds_name}): '
            f'W15/100/400={ds_s["wide15"]}/{ds_s["wide100"]}/{ds_s["wide400"]} '
            f'flag={arr_out["meta"]["raw_flag_rate"]:.3f} rpc1={arr_out["meta"]["pass1_rpc"]} '
            f'c3={arr_out["meta"]["c3_fired"]} rooms+={n_rooms_next - n_rooms_prev} ({rec["wall_s"]:.0f}s)')

    max_loss_15, max_loss_100 = 0.0, 0.0
    drift_by_ds = {}
    for idx_a, dk in enumerate(order_list):
        s_init = steps_out[idx_a]['scores_by_dataset'][dk]
        s_end = steps_out[-1]['scores_by_dataset'][dk]
        worst15 = min(steps_out[j]['scores_by_dataset'][dk]['wide15'] - s_init['wide15'] for j in range(idx_a, len(order_list)))
        worst100 = min(steps_out[j]['scores_by_dataset'][dk]['wide100'] - s_init['wide100'] for j in range(idx_a, len(order_list)))
        drift_by_ds[dk] = {
            'arrival_step': idx_a + 1,
            'init_15_100_400': [s_init['wide15'], s_init['wide100'], s_init['wide400']],
            'end_15_100_400': [s_end['wide15'], s_end['wide100'], s_end['wide400']],
            'delta_end_15_100_400': [round(s_end['wide15'] - s_init['wide15'], 2), round(s_end['wide100'] - s_init['wide100'], 2), round(s_end['wide400'] - s_init['wide400'], 2)],
            'worst_drop_15': round(worst15, 2),
            'worst_drop_100': round(worst100, 2),
        }
        max_loss_15 = max(max_loss_15, -worst15)
        max_loss_100 = max(max_loss_100, -worst100)

    if save_end_state_dir is not None:
        save_end_state_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_end_state_dir / 'node_room.i32.npy', node_room_cur)
        np.save(save_end_state_dir / 'rmass.i64.npy', rmass_cur)
        np.save(save_end_state_dir / 'rcen.f64.npy', rcen_cur)
        np.save(save_end_state_dir / 'rrad.f64.npy', rrad_cur)
        np.save(save_end_state_dir / 'rspaced.f64.npy', rspaced_cur)
        np.save(save_end_state_dir / 'pos_arrivals.f32.npy', np.concatenate(pos_arr_parts, axis=0))
        np.save(save_end_state_dir / 'c0_arrivals.i32.npy', np.concatenate(c0_arr_parts, axis=0))
        np.save(save_end_state_dir / 'row_room_arrivals.i32.npy', np.concatenate(row_room_arr_parts, axis=0))
        touched_per_step = {
            ds_k: sorted(set(int(r) for r in node_room_cur[c0_k] if r < n_r0))
            for ds_k, c0_k in zip(order_list, c0_arr_parts)
        }
        manifest = {
            'order': list(order_list),
            'seed': int(seed),
            'settings_file': str(frozen_path),
            'settings_sha256': frozen_sha,
            'settings_used': last_settings_used,
            'n_monet_rows': int(N0),
            'n_monet_rooms': int(n_r0),
            'n_total_rooms': int(len(rspaced_cur)),
            'arrived_slices': arrived_slices,
            'arrived_rooms': arrived_rooms,
            'touched_monet_rooms_by_dataset': touched_per_step,
            'region_centers': steps_out[-1]['region_centers'],
            'region_monet_nn5': steps_out[-1]['region_monet_nn5'],
        }
        verify_run_settings(manifest, frozen_path, context=f'{run_tag_prefix}_end_state')
        (save_end_state_dir / 'arrival_manifest.json').write_text(json.dumps(manifest, indent=1))

    doc = {
        'order_name': order_name,
        'order': list(order_list),
        'seed': int(seed),
        'wall_s': round(time.monotonic() - t0_s, 1),
        'settings_file': str(frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': last_settings_used,
        'steps': steps_out,
        'drift_by_dataset': drift_by_ds,
        'max_earlier_loss_15': round(max_loss_15, 2),
        'max_earlier_loss_100': round(max_loss_100, 2),
        'seq_line_met_le_1pt': bool(max_loss_15 <= 1.0 and max_loss_100 <= 1.0),
    }
    verify_run_settings(doc, frozen_path, context=f'{run_tag_prefix}_seq_{order_name}_s{seed}')
    out_path.write_text(json.dumps(doc, indent=1))
    return doc


def aggregate_sequence_3seed(
    fwd_runs: dict[str, dict],
    rev_runs: dict[str, dict],
    t0_data: dict[str, Any],
    seeds: tuple[int, ...] = SEEDS,
) -> dict[str, Any]:
    med_r0 = float(np.median(t0_data['rrad_t0']))
    per_ds = {}
    max_order_diff_15 = 0.0
    max_order_diff_15_end = 0.0
    for dk in FORWARD_SEQ:
        f_init15, f_init100, f_init400 = [], [], []
        f_end15, f_end100, f_end400 = [], [], []
        f_flag, f_rpc, f_c3, f_ex = [], [], [], []
        f_w15, f_w100 = [], []
        r_init15, r_init100, r_init400 = [], [], []
        r_end15, r_end100, r_end400 = [], [], []
        r_flag, r_rpc, r_c3, r_ex = [], [], [], []
        r_w15, r_w100 = [], []
        jacc = []
        for s in seeds:
            fr = fwd_runs[f's{s}']
            rr = rev_runs[f's{s}']
            fs = next(x for x in fr['steps'] if x['arrived'] == dk)
            rs = next(x for x in rr['steps'] if x['arrived'] == dk)
            fd = fr['drift_by_dataset'][dk]
            rd = rr['drift_by_dataset'][dk]
            f_init15.append(fd['init_15_100_400'][0]); f_init100.append(fd['init_15_100_400'][1]); f_init400.append(fd['init_15_100_400'][2])
            f_end15.append(fd['end_15_100_400'][0]); f_end100.append(fd['end_15_100_400'][1]); f_end400.append(fd['end_15_100_400'][2])
            f_flag.append(fs['arrival_meta']['raw_flag_rate']); f_rpc.append(fs['arrival_meta']['pass1_rpc'])
            f_c3.append(int(fs['arrival_meta']['c3_fired'])); f_ex.append(fs['arrival_meta']['existing_centroid_share'])
            f_w15.append(fd['worst_drop_15']); f_w100.append(fd['worst_drop_100'])

            r_init15.append(rd['init_15_100_400'][0]); r_init100.append(rd['init_15_100_400'][1]); r_init400.append(rd['init_15_100_400'][2])
            r_end15.append(rd['end_15_100_400'][0]); r_end100.append(rd['end_15_100_400'][1]); r_end400.append(rd['end_15_100_400'][2])
            r_flag.append(rs['arrival_meta']['raw_flag_rate']); r_rpc.append(rs['arrival_meta']['pass1_rpc'])
            r_c3.append(int(rs['arrival_meta']['c3_fired'])); r_ex.append(rs['arrival_meta']['existing_centroid_share'])
            r_w15.append(rd['worst_drop_15']); r_w100.append(rd['worst_drop_100'])

            s1 = set(fr['steps'][-1]['region_monet_nn5'].get(dk, []))
            s2 = set(rr['steps'][-1]['region_monet_nn5'].get(dk, []))
            jacc.append(len(s1 & s2) / max(len(s1 | s2), 1))

        diff15_init = round(abs(float(np.mean(f_init15)) - float(np.mean(r_init15))), 2)
        diff15_end = round(abs(float(np.mean(f_end15)) - float(np.mean(r_end15))), 2)
        diff100_end = round(abs(float(np.mean(f_end100)) - float(np.mean(r_end100))), 2)
        diff400_end = round(abs(float(np.mean(f_end400)) - float(np.mean(r_end400))), 2)
        max_order_diff_15 = max(max_order_diff_15, diff15_init)
        max_order_diff_15_end = max(max_order_diff_15_end, diff15_end)
        per_ds[dk] = {
            'fwd_init_15_100_400': [round(float(np.mean(f_init15)), 2), round(float(np.mean(f_init100)), 2), round(float(np.mean(f_init400)), 2)],
            'fwd_end_15_100_400': [round(float(np.mean(f_end15)), 2), round(float(np.mean(f_end100)), 2), round(float(np.mean(f_end400)), 2)],
            'fwd_flag_mean': round(float(np.mean(f_flag)), 4),
            'fwd_rpc1_mean': round(float(np.mean(f_rpc)), 1),
            'fwd_c3_fires': int(sum(f_c3)),
            'fwd_exist_share_mean': round(float(np.mean(f_ex)), 4),
            'fwd_worst_drop_15_min': round(float(min(f_w15)), 2),
            'fwd_worst_drop_100_min': round(float(min(f_w100)), 2),
            'rev_init_15_100_400': [round(float(np.mean(r_init15)), 2), round(float(np.mean(r_init100)), 2), round(float(np.mean(r_init400)), 2)],
            'rev_end_15_100_400': [round(float(np.mean(r_end15)), 2), round(float(np.mean(r_end100)), 2), round(float(np.mean(r_end400)), 2)],
            'rev_flag_mean': round(float(np.mean(r_flag)), 4),
            'rev_rpc1_mean': round(float(np.mean(r_rpc)), 1),
            'rev_c3_fires': int(sum(r_c3)),
            'rev_exist_share_mean': round(float(np.mean(r_ex)), 4),
            'rev_worst_drop_15_min': round(float(min(r_w15)), 2),
            'rev_worst_drop_100_min': round(float(min(r_w100)), 2),
            'order_abs_diff_15_init': diff15_init,
            'order_abs_diff_15_end': diff15_end,
            'order_abs_diff_100_end': diff100_end,
            'order_abs_diff_400_end': diff400_end,
            'nn5_jaccard_mean': round(float(np.mean(jacc)), 3),
        }

    # Pairwise region distance Spearman correlation (averaged across seeds)
    rhos = []
    for s in seeds:
        fe = fwd_runs[f's{s}']['steps'][-1]['region_centers']
        re = rev_runs[f's{s}']['steps'][-1]['region_centers']
        df, dr = [], []
        for i in range(len(FORWARD_SEQ)):
            for j in range(i + 1, len(FORWARD_SEQ)):
                a, b = FORWARD_SEQ[i], FORWARD_SEQ[j]
                if fe[a] and fe[b] and re[a] and re[b]:
                    df.append(float(np.linalg.norm(np.asarray(fe[a]) - np.asarray(fe[b])) / med_r0))
                    dr.append(float(np.linalg.norm(np.asarray(re[a]) - np.asarray(re[b])) / med_r0))
        rhos.append(float(spearmanr(df, dr).statistic) if len(df) >= 3 else 0.0)

    fwd_max_loss_15 = max(fwd_runs[f's{s}']['max_earlier_loss_15'] for s in seeds)
    fwd_max_loss_100 = max(fwd_runs[f's{s}']['max_earlier_loss_100'] for s in seeds)
    rev_max_loss_15 = max(rev_runs[f's{s}']['max_earlier_loss_15'] for s in seeds)
    rev_max_loss_100 = max(rev_runs[f's{s}']['max_earlier_loss_100'] for s in seeds)
    return {
        'per_dataset': per_ds,
        'fwd_max_earlier_loss_15': round(fwd_max_loss_15, 2),
        'fwd_max_earlier_loss_100': round(fwd_max_loss_100, 2),
        'rev_max_earlier_loss_15': round(rev_max_loss_15, 2),
        'rev_max_earlier_loss_100': round(rev_max_loss_100, 2),
        'non_interference_met': bool(max(fwd_max_loss_15, rev_max_loss_15) <= 1.0 and max(fwd_max_loss_100, rev_max_loss_100) <= 1.0),
        'max_order_abs_diff_15_init': round(max_order_diff_15, 2),
        'max_order_abs_diff_15_end': round(max_order_diff_15_end, 2),
        'order_line_met_le_2pt': bool(max_order_diff_15_end <= 2.0 and max_order_diff_15 <= 2.0),
        'pairwise_region_dist_spearman_mean': round(float(np.mean(rhos)), 4),
        'fwd_disp_p95_mean': round(float(np.mean([fwd_runs[f's{s}']['steps'][-1]['stability_vs_r0']['room_disp_p95_radii'] for s in seeds])), 3),
        'rev_disp_p95_mean': round(float(np.mean([rev_runs[f's{s}']['steps'][-1]['stability_vs_r0']['room_disp_p95_radii'] for s in seeds])), 3),
    }


def main():
    t0_all = time.monotonic()
    R4_D1.mkdir(parents=True, exist_ok=True)
    check_kernel()
    check_disk(forecast_gib=4.0, tag='r4_d1')

    frozen, frozen_sha = load_frozen_settings(R4A_FROZEN)
    log(f'D1 loaded {R4A_FROZEN.name} (sha256={frozen_sha[:16]}...): thr={frozen["novelty_ood_ratio_threshold"]}, ov={frozen["overload_factor"]}')

    t0_data = load_t0_19m_data()

    # Part 1: Each holdout alone (3 seeds)
    alone_res = {}
    for name in HOLDOUTS:
        alone_res[name] = run_holdout_alone(name, R4A_FROZEN, frozen, frozen_sha, t0_data, R4_D1, run_tag_prefix='d1', seeds=SEEDS)

    # Part 2: Seven-dataset sequence in Forward and Reverse orders (3 seeds each)
    seq_cache = load_seq_cache(t0_data)
    fwd_runs = {}
    rev_runs = {}
    for s in SEEDS:
        fwd_runs[f's{s}'] = run_sequence_one_seed(
            'forward', FORWARD_SEQ, s, R4A_FROZEN, frozen, frozen_sha, t0_data, seq_cache,
            R4_D1 / 'sequences' / f'forward_s{s}.json', run_tag_prefix='d1',
        )
        rev_runs[f's{s}'] = run_sequence_one_seed(
            'reverse', tuple(reversed(FORWARD_SEQ)), s, R4A_FROZEN, frozen, frozen_sha, t0_data, seq_cache,
            R4_D1 / 'sequences' / f'reverse_s{s}.json', run_tag_prefix='d1',
        )

    seq_agg = aggregate_sequence_3seed(fwd_runs, rev_runs, t0_data, seeds=SEEDS)

    # Baseline check for the new order-spread <= 2.0 line on Round 3's 1.35 run
    r3_c6 = json.loads((R3_C6 / 'c6_summary.json').read_text())
    r3_order_diffs = {}
    for dk in FORWARD_SEQ:
        f_init = r3_c6['sequence_forward']['drift_by_dataset'][dk]['init_15_100_400'][0]
        r_init = r3_c6['sequence_reverse']['drift_by_dataset'][dk]['init_15_100_400'][0]
        f_end = r3_c6['sequence_forward']['drift_by_dataset'][dk]['end_15_100_400'][0]
        r_end = r3_c6['sequence_reverse']['drift_by_dataset'][dk]['end_15_100_400'][0]
        r3_order_diffs[dk] = {
            'r3_fwd_init15': f_init, 'r3_rev_init15': r_init, 'r3_abs_diff_init15': round(abs(f_init - r_init), 2),
            'r3_fwd_end15': f_end, 'r3_rev_end15': r_end, 'r3_abs_diff_end15': round(abs(f_end - r_end), 2),
        }
    r3_max_diff = max(v['r3_abs_diff_init15'] for v in r3_order_diffs.values())

    summary = {
        'step': 'D1',
        'protocol_note': 'Rerun after Round 3 protocol error (frozen-settings-r3.json carried 1.35/2.5 instead of 1.15/2.0). Holdouts were seen once at 1.35; nothing was tuned between runs.',
        'settings_file': str(R4A_FROZEN),
        'settings_sha256': frozen_sha,
        'settings_used': alone_res[HOLDOUTS[0]]['settings_used'],
        'seeds': list(SEEDS),
        'wall_s': round(time.monotonic() - t0_all, 1),
        'alone': alone_res,
        'sequences_agg': seq_agg,
        'r3_baseline_order_spread_check': {
            'per_dataset': r3_order_diffs,
            'r3_max_abs_diff_15_init': round(r3_max_diff, 2),
            'line_can_fail_on_r3': bool(r3_max_diff > 2.0),
        },
    }
    verify_run_settings(summary, R4A_FROZEN, context='d1_summary')
    (R4_D1 / 'd1_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r4-d1-rerun', summary['wall_s'], seeds=len(SEEDS))
    log('D1 COMPLETE:', json.dumps({
        'wall_s': summary['wall_s'],
        'alone_lines': {k: v['line_check'] for k, v in alone_res.items()},
        'seq_non_interference': seq_agg['non_interference_met'],
        'seq_max_order_diff_15': seq_agg['max_order_abs_diff_15_init'],
        'seq_order_line_met': seq_agg['order_line_met_le_2pt'],
    }, indent=1))


if __name__ == '__main__':
    main()
