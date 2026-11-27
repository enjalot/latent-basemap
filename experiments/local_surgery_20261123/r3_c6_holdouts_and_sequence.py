"""Round 3 — C6: Unseen Holdouts (alone) & Multi-Domain Arrivals in Sequence (forward & reverse).

Strictly reads `/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-r3.json`
(frozen after C1–C4, recording its exact SHA-256 hash) BEFORE touching any holdout dataset.
Holdouts are touched ONCE; nothing is tuned on them.

Part 1 — Each holdout alone (`nct_crc`, `gz2`, `nih_cxr`) onto 19.33M MONET:
  - `arm0`: frozen append (place directly on MONET C18_t0 / W18_t0)
  - `r3_recipe`: full frozen Round 3 recipe (3 paired seeds `s0, s1, s2`), reporting:
      * standard scores (`old`, `new_novel`: W@15, 100, 400, 2000, 10000, B15, R01, label purity@15)
      * stability (`t0_unmoved_share == 1.0`, `room_disp_p95_radii`, `room_nn5_kept`)
      * C2 geometry (`radial_rank_med`, `open_sky_med`)
      * C3 undersupply trigger (`pass1_rpc`, `c3_fired`)
      * C5-style query split (`all_holdout_true100`, `mixed_light_1_20`, `mixed_heavy_gt20`)
  - `arm2_ft`: anchored rebuild (refit 2^15 + 2^18 on 19.33M + holdout, fine-tune H2 top net with
    anchored MSE on C15_t0 as in Round 2 B4, chain + place all rows).

Part 2 — Arrivals in sequence onto ONE 19.33M MONET map:
  - Forward order (7 arrivals, exact plan order):
      1. `bl250k`    (250,000)
      2. `rxrx1`     (125,510)
      3. `nct_crc`   (100,000 — first holdout)
      4. `rxrx3`     (222,601)
      5. `prelinger` (23,125)
      6. `gz2`       (172,377)
      7. `nih_cxr`   (~55,290)
  - Reverse order: exact reverse of the 7 datasets above.
  - After EVERY arrival t = 1..7:
      * Exact top-10,000 truth over all present rows (19.33M + arrivals 1..t) via cached T0 top-10,001 merge.
      * Score MONET (`old`) AND every dataset already on the map (`<= 1.0 pt` loss line at 15 & 100!).
      * Track existing-room displacement (`home` spring), pairwise distances among arriving regions,
        and nearest-5 MONET rooms for each arriving region.
  - End comparison (forward vs reverse):
      * Jaccard overlap of nearest-5 MONET rooms per arriving dataset
      * Spearman rank correlation of pairwise distances among the 7 arriving regions
  - Save complete `forward_end_state/` for C7 selective hunt world build!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    H2_MODEL,
    M1,
    OUT,
    S0,
    check_disk,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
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
)
from experiments.local_surgery_20261123.s2b_s3_external import (
    T0_19M,
    _concat_reader,
    _concat_slice_reader,
    _m1_slice_reader,
)
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r2_b4_fair_rebuild_and_split import finetune_top_network_anchored
from experiments.local_surgery_20261123.r3_c2_rim import compute_radial_rank_and_open_sky
from experiments.local_surgery_20261123.r3_c3_undersupply import _build_top_up_children
from experiments.local_surgery_20261123.r3_c4_whole_recipe import _gpu_emeans, space_rooms_gpu

R3_HOLD = OUT / 'r3' / 'holdouts'
R3_C6 = OUT / 'r3' / 'c6_holdouts'
FROZEN_R3 = OUT / 'frozen-settings-r3.json'
SEEDS = (0, 1, 2)
HOLDOUTS = ('nct_crc', 'gz2', 'nih_cxr')
FORWARD_SEQ = ('bl250k', 'rxrx1', 'nct_crc', 'rxrx3', 'prelinger', 'gz2', 'nih_cxr')


def _dataset_paths(name: str) -> tuple[Path, Path, str]:
    """Return (pca768_path, meta_parquet_path, label_col) for any of the 7 sequence datasets."""
    if name == 'bl250k':
        return S0 / 'bl250k' / 'pca768.f16.npy', S0 / 'bl250k' / 'meta.parquet', 'subset'
    if name == 'rxrx1':
        return S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', 'cell_type'
    if name == 'rxrx3':
        return S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', 'perturbation_type'
    if name == 'prelinger':
        return OUT / 'r2' / 'b5_fresh' / 'prelinger' / 'pca768.f16.npy', OUT / 'r2' / 'b5_fresh' / 'prelinger' / 'meta.parquet', 'film_id'
    if name in ('nct_crc', 'gz2', 'nih_cxr'):
        return R3_HOLD / name / 'pca768.f16.npy', R3_HOLD / name / 'meta.parquet', 'label'
    raise ValueError(f'Unknown dataset {name}')


def _slice_arr(X: np.ndarray):
    def _rd(a: int, b: int) -> np.ndarray:
        return np.asarray(X[a:b], dtype=np.float32)
    return _rd


def _idx_arr(X: np.ndarray):
    def _rd(idx: np.ndarray) -> np.ndarray:
        return np.asarray(X[idx], dtype=np.float32)
    return _rd


def _c5_bucket_scores(sc: dict, q_group: np.ndarray, tt_full: np.ndarray, N0: int) -> dict:
    """Compute C5-style query split on new_novel queries (true top-100 MONET count: 0, 1-20, >20)."""
    nov_q = np.flatnonzero(q_group == 1)
    n_monet = (tt_full[nov_q, :100] < N0).sum(axis=1)
    buckets = {
        'all_new_true100': n_monet == 0,
        'mixed_light_1_20': (n_monet >= 1) & (n_monet <= 20),
        'mixed_heavy_gt20': n_monet > 20,
    }
    out = {}
    for bname, bm in buckets.items():
        idx = nov_q[bm]
        if len(idx) == 0:
            out[bname] = {'n': 0}
            continue
        d = {'n': int(len(idx))}
        for i, k in enumerate(KS):
            d[f'wide{k}'] = round(100.0 * float(sc['wide'][idx, i].mean()), 2)
        d['B15'] = round(100.0 * float(sc['b15'][idx].mean()), 2)
        out[bname] = d
    return out


def apply_frozen_r3_arrival(
    X_arr: np.ndarray,
    C_cur: np.ndarray,
    W_cur: np.ndarray,
    rad_cur: np.ndarray,
    C15_t0: np.ndarray,
    W15_t0: np.ndarray,
    obs_cen: np.ndarray,
    obs_rad: np.ndarray,
    frozen: dict,
    cos1_p01: float,
    seed: int,
    tag: str,
) -> dict:
    """Apply ONE arrival using the exact frozen Round 3 recipe:
    1. Scan arriving batch against C_cur -> raw novel rows (`cos1 < cos1_p01 | ood > ratio_thr`).
    2. Pass-1 fine emeans (`k = round(n_raw / 64)`), straggler filter (`beats & >= min_group_size`),
       coarse emeans (`k_c = max(8, round(k_f / 32))`), C1 winner placement (`1c` + push_outside_spheres),
       chain fine centroids (`rfrac = 0.45`).
    3. C3 undersupply trigger (`rpc1 = n_recruited / k_nf > 100`): apply frozen C3 variant if triggered!
    4. Search arriving batch against appended table `C_next` -> `I15_app`, place via `place_rows_ms10`.
    """
    n_arr = len(X_arr)
    K_prev = len(C_cur)
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    min_grp = int(frozen['min_group_size'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])

    g = lease(f'c6-{tag}-scan')
    try:
        I15_cur, S15_cur = exact_topk_gpu(_slice_arr(X_arr), n_arr, C_cur, k=15, tag=f'c6-{tag}-scan')
    finally:
        g.release()
    cos1_b = S15_cur[:, 0].astype(np.float32)
    ood_b = compute_ood_ratio(S15_cur, I15_cur, rad_cur)
    raw_nov = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr)).astype(np.int32)
    raw_flag_rate = float(len(raw_nov) / max(n_arr, 1))

    C_nf = np.zeros((0, 768), np.float32)
    W_nf = np.zeros((0, 3), np.float64)
    C_nc = np.zeros((0, 768), np.float32)
    W_nc = np.zeros((0, 3), np.float64)
    pass1_rpc = 0.0
    c3_fired = False
    k_nf_pass1 = 0
    k_nf_added_c3 = 0

    if len(raw_nov) >= min_grp:
        k_cand = max(16, int(round(len(raw_nov) / 64.0)))
        C_cand = _gpu_emeans(X_arr[raw_nov], k_cand, seed=20268000 + seed * 100, epochs=5, tag=f'c6-{tag}-nf1')
        g = lease(f'c6-{tag}-filt')
        try:
            Ic, Sc = exact_topk_gpu(_slice_arr(X_arr[raw_nov]), len(raw_nov), C_cand, k=1, tag=f'c6-{tag}-filt')
        finally:
            g.release()
        beats = Sc[:, 0] >= cos1_b[raw_nov]
        cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
        keep_c = np.flatnonzero(cnt >= min_grp)
        if len(keep_c) < 4:
            keep_c = np.flatnonzero(cnt >= 10)
        if len(keep_c) > 0:
            C_nf = C_cand[keep_c]
            k_nf_pass1 = len(C_nf)
            km = np.zeros(len(C_cand), bool); km[keep_c] = True
            kept_loc = raw_nov[beats & km[Ic[:, 0]]]
            k_nc = max(4, min(len(C_nf), max(8 if len(kept_loc) > 50_000 else 4, int(round(len(C_nf) / 32.0)))))
            C_nc = _gpu_emeans(X_arr[kept_loc], k_nc, seed=20268100 + seed * 100, epochs=5, tag=f'c6-{tag}-nc1')

            g = lease(f'c6-{tag}-par1')
            try:
                par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'c6-{tag}-nfnc')
                par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=15, tag=f'c6-{tag}-ncc15')
            finally:
                g.release()
            W_nc = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
            W_nc, _ = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.2)
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))

            # Check fixed C3 undersupply trigger (`rows_per_new_fine > 100`)
            g = lease(f'c6-{tag}-c3chk')
            try:
                I_n1, S_n1 = exact_topk_gpu(_slice_arr(X_arr), n_arr, C_nf, k=1, tag=f'c6-{tag}-c3chk')
            finally:
                g.release()
            rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_b)
            pass1_rpc = float(len(rec_loc) / max(len(C_nf), 1))
            if pass1_rpc > c3_thr and c3_var != 'one_pass' and len(rec_loc) >= min_grp:
                c3_fired = True
                X_rec = X_arr[rec_loc]
                if c3_var == 'top_up':
                    C_ch, W_ch, _ = _build_top_up_children(X_rec, I_n1[rec_loc, 0], len(C_nf), C_nf, W_nf, seed=seed * 100 + 7, cell_cap=int(c3_thr))
                    k_nf_added_c3 = len(C_ch)
                    if len(C_ch) > 0:
                        C_nf = np.concatenate([C_nf, C_ch], 0)
                        W_nf = np.concatenate([W_nf, W_ch], 0)
                elif c3_var == 'fine_only':
                    k_f2 = max(16, int(round(len(rec_loc) / 64.0)))
                    C_nf = _gpu_emeans(X_rec, k_f2, seed=20268200 + seed * 100, epochs=5, tag=f'c6-{tag}-c3f')
                    g = lease(f'c6-{tag}-c3par')
                    try:
                        par2, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'c6-{tag}-c3par')
                    finally:
                        g.release()
                    W_nf = chain_step(C_nf, C_nc, W_nc, par2, rfrac=0.45, K=min(15, len(C_nc)))
                    k_nf_added_c3 = len(C_nf) - k_nf_pass1
                elif c3_var == 'two_pass':
                    k_f2 = max(16, int(round(len(rec_loc) / 64.0)))
                    k_c2 = max(4, min(k_f2, max(8 if len(rec_loc) > 50_000 else 4, int(round(k_f2 / 32.0)))))
                    C_nf = _gpu_emeans(X_rec, k_f2, seed=20268200 + seed * 100, epochs=5, tag=f'c6-{tag}-c3f2')
                    C_nc = _gpu_emeans(X_rec, k_c2, seed=20268300 + seed * 100, epochs=5, tag=f'c6-{tag}-c3c2')
                    g = lease(f'c6-{tag}-c3p2')
                    try:
                        par2, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'c6-{tag}-c3p2')
                        pnc2, snc2 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=15, tag=f'c6-{tag}-c3nc15')
                    finally:
                        g.release()
                    W_nc = _start_1c(snc2, pnc2, W15_t0)
                    W_nc, _ = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.2)
                    W_nf = chain_step(C_nf, C_nc, W_nc, par2, rfrac=0.45, K=min(15, len(C_nc)))
                    k_nf_added_c3 = len(C_nf) - k_nf_pass1

    C_next = np.concatenate([C_cur, C_nf], 0)
    W_next = np.concatenate([W_cur, W_nf], 0)
    if len(C_nf) > 0:
        g = lease(f'c6-{tag}-app')
        try:
            I15_app, _ = exact_topk_gpu(_slice_arr(X_arr), n_arr, C_next, k=15, tag=f'c6-{tag}-app')
            ids_nr, sims_nr = exact_topk_gpu(C_nf, len(C_nf), C_next, k=16, tag=f'c6-{tag}-rad')
        finally:
            g.release()
        idx_a = np.arange(K_prev, len(C_next), dtype=np.int32)
        sm = ids_nr[:, 0] == idx_a
        so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
        new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
        rad_next = np.concatenate([rad_cur, new_rad])
    else:
        I15_app = I15_cur
        rad_next = rad_cur

    pos_arr = place_rows_ms10(I15_app, _idx_arr(X_arr), W_next, C_next, threads=12)
    return {
        'C_next': C_next, 'W_next': W_next, 'rad_next': rad_next,
        'C_nf': C_nf, 'W_nf': W_nf, 'I15_app': I15_app, 'pos_arr': pos_arr,
        'meta': {
            'n_rows': int(n_arr), 'raw_flag_rate': round(raw_flag_rate, 4),
            'k_nf_pass1': int(k_nf_pass1), 'k_nf_final': int(len(C_nf)),
            'k_nf_added_c3': int(k_nf_added_c3), 'k_nc': int(len(C_nc)),
            'pass1_rpc': round(pass1_rpc, 2), 'c3_fired': bool(c3_fired),
            'new_centroid_share': round(float((I15_app[:, 0] >= K_prev).mean()), 4),
        },
    }


def run_holdout_alone(name: str, frozen: dict, t0_data: dict) -> dict:
    """Evaluate one holdout dataset alone onto 19.33M MONET: arm0, r3_recipe (3 seeds), arm2_ft."""
    ddir = R3_C6 / 'alone' / name
    out_p = ddir / 'alone_summary.json'
    if out_p.exists():
        log(f'C6 alone {name} already done')
        return json.loads(out_p.read_text())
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
    q_vecs = np.concatenate([np.asarray(X0_mm[q_old], np.float32), np.asarray(X1[q_new_loc], np.float32)], 0)

    tt_p = ddir / 'truth_full.i32.npy'
    if not tt_p.exists():
        tt_full, _ = compute_truth_gpu(_concat_reader(X0_mm, X1), N_all, q_pos, q_vecs, tag=f'c6-alone-{name}')
        np.save(tt_p, tt_full)
    tt_full = np.load(tt_p)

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
    target_room_size = int(frozen['target_room_size'])

    def _summarize(pos_all, rspaced_a, rcen_a, rrad_a, new_room_start, tag):
        sc = score_map_gpu(pos_all, q_pos, tt_full, tag=tag)
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
        nov_q = q_group == 1
        ql = full_lab[q_pos[nov_q]]
        nl = full_lab[sc['top15'][nov_q]]
        by_g['new_novel'][f'purity15_{lcol}'] = round(100.0 * float((nl == ql[:, None]).mean()), 2)
        stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rspaced_a, np.arange(n_r0, dtype=np.int32))
        split = _c5_bucket_scores(sc, q_group, tt_full, N0)
        geom = None
        if len(rspaced_a) > new_room_start:
            geom = compute_radial_rank_and_open_sky(
                rspaced_a[new_room_start:], rspaced_a,
                rspaced_a[:n_r0], rrad_a[:n_r0], t0_data['rmass_t0'],
            )
        return {'scores': by_g, 'stability': stab, 'query_split': split, 'geom_c2': geom}

    # 1. Arm 0 (frozen append)
    g = lease(f'c6-{name}-arm0')
    try:
        I15_t1_0, _ = exact_topk_gpu(_slice_arr(X1), N1, C18_t0, k=15, tag=f'c6-{name}-arm0')
    finally:
        g.release()
    pos_a0 = place_rows_ms10(I15_t1_0, _idx_arr(X1), W18_t0, C18_t0, threads=12)
    res_arm0 = _summarize(np.concatenate([pos_t0, pos_a0], 0), rspaced_t0, rcen_t0, rrad_t0, n_r0 + 1, f'c6-{name}-arm0')
    log(f'C6 alone {name} arm0: nov={res_arm0["scores"]["new_novel"]["wide15"]}/{res_arm0["scores"]["new_novel"]["wide100"]}/{res_arm0["scores"]["new_novel"]["wide400"]}')

    # 2. Full frozen R3 recipe (3 seeds)
    runs_r3 = {}
    for s in SEEDS:
        arr_out = apply_frozen_r3_arrival(X1, C18_t0, W18_t0, rad_t0, C15_t0, W15_t0, rcen_t0, rrad_t0, frozen, cos1_p01, seed=s, tag=f'{name}-s{s}')
        C_app, W_app = arr_out['C_next'], arr_out['W_next']
        c0_t1 = arr_out['I15_app'][:, 0]
        app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
        nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
        nov_mass = int(app_mass[K18_0:].sum())
        kn = max(4, int(round(nov_mass / target_room_size)))
        if len(C_app) > K18_0:
            nl, _ = cut_rooms_kmeans(W_app[K18_0:], np.maximum(app_mass[K18_0:], 1), kn, seed=s)
            nr[K18_0:] = n_r0 + nl
            n_rooms_a = n_r0 + int(nl.max()) + 1
        else:
            n_rooms_a = n_r0
        _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_rooms_a)
        init_sp = rcen_a.copy(); init_sp[:n_r0] = rspaced_t0
        home_t = init_sp.copy()
        fm = np.zeros(n_rooms_a, bool); fm[:n_r0] = True
        rspaced_a = space_rooms_gpu(init_sp, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=home_t)
        ev = _summarize(np.concatenate([pos_t0, arr_out['pos_arr']], 0), rspaced_a, rcen_a, rrad_a, n_r0, f'c6-{name}-r3-s{s}')
        assert ev['stability']['t0_unmoved_share'] == 1.0
        ev['arrival_meta'] = arr_out['meta']
        runs_r3[f's{s}'] = ev
        ns = ev['scores']['new_novel']
        log(f'C6 alone {name} r3 s{s}: nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]} '
            f'rpc1={arr_out["meta"]["pass1_rpc"]} c3={arr_out["meta"]["c3_fired"]} '
            f'rr={ev["geom_c2"]["radial_rank_med"] if ev["geom_c2"] else 0}')

    # 3. Anchored rebuild with fine-tuned top net (`arm2_ft`, seed 0)
    a2_dir = ddir / 'arm2_ft'
    a2_dir.mkdir(exist_ok=True)
    spec_all = {
        'mode': 'concat',
        'items': [{'path': str(M1 / 'pca768.f16.npy'), 'indices_path': None}, {'path': str(pca_p), 'indices_path': None}],
    }
    C15_a2 = run_emeans_subproc(spec_all, 1 << 15, a2_dir / 'c15.npy', seed=20269000, epochs=3, tag=f'c6-{name}-a2-15')
    C18_a2 = run_emeans_subproc(spec_all, 1 << 18, a2_dir / 'c18.npy', seed=20269001, epochs=3, tag=f'c6-{name}-a2-18')
    W15_ft, ft_diag = finetune_top_network_anchored(H2_MODEL, C15_t0, C15_a2, a2_dir, f'c6-{name}', steps=4000, anchor_weight=25.0)
    g = lease(f'c6-{name}-a2-search')
    try:
        I15_a2, _ = exact_topk_gpu(_concat_reader(X0_mm, X1), N_all, C18_a2, k=15, tag=f'c6-{name}-a2-t15', chunk=262144)
        par_a2, _ = exact_topk_gpu(C18_a2, len(C18_a2), C15_a2, k=15, tag=f'c6-{name}-a2-par')
    finally:
        g.release()
    W18_ft = chain_step(C18_a2, C15_a2, W15_ft, par_a2, rfrac=0.45, K=15)
    pos_a2 = place_rows_ms10(I15_a2, _concat_slice_reader(X0_mm, X1), W18_ft, C18_a2, threads=12)
    c18_m2 = np.bincount(I15_a2[:, 0], minlength=len(C18_a2)).astype(np.int64)
    k_extra = max(4, int(round(N1 / target_room_size)))
    d_old, _ = cKDTree(rcen_t0).query(W18_ft, k=1)
    pr = (d_old ** 2) * np.maximum(c18_m2, 1); pr /= pr.sum()
    ic = np.vstack([rcen_t0, W18_ft[np.random.default_rng(0).choice(len(W18_ft), k_extra, replace=False, p=pr)]])
    nr_a2, _ = cut_rooms_kmeans(W18_ft, c18_m2, len(ic), seed=0, init_centers=ic)
    _, rcen_a2, rrad_a2 = room_stats(W18_ft, c18_m2, nr_a2, len(ic))
    rsp_a2 = space_rooms_gpu(rcen_a2, rrad_a2, scale=1.5, gap=1.3)
    res_arm2_ft = _summarize(pos_a2, rsp_a2, rcen_a2, rrad_a2, n_r0, f'c6-{name}-arm2ft')
    res_arm2_ft['ft_diag'] = ft_diag
    # Delete temporary huge arm2 centroids after scoring to stay well under disk cap
    (a2_dir / 'c18.npy').unlink(missing_ok=True)
    (a2_dir / 'c15.npy').unlink(missing_ok=True)
    log(f'C6 alone {name} arm2_ft: nov={res_arm2_ft["scores"]["new_novel"]["wide15"]}/{res_arm2_ft["scores"]["new_novel"]["wide100"]}/{res_arm2_ft["scores"]["new_novel"]["wide400"]}')

    # Aggregate 3-seed R3 recipe vs arm2_ft & arm0
    r3_means = {
        m: round(float(np.mean([runs_r3[f's{s}']['scores']['new_novel'][m] for s in SEEDS])), 2)
        for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', f'purity15_{lcol}')
    }
    old_means = {
        m: round(float(np.mean([runs_r3[f's{s}']['scores']['old'][m] for s in SEEDS])), 2)
        for m in ('wide15', 'wide100', 'wide400')
    }
    old_ref = json.loads((T0_19M / 't0_summary.json').read_text())
    gap15_vs_a2 = round(r3_means['wide15'] - res_arm2_ft['scores']['new_novel']['wide15'], 2)
    doc = {
        'dataset': name, 'n_rows': int(N1), 'label_col': lcol,
        'wall_s': round(time.monotonic() - t0_s, 1),
        'arm0': res_arm0, 'r3_recipe_runs': runs_r3, 'r3_recipe_means': r3_means,
        'r3_old_means': old_means, 'arm2_ft': res_arm2_ft,
        'line_check': {
            'gap15_vs_arm2_ft': gap15_vs_a2,
            'within_2pt_at_15': bool(gap15_vs_a2 >= -2.0),
            'old_within_0p5_at_15_100': bool(
                abs(old_means['wide15'] - res_arm0['scores']['old']['wide15']) <= 0.5
                and abs(old_means['wide100'] - res_arm0['scores']['old']['wide100']) <= 0.5
            ),
            't0_all_unmoved': all(runs_r3[f's{s}']['stability']['t0_unmoved_share'] == 1.0 for s in SEEDS),
        },
    }
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def ensure_seq_t0_truth(X0_mm, q_all_vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cache exact top-21,001 (fp32, TF32 off) of ALL sequence queries against 19.33M MONET ONCE.
    21,001 > 0.1% of 20.3M (20,300) so every arrival step gets exact top-0.1% (`max(10000, int(N_pres*0.001))`)!"""
    tdir = R3_C6 / 'seq_truth_cache'
    tdir.mkdir(parents=True, exist_ok=True)
    ip = tdir / 't0_top21001_ids.i32.npy'
    sp = tdir / 't0_top21001_sims.f32.npy'
    if ip.exists() and sp.exists():
        return np.load(ip), np.load(sp)
    log(f'C6 seq: caching exact top-21,001 (fp32) of {len(q_all_vecs):,} queries against 19.33M MONET...')
    g = lease('c6-seq-t0-truth')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        n0 = len(X0_mm)
        nq = len(q_all_vecs)
        k = 21001
        device = torch.device('cuda')
        Q = torch.from_numpy(q_all_vecs.astype(np.float32)).to(device)
        Q = torch.nn.functional.normalize(Q, dim=1)
        best_s = torch.full((nq, k), -1e9, device=device, dtype=torch.float32)
        best_i = torch.full((nq, k), -1, device=device, dtype=torch.int32)
        chunk = 131072
        for a in range(0, n0, chunk):
            b = min(n0, a + chunk)
            xb = torch.from_numpy(np.asarray(X0_mm[a:b], np.float32)).to(device)
            xb = torch.nn.functional.normalize(xb, dim=1)
            sc = Q @ xb.t()
            kc = min(k, b - a)
            cs, ci = torch.topk(sc, k=kc, dim=1)
            ci = ci.to(torch.int32) + a
            comb_s = torch.cat([best_s, cs], dim=1)
            comb_i = torch.cat([best_i, ci], dim=1)
            best_s, idx = torch.topk(comb_s, k=k, dim=1)
            best_i = torch.gather(comb_i, 1, idx)
        ids_np = best_i.cpu().numpy()
        sims_np = best_s.cpu().numpy().astype(np.float32)
        del Q, best_s, best_i
        torch.cuda.empty_cache()
    finally:
        g.release()
    np.save(ip, ids_np)
    np.save(sp, sims_np)
    log('C6 seq: cached 19.33M T0 top-21,001 truth!')
    return ids_np, sims_np


def run_sequence(order_name: str, order_list: tuple[str, ...], frozen: dict, t0_data: dict, seq_cache: dict, save_end_state: bool = False) -> dict:
    """Run all 7 datasets sequentially onto ONE 19.33M MONET map, scoring every present dataset after every arrival!"""
    out_p = R3_C6 / f'sequence_{order_name}.json'
    if out_p.exists() and (not save_end_state or (R3_C6 / 'forward_end_state' / 'arrival_manifest.json').exists()):
        log(f'C6 sequence {order_name} already done')
        return json.loads(out_p.read_text())

    t0_s = time.monotonic()
    N0 = len(t0_data['pos_t0'])
    C_cur = t0_data['C18_t0'].copy()
    W_cur = t0_data['W18_t0'].copy()
    rad_cur = t0_data['rad_t0'].copy()
    C15_t0, W15_t0 = t0_data['C15_t0'], t0_data['W15_t0']
    K18_0 = len(C_cur)
    pos_t0 = t0_data['pos_t0']
    node_room_cur = t0_data['node_room_t0'].copy()
    c_mass_cur = t0_data['c18_mass_t0'].copy()
    rcen_t0, rrad_t0, rspaced_t0 = t0_data['rcen_t0'], t0_data['rrad_t0'], t0_data['rspaced_t0']
    n_r0 = len(rcen_t0)
    rcen_cur, rrad_cur, rspaced_cur = rcen_t0.copy(), rrad_t0.copy(), rspaced_t0.copy()
    med_r0 = float(np.median(rrad_t0))
    cos1_p01 = t0_data['cos1_p01']
    spr = float(frozen['spring_weight'])
    target_room_size = int(frozen['target_room_size'])

    pos_arr_parts = []
    c0_arr_parts = []
    row_room_arr_parts = []
    X_arr_parts = []
    arrived_slices = {}  # ds_name -> (global_start, global_end)
    arrived_rooms = {}   # ds_name -> (room_start, room_end)
    arrived_order = []
    cur_global = N0

    q_ds_idx = seq_cache['q_ds_idx']        # ds_name -> (local_idx_in_ds, query_slice_in_q_all)
    q_all_vecs = seq_cache['q_all_vecs']
    t0_ids, t0_sims = seq_cache['t0_ids'], seq_cache['t0_sims']
    steps_out = []

    for step_i, ds_name in enumerate(order_list, start=1):
        ts_st = time.monotonic()
        X_ds = seq_cache['X_by_ds'][ds_name]
        n_ds = len(X_ds)
        K_prev = len(C_cur)
        n_rooms_prev = len(rcen_cur)

        arr_out = apply_frozen_r3_arrival(
            X_ds, C_cur, W_cur, rad_cur, C15_t0, W15_t0,
            rcen_cur, rrad_cur, frozen, cos1_p01, seed=0, tag=f'seq-{order_name}-{step_i}-{ds_name}',
        )
        C_cur, W_cur, rad_cur = arr_out['C_next'], arr_out['W_next'], arr_out['rad_next']
        pos_ds = arr_out['pos_arr']
        c0_ds = arr_out['I15_app'][:, 0]

        # Update centroid masses & cut new rooms strictly for newly added centroids!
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
            nl, _ = cut_rooms_kmeans(W_cur[K_prev:], np.maximum(c_mass_cur[K_prev:], 1), kn, seed=step_i)
            nr_next[K_prev:] = n_rooms_prev + nl
            n_rooms_next = n_rooms_prev + int(nl.max()) + 1
        else:
            n_rooms_next = n_rooms_prev
        node_room_cur = nr_next
        arrived_rooms[ds_name] = (int(n_rooms_prev), int(n_rooms_next))

        # Room stats + HOME spring spacing (all untouched MONET R0 rooms anchored to rspaced_t0!)
        rmass_cur, rcen_cur, rrad_cur = room_stats(W_cur, c_mass_cur, node_room_cur, n_rooms_next)
        init_sp = rcen_cur.copy()
        init_sp[:n_rooms_prev] = rspaced_cur
        home_t = init_sp.copy()
        home_t[:n_r0] = rspaced_t0
        fm = np.zeros(n_rooms_next, bool); fm[:n_r0] = True
        rspaced_cur = space_rooms_gpu(init_sp, rrad_cur, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=home_t)

        # Record arriving rows
        arrived_slices[ds_name] = (int(cur_global), int(cur_global + n_ds))
        cur_global += n_ds
        arrived_order.append(ds_name)
        pos_arr_parts.append(pos_ds)
        c0_arr_parts.append(c0_ds)
        row_room_arr_parts.append(node_room_cur[c0_ds].astype(np.int32))
        X_arr_parts.append(X_ds)

        # Compute exact top-10,000 truth for MONET + ALL arrived datasets over present rows!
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

        # Merge cached T0 top-21,001 with GPU search over concatenated arrived vectors (exact top-0.1%!)
        X_arr_cat = np.concatenate(X_arr_parts, axis=0)
        n_pres_step = N0 + len(X_arr_cat)
        n_true_step = max(10000, int(n_pres_step * 0.001))
        nq_act = len(q_pos_act)
        k_tt = n_true_step + 1
        g = lease(f'c6-seq-tt-{order_name}-{step_i}')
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
        sc_step = score_map_gpu(pos_pres, q_pos_act, tt_step, tag=f'c6-seq-sc-{order_name}-{step_i}')
        scores_by_ds = {}
        for qi_k, dk in enumerate(active_keys):
            m = q_ds_id == qi_k
            scores_by_ds[dk] = {
                **{f'wide{k}': round(100.0 * float(sc_step['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
                'B15': round(100.0 * float(sc_step['b15'][m].mean()), 2),
            }

        stab = stability_metrics(pos_t0, pos_pres[:N0], rspaced_t0, rrad_t0, rspaced_cur, np.arange(n_r0, dtype=np.int32))
        assert stab['t0_unmoved_share'] == 1.0

        # Region geometry: center of each arrived dataset's new rooms, pairwise distances & nearest-5 MONET rooms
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

        # Distances from the newest dataset's region center to all earlier arrived regions (in median MONET room radii)
        dist_to_earlier = {}
        if reg_centers[ds_name] is not None:
            c_new = np.asarray(reg_centers[ds_name])
            for prev_ds in arrived_order[:-1]:
                if reg_centers[prev_ds] is not None:
                    dist_to_earlier[prev_ds] = round(float(np.linalg.norm(c_new - np.asarray(reg_centers[prev_ds])) / med_r0), 2)

        # Count MONET rooms that received any arriving rows from this dataset (touched MONET rooms for C7 accounting!)
        t0_hit_rooms = sorted(set(int(r) for r in node_room_cur[c0_ds] if r < n_r0))

        rec = {
            'step': step_i, 'arrived': ds_name,
            'arrival_meta': arr_out['meta'],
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
        log(f'C6 seq [{order_name}] step {step_i}/7 ({ds_name}): W15/100/400={ds_s["wide15"]}/{ds_s["wide100"]}/{ds_s["wide400"]} '
            f'rooms+={n_rooms_next - n_rooms_prev} d95={stab["room_disp_p95_radii"]} ({rec["wall_s"]:.0f}s)')

    # Check sequence stability line: max loss of any earlier arrival at 15 or 100 after later arrivals!
    max_loss_15, max_loss_100 = 0.0, 0.0
    drift_by_ds = {}
    for idx_a, dk in enumerate(order_list):
        s_init = steps_out[idx_a]['scores_by_dataset'][dk]
        s_end = steps_out[-1]['scores_by_dataset'][dk]
        # Also track worst drop at ANY later step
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

    # Save complete end state of forward sequence for C7!
    if save_end_state:
        edir = R3_C6 / 'forward_end_state'
        edir.mkdir(parents=True, exist_ok=True)
        np.save(edir / 'node_room.i32.npy', node_room_cur)
        np.save(edir / 'rmass.i64.npy', rmass_cur)
        np.save(edir / 'rcen.f64.npy', rcen_cur)
        np.save(edir / 'rrad.f64.npy', rrad_cur)
        np.save(edir / 'rspaced.f64.npy', rspaced_cur)
        np.save(edir / 'pos_arrivals.f32.npy', np.concatenate(pos_arr_parts, axis=0))
        np.save(edir / 'c0_arrivals.i32.npy', np.concatenate(c0_arr_parts, axis=0))
        np.save(edir / 'row_room_arrivals.i32.npy', np.concatenate(row_room_arr_parts, axis=0))
        # Also store per-arrival exact touched MONET room IDs for C7 cumulative byte accounting!
        touched_per_step = {}
        for ds_k, c0_k in zip(order_list, c0_arr_parts):
            touched_per_step[ds_k] = sorted(set(int(r) for r in node_room_cur[c0_k] if r < n_r0))
        manifest = {
            'order': list(order_list),
            'n_monet_rows': int(N0),
            'n_monet_rooms': int(n_r0),
            'n_total_rooms': int(len(rspaced_cur)),
            'arrived_slices': arrived_slices,
            'arrived_rooms': arrived_rooms,
            'touched_monet_rooms_by_dataset': touched_per_step,
            'region_centers': steps_out[-1]['region_centers'],
            'region_monet_nn5': steps_out[-1]['region_monet_nn5'],
        }
        (edir / 'arrival_manifest.json').write_text(json.dumps(manifest, indent=1))
        log(f'C6 saved forward_end_state for C7 ({len(rspaced_cur)} total rooms)')

    doc = {
        'order_name': order_name, 'order': list(order_list),
        'wall_s': round(time.monotonic() - t0_s, 1),
        'steps': steps_out,
        'drift_by_dataset': drift_by_ds,
        'max_earlier_loss_15': round(max_loss_15, 2),
        'max_earlier_loss_100': round(max_loss_100, 2),
        'seq_line_met_le_1pt': bool(max_loss_15 <= 1.0 and max_loss_100 <= 1.0),
    }
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def main():
    t0_all = time.monotonic()
    R3_C6.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=8.0, tag='r3_c6')

    assert FROZEN_R3.exists(), f'Missing {FROZEN_R3}! Freeze settings after C1-C4 before touching C6 holdouts!'
    frozen_bytes = FROZEN_R3.read_bytes()
    frozen_sha256 = hashlib.sha256(frozen_bytes).hexdigest()
    frozen = json.loads(frozen_bytes.decode())
    log(f'C6 loaded frozen-settings-r3.json (sha256={frozen_sha256[:16]}...): {json.dumps(frozen)}')

    # Load shared 19.33M MONET T0 state
    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    t0_data = {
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
        'rcen_t0': rz0['rcen'].copy(), 'rrad_t0': rz0['rrad'].copy(), 'rspaced_t0': rz0['rspaced'].copy(), 'rmass_t0': rz0['rmass'].copy(),
        'cos1_p01': float(json.loads((T0_19M / 't0_summary.json').read_text())['cos1_t0_p01']),
    }

    # Part 1: Each holdout alone
    alone_res = {}
    for name in HOLDOUTS:
        alone_res[name] = run_holdout_alone(name, frozen, t0_data)

    # Part 2: 7-dataset sequence in Forward AND Reverse order
    # Preload all 7 datasets' PCA-768 (~950K x 768 f16 = ~1.4 GiB total in RAM!) and build unified query set
    X_by_ds = {}
    q_ds_idx = {}
    q_vec_parts = []
    cur_q = 0
    # MONET queries
    q_old = t0_data['q_old']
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
    t0_ids, t0_sims = ensure_seq_t0_truth(X0_mm, q_all_vecs)
    seq_cache = {'X_by_ds': X_by_ds, 'q_ds_idx': q_ds_idx, 'q_all_vecs': q_all_vecs, 't0_ids': t0_ids, 't0_sims': t0_sims}

    seq_fwd = run_sequence('forward', FORWARD_SEQ, frozen, t0_data, seq_cache, save_end_state=True)
    seq_rev = run_sequence('reverse', tuple(reversed(FORWARD_SEQ)), frozen, t0_data, seq_cache, save_end_state=False)

    # Compare forward vs reverse end placement!
    fwd_end = seq_fwd['steps'][-1]
    rev_end = seq_rev['steps'][-1]
    nn5_jaccard = {}
    for dk in FORWARD_SEQ:
        s1 = set(fwd_end['region_monet_nn5'].get(dk, []))
        s2 = set(rev_end['region_monet_nn5'].get(dk, []))
        nn5_jaccard[dk] = round(len(s1 & s2) / max(len(s1 | s2), 1), 3)
    # Pairwise distances among the 7 region centers in forward vs reverse
    d_fwd, d_rev = [], []
    med_r0 = float(np.median(t0_data['rrad_t0']))
    for i in range(len(FORWARD_SEQ)):
        for j in range(i + 1, len(FORWARD_SEQ)):
            a, b = FORWARD_SEQ[i], FORWARD_SEQ[j]
            if fwd_end['region_centers'][a] and fwd_end['region_centers'][b] and rev_end['region_centers'][a] and rev_end['region_centers'][b]:
                d_fwd.append(float(np.linalg.norm(np.asarray(fwd_end['region_centers'][a]) - np.asarray(fwd_end['region_centers'][b])) / med_r0))
                d_rev.append(float(np.linalg.norm(np.asarray(rev_end['region_centers'][a]) - np.asarray(rev_end['region_centers'][b])) / med_r0))
    pw_rho = float(spearmanr(d_fwd, d_rev).statistic) if len(d_fwd) >= 3 else 0.0

    summary = {
        'frozen_settings_sha256': frozen_sha256,
        'frozen_settings': frozen,
        'wall_s': round(time.monotonic() - t0_all, 1),
        'alone': alone_res,
        'sequence_forward': seq_fwd,
        'sequence_reverse': seq_rev,
        'order_comparison': {
            'monet_nn5_jaccard_by_dataset': nn5_jaccard,
            'monet_nn5_jaccard_mean': round(float(np.mean(list(nn5_jaccard.values()))), 3),
            'pairwise_region_dist_spearman': round(pw_rho, 4),
            'n_pairs': len(d_fwd),
        },
    }
    (R3_C6 / 'c6_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r3-c6-holdouts-seq', summary['wall_s'])
    log('C6 ALL COMPLETE:', json.dumps(summary['order_comparison']))


if __name__ == '__main__':
    main()
