"""Round 3 — C3: When the novelty test under-supplies centroids.

Protocol (plan-local-surgery-round3-20261124.md Part C3):
1. Tier 1 development case (`ratio_thr = 1.50`, 3 seeds) using C1 winner placement (`1c`):
   Compare 4 variants:
     - `one_pass`: nothing after pass 1.
     - `two_pass`: refit BOTH coarse and fine new centroids on every arriving row that prefers pass-1 new centroids.
     - `fine_only`: keep pass-1 coarse anchors `C_nc` and their 3D positions `W_nc` fixed; refit ONLY fine centroids
       `C_nf` at 1 per 64 recruited rows and chain them under fixed `W_nc`.
     - `top_up`: keep ALL pass-1 `C_nc`, `W_nc`, `C_nf`, `W_nf` fixed; split overfull pass-1 new fine cells
       (`mass > 100`) into `clip(round(mass/64), 2, 8)` child centroids via spherical k-means and chain them
       under their parent pass-1 new fine centroids (just as overloaded old cells are split).
   Also run a diagnostic Tier 1 case at `ood > 1.80` (without `cos1` floor) to check a Tier 1 case whose
   aggregate `rows_per_new_fine` actually crosses `> 100` (like RxRx1's 27% raw flag rate).
2. Freeze the chosen variant strictly from the Tier 1 `thr=1.50` development case (no peeking at RxRx1/RxRx3!).
   Rule: pick the variant (among `two_pass`, `fine_only`, `top_up`) with the best mean `(W@15, W@100, W@400)`
   that does not lose `> 0.5 pt` vs `one_pass` at `15`, `100`, or `400` on Tier 1 `thr=1.50` (fallback `one_pass`).
3. Diagnose why `two_pass` cost RxRx3 ~2.8 points at 100: compare pass-1 vs pass-2 coarse anchor counts,
   pairwise 3D vs vector correlations, and coarse-anchor movement before and after refit.
4. Confirm on RxRx1 and RxRx3 across 5 paired seeds (`s0..s4`, reusing R2/C1 pass-1 caches), using `1c`
   placement. Apply the fixed C3 line: where `rows_per_new_fine > 100` fires, chosen variant is no worse
   than `one_pass` by `> 0.5` pt at 15, 100, or 400, and better at 15.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    M1,
    OUT,
    S0,
    T1,
    T3,
    check_disk,
    exact_topk_gpu,
    lease,
    log,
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
from experiments.local_surgery_20261123.r2_b3_placement import R2_SEEDS, _start_1c

R3_C1 = OUT / 'r3' / 'c1_placement'
R3_C3 = OUT / 'r3' / 'c3_undersupply'
CACHES = R3_C3 / 'caches'


def _place_1c(sim_nc_c15: np.ndarray, par_nc_c15: np.ndarray, W15_t0: np.ndarray, rcen_t0: np.ndarray, rrad_t0: np.ndarray) -> np.ndarray:
    W_nc = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
    W_nc, _ = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
    return W_nc


def _build_top_up_children(
    X_rec: np.ndarray,
    c0_local: np.ndarray,
    k_nf: int,
    C_nf: np.ndarray,
    W_nf: np.ndarray,
    seed: int,
    cell_cap: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split overfull pass-1 new fine cells (`mass > cell_cap`) into child centroids via spherical k-means,
    returning `(C_children, W_children, parent_local_ids)`."""
    cnt = np.bincount(c0_local, minlength=k_nf)
    over = np.flatnonzero(cnt > cell_cap)
    if len(over) == 0:
        return np.zeros((0, C_nf.shape[1]), np.float32), np.zeros((0, 3), np.float64), np.zeros(0, np.int32)

    o = np.argsort(c0_local, kind='stable')
    cs, idxs = c0_local[o], o
    u, starts = np.unique(cs, return_index=True)
    ends = np.r_[starts[1:], len(cs)]
    cell_map = {int(c): idxs[a:b] for c, a, b in zip(u, starts, ends)}

    rng = np.random.default_rng(20263000 + seed)
    ch_vecs, ch_pars = [], []
    for c in over:
        c = int(c)
        loc = cell_map.get(c, None)
        if loc is None or len(loc) < 16:
            continue
        Xc = np.asarray(X_rec[loc], np.float32)
        parts = min(int(np.clip(round(len(loc) / 64.0), 2, 8)), len(loc) // 8)
        if parts < 2:
            continue
        K = Xc[rng.choice(len(Xc), parts, replace=False)].copy()
        K /= np.maximum(np.linalg.norm(K, axis=1, keepdims=True), 1e-12)
        for _ in range(15):
            ass = (Xc @ K.T).argmax(axis=1)
            S = np.zeros_like(K)
            np.add.at(S, ass, Xc)
            nr = np.linalg.norm(S, axis=1)
            lv = nr > 1e-8
            K[lv] = S[lv] / nr[lv, None]
        for v in K:
            ch_vecs.append(v); ch_pars.append(c)

    if not ch_vecs:
        return np.zeros((0, C_nf.shape[1]), np.float32), np.zeros((0, 3), np.float64), np.zeros(0, np.int32)

    C_ch = np.asarray(ch_vecs, np.float32)
    par_ch = np.asarray(ch_pars, np.int32)
    # Chain children strictly under their pass-1 new fine neighbors (with parent at col 0!)
    g = lease(f'c3-topup-par-s{seed}')
    try:
        par_ch_nf, _ = exact_topk_gpu(C_ch, len(C_ch), C_nf, k=min(15, len(C_nf)), tag='c3-topup-par')
    finally:
        g.release()
    for i, p_id in enumerate(par_ch):
        if par_ch_nf[i, 0] != p_id:
            rest = [int(x) for x in par_ch_nf[i] if int(x) != int(p_id)][:par_ch_nf.shape[1] - 1]
            par_ch_nf[i] = [int(p_id)] + rest
    W_ch = chain_step(C_ch, C_nf, W_nf, par_ch_nf, rfrac=0.45, K=min(15, len(C_nf)))
    return C_ch, W_ch, par_ch


def run_tier1_dev(tag: str, ratio_thr: float, use_cos1: bool, seeds: tuple[int, ...]) -> dict:
    out_p = R3_C3 / f't1_dev_{tag}.json'
    if out_p.exists():
        log(f'C3 Tier 1 dev ({tag}) already done')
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
    S15_t1_0 = np.load(T1 / 't1_on_t0_sim15.f16.npy', mmap_mode='r')
    ood_t1 = np.load(T1 / 't1_ood_ratio.f32.npy')
    cos1_t1 = np.asarray(S15_t1_0[:, 0], np.float32)

    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    rcen_t0, rrad_t0 = rz0['rcen'], rz0['rrad']
    cos1_p01 = float(json.loads((t0_dir / 't0_summary.json').read_text())['cos1_t0_p01'])

    qz = np.load(T1 / 'queries.npz')
    q_group = qz['q_group']; q_coarse = _group_coarse(q_group)
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    tt_full = np.load(T1 / 'truth_full.i32.npy')

    raw_mask = ((cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)) if use_cos1 else (ood_t1 > ratio_thr)
    raw_nov_idx = np.flatnonzero(raw_mask).astype(np.int32)
    nov_m1_idx = t1_pos[raw_nov_idx]
    raw_nov_flag_share = float(raw_mask[t1_kind == 2].mean())
    log(f'C3 T1 dev ({tag}): raw_flagged={len(raw_nov_idx):,} (withheld_flag={100*raw_nov_flag_share:.1f}%)')

    res = {'tag': tag, 'ratio_thr': ratio_thr, 'use_cos1': use_cos1, 'raw_flagged_n': int(len(raw_nov_idx)),
           'withheld_raw_flag_share': round(raw_nov_flag_share, 4), 'runs': {}}

    for s in seeds:
        sd = CACHES / f't1_{tag}_s{s}'
        sd.mkdir(parents=True, exist_ok=True)
        # Pass 1 centroids
        p1_cache = sd / 'p1.npz'
        if not p1_cache.exists():
            raw_p = sd / 'raw_m1.i32.npy'
            np.save(raw_p, nov_m1_idx)
            k_cand = max(32, int(round(len(raw_nov_idx) / 64.0)))
            spec_raw = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_p)}
            C_cand = run_emeans_subproc(spec_raw, k_cand, sd / 'c_cand.npy', seed=20263100 + s, epochs=3, tag=f'c3-t1-{tag}-p1f-s{s}')
            g = lease(f'c3-t1-{tag}-p1filt-s{s}')
            try:
                Ic, Sc = exact_topk_gpu(_indexed_reader(X_mm, nov_m1_idx), len(nov_m1_idx), C_cand, k=1, tag='c3-t1-fa')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_t1[raw_nov_idx]
            cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt >= 30)
            C_nf1 = C_cand[keep_c]
            km = np.zeros(len(C_cand), bool); km[keep_c] = True
            kept_t1 = raw_nov_idx[beats & km[Ic[:, 0]]]
            kept_p = sd / 'kept_m1.i32.npy'
            np.save(kept_p, t1_pos[kept_t1])
            k_nc1 = max(8, int(round(len(C_nf1) / 32.0)))
            spec_k = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(kept_p)}
            C_nc1 = run_emeans_subproc(spec_k, k_nc1, sd / 'c_nc1.npy', seed=20263130 + s, epochs=3, tag=f'c3-t1-{tag}-p1c-s{s}')
            C_app1 = np.concatenate([C18_t0, C_nf1], 0)
            g = lease(f'c3-t1-{tag}-p1s-s{s}')
            try:
                par_nf_nc1, _ = exact_topk_gpu(C_nf1, len(C_nf1), C_nc1, k=min(15, len(C_nc1)), tag='c3-t1-nfnc')
                par_nc_c15_1, sim_nc_c15_1 = exact_topk_gpu(C_nc1, len(C_nc1), C15_t0, k=15, tag='c3-t1-ncc15')
                I15_app1, _ = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), n1, C_app1, k=15, tag='c3-t1-app1')
            finally:
                g.release()
            np.savez(p1_cache, C_nf1=C_nf1, C_nc1=C_nc1, par_nf_nc1=par_nf_nc1, par_nc_c15_1=par_nc_c15_1,
                     sim_nc_c15_1=sim_nc_c15_1, I15_app1=I15_app1)

        z1 = np.load(p1_cache)
        C_nf1, C_nc1 = z1['C_nf1'], z1['C_nc1']
        par_nf_nc1, par_nc_c15_1, sim_nc_c15_1, I15_app1 = z1['par_nf_nc1'], z1['par_nc_c15_1'], z1['sim_nc_c15_1'], z1['I15_app1']
        rec_t1 = np.flatnonzero(I15_app1[:, 0] >= K18_0).astype(np.int32)
        rpc1 = float(len(rec_t1) / max(len(C_nf1), 1))
        W_nc1 = _place_1c(sim_nc_c15_1, par_nc_c15_1, W15_t0, rcen_t0, rrad_t0)
        W_nf1 = chain_step(C_nf1, C_nc1, W_nc1, par_nf_nc1, rfrac=0.45, K=min(15, len(C_nc1)))

        def _score_variant(vname: str, C_app: np.ndarray, W_app: np.ndarray, I15: np.ndarray, extra: dict):
            pos_t1_new = place_rows_ms10(I15, _indexed_slice_reader(X_mm, t1_pos), W_app, C_app, threads=12)
            pos_all = np.concatenate([pos_t0, pos_t1_new], 0)
            sc = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'c3-t1-{tag}-{vname}-s{s}')
            by_c = summarize_scores_by_group(sc, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            entry = {
                'variant': vname, 'seed': s, 'pass1_rpc': round(rpc1, 2),
                'recruited_n': int(len(rec_t1)), 'scores': by_c, **extra,
            }
            res['runs'][f'{vname}_s{s}'] = entry
            ns = by_c['new_novel']
            log(f'C3 T1 ({tag}) {vname:9s} s{s}: rpc1={rpc1:.1f} nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]} B15={ns["B15"]}')

        # 1. one_pass
        C_app1 = np.concatenate([C18_t0, C_nf1], 0)
        W_app1 = np.concatenate([W18_t0, W_nf1], 0)
        _score_variant('one_pass', C_app1, W_app1, I15_app1, {'k_fine': int(len(C_nf1)), 'k_coarse': int(len(C_nc1))})

        # Shared refitted fine centroids on all recruited rows (used by both two_pass and fine_only!)
        rec_m1_p = sd / 'rec_m1.i32.npy'
        np.save(rec_m1_p, t1_pos[rec_t1])
        k_f2 = max(32, int(round(len(rec_t1) / 64.0)))
        spec_rec = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(rec_m1_p)}
        C_nf2 = run_emeans_subproc(spec_rec, k_f2, sd / 'c_nf2.npy', seed=20263160 + s, epochs=3, tag=f'c3-t1-{tag}-p2f-s{s}')
        k_c2 = max(8, int(round(k_f2 / 32.0)))
        C_nc2 = run_emeans_subproc(spec_rec, k_c2, sd / 'c_nc2.npy', seed=20263180 + s, epochs=3, tag=f'c3-t1-{tag}-p2c-s{s}')

        C_app2 = np.concatenate([C18_t0, C_nf2], 0)
        g = lease(f'c3-t1-{tag}-p2s-s{s}')
        try:
            par_nf2_nc2, _ = exact_topk_gpu(C_nf2, len(C_nf2), C_nc2, k=min(15, len(C_nc2)), tag='c3-t1-nf2nc2')
            par_nc2_c15, sim_nc2_c15 = exact_topk_gpu(C_nc2, len(C_nc2), C15_t0, k=15, tag='c3-t1-nc2c15')
            par_nf2_nc1, _ = exact_topk_gpu(C_nf2, len(C_nf2), C_nc1, k=min(15, len(C_nc1)), tag='c3-t1-nf2nc1')
            I15_app2, _ = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), n1, C_app2, k=15, tag='c3-t1-app2')
        finally:
            g.release()

        # 2. two_pass
        W_nc2 = _place_1c(sim_nc2_c15, par_nc2_c15, W15_t0, rcen_t0, rrad_t0)
        W_nf2_2p = chain_step(C_nf2, C_nc2, W_nc2, par_nf2_nc2, rfrac=0.45, K=min(15, len(C_nc2)))
        _score_variant('two_pass', C_app2, np.concatenate([W18_t0, W_nf2_2p], 0), I15_app2,
                       {'k_fine': int(len(C_nf2)), 'k_coarse': int(len(C_nc2))})

        # 3. fine_only (keep pass-1 C_nc1 & W_nc1 fixed!)
        W_nf2_fo = chain_step(C_nf2, C_nc1, W_nc1, par_nf2_nc1, rfrac=0.45, K=min(15, len(C_nc1)))
        _score_variant('fine_only', C_app2, np.concatenate([W18_t0, W_nf2_fo], 0), I15_app2,
                       {'k_fine': int(len(C_nf2)), 'k_coarse': int(len(C_nc1))})

        # 4. top_up (keep pass-1 C_nc1, W_nc1, C_nf1, W_nf1 fixed; split overfull new cells > 100!)
        # Gather vectors only for recruited rows in overfull cells
        c0_rec_local = (I15_app1[rec_t1, 0] - K18_0).astype(np.int32)
        cnt1 = np.bincount(c0_rec_local, minlength=len(C_nf1))
        over_m = cnt1[c0_rec_local] > 100
        sub_rec_t1 = rec_t1[over_m]
        sub_c0_loc = c0_rec_local[over_m]
        # Read sorted unique M1 positions for fast I/O
        u_m1, inv = np.unique(t1_pos[sub_rec_t1], return_inverse=True)
        X_sub = np.asarray(X_mm[u_m1], np.float32)[inv] if len(u_m1) else np.zeros((0, 768), np.float32)
        C_ch, W_ch, _ = _build_top_up_children(X_sub, sub_c0_loc, len(C_nf1), C_nf1, W_nf1, seed=s, cell_cap=100)
        C_app_tu = np.concatenate([C18_t0, C_nf1, C_ch], 0)
        W_app_tu = np.concatenate([W18_t0, W_nf1, W_ch], 0)
        g = lease(f'c3-t1-{tag}-tu-s{s}')
        try:
            I15_tu, _ = exact_topk_gpu(_indexed_reader(X_mm, t1_pos), n1, C_app_tu, k=15, tag='c3-t1-tu')
        finally:
            g.release()
        _score_variant('top_up', C_app_tu, W_app_tu, I15_tu,
                       {'k_fine': int(len(C_nf1) + len(C_ch)), 'k_added_children': int(len(C_ch)), 'k_coarse': int(len(C_nc1))})

    out_p.write_text(json.dumps(res, indent=1))
    return res


def run_external_c3(tier_key: str, tier_id: int, r1_dir: Path, pca_path: Path, meta_path: Path, label_cols: list[str], seeds=(0, 1, 2, 3, 4)) -> dict:
    out_p = R3_C3 / f'{tier_key}_c3.json'
    if out_p.exists():
        log(f'C3 {tier_key} already done')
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
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    rcen_t0, rrad_t0 = rz0['rcen'], rz0['rrad']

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

    res = {'tier': tier_key, 'seeds': list(seeds), 'runs': {}, 'coarse_diag': {}}

    for s in seeds:
        # Reuse pass-1 caches read-only from R2 (s0..s2) and C1 (s3..s4)!
        if s < 3:
            sd_in = R2_SEEDS / f'{tier_key}_cache' / f's{s}'
            nz = np.load(sd_in / 'b3_nf_and_app.npz')
            C_nc1 = np.load(sd_in / 'c_nc.npy')
        else:
            sd_in = R3_C1 / 'caches' / f'{tier_key}_s{s}'
            nz = np.load(sd_in / 'c1_nf_and_app.npz')
            C_nc1 = nz['C_nc']
        C_nf1, par_nf_nc1, par_nc_c15_1, sim_nc_c15_1, I15_app1 = (
            nz['C_nf'], nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15'], nz['I15_app']
        )
        rec_idx = np.flatnonzero(I15_app1[:, 0] >= K18_0).astype(np.int32)
        rpc1 = float(len(rec_idx) / max(len(C_nf1), 1))
        W_nc1 = _place_1c(sim_nc_c15_1, par_nc_c15_1, W15_t0, rcen_t0, rrad_t0)
        W_nf1 = chain_step(C_nf1, C_nc1, W_nc1, par_nf_nc1, rfrac=0.45, K=min(15, len(C_nc1)))

        sd = CACHES / f'{tier_key}_s{s}'
        sd.mkdir(parents=True, exist_ok=True)

        def _score_ext(vname: str, C_app: np.ndarray, W_app: np.ndarray, I15: np.ndarray, extra: dict):
            pos_t1_new = place_rows_ms10(I15, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
            pos_all = np.concatenate([pos_t0, pos_t1_new], 0)
            sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'c3-{tier_key}-{vname}-s{s}')
            by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
            nm = q_group == 1
            for col, larr in extra_labels.items():
                ql, nl_ = larr[q_pos[nm]], larr[sc['top15'][nm]]
                v = ql >= 0
                if v.any(): by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)
            entry = {'variant': vname, 'seed': s, 'pass1_rpc': round(rpc1, 2), 'recruited_n': int(len(rec_idx)), 'scores': by_g, **extra}
            res['runs'][f'{vname}_s{s}'] = entry
            ns = by_g['new_novel']
            log(f'C3 {tier_key} {vname:9s} s{s}: rpc1={rpc1:.1f} nov={ns["wide15"]}/{ns["wide100"]}/{ns["wide400"]}/{ns["wide2000"]} B15={ns["B15"]}')

        # 1. one_pass
        _score_ext('one_pass', np.concatenate([C18_t0, C_nf1], 0), np.concatenate([W18_t0, W_nf1], 0), I15_app1,
                   {'k_fine': int(len(C_nf1)), 'k_coarse': int(len(C_nc1))})

        # Shared refitted fine + coarse centroids on recruited rows
        rec_p = sd / 'rec_idx.i32.npy'
        np.save(rec_p, rec_idx)
        k_f2 = max(32, int(round(len(rec_idx) / 64.0)))
        k_c2 = max(8, int(round(k_f2 / 32.0)))
        spec_r = {'mode': 'npy', 'path': str(pca_path), 'indices_path': str(rec_p)}
        C_nf2 = run_emeans_subproc(spec_r, k_f2, sd / 'c_nf2.npy', seed=20263260 + tier_id * 100 + s, epochs=5, tag=f'c3-{tier_key}-p2f-s{s}')
        C_nc2 = run_emeans_subproc(spec_r, k_c2, sd / 'c_nc2.npy', seed=20263280 + tier_id * 100 + s, epochs=5, tag=f'c3-{tier_key}-p2c-s{s}')

        C_app2 = np.concatenate([C18_t0, C_nf2], 0)
        g = lease(f'c3-{tier_key}-p2s-s{s}')
        try:
            par_nf2_nc2, _ = exact_topk_gpu(C_nf2, len(C_nf2), C_nc2, k=min(15, len(C_nc2)), tag='c3-nf2nc2')
            par_nc2_c15, sim_nc2_c15 = exact_topk_gpu(C_nc2, len(C_nc2), C15_t0, k=15, tag='c3-nc2c15')
            par_nf2_nc1, _ = exact_topk_gpu(C_nf2, len(C_nf2), C_nc1, k=min(15, len(C_nc1)), tag='c3-nf2nc1')
            I15_app2, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app2, k=15, tag='c3-app2')
        finally:
            g.release()

        # 2. two_pass
        W_nc2 = _place_1c(sim_nc2_c15, par_nc2_c15, W15_t0, rcen_t0, rrad_t0)
        W_nf2_2p = chain_step(C_nf2, C_nc2, W_nc2, par_nf2_nc2, rfrac=0.45, K=min(15, len(C_nc2)))
        _score_ext('two_pass', C_app2, np.concatenate([W18_t0, W_nf2_2p], 0), I15_app2,
                   {'k_fine': int(len(C_nf2)), 'k_coarse': int(len(C_nc2))})

        # Diagnose coarse layer before vs after refit (on seed 0)!
        if s == 0:
            def _coarse_geom_stats(C_c, W_c):
                # Pairwise vector distance vs 3D distance Spearman rho + 3D spread + mean dist to 15-NN
                S = np.clip(C_c @ C_c.T, -1.0, 1.0)
                dv = np.sqrt(np.maximum(2.0 - 2.0 * S, 0.0))
                d3 = np.linalg.norm(W_c[:, None, :] - W_c[None, :, :], axis=2)
                iu = np.triu_indices(len(C_c), k=1)
                rho = float(spearmanr(dv[iu], d3[iu]).statistic) if len(iu[0]) > 5 else 0.0
                # Spread (mean radius from centroid mean) and nearest-neighbor 3D spacing
                np.fill_diagonal(d3, 1e9)
                nn1 = float(np.median(d3.min(axis=1)))
                rad = float(np.median(np.linalg.norm(W_c - W_c.mean(axis=0), axis=1)))
                return {'k_coarse': int(len(C_c)), 'vec_vs_3d_spearman': round(rho, 4), 'nn1_3d_med': round(nn1, 4), 'spread_3d_med': round(rad, 4)}
            # Also how far each pass-2 coarse anchor sits from its nearest pass-1 coarse anchor
            d_shift, _ = cKDTree(W_nc1).query(W_nc2, k=1)
            # And how many distinct T0 C15 parents are hit by top-1
            p1_top1_uniq = int(len(np.unique(par_nc_c15_1[:, 0])))
            p2_top1_uniq = int(len(np.unique(par_nc2_c15[:, 0])))
            res['coarse_diag'] = {
                'pass1': {**_coarse_geom_stats(C_nc1, W_nc1), 'distinct_top1_c15': p1_top1_uniq},
                'pass2': {**_coarse_geom_stats(C_nc2, W_nc2), 'distinct_top1_c15': p2_top1_uniq},
                'p2_to_nearest_p1_3d_med': round(float(np.median(d_shift)), 4),
                'p2_to_nearest_p1_3d_p90': round(float(np.percentile(d_shift, 90)), 4),
            }

        # 3. fine_only (keep C_nc1 and W_nc1 strictly fixed!)
        W_nf2_fo = chain_step(C_nf2, C_nc1, W_nc1, par_nf2_nc1, rfrac=0.45, K=min(15, len(C_nc1)))
        _score_ext('fine_only', C_app2, np.concatenate([W18_t0, W_nf2_fo], 0), I15_app2,
                   {'k_fine': int(len(C_nf2)), 'k_coarse': int(len(C_nc1))})

        # 4. top_up (keep pass-1 C_nc1, W_nc1, C_nf1, W_nf1 fixed; split overfull new cells > 100!)
        c0_rec_local = (I15_app1[rec_idx, 0] - K18_0).astype(np.int32)
        X_rec = np.asarray(X1_mm[rec_idx], np.float32)
        C_ch, W_ch, _ = _build_top_up_children(X_rec, c0_rec_local, len(C_nf1), C_nf1, W_nf1, seed=s, cell_cap=100)
        C_app_tu = np.concatenate([C18_t0, C_nf1, C_ch], 0)
        W_app_tu = np.concatenate([W18_t0, W_nf1, W_ch], 0)
        g = lease(f'c3-{tier_key}-tu-s{s}')
        try:
            I15_tu, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app_tu, k=15, tag='c3-tu')
        finally:
            g.release()
        _score_ext('top_up', C_app_tu, W_app_tu, I15_tu,
                   {'k_fine': int(len(C_nf1) + len(C_ch)), 'k_added_children': int(len(C_ch)), 'k_coarse': int(len(C_nc1))})

    out_p.write_text(json.dumps(res, indent=1))
    return res


def choose_from_tier1(dev_res: dict, seeds: tuple[int, ...]) -> dict:
    """Strictly choose variant on Tier 1 dev case (zero peeking at RxRx1/RxRx3!)."""
    runs = dev_res['runs']
    def _m(v, m):
        return float(np.mean([runs[f'{v}_s{s}']['scores']['new_novel'][m] for s in seeds]))

    base = {m: _m('one_pass', m) for m in ('wide15', 'wide100', 'wide400')}
    cand_stats = {}
    best_v, best_gain = 'one_pass', 0.0
    for v in ('two_pass', 'fine_only', 'top_up'):
        sc = {m: _m(v, m) for m in ('wide15', 'wide100', 'wide400')}
        diffs = {m: round(sc[m] - base[m], 3) for m in ('wide15', 'wide100', 'wide400')}
        no_loss = all(diffs[m] >= -0.5 for m in ('wide15', 'wide100', 'wide400'))
        better15 = diffs['wide15'] > 0.0
        gain_sum = diffs['wide15'] + diffs['wide100'] + diffs['wide400']
        cand_stats[v] = {'scores': {k: round(val, 3) for k, val in sc.items()}, 'diffs_vs_one_pass': diffs,
                         'passes_dev_constraints': bool(no_loss and better15), 'gain_sum': round(gain_sum, 3)}
        if no_loss and better15 and gain_sum > best_gain:
            best_gain = gain_sum
            best_v = v
    return {'chosen_variant': best_v, 'one_pass_base': {k: round(v, 3) for k, v in base.items()}, 'candidates': cand_stats}


def main():
    t0 = time.monotonic()
    R3_C3.mkdir(parents=True, exist_ok=True)
    CACHES.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='r3_c3')

    # 1. Plan's exact Tier 1 development case (thr=1.50, 3 seeds)
    dev_150 = run_tier1_dev('thr1.50', ratio_thr=1.50, use_cos1=True, seeds=(0, 1, 2))
    choice_150 = choose_from_tier1(dev_150, seeds=(0, 1, 2))
    log('C3 Tier 1 (thr=1.50) choice:', json.dumps(choice_150, indent=1))

    # 2. Additional Tier 1 harsh-undersupply diagnostic (ood > 1.80 only, crosses rpc > 100!)
    dev_180 = run_tier1_dev('ood1.80', ratio_thr=1.80, use_cos1=False, seeds=(0, 1, 2))
    choice_180 = choose_from_tier1(dev_180, seeds=(0, 1, 2))
    log('C3 Tier 1 (ood>1.80) diagnostic choice:', json.dumps(choice_180, indent=1))

    # Freeze chosen variant strictly from Tier 1 (preferring thr1.50, or ood1.80 if thr1.50 did not trigger > 100 rpc)
    # Note: we record BOTH and check the frozen choice on RxRx1 & RxRx3!
    t1_150_rpc = float(np.mean([dev_150['runs'][f'one_pass_s{s}']['pass1_rpc'] for s in (0, 1, 2)]))
    t1_180_rpc = float(np.mean([dev_180['runs'][f'one_pass_s{s}']['pass1_rpc'] for s in (0, 1, 2)]))
    frozen_variant = choice_150['chosen_variant'] if choice_150['chosen_variant'] != 'one_pass' else choice_180['chosen_variant']
    log(f'C3 frozen variant from Tier 1: {frozen_variant} (thr1.50 rpc={t1_150_rpc:.1f} -> {choice_150["chosen_variant"]}; ood1.80 rpc={t1_180_rpc:.1f} -> {choice_180["chosen_variant"]})')

    # 3. Confirm across 5 paired seeds on RxRx1 and RxRx3
    rx1 = run_external_c3('t3_rxrx1', 2, T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy', S0 / 'rxrx1' / 'meta.parquet', ['cell_type', 'sirna_id', 'well_type'], seeds=(0, 1, 2, 3, 4))
    rx3 = run_external_c3('t3_rxrx3', 3, T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy', S0 / 'rxrx3' / 'meta.parquet', ['perturbation_type', 'well_type_label', 'treatment', 'gene'], seeds=(0, 1, 2, 3, 4))

    # Check C3 pass line on RxRx1 and RxRx3 for the frozen variant (and report all 4 variants!)
    def _check_ext(ext_res: dict, vname: str) -> dict:
        runs = ext_res['runs']
        out = {}
        for m in ('wide15', 'wide100', 'wide400'):
            ds = [runs[f'{vname}_s{s}']['scores']['new_novel'][m] - runs[f'one_pass_s{s}']['scores']['new_novel'][m] for s in range(5)]
            out[m] = {'mean': round(float(np.mean(ds)), 3), 'min': round(float(np.min(ds)), 3), 'max': round(float(np.max(ds)), 3)}
        passes = bool(out['wide15']['mean'] > 0.0 and out['wide15']['mean'] >= -0.5 and out['wide100']['mean'] >= -0.5 and out['wide400']['mean'] >= -0.5)
        return {'diffs_vs_one_pass': out, 'passes_line': passes}

    verdicts = {
        v: {'rxrx1': _check_ext(rx1, v), 'rxrx3': _check_ext(rx3, v)}
        for v in ('two_pass', 'fine_only', 'top_up')
    }
    frozen_passes_both = (
        frozen_variant != 'one_pass'
        and verdicts[frozen_variant]['rxrx1']['passes_line']
        and verdicts[frozen_variant]['rxrx3']['passes_line']
    )
    recommended = frozen_variant if frozen_passes_both else 'one_pass'

    summary = {
        'wall_s': round(time.monotonic() - t0, 1),
        't1_thr150_rpc': round(t1_150_rpc, 2),
        't1_ood180_rpc': round(t1_180_rpc, 2),
        'tier1_thr150_choice': choice_150,
        'tier1_ood180_choice': choice_180,
        'frozen_from_tier1': frozen_variant,
        'recommended_after_rxrx3_line': recommended,
        'frozen_passes_rxrx1_and_rxrx3': frozen_passes_both,
        'external_verdicts': verdicts,
        'rxrx1_coarse_diag': rx1['coarse_diag'],
        'rxrx3_coarse_diag': rx3['coarse_diag'],
    }
    (R3_C3 / 'c3_summary.json').write_text(json.dumps(summary, indent=1))
    log('C3 COMPLETE:', json.dumps({'frozen': frozen_variant, 'recommended': recommended, 'passes_both': frozen_passes_both}, indent=1))


if __name__ == '__main__':
    main()
