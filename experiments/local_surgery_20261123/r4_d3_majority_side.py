"""Round 4 — D3: One-sided placement (`majority_side`), beyond British Library (8 settings, 3 paired seeds).

Runs with and without `majority_side_placement` under the settings that came out of D2
(read automatically from `r4/d2_fit_all/d2_summary.json` -> `verdict.recommended_settings_for_d3`,
which is either `frozen-settings-r4b.json` or `frozen-settings-r4a.json`).

Eight settings (3 paired seeds `s0, s1, s2` each, identical centroids & rooms per seed):
  1. `t1_oneshot`: Tier 1 one shot (15.56M -> 19.33M)
  2. `r8_waves`:   8-round growth replay (`waves` schedule, reporting both `none` and operator `final`)
  3. `bl250k`:     British Library 250K onto 19.33M MONET
  4. `rxrx1`:      RxRx1 onto 19.33M MONET
  5. `rxrx3`:      RxRx3 onto 19.33M MONET
  6. `nct_crc`:    Histopathology holdout alone onto 19.33M MONET
  7. `gz2`:        Galaxies holdout alone onto 19.33M MONET
  8. `nih_cxr`:    Chest X-rays holdout alone onto 19.33M MONET

On every setting, splits new/novel queries by how many of their true top-100 nearest are existing rows:
  - `none_0`:     0 existing rows
  - `mixed_1_20`: 1 to 20 existing rows
  - `mixed_gt20`: > 20 existing rows
plus `all` combined (and `new_familiar` on Tier 1 & 8-round replay).

Fixed decision rule from plan-local-surgery-round4-20261125.md:
  Adopt `majority_side_placement` iff across the 8 settings:
    (a) it loses > 0.5 point at 15, 100, or 400 on NONE of the 8 settings, AND
    (b) it gains more than the paired seed spread (half-range) at 100 or 400 on at least TWO
        settings besides British Library.
"""
from __future__ import annotations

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
from experiments.local_surgery_20261123.s1_tier1 import COARSE_GROUPS, _group_coarse
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r3_c3_undersupply import _build_top_up_children
from experiments.local_surgery_20261123.r3_c4_whole_recipe import (
    _gpu_emeans,
    build_schedules,
    exact_topk_merged_t1,
    partition_new_centroids,
)
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import HOLDOUTS, R3_C6, _dataset_paths
from experiments.local_surgery_20261123.r4_core import (
    apply_arrival_r4,
    c5_bucket_scores,
    compute_fit_all_candidates_stats,
    idx_arr,
    place_rows_majority_side,
    slice_arr,
)
from experiments.local_surgery_20261123.r4_d1_rerun import load_t0_19m_data
from experiments.local_surgery_20261123.r4_d2_fit_all import R4_D2, load_tier1_shared
from experiments.local_surgery_20261123.r4_settings import (
    load_frozen_settings,
    snapshot_settings_used,
    verify_run_settings,
)

R4_D3 = OUT / 'r4' / 'd3_majority_side'
SEEDS = (0, 1, 2)


def paired_bucket_summary(runs_std: dict[str, dict], runs_maj: dict[str, dict], bucket_keys: tuple[str, ...]) -> dict[str, Any]:
    out = {}
    for bk in bucket_keys:
        n_q = runs_std['s0'][bk]['n']
        if n_q == 0:
            out[bk] = {'n': 0}
            continue
        bd = {'n': int(n_q)}
        for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'B15'):
            v0 = [float(runs_std[f's{s}'][bk][m]) for s in SEEDS]
            v1 = [float(runs_maj[f's{s}'][bk][m]) for s in SEEDS]
            ds = [b - a for a, b in zip(v0, v1)]
            hr = float((max(ds) - min(ds)) / 2.0)
            bd[m] = {
                'std_mean': round(float(np.mean(v0)), 2),
                'std_rng': [round(min(v0), 2), round(max(v0), 2)],
                'maj_mean': round(float(np.mean(v1)), 2),
                'maj_rng': [round(min(v1), 2), round(max(v1), 2)],
                'diff_mean': round(float(np.mean(ds)), 2),
                'diff_rng': [round(min(ds), 2), round(max(ds), 2)],
                'diff_hr': round(hr, 2),
                'gains_beyond_spread': bool(float(np.mean(ds)) > hr and float(np.mean(ds)) > 0.0),
                'loses_gt_0p5': bool(float(np.mean(ds)) < -0.5),
            }
        out[bk] = bd
    return out


def run_single_19m_setting(
    name: str,
    pca_path: Path,
    q_pos: np.ndarray,
    q_group: np.ndarray,
    tt_full: np.ndarray,
    t0_data: dict[str, Any],
    frozen_path: Path,
    frozen: dict[str, Any],
    frozen_sha: str,
    I15_cur_pre: np.ndarray | None = None,
    S15_cur_pre: np.ndarray | None = None,
) -> dict[str, Any]:
    out_p = R4_D3 / f'{name}.json'
    if out_p.exists():
        doc = json.loads(out_p.read_text())
        verify_run_settings(doc['std_meta'], frozen_path, context=f'd3_{name}_std')
        verify_run_settings(doc['maj_meta'], frozen_path, allowed_overrides={'majority_side_placement': True}, context=f'd3_{name}_maj')
        log(f'D3 {name} already done & verified')
        return doc

    t0_s = time.monotonic()
    X1 = np.asarray(np.load(pca_path, mmap_mode='r'), dtype=np.float16)
    N0, N1 = len(t0_data['pos_t0']), len(X1)
    C18_t0, W18_t0, rad_t0 = t0_data['C18_t0'], t0_data['W18_t0'], t0_data['rad_t0']
    C15_t0, W15_t0 = t0_data['C15_t0'], t0_data['W15_t0']
    K18_0 = len(C18_t0)
    pos_t0 = t0_data['pos_t0']
    rcen_t0, rrad_t0 = t0_data['rcen_t0'], t0_data['rrad_t0']
    cos1_p01 = t0_data['cos1_p01']

    if I15_cur_pre is None or S15_cur_pre is None:
        g = lease(f'd3-{name}-scan0')
        try:
            I15_cur_pre, S15_cur_pre = exact_topk_gpu(slice_arr(X1), N1, C18_t0, k=int(frozen['chain_k']), tag=f'd3-{name}-scan0')
        finally:
            g.release()

    runs_std, runs_maj = {}, {}
    maj_stats = {}
    last_used_std, last_used_maj = None, None
    for s in SEEDS:
        check_kernel()
        # Run arrival once (with standard placement) -> exact centroids & I15_app
        arr_out = apply_arrival_r4(
            X1, C18_t0, W18_t0, rad_t0, C15_t0, W15_t0, rcen_t0, rrad_t0,
            frozen, cos1_p01, seed=s, tag=f'd3-{name}-s{s}',
            I15_cur_pre=I15_cur_pre, S15_cur_pre=S15_cur_pre,
            majority_side_override=False,
        )
        C_app, W_app = arr_out['C_next'], arr_out['W_next']
        I15_app = arr_out['I15_app']
        pos_std = arr_out['pos_arr']
        sc_std = score_map_gpu(np.concatenate([pos_t0, pos_std], 0), q_pos, tt_full, tag=f'd3-{name}-std-s{s}')
        runs_std[f's{s}'] = c5_bucket_scores(sc_std, q_group, tt_full, N0, target_gid=1)
        last_used_std = arr_out['settings_used']

        # Exact paired majority_side placement on the IDENTICAL centroids & I15_app!
        is_new_c = np.arange(len(C_app), dtype=np.int32) >= K18_0
        pos_maj, mstat = place_rows_majority_side(I15_app, I15_cur_pre, X1, C_app, W_app, is_new_c, tag=f'd3-{name}-s{s}', threads=12)
        sc_maj = score_map_gpu(np.concatenate([pos_t0, pos_maj], 0), q_pos, tt_full, tag=f'd3-{name}-maj-s{s}')
        runs_maj[f's{s}'] = c5_bucket_scores(sc_maj, q_group, tt_full, N0, target_gid=1)
        maj_stats[f's{s}'] = mstat
        last_used_maj = snapshot_settings_used(frozen, **{**arr_out['settings_used'], 'majority_side_placement': True})

        sa, sb = runs_std[f's{s}']['all'], runs_maj[f's{s}']['all']
        log(f'D3 {name} s{s}: std={sa["wide15"]}/{sa["wide100"]}/{sa["wide400"]} vs maj={sb["wide15"]}/{sb["wide100"]}/{sb["wide400"]} '
            f'(mixed_rows={100*mstat["mixed_rows_share"]:.1f}%, old_sh={100*mstat["choose_old_share"]:.1f}%)')

    paired = paired_bucket_summary(runs_std, runs_maj, ('all', 'none_0', 'mixed_1_20', 'mixed_gt20'))
    doc = {
        'setting': name,
        'wall_s': round(time.monotonic() - t0_s, 1),
        'seeds': list(SEEDS),
        'std_meta': {'settings_file': str(frozen_path), 'settings_sha256': frozen_sha, 'settings_used': last_used_std},
        'maj_meta': {'settings_file': str(frozen_path), 'settings_sha256': frozen_sha, 'settings_used': last_used_maj},
        'runs_std': runs_std,
        'runs_maj': runs_maj,
        'maj_side_stats': maj_stats,
        'paired': paired,
    }
    verify_run_settings(doc['std_meta'], frozen_path, context=f'd3_{name}_std')
    verify_run_settings(doc['maj_meta'], frozen_path, allowed_overrides={'majority_side_placement': True}, context=f'd3_{name}_maj')
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def run_tier1_oneshot_d3(sh: dict[str, Any], frozen_path: Path, frozen: dict[str, Any], frozen_sha: str) -> dict[str, Any]:
    out_p = R4_D3 / 't1_oneshot.json'
    if out_p.exists():
        doc = json.loads(out_p.read_text())
        verify_run_settings(doc['std_meta'], frozen_path, context='d3_t1_oneshot_std')
        verify_run_settings(doc['maj_meta'], frozen_path, allowed_overrides={'majority_side_placement': True}, context='d3_t1_oneshot_maj')
        log('D3 t1_oneshot already done & verified')
        return doc

    t0_s = time.monotonic()
    X_mm, X_t1 = sh['X_mm'], sh['X_t1']
    t0_pos, t1_pos = sh['t0_pos'], sh['t1_pos']
    n0, n1 = len(t0_pos), len(t1_pos)
    C15_t0, W15_t0 = sh['C15_t0'], sh['W15_t0']
    C18_t0, W18_t0 = sh['C18_t0'], sh['W18_t0']
    K18_0 = len(C18_t0)
    pos_t0, t0_c0 = sh['pos_t0'], sh['t0_c0']
    I15_t1_0, S15_t1_0 = sh['I15_t1_0'], sh['S15_t1_0']
    cos1_t1 = np.asarray(S15_t1_0[:, 0], dtype=np.float32)
    ood_t1 = sh['ood_t1']
    c18_mass_t0 = sh['c18_mass_t0']
    rcen_t0, rrad_t0 = sh['rcen_t0'], sh['rrad_t0']
    med_c18, cos1_p01 = sh['med_c18'], sh['cos1_p01']

    novelty_mode = str(frozen['novelty_mode'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    fit_all_margin = None if frozen.get('fit_all_margin') is None else float(frozen['fit_all_margin'])
    min_grp = int(frozen['min_group_size'])
    overload_factor = float(frozen['overload_factor'])
    chain_k = int(frozen['chain_k'])
    chain_rfrac = float(frozen['chain_radius_frac'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])

    cache_dir = R4_D3 / 't1_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    runs_std_nov, runs_maj_nov = {}, {}
    runs_std_fam, runs_maj_fam = {}, {}
    maj_stats = {}

    for s in SEEDS:
        check_kernel()
        C_nf = np.zeros((0, 768), np.float32)
        W_nf = np.zeros((0, 3), np.float64)
        is_kept_nov = np.zeros(n1, dtype=bool)
        if novelty_mode == 'gated_ood_ratio':
            raw_idx = np.flatnonzero((cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)).astype(np.int32)
            raw_p = cache_dir / f'raw_m1_s{s}.i32.npy'
            np.save(raw_p, t1_pos[raw_idx])
            k_cand = max(16, int(round(len(raw_idx) / 64.0)))
            cp = cache_dir / f'cand_s{s}.npy'
            cp.unlink(missing_ok=True)
            C_cand = run_emeans_subproc({'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_p)}, k_cand, cp, seed=20261130 + s, epochs=3, tag=f'd3-t1-g-s{s}')
            raw_p.unlink(missing_ok=True); cp.unlink(missing_ok=True); cp.with_suffix('.spec.json').unlink(missing_ok=True); cp.with_suffix('.fit.json').unlink(missing_ok=True)
            g = lease(f'd3-t1-gf-s{s}')
            try:
                Ic, Sc = exact_topk_gpu(slice_arr(X_t1[raw_idx]), len(raw_idx), C_cand, k=1, tag='d3-t1-gf')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_t1[raw_idx]
            keep_c = np.flatnonzero(np.bincount(Ic[beats, 0], minlength=len(C_cand)) >= min_grp)
            if len(keep_c) > 0:
                C_nf = C_cand[keep_c]
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                is_kept_nov[raw_idx[beats & km[Ic[:, 0]]]] = True
        else:
            k_cand = max(16, int(round(n1 / 64.0)))
            cp = cache_dir / f'fa_cand_s{s}.npy'
            cp.unlink(missing_ok=True)
            C_cand = run_emeans_subproc({'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(T1 / 't1_pos.i32.npy')}, k_cand, cp, seed=20261130 + s, epochs=3, tag=f'd3-t1-fa-s{s}')
            cp.unlink(missing_ok=True); cp.with_suffix('.spec.json').unlink(missing_ok=True); cp.with_suffix('.fit.json').unlink(missing_ok=True)
            g = lease(f'd3-t1-faf-s{s}')
            try:
                Ic, Sc = exact_topk_gpu(slice_arr(X_t1), n1, C_cand, k=1, tag='d3-t1-faf')
            finally:
                g.release()
            cnt_beats, mean_gain, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_t1, len(C_cand))
            keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= float(fit_all_margin)))
            if len(keep_c) > 0:
                C_nf = C_cand[keep_c]
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                is_kept_nov[np.flatnonzero(beats & km[Ic[:, 0]])] = True

        if len(C_nf) > 0:
            kept_loc = np.flatnonzero(is_kept_nov).astype(np.int32)
            k_nc = max(8, min(len(C_nf), int(round(len(C_nf) / 32.0))))
            C_nc = _gpu_emeans(X_t1[kept_loc], k_nc, seed=20261140 + s, epochs=3, tag=f'd3-t1-nc-s{s}')
            g = lease(f'd3-t1-par-s{s}')
            try:
                par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(chain_k, len(C_nc)), tag='d3-t1-nfnc')
                par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=chain_k, tag='d3-t1-ncc15')
            finally:
                g.release()
            W_nc, _ = push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), rcen_t0, rrad_t0, margin=1.2)
            W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc)))
            g = lease(f'd3-t1-c3-s{s}')
            try:
                I_n1, S_n1 = exact_topk_gpu(slice_arr(X_t1), n1, C_nf, k=1, tag='d3-t1-c3')
            finally:
                g.release()
            rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_t1)
            if len(rec_loc) / max(len(C_nf), 1) > c3_thr and c3_var == 'top_up' and len(rec_loc) >= min_grp:
                C_ch, W_ch, _ = _build_top_up_children(X_t1[rec_loc], I_n1[rec_loc, 0], len(C_nf), C_nf, W_nf, seed=s * 100 + 7, cell_cap=int(c3_thr))
                if len(C_ch) > 0:
                    C_nf = np.concatenate([C_nf, C_ch], 0)
                    W_nf = np.concatenate([W_nf, W_ch], 0)

        # Overload splits of existing T0 cells
        non_nov_c0 = np.asarray(I15_t1_0[~is_kept_nov, 0])
        add_c18 = np.bincount(non_nov_c0, minlength=K18_0)
        mass_after = c18_mass_t0 + add_c18
        over_cells = np.flatnonzero((add_c18 > 0) & (mass_after > overload_factor * med_c18) & (add_c18 >= 0.25 * np.maximum(c18_mass_t0, 1)))
        t1_c0 = np.asarray(I15_t1_0[:, 0])
        is_ov = np.zeros(K18_0, bool); is_ov[over_cells] = True
        over_t0_idx = np.flatnonzero(is_ov[t0_c0])
        over_t1_idx = np.flatnonzero((~is_kept_nov) & is_ov[t1_c0])
        o0 = np.argsort(t0_c0[over_t0_idx], kind='stable'); o1 = np.argsort(t1_c0[over_t1_idx], kind='stable')
        u0, s0_i = np.unique(t0_c0[over_t0_idx][o0], return_index=True); e0 = np.r_[s0_i[1:], len(over_t0_idx)]
        map0 = {int(c): over_t0_idx[o0][a:b] for c, a, b in zip(u0, s0_i, e0)}
        u1, s1_i = np.unique(t1_c0[over_t1_idx][o1], return_index=True); e1 = np.r_[s1_i[1:], len(over_t1_idx)]
        map1 = {int(c): over_t1_idx[o1][a:b] for c, a, b in zip(u1, s1_i, e1)}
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
                nr_ = np.linalg.norm(S, axis=1); lv = nr_ > 1e-8
                K_init[lv] = S[lv] / nr_[lv, None]
            for v_c in K_init: split_vecs.append(v_c); split_pars.append(c)
        C_sp = np.asarray(split_vecs, np.float32) if split_vecs else np.zeros((0, 768), np.float32)
        sp_par = np.asarray(split_pars, np.int32)
        if len(C_sp):
            g = lease(f'd3-t1-sppar-s{s}')
            try:
                par_sp_t0, _ = exact_topk_gpu(C_sp, len(C_sp), C18_t0, k=chain_k, tag='d3-t1-sppar')
            finally:
                g.release()
            for i_sp, p_id in enumerate(sp_par):
                if par_sp_t0[i_sp, 0] != p_id:
                    par_sp_t0[i_sp] = [p_id] + [x for x in par_sp_t0[i_sp] if x != p_id][:chain_k - 1]
            W_sp = chain_step(C_sp, C18_t0, W18_t0, par_sp_t0, rfrac=chain_rfrac, K=chain_k)
        else:
            W_sp = np.zeros((0, 3), np.float64)

        # Put old-side centroids [C18_t0, C_sp] and new-region centroids C_nf clearly separated!
        # Old side = [0, K18_0 + len(C_sp)), New side = [K18_0 + len(C_sp), end)
        C_old_all = np.concatenate([C18_t0, C_sp], 0) if len(C_sp) else C18_t0
        W_old_all = np.concatenate([W18_t0, W_sp], 0) if len(C_sp) else W18_t0
        old_end = len(C_old_all)
        C_app = np.concatenate([C_old_all, C_nf], 0)
        W_app = np.concatenate([W_old_all, W_nf], 0)

        I15_old_only, S15_old_only = exact_topk_merged_t1(X_t1, I15_t1_0, S15_t1_0, C_sp, K18_0, tag=f'd3-t1-old-s{s}')
        I15_app, _ = exact_topk_merged_t1(X_t1, I15_old_only, S15_old_only, C_nf, old_end, tag=f'd3-t1-app-s{s}')

        # Standard placement
        pos_std = place_rows_ms10(I15_app, idx_arr(X_t1), W_app, C_app, threads=12)
        sc_std = score_map_gpu(np.concatenate([pos_t0, pos_std], 0), sh['q_concat_pos'], sh['tt_full'], tag=f'd3-t1-std-s{s}')
        runs_std_nov[f's{s}'] = c5_bucket_scores(sc_std, sh['q_coarse'], sh['tt_full'], n0, target_gid=2)
        runs_std_fam[f's{s}'] = c5_bucket_scores(sc_std, sh['q_coarse'], sh['tt_full'], n0, target_gid=1)

        # Majority-side placement (old = T0 + splits of T0 cells; new = C_nf)
        is_new_c = np.arange(len(C_app), dtype=np.int32) >= old_end
        pos_maj, mstat = place_rows_majority_side(I15_app, I15_old_only, X_t1, C_app, W_app, is_new_c, tag=f'd3-t1-s{s}', threads=12)
        sc_maj = score_map_gpu(np.concatenate([pos_t0, pos_maj], 0), sh['q_concat_pos'], sh['tt_full'], tag=f'd3-t1-maj-s{s}')
        runs_maj_nov[f's{s}'] = c5_bucket_scores(sc_maj, sh['q_coarse'], sh['tt_full'], n0, target_gid=2)
        runs_maj_fam[f's{s}'] = c5_bucket_scores(sc_maj, sh['q_coarse'], sh['tt_full'], n0, target_gid=1)
        maj_stats[f's{s}'] = mstat
        sa, sb = runs_std_nov[f's{s}']['all'], runs_maj_nov[f's{s}']['all']
        log(f'D3 t1_oneshot s{s} nov: std={sa["wide15"]}/{sa["wide100"]}/{sa["wide400"]} vs maj={sb["wide15"]}/{sb["wide100"]}/{sb["wide400"]}')

    used_std = snapshot_settings_used(frozen, majority_side_placement=False)
    used_maj = snapshot_settings_used(frozen, majority_side_placement=True)
    doc = {
        'setting': 't1_oneshot',
        'wall_s': round(time.monotonic() - t0_s, 1),
        'seeds': list(SEEDS),
        'std_meta': {'settings_file': str(frozen_path), 'settings_sha256': frozen_sha, 'settings_used': used_std},
        'maj_meta': {'settings_file': str(frozen_path), 'settings_sha256': frozen_sha, 'settings_used': used_maj},
        'runs_std': runs_std_nov,
        'runs_maj': runs_maj_nov,
        'runs_std_familiar': runs_std_fam,
        'runs_maj_familiar': runs_maj_fam,
        'maj_side_stats': maj_stats,
        'paired': paired_bucket_summary(runs_std_nov, runs_maj_nov, ('all', 'none_0', 'mixed_1_20', 'mixed_gt20')),
        'paired_familiar': paired_bucket_summary(runs_std_fam, runs_maj_fam, ('all', 'none_0', 'mixed_1_20', 'mixed_gt20')),
    }
    verify_run_settings(doc['std_meta'], frozen_path, context='d3_t1_oneshot_std')
    verify_run_settings(doc['maj_meta'], frozen_path, allowed_overrides={'majority_side_placement': True}, context='d3_t1_oneshot_maj')
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def run_r8_waves_d3(sh: dict[str, Any], frozen_path: Path, frozen: dict[str, Any], frozen_sha: str) -> dict[str, Any]:
    """8-round `waves` growth replay (3 paired seeds), placing arriving rows WITH and WITHOUT `majority_side`
    on identical centroid/region trajectories (reporting end-of-round-8 `none` AND operator `final`)."""
    out_p = R4_D3 / 'r8_waves.json'
    if out_p.exists():
        doc = json.loads(out_p.read_text())
        verify_run_settings(doc['std_meta'], frozen_path, context='d3_r8_waves_std')
        verify_run_settings(doc['maj_meta'], frozen_path, allowed_overrides={'majority_side_placement': True}, context='d3_r8_waves_maj')
        log('D3 r8_waves already done & verified')
        return doc

    t0_s = time.monotonic()
    X_mm, X_t1 = sh['X_mm'], sh['X_t1']
    t0_pos, t1_pos = sh['t0_pos'], sh['t1_pos']
    n0, n1 = len(t0_pos), len(t1_pos)
    N_full = n0 + n1
    all_m1_pos = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    C15_t0, W15_t0 = sh['C15_t0'], sh['W15_t0']
    C18_t0, W18_t0 = sh['C18_t0'], sh['W18_t0']
    rad18_t0 = np.load(T1 / 't0' / 'c18_radii.f32.npy').astype(np.float32)
    K18_0 = len(C18_t0)
    pos_t0 = sh['pos_t0']
    t0_c0 = sh['t0_c0']
    I15_t1_0, S15_t1_0 = sh['I15_t1_0'], sh['S15_t1_0']
    rcen_t0, rrad_t0 = sh['rcen_t0'], sh['rrad_t0']
    med_c18, cos1_p01 = sh['med_c18'], sh['cos1_p01']
    t1_round = build_schedules(8)['waves']

    novelty_mode = str(frozen['novelty_mode'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    fit_all_margin = None if frozen.get('fit_all_margin') is None else float(frozen['fit_all_margin'])
    min_grp = int(frozen['min_group_size'])
    overload_factor = float(frozen['overload_factor'])
    chain_k = int(frozen['chain_k'])
    chain_rfrac = float(frozen['chain_radius_frac'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])

    runs_std_none, runs_maj_none = {}, {}
    runs_std_fin, runs_maj_fin = {}, {}
    runs_std_fam, runs_maj_fam = {}, {}

    for s in SEEDS:
        check_kernel()
        C_fixed = C18_t0.copy()
        W_fixed = W18_t0.copy()
        rad_fixed = rad18_t0.copy()
        regions: list[dict[str, Any]] = []
        next_reg_id = 1

        pos_std = np.zeros((N_full, 3), dtype=np.float32); pos_std[:n0] = pos_t0
        pos_maj = np.zeros((N_full, 3), dtype=np.float32); pos_maj[:n0] = pos_t0
        c0_all = np.full(N_full, -1, dtype=np.int32); c0_all[:n0] = t0_c0
        row_reg_id = np.zeros(N_full, dtype=np.int32)
        present_mask = np.zeros(N_full, dtype=bool); present_mask[:n0] = True

        def assemble():
            Cs = [C_fixed]; Ws = [W_fixed]; Rads = [rad_fixed]
            regs = [np.zeros(len(C_fixed), dtype=np.int32)]
            offsets = {}
            cur = len(C_fixed)
            for reg in regions:
                k = len(reg['C_nf'])
                if k == 0: continue
                offsets[reg['id']] = (cur, cur + k)
                Cs.append(reg['C_nf']); Ws.append(reg['W_nf']); Rads.append(reg['rad'])
                regs.append(np.full(k, reg['id'], dtype=np.int32))
                cur += k
            return np.concatenate(Cs, 0), np.concatenate(Ws, 0), np.concatenate(Rads, 0), np.concatenate(regs, 0), offsets

        def place_1c_local(C_nc: np.ndarray, obs_cen: np.ndarray, obs_rad: np.ndarray, tag: str) -> np.ndarray:
            g = lease(tag)
            try:
                par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=chain_k, tag=tag)
            finally:
                g.release()
            W_nc, _ = push_outside_spheres(_start_1c(sim_nc_c15, par_nc_c15, W15_t0), obs_cen, obs_rad, margin=1.2)
            return W_nc

        for r in range(1, 9):
            r_t1_idx = np.flatnonzero(t1_round == r).astype(np.int32)
            r_concat = n0 + r_t1_idx
            X_batch = X_t1[r_t1_idx]
            n_batch = len(X_batch)
            C_cur, W_cur, rad_cur, reg_of_c, _ = assemble()

            I15_cur, S15_cur = exact_topk_merged_t1(X_batch, I15_t1_0[r_t1_idx], S15_t1_0[r_t1_idx], C_cur[K18_0:], K18_0, tag=f'd3-r8-sc-s{s}-r{r}')
            cos1_b = S15_cur[:, 0]

            kept_nov_mask = np.zeros(n_batch, dtype=bool)
            C_nf_new = np.zeros((0, 768), np.float32)
            if novelty_mode == 'gated_ood_ratio':
                ood_b = compute_ood_ratio(S15_cur, I15_cur, rad_cur)
                raw_nov_loc = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr))
                if len(raw_nov_loc) >= min_grp:
                    X_raw = X_batch[raw_nov_loc]
                    k_cand = max(4, int(round(len(raw_nov_loc) / 64.0)))
                    C_cand = _gpu_emeans(X_raw, k_cand, seed=20261000 + s * 1000 + r, epochs=3, tag=f'd3-r8-g-s{s}-r{r}')
                    g = lease(f'd3-r8-gf-s{s}-r{r}')
                    try:
                        Ic, Sc = exact_topk_gpu(slice_arr(X_raw), len(X_raw), C_cand, k=1, tag='d3-r8-gf')
                    finally:
                        g.release()
                    beats = Sc[:, 0] >= cos1_b[raw_nov_loc]
                    keep_c = np.flatnonzero(np.bincount(Ic[beats, 0], minlength=len(C_cand)) >= min_grp)
                    if len(keep_c) > 0:
                        C_nf_new = C_cand[keep_c]
                        km = np.zeros(len(C_cand), bool); km[keep_c] = True
                        kept_nov_mask[raw_nov_loc[beats & km[Ic[:, 0]]]] = True
            else:
                if n_batch >= min_grp:
                    k_cand = max(16, int(round(n_batch / 64.0)))
                    C_cand = _gpu_emeans(X_batch, k_cand, seed=20261000 + s * 1000 + r, epochs=3, tag=f'd3-r8-fa-s{s}-r{r}')
                    g = lease(f'd3-r8-faf-s{s}-r{r}')
                    try:
                        Ic, Sc = exact_topk_gpu(slice_arr(X_batch), n_batch, C_cand, k=1, tag='d3-r8-faf')
                    finally:
                        g.release()
                    cnt_b, mean_g, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_b, len(C_cand))
                    keep_c = np.flatnonzero((cnt_b >= min_grp) & (mean_g >= float(fit_all_margin)))
                    if len(keep_c) > 0:
                        C_nf_new = C_cand[keep_c]
                        km = np.zeros(len(C_cand), bool); km[keep_c] = True
                        kept_nov_mask[np.flatnonzero(beats & km[Ic[:, 0]])] = True

            if len(C_nf_new) > 0:
                kept_loc = np.flatnonzero(kept_nov_mask)
                k_nc = max(4, min(len(C_nf_new), max(8 if len(kept_loc) > 100_000 else 4, int(round(len(C_nf_new) / 32.0)))))
                C_nc_new = _gpu_emeans(X_batch[kept_loc], k_nc, seed=20262000 + s * 1000 + r, epochs=3, tag=f'd3-r8-nc-s{s}-r{r}')
                g = lease(f'd3-r8-par-s{s}-r{r}')
                try:
                    par_nf_nc, _ = exact_topk_gpu(C_nf_new, len(C_nf_new), C_nc_new, k=min(chain_k, len(C_nc_new)), tag='d3-r8-par')
                finally:
                    g.release()
                # Existing obstacle spheres = T0 rooms + current region coarse spheres
                obs_c_list, obs_r_list = [rcen_t0], [rrad_t0]
                for reg in regions:
                    if len(reg['W_nf']) > 0:
                        rc = reg['W_nf'].mean(axis=0, keepdims=True)
                        rr = np.array([max(float(np.linalg.norm(reg['W_nf'] - rc, axis=1).mean()) * 1.5, 0.5)])
                        obs_c_list.append(rc); obs_r_list.append(rr)
                W_nc_new = place_1c_local(C_nc_new, np.concatenate(obs_c_list, 0), np.concatenate(obs_r_list, 0), tag=f'd3-r8-1c-s{s}-r{r}')
                W_nf_new = chain_step(C_nf_new, C_nc_new, W_nc_new, par_nf_nc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc_new)))

                g = lease(f'd3-r8-c3-s{s}-r{r}')
                try:
                    I_n1, S_n1 = exact_topk_gpu(slice_arr(X_batch), n_batch, C_nf_new, k=1, tag='d3-r8-c3')
                finally:
                    g.release()
                rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_b)
                if len(rec_loc) / max(len(C_nf_new), 1) > c3_thr and c3_var == 'top_up' and len(rec_loc) >= min_grp:
                    C_ch, W_ch, _ = _build_top_up_children(X_batch[rec_loc], I_n1[rec_loc, 0], len(C_nf_new), C_nf_new, W_nf_new, seed=s * 100 + r, cell_cap=int(c3_thr))
                    if len(C_ch) > 0:
                        C_nf_new = np.concatenate([C_nf_new, C_ch], 0)
                        W_nf_new = np.concatenate([W_nf_new, W_ch], 0)

                cc_lab = partition_new_centroids(C_nf_new, cos_thr=0.55)
                exist_c = [reg['C_nf'] for reg in regions if len(reg['C_nf']) > 0]
                exist_r = [np.full(len(reg['C_nf']), reg['id'], np.int32) for reg in regions if len(reg['C_nf']) > 0]
                C_ex = np.concatenate(exist_c, 0) if exist_c else np.zeros((0, 768), np.float32)
                R_ex = np.concatenate(exist_r, 0) if exist_r else np.zeros(0, np.int32)
                for cid_cc in np.unique(cc_lab):
                    cm = cc_lab == cid_cc
                    c_sub, w_sub = C_nf_new[cm], W_nf_new[cm]
                    merged_into = None
                    if len(C_ex) > 0:
                        mv = c_sub.mean(axis=0); mv /= max(float(np.linalg.norm(mv)), 1e-12)
                        se = C_ex @ mv; be = int(np.argmax(se))
                        if float(se[be]) >= 0.60:
                            merged_into = int(R_ex[be])
                    if merged_into is not None:
                        for reg in regions:
                            if reg['id'] == merged_into:
                                reg['C_nf'] = np.concatenate([reg['C_nf'], c_sub], 0)
                                reg['W_nf'] = np.concatenate([reg['W_nf'], w_sub], 0)
                                reg['rad'] = np.concatenate([reg['rad'], np.ones(len(c_sub), np.float32) * 0.5])
                                break
                    else:
                        regions.append({'id': next_reg_id, 'C_nf': c_sub, 'W_nf': w_sub, 'rad': np.ones(len(c_sub), np.float32) * 0.5})
                        next_reg_id += 1

            # Overloaded cell splits (keeping new-origin cell splits, as settled in C4!)
            non_nov_c0 = I15_cur[~kept_nov_mask, 0]
            add_c = np.bincount(non_nov_c0, minlength=len(C_cur))
            cur_c_mass = np.bincount(c0_all[present_mask], minlength=len(C_cur)).astype(np.int64)
            mass_after_c = cur_c_mass + add_c
            over_cells = np.flatnonzero((add_c > 0) & (mass_after_c > overload_factor * med_c18) & (add_c >= 0.25 * np.maximum(cur_c_mass, 1)))
            old_fixed_len = len(C_fixed)
            if len(over_cells) > 0:
                is_oc = np.zeros(len(C_cur), bool); is_oc[over_cells] = True
                pres_oc = np.flatnonzero(present_mask & is_oc[c0_all])
                arr_oc_loc = np.flatnonzero((~kept_nov_mask) & is_oc[I15_cur[:, 0]])
                all_oc_m1 = np.concatenate([all_m1_pos[pres_oc], t1_pos[r_t1_idx[arr_oc_loc]]])
                all_oc_cell = np.concatenate([c0_all[pres_oc], I15_cur[arr_oc_loc, 0]])
                u_m1, inv_m1 = np.unique(all_oc_m1, return_inverse=True)
                X_oc = np.asarray(X_mm[u_m1], np.float32)
                o_c = np.argsort(all_oc_cell, kind='stable')
                uc, sc_i = np.unique(all_oc_cell[o_c], return_index=True)
                ec_i = np.r_[sc_i[1:], len(o_c)]
                inv_s = inv_m1[o_c]
                rng_sp = np.random.default_rng(20267000 + s * 1000 + r)
                sp_t0_v, sp_t0_p = [], []
                sp_nov_by_reg: dict[int, list] = {}
                for c_id, a_i, b_i in zip(uc, sc_i, ec_i):
                    loc = inv_s[a_i:b_i]
                    if len(loc) < 8: continue
                    parts = min(len(loc) // 2, int(np.clip(round(len(loc) / max(med_c18, 1.0)), 2, 4)))
                    if parts < 2: continue
                    Xc = X_oc[loc]
                    K_i = Xc[rng_sp.choice(len(Xc), parts, replace=False)].copy()
                    K_i /= np.maximum(np.linalg.norm(K_i, axis=1, keepdims=True), 1e-12)
                    for _ in range(15):
                        ass = (Xc @ K_i.T).argmax(axis=1)
                        S = np.zeros_like(K_i); np.add.at(S, ass, Xc)
                        nr_ = np.linalg.norm(S, axis=1); lv = nr_ > 1e-8
                        K_i[lv] = S[lv] / nr_[lv, None]
                    cid_i = int(c_id)
                    if cid_i < old_fixed_len:
                        for v_i in K_i: sp_t0_v.append(v_i); sp_t0_p.append(cid_i)
                    else:
                        rg = int(reg_of_c[cid_i])
                        sp_nov_by_reg.setdefault(rg, []).extend([(v_i, cid_i) for v_i in K_i])

                if sp_t0_v:
                    C_sp0 = np.asarray(sp_t0_v, np.float32); par_p0 = np.asarray(sp_t0_p, np.int32)
                    g = lease(f'd3-r8-sp0-s{s}-r{r}')
                    try:
                        par_sp0, _ = exact_topk_gpu(C_sp0, len(C_sp0), C_cur, k=chain_k, tag='d3-r8-sp0')
                    finally:
                        g.release()
                    for i, pid in enumerate(par_p0):
                        if par_sp0[i, 0] != pid:
                            par_sp0[i] = [pid] + [x for x in par_sp0[i] if x != pid][:chain_k - 1]
                    W_sp0 = chain_step(C_sp0, C_cur, W_cur, par_sp0, rfrac=chain_rfrac, K=chain_k)
                    C_fixed = np.concatenate([C_fixed, C_sp0], 0)
                    W_fixed = np.concatenate([W_fixed, W_sp0], 0)
                    rad_fixed = np.concatenate([rad_fixed, np.ones(len(C_sp0), np.float32) * 0.5])
                    m_shift = present_mask & (c0_all >= old_fixed_len)
                    c0_all[m_shift] += len(C_sp0)

                if sp_nov_by_reg:
                    all_v = np.asarray([x[0] for lst in sp_nov_by_reg.values() for x in lst], np.float32)
                    all_p = np.asarray([x[1] for lst in sp_nov_by_reg.values() for x in lst], np.int32)
                    g = lease(f'd3-r8-spn-s{s}-r{r}')
                    try:
                        par_spn, _ = exact_topk_gpu(all_v, len(all_v), C_cur, k=chain_k, tag='d3-r8-spn')
                    finally:
                        g.release()
                    for i, pid in enumerate(all_p):
                        if par_spn[i, 0] != pid:
                            par_spn[i] = [pid] + [x for x in par_spn[i] if x != pid][:chain_k - 1]
                    W_spn = chain_step(all_v, C_cur, W_cur, par_spn, rfrac=chain_rfrac, K=chain_k)
                    cur_idx = 0
                    for rg, lst in sp_nov_by_reg.items():
                        k_l = len(lst)
                        for reg in regions:
                            if reg['id'] == rg:
                                reg['C_nf'] = np.concatenate([reg['C_nf'], all_v[cur_idx:cur_idx + k_l]], 0)
                                reg['W_nf'] = np.concatenate([reg['W_nf'], W_spn[cur_idx:cur_idx + k_l]], 0)
                                reg['rad'] = np.concatenate([reg['rad'], np.ones(k_l, np.float32) * 0.5])
                                break
                        cur_idx += k_l

            # Reassemble full table after round r updates & update new centroid radii
            C_all, W_all, rad_all, reg_all, offsets = assemble()
            if len(C_all) > len(C_cur):
                upd_c = np.arange(len(C_fixed), len(C_all), dtype=np.int32)
                if len(upd_c) > 0:
                    g = lease(f'd3-r8-rad-s{s}-r{r}')
                    try:
                        ids_nr, sims_nr = exact_topk_gpu(C_all[upd_c], len(upd_c), C_all, k=chain_k + 1, tag='d3-r8-rad')
                    finally:
                        g.release()
                    sm = ids_nr[:, 0] == upd_c
                    so = np.where(sm[:, None], sims_nr[:, 1:chain_k + 1], sims_nr[:, :chain_k])
                    nrads = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
                    cursor = 0
                    for reg in regions:
                        k_r = len(reg['C_nf'])
                        if k_r > 0:
                            reg['rad'] = nrads[cursor:cursor + k_r]
                            cursor += k_r

            # Place arriving batch of round r BOTH ways (std & maj_side)
            old_end = len(C_fixed)
            I15_old_b, S15_old_b = exact_topk_merged_t1(X_batch, I15_t1_0[r_t1_idx], S15_t1_0[r_t1_idx], C_fixed[K18_0:], K18_0, tag=f'd3-r8-oldb-s{s}-r{r}')
            I15_app_b, _ = exact_topk_merged_t1(X_batch, I15_old_b, S15_old_b, C_all[old_end:], old_end, tag=f'd3-r8-appb-s{s}-r{r}')

            pos_std[r_concat] = place_rows_ms10(I15_app_b, idx_arr(X_batch), W_all, C_all, threads=12)
            is_new_c = np.arange(len(C_all), dtype=np.int32) >= old_end
            pos_maj[r_concat], _ = place_rows_majority_side(I15_app_b, I15_old_b, X_batch, C_all, W_all, is_new_c, tag=f'd3-r8-s{s}-r{r}', threads=12)

            c0_all[r_concat] = I15_app_b[:, 0]
            row_reg_id[r_concat] = reg_all[I15_app_b[:, 0]]
            present_mask[r_concat] = True

        # Score end of round 8 (`none`, before operator consolidation)
        sc_std_n = score_map_gpu(pos_std, sh['q_concat_pos'], sh['tt_full'], tag=f'd3-r8-none-std-s{s}')
        sc_maj_n = score_map_gpu(pos_maj, sh['q_concat_pos'], sh['tt_full'], tag=f'd3-r8-none-maj-s{s}')
        runs_std_none[f's{s}'] = c5_bucket_scores(sc_std_n, sh['q_coarse'], sh['tt_full'], n0, target_gid=2)
        runs_maj_none[f's{s}'] = c5_bucket_scores(sc_maj_n, sh['q_coarse'], sh['tt_full'], n0, target_gid=2)
        runs_std_fam[f's{s}'] = c5_bucket_scores(sc_std_n, sh['q_coarse'], sh['tt_full'], n0, target_gid=1)
        runs_maj_fam[f's{s}'] = c5_bucket_scores(sc_maj_n, sh['q_coarse'], sh['tt_full'], n0, target_gid=1)

        # Operator `final` consolidation on all new-origin regions, then score BOTH std & maj!
        sph_cen, sph_rad = rcen_t0.copy(), rrad_t0.copy()
        rows_to_rep = []
        for reg in regions:
            r_rows = np.flatnonzero(present_mask & (row_reg_id == reg['id']))
            if len(r_rows) < min_grp:
                continue
            rows_to_rep.append(r_rows)
            X_reg = X_t1[r_rows - n0]
            k_f = max(4, int(round(len(r_rows) / 64.0)))
            k_c = max(4, min(k_f, max(8 if len(r_rows) > 100_000 else 4, int(round(k_f / 32.0)))))
            C_nf = _gpu_emeans(X_reg, k_f, seed=20265000 + s * 10000 + reg['id'], epochs=3, tag=f'd3-r8-fin-f-s{s}')
            C_nc = _gpu_emeans(X_reg, k_c, seed=20266000 + s * 10000 + reg['id'], epochs=3, tag=f'd3-r8-fin-c-s{s}')
            g = lease(f'd3-r8-fin-p-s{s}')
            try:
                par_fc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(chain_k, len(C_nc)), tag='d3-r8-fin-p')
            finally:
                g.release()
            W_nc = place_1c_local(C_nc, sph_cen, sph_rad, tag=f'd3-r8-fin-1c-s{s}')
            W_nf = chain_step(C_nf, C_nc, W_nc, par_fc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc)))
            reg['C_nf'], reg['W_nf'] = C_nf, W_nf
            rc = W_nf.mean(axis=0, keepdims=True)
            rr = np.array([max(float(np.linalg.norm(W_nf - rc, axis=1).mean()) * 1.5, 0.5)])
            sph_cen = np.concatenate([sph_cen, rc], 0)
            sph_rad = np.concatenate([sph_rad, rr], 0)

        pos_std_f = pos_std.copy()
        pos_maj_f = pos_maj.copy()
        if rows_to_rep:
            C_all, W_all, _, _, _ = assemble()
            old_end = len(C_fixed)
            rep_rows = np.concatenate(rows_to_rep)
            rep_loc = rep_rows - n0
            X_rep = X_t1[rep_loc]
            I15_old_r, S15_old_r = exact_topk_merged_t1(X_rep, I15_t1_0[rep_loc], S15_t1_0[rep_loc], C_fixed[K18_0:], K18_0, tag=f'd3-r8-fro-s{s}')
            I15_app_r, _ = exact_topk_merged_t1(X_rep, I15_old_r, S15_old_r, C_all[old_end:], old_end, tag=f'd3-r8-fra-s{s}')
            pos_std_f[rep_rows] = place_rows_ms10(I15_app_r, idx_arr(X_rep), W_all, C_all, threads=12)
            is_new_c = np.arange(len(C_all), dtype=np.int32) >= old_end
            pos_maj_f[rep_rows], _ = place_rows_majority_side(I15_app_r, I15_old_r, X_rep, C_all, W_all, is_new_c, tag=f'd3-r8-fin-s{s}', threads=12)

        sc_std_f = score_map_gpu(pos_std_f, sh['q_concat_pos'], sh['tt_full'], tag=f'd3-r8-fin-std-s{s}')
        sc_maj_f = score_map_gpu(pos_maj_f, sh['q_concat_pos'], sh['tt_full'], tag=f'd3-r8-fin-maj-s{s}')
        runs_std_fin[f's{s}'] = c5_bucket_scores(sc_std_f, sh['q_coarse'], sh['tt_full'], n0, target_gid=2)
        runs_maj_fin[f's{s}'] = c5_bucket_scores(sc_maj_f, sh['q_coarse'], sh['tt_full'], n0, target_gid=2)
        sn, sm = runs_std_none[f's{s}']['all'], runs_maj_none[f's{s}']['all']
        fn, fm = runs_std_fin[f's{s}']['all'], runs_maj_fin[f's{s}']['all']
        log(f'D3 r8_waves s{s}: none std={sn["wide15"]}/{sn["wide100"]}/{sn["wide400"]} maj={sm["wide15"]}/{sm["wide100"]}/{sm["wide400"]} | '
            f'final std={fn["wide15"]}/{fn["wide100"]}/{fn["wide400"]} maj={fm["wide15"]}/{fm["wide100"]}/{fm["wide400"]}')

    used_std = snapshot_settings_used(frozen, majority_side_placement=False)
    used_maj = snapshot_settings_used(frozen, majority_side_placement=True)
    doc = {
        'setting': 'r8_waves',
        'wall_s': round(time.monotonic() - t0_s, 1),
        'seeds': list(SEEDS),
        'std_meta': {'settings_file': str(frozen_path), 'settings_sha256': frozen_sha, 'settings_used': used_std},
        'maj_meta': {'settings_file': str(frozen_path), 'settings_sha256': frozen_sha, 'settings_used': used_maj},
        'runs_std': runs_std_none,
        'runs_maj': runs_maj_none,
        'runs_std_final': runs_std_fin,
        'runs_maj_final': runs_maj_fin,
        'runs_std_familiar': runs_std_fam,
        'runs_maj_familiar': runs_maj_fam,
        'paired': paired_bucket_summary(runs_std_none, runs_maj_none, ('all', 'none_0', 'mixed_1_20', 'mixed_gt20')),
        'paired_final': paired_bucket_summary(runs_std_fin, runs_maj_fin, ('all', 'none_0', 'mixed_1_20', 'mixed_gt20')),
        'paired_familiar': paired_bucket_summary(runs_std_fam, runs_maj_fam, ('all', 'none_0', 'mixed_1_20', 'mixed_gt20')),
    }
    verify_run_settings(doc['std_meta'], frozen_path, context='d3_r8_waves_std')
    verify_run_settings(doc['maj_meta'], frozen_path, allowed_overrides={'majority_side_placement': True}, context='d3_r8_waves_maj')
    out_p.write_text(json.dumps(doc, indent=1))
    return doc


def main():
    t0_all = time.monotonic()
    R4_D3.mkdir(parents=True, exist_ok=True)
    check_kernel()
    check_disk(forecast_gib=3.0, tag='r4_d3')

    d2 = json.loads((R4_D2 / 'd2_summary.json').read_text())
    base_frozen_path = Path(d2['verdict']['recommended_settings_for_d3'])
    frozen, frozen_sha = load_frozen_settings(base_frozen_path)
    log(f'D3 loaded D2-selected settings {base_frozen_path.name} (sha256={frozen_sha[:16]}...): novelty_mode={frozen["novelty_mode"]}')

    # 1 & 2: Tier 1 one-shot & 8-round replay (sharing loaded X_t1)
    sh = load_tier1_shared()
    results = {}
    results['t1_oneshot'] = run_tier1_oneshot_d3(sh, base_frozen_path, frozen, frozen_sha)
    results['r8_waves'] = run_r8_waves_d3(sh, base_frozen_path, frozen, frozen_sha)
    del sh  # free 5.4 GiB X_t1 before loading 19.33M MONET data

    # 3..8: BL, RxRx1, RxRx3, and 3 holdouts alone onto 19.33M MONET
    t0_data = load_t0_19m_data()
    ext_specs = [
        ('bl250k', T2B, S0 / 'bl250k' / 'pca768.f16.npy'),
        ('rxrx1', T3 / 'rxrx1', S0 / 'rxrx1' / 'pca768.f16.npy'),
        ('rxrx3', T3 / 'rxrx3', S0 / 'rxrx3' / 'pca768.f16.npy'),
    ]
    for name, tdir, pca_p in ext_specs:
        qz = np.load(tdir / 'queries.npz')
        tt_full = np.load(tdir / 'truth_full.i32.npy')
        I15_0 = np.load(tdir / 't1_on_t0_top15.i32.npy')
        S15_0 = np.load(tdir / 't1_on_t0_sim15.f16.npy')
        results[name] = run_single_19m_setting(
            name, pca_p, qz['q_pos'], qz['q_group'], tt_full, t0_data,
            base_frozen_path, frozen, frozen_sha, I15_cur_pre=I15_0, S15_cur_pre=S15_0,
        )

    N0 = len(t0_data['pos_t0'])
    q_old = t0_data['q_old']
    for h in HOLDOUTS:
        pca_p, _, _ = _dataset_paths(h)
        N1 = len(np.load(pca_p, mmap_mode='r'))
        rng = np.random.default_rng(0)
        q_new_loc = np.sort(rng.choice(N1, min(1536, N1), replace=False)).astype(np.int32)
        q_pos = np.concatenate([q_old, N0 + q_new_loc]).astype(np.int32)
        q_group = np.concatenate([np.zeros(len(q_old), np.uint8), np.ones(len(q_new_loc), np.uint8)])
        tt_full = np.load(R3_C6 / 'alone' / h / 'truth_full.i32.npy')
        results[h] = run_single_19m_setting(
            h, pca_p, q_pos, q_group, tt_full, t0_data,
            base_frozen_path, frozen, frozen_sha,
        )

    # Apply D3's fixed decision rule across the 8 settings (evaluating `all` queries on each setting;
    # also checking r8_waves under both `none` and `final` so any sensitivity is explicit!).
    eight_order = ('t1_oneshot', 'r8_waves', 'bl250k', 'rxrx1', 'rxrx3', 'nct_crc', 'gz2', 'nih_cxr')
    def _eval_rule(r8_key: str) -> dict[str, Any]:
        losers = []
        gainers_ex_bl = []
        per_s = {}
        for sname in eight_order:
            p_all = results[sname][r8_key if sname == 'r8_waves' else 'paired']['all']
            lost = any(p_all[m]['loses_gt_0p5'] for m in ('wide15', 'wide100', 'wide400'))
            gained = any(p_all[m]['gains_beyond_spread'] for m in ('wide100', 'wide400'))
            per_s[sname] = {
                'diff_15': p_all['wide15']['diff_mean'], 'hr_15': p_all['wide15']['diff_hr'],
                'diff_100': p_all['wide100']['diff_mean'], 'hr_100': p_all['wide100']['diff_hr'],
                'diff_400': p_all['wide400']['diff_mean'], 'hr_400': p_all['wide400']['diff_hr'],
                'loses_gt_0p5': lost,
                'gains_100_or_400_beyond_spread': gained,
            }
            if lost:
                losers.append(sname)
            if gained and sname != 'bl250k':
                gainers_ex_bl.append(sname)
        adopt = (len(losers) == 0) and (len(gainers_ex_bl) >= 2)
        return {
            'per_setting': per_s,
            'losers_gt_0p5': losers,
            'gainers_beyond_spread_excluding_bl': gainers_ex_bl,
            'adopt_majority_side': adopt,
        }

    dec_none = _eval_rule('paired')
    dec_final = _eval_rule('paired_final')
    # Primary decision uses `paired` (r8_waves none, the automatic recipe without operator hindsight refit)
    # and records `dec_final` side-by-side.
    adopt = bool(dec_none['adopt_majority_side'])

    summary = {
        'step': 'D3',
        'settings_file': str(base_frozen_path),
        'settings_sha256': frozen_sha,
        'settings_used': snapshot_settings_used(frozen),
        'wall_s': round(time.monotonic() - t0_all, 1),
        'seeds': list(SEEDS),
        'eight_settings': list(eight_order),
        'results': results,
        'decision_primary_r8_none': dec_none,
        'decision_r8_final_check': dec_final,
        'adopt_majority_side': adopt,
    }
    verify_run_settings(summary, base_frozen_path, context='d3_summary')
    (R4_D3 / 'd3_summary.json').write_text(json.dumps(summary, indent=1))
    log_ledger('gpu', 'r4-d3-majority-side', summary['wall_s'], adopt_majority_side=adopt)
    log('D3 COMPLETE:', json.dumps({'primary': dec_none, 'r8_final_check': dec_final}, indent=1))


if __name__ == '__main__':
    main()
