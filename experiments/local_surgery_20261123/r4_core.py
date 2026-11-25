"""Round 4 — Shared audited local-surgery arrival engine (`r4_core.py`).

Supports:
  - `novelty_mode == "gated_ood_ratio"`: Round 1-3 gated novelty step using `novelty_ood_ratio_threshold`
    and `novelty_cos1_percentile` (exact match to R3 C6 logic, reading every setting from `frozen`).
  - `novelty_mode == "fit_all"`: Gate-free D2 novelty step fitting candidate centroids on ALL arriving
    rows (`k = max(16, round(n_arr / 64))`) and keeping candidate `j` iff it holds `>= min_group_size`
    rows (`c_sim >= cos1_existing`) whose mean cosine gain `mean(c_sim - cos1_existing) >= fit_all_margin`.
  - `c3_undersupply_variant == "top_up"` when pass-1 recruited `rows_per_new_fine > c3_trigger_rows_per_new_fine`.
  - `majority_side_placement` (optional one-sided placement for D3): places each arriving row using
    its top-15 centroids purely from whichever side (old vs new) holds the majority of its 15 nearest.
  - Strictly logs every runtime setting consumed (`settings_used`) so `verify_run_settings` catches
    any divergence immediately.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    exact_topk_gpu,
    lease,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
    compute_ood_ratio,
    place_rows_ms10,
    push_outside_spheres,
    run_emeans_subproc,
)
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r3_c3_undersupply import _build_top_up_children
from experiments.local_surgery_20261123.r3_c4_whole_recipe import _gpu_emeans
from experiments.local_surgery_20261123.r4_settings import snapshot_settings_used


def slice_arr(X: np.ndarray):
    def _rd(a: int, b: int) -> np.ndarray:
        return np.asarray(X[a:b], dtype=np.float32)
    return _rd


def idx_arr(X: np.ndarray):
    def _rd(idx: np.ndarray) -> np.ndarray:
        return np.asarray(X[idx], dtype=np.float32)
    return _rd


def compute_fit_all_candidates_stats(
    I_cand: np.ndarray,
    S_cand: np.ndarray,
    cos1_exist: np.ndarray,
    k_cand: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given top-1 assignment `(I_cand[:,0], S_cand[:,0])` of arriving rows to `k_cand` candidates,
    compute per-candidate:
      - `cnt_beats[j]`: number of rows assigned to `j` with `c_sim >= cos1_exist`
      - `mean_gain_beats[j]`: mean `(c_sim - cos1_exist)` over those `cnt_beats[j]` rows (0 if none)
      - `beats`: bool mask of length `n_arr` where `c_sim >= cos1_exist`
    """
    c_ass = I_cand[:, 0].astype(np.int32)
    c_sim = S_cand[:, 0].astype(np.float32)
    cos1 = cos1_exist.astype(np.float32)
    beats = c_sim >= cos1
    gain = (c_sim - cos1).astype(np.float64)
    cnt_beats = np.bincount(c_ass[beats], minlength=k_cand).astype(np.int64)
    sum_gain = np.bincount(c_ass[beats], weights=gain[beats], minlength=k_cand).astype(np.float64)
    mean_gain = np.where(cnt_beats > 0, sum_gain / np.maximum(cnt_beats, 1), 0.0).astype(np.float64)
    return cnt_beats, mean_gain, beats


def place_rows_majority_side(
    I15_app: np.ndarray,
    I15_old_only: np.ndarray,
    X_arr: np.ndarray,
    C_next: np.ndarray,
    W_next: np.ndarray,
    is_new_centroid: np.ndarray,
    tag: str,
    threads: int = 12,
) -> tuple[np.ndarray, dict[str, float]]:
    """Place arriving rows using ONLY the side (old vs new centroids) that holds the majority of
    each row's 15 nearest centroids in `I15_app` (ties broken by the #1 nearest centroid's side).

    Handles any `len(C_new) >= 1`, including `len(C_new) < 15`, without shape mismatch.
    """
    n_arr = len(I15_app)
    new_c_ids = np.flatnonzero(is_new_centroid).astype(np.int32)
    if len(new_c_ids) == 0:
        pos = place_rows_ms10(I15_old_only.astype(np.int32), idx_arr(X_arr), W_next, C_next, threads=threads)
        return pos, {'choose_new_share': 0.0, 'choose_old_share': 1.0, 'mixed_rows_share': 0.0}

    is_new_15 = is_new_centroid[I15_app]
    n_new = is_new_15.sum(axis=1)
    choose_new = (n_new > 7) | ((n_new == 7) & is_new_15[:, 0])
    mixed_share = float(((n_new > 0) & (n_new < 15)).mean())

    C_new_only = C_next[new_c_ids]
    k_new = min(15, len(C_new_only))
    new_rows = np.flatnonzero(choose_new)
    old_rows = np.flatnonzero(~choose_new)

    pos = np.empty((n_arr, 3), dtype=np.float32)
    if len(old_rows) > 0:
        if len(new_rows) == 0:
            pos = place_rows_ms10(I15_old_only.astype(np.int32), idx_arr(X_arr), W_next, C_next, threads=threads)
        else:
            pos[old_rows] = place_rows_ms10(
                I15_old_only[old_rows].astype(np.int32),
                lambda s: np.asarray(X_arr[old_rows[np.asarray(s)]], dtype=np.float32),
                W_next,
                C_next,
                threads=threads,
            )
    if len(new_rows) > 0:
        g = lease(f'maj-new15-{tag}')
        try:
            I_new_loc, _ = exact_topk_gpu(
                lambda a, b: np.asarray(X_arr[new_rows[a:b]], dtype=np.float32),
                len(new_rows),
                C_new_only,
                k=k_new,
                tag=f'maj-new15-{tag}',
            )
        finally:
            g.release()
        I_new_glob = new_c_ids[I_new_loc].astype(np.int32)
        pos[new_rows] = place_rows_ms10(
            I_new_glob,
            lambda s: np.asarray(X_arr[new_rows[np.asarray(s)]], dtype=np.float32),
            W_next,
            C_next,
            threads=threads,
        )

    stats = {
        'choose_new_share': round(float(choose_new.mean()), 4),
        'choose_old_share': round(float((~choose_new).mean()), 4),
        'mixed_rows_share': round(mixed_share, 4),
    }
    return pos, stats


def c5_bucket_scores(sc: dict, q_group: np.ndarray, tt_full: np.ndarray, N0: int, target_gid: int = 1) -> dict:
    """Split queries in `q_group == target_gid` by how many of their true top-100 are existing rows (`< N0`):
    none (`0`), lightly mixed (`1..20`), heavily mixed (`> 20`), plus `all`."""
    nov_q = np.flatnonzero(q_group == target_gid)
    n_exist = (tt_full[nov_q, :100] < N0).sum(axis=1)
    buckets = {
        'all': np.ones(len(nov_q), dtype=bool),
        'none_0': n_exist == 0,
        'mixed_1_20': (n_exist >= 1) & (n_exist <= 20),
        'mixed_gt20': n_exist > 20,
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


def apply_arrival_r4(
    X_arr: np.ndarray,
    C_cur: np.ndarray,
    W_cur: np.ndarray,
    rad_cur: np.ndarray,
    C15_t0: np.ndarray,
    W15_t0: np.ndarray,
    obs_cen: np.ndarray,
    obs_rad: np.ndarray,
    frozen: dict[str, Any],
    cos1_p01: float,
    seed: int,
    tag: str,
    I15_cur_pre: np.ndarray | None = None,
    S15_cur_pre: np.ndarray | None = None,
    emeans_epochs: int = 5,
    majority_side_override: bool | None = None,
    old_centroid_cutoff: int | None = None,
    use_subproc_emeans_threshold: int = 500_000,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one single-batch arrival using the exact parameters from `frozen`.

    Returns dict with `C_next`, `W_next`, `rad_next`, `C_nf`, `W_nf`, `C_nc`, `W_nc`,
    `I15_app`, `I15_cur`, `pos_arr`, `kept_nov_mask`, `meta`, `timings`, `settings_used`.
    """
    t_total0 = time.monotonic()
    n_arr = len(X_arr)
    K_prev = len(C_cur)

    # Read EVERY setting explicitly from `frozen`
    novelty_mode = str(frozen['novelty_mode'])
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    cos1_pct = float(frozen['novelty_cos1_percentile'])
    fit_all_margin = frozen.get('fit_all_margin', None)
    if fit_all_margin is not None:
        fit_all_margin = float(fit_all_margin)
    min_grp = int(frozen['min_group_size'])
    placement_rule = str(frozen['placement_rule'])
    chain_k = int(frozen['chain_k'])
    chain_rfrac = float(frozen['chain_radius_frac'])
    c3_var = str(frozen['c3_undersupply_variant'])
    c3_thr = float(frozen['c3_trigger_rows_per_new_fine'])
    maj_side = bool(frozen['majority_side_placement']) if majority_side_override is None else bool(majority_side_override)

    assert placement_rule == '1c', f'Unexpected placement_rule={placement_rule!r}'
    assert novelty_mode in ('gated_ood_ratio', 'fit_all'), f'Unexpected novelty_mode={novelty_mode!r}'
    if novelty_mode == 'fit_all':
        assert fit_all_margin is not None, 'fit_all requires non-null fit_all_margin'

    # 1. Scan arriving batch against C_cur
    t0 = time.monotonic()
    if I15_cur_pre is not None and S15_cur_pre is not None:
        I15_cur = I15_cur_pre
        S15_cur = S15_cur_pre
    else:
        g = lease(f'r4-{tag}-scan')
        try:
            I15_cur, S15_cur = exact_topk_gpu(slice_arr(X_arr), n_arr, C_cur, k=chain_k, tag=f'r4-{tag}-scan')
        finally:
            g.release()
    t_scan = time.monotonic() - t0
    cos1_b = np.asarray(S15_cur[:, 0], dtype=np.float32)

    C_nf = np.zeros((0, 768), np.float32)
    W_nf = np.zeros((0, 3), np.float64)
    C_nc = np.zeros((0, 768), np.float32)
    W_nc = np.zeros((0, 3), np.float64)
    kept_nov_mask = np.zeros(n_arr, dtype=bool)
    pass1_rpc = 0.0
    final_rpc = 0.0
    c3_fired = False
    k_nf_pass1 = 0
    k_nf_added_c3 = 0
    raw_flag_rate = 1.0 if novelty_mode == 'fit_all' else 0.0
    t_fit_cand = 0.0
    t_filt = 0.0
    t_coarse_place = 0.0
    t_top_up = 0.0

    def _fit_km(X_sub: np.ndarray, k_c: int, km_seed: int, km_tag: str) -> np.ndarray:
        if len(X_sub) >= use_subproc_emeans_threshold and tmp_dir is not None:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            xp = tmp_dir / f'{km_tag}_x.f16.npy'
            cp = tmp_dir / f'{km_tag}_c.npy'
            np.save(xp, np.asarray(X_sub, np.float16))
            try:
                C_out = run_emeans_subproc({'mode': 'npy', 'path': str(xp), 'indices_path': None}, k_c, cp, seed=km_seed, epochs=emeans_epochs, tag=km_tag)
            finally:
                xp.unlink(missing_ok=True)
                cp.unlink(missing_ok=True)
                cp.with_suffix('.spec.json').unlink(missing_ok=True)
                cp.with_suffix('.fit.json').unlink(missing_ok=True)
            return C_out
        return _gpu_emeans(X_sub, k_c, seed=km_seed, epochs=emeans_epochs, tag=km_tag)

    if novelty_mode == 'gated_ood_ratio':
        ood_b = compute_ood_ratio(S15_cur, I15_cur, rad_cur)
        raw_nov = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr)).astype(np.int32)
        raw_flag_rate = float(len(raw_nov) / max(n_arr, 1))
        if len(raw_nov) >= min_grp:
            t0 = time.monotonic()
            k_cand = max(16, int(round(len(raw_nov) / 64.0)))
            C_cand = _fit_km(X_arr[raw_nov], k_cand, 20268000 + seed * 100, f'r4-{tag}-nf1')
            t_fit_cand = time.monotonic() - t0

            t0 = time.monotonic()
            g = lease(f'r4-{tag}-filt')
            try:
                Ic, Sc = exact_topk_gpu(slice_arr(X_arr[raw_nov]), len(raw_nov), C_cand, k=1, tag=f'r4-{tag}-filt')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_b[raw_nov]
            cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt >= min_grp)
            if len(keep_c) < 4:
                keep_c = np.flatnonzero(cnt >= 10)
            t_filt = time.monotonic() - t0

            if len(keep_c) > 0:
                C_nf = C_cand[keep_c]
                k_nf_pass1 = len(C_nf)
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = raw_nov[beats & km[Ic[:, 0]]]
                kept_nov_mask[kept_loc] = True
    else:
        # Gate-free `fit_all` novelty step
        if n_arr >= min_grp:
            t0 = time.monotonic()
            k_cand = max(16, int(round(n_arr / 64.0)))
            C_cand = _fit_km(X_arr, k_cand, 20268000 + seed * 100, f'r4-{tag}-fa-nf1')
            t_fit_cand = time.monotonic() - t0

            t0 = time.monotonic()
            g = lease(f'r4-{tag}-fa-filt')
            try:
                Ic, Sc = exact_topk_gpu(slice_arr(X_arr), n_arr, C_cand, k=1, tag=f'r4-{tag}-fa-filt')
            finally:
                g.release()
            cnt_beats, mean_gain, beats = compute_fit_all_candidates_stats(Ic, Sc, cos1_b, len(C_cand))
            keep_c = np.flatnonzero((cnt_beats >= min_grp) & (mean_gain >= fit_all_margin))
            t_filt = time.monotonic() - t0

            if len(keep_c) > 0:
                C_nf = C_cand[keep_c]
                k_nf_pass1 = len(C_nf)
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = np.flatnonzero(beats & km[Ic[:, 0]]).astype(np.int32)
                kept_nov_mask[kept_loc] = True

    if len(C_nf) > 0:
        t0 = time.monotonic()
        kept_loc = np.flatnonzero(kept_nov_mask).astype(np.int32)
        k_nc = max(4, min(len(C_nf), max(8 if len(kept_loc) > 50_000 else 4, int(round(len(C_nf) / 32.0)))))
        C_nc = _gpu_emeans(X_arr[kept_loc], k_nc, seed=20268100 + seed * 100, epochs=emeans_epochs, tag=f'r4-{tag}-nc1')

        g = lease(f'r4-{tag}-par1')
        try:
            par_nf_nc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(chain_k, len(C_nc)), tag=f'r4-{tag}-nfnc')
            par_nc_c15, sim_nc_c15 = exact_topk_gpu(C_nc, len(C_nc), C15_t0, k=chain_k, tag=f'r4-{tag}-ncc15')
        finally:
            g.release()
        W_nc = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
        W_nc, _ = push_outside_spheres(W_nc, obs_cen, obs_rad, margin=1.2)
        W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=chain_rfrac, K=min(chain_k, len(C_nc)))
        t_coarse_place = time.monotonic() - t0

        # C3 undersupply trigger check (`pass1_rpc > c3_thr`)
        t0 = time.monotonic()
        g = lease(f'r4-{tag}-c3chk')
        try:
            I_n1, S_n1 = exact_topk_gpu(slice_arr(X_arr), n_arr, C_nf, k=1, tag=f'r4-{tag}-c3chk')
        finally:
            g.release()
        rec_loc = np.flatnonzero(S_n1[:, 0] >= cos1_b)
        pass1_rpc = float(len(rec_loc) / max(len(C_nf), 1))
        if pass1_rpc > c3_thr and c3_var != 'one_pass' and len(rec_loc) >= min_grp:
            c3_fired = True
            X_rec = X_arr[rec_loc]
            if c3_var == 'top_up':
                C_ch, W_ch, _ = _build_top_up_children(
                    X_rec, I_n1[rec_loc, 0], len(C_nf), C_nf, W_nf,
                    seed=seed * 100 + 7, cell_cap=int(c3_thr),
                )
                k_nf_added_c3 = len(C_ch)
                if len(C_ch) > 0:
                    C_nf = np.concatenate([C_nf, C_ch], 0)
                    W_nf = np.concatenate([W_nf, W_ch], 0)
            else:
                raise ValueError(f'Unsupported c3_var={c3_var!r}')
        t_top_up = time.monotonic() - t0

    C_next = np.concatenate([C_cur, C_nf], 0)
    W_next = np.concatenate([W_cur, W_nf], 0)

    t0 = time.monotonic()
    if len(C_nf) > 0:
        g = lease(f'r4-{tag}-app')
        try:
            I15_app, _ = exact_topk_gpu(slice_arr(X_arr), n_arr, C_next, k=chain_k, tag=f'r4-{tag}-app')
            ids_nr, sims_nr = exact_topk_gpu(C_nf, len(C_nf), C_next, k=chain_k + 1, tag=f'r4-{tag}-rad')
        finally:
            g.release()
        idx_a = np.arange(K_prev, len(C_next), dtype=np.int32)
        sm = ids_nr[:, 0] == idx_a
        so = np.where(sm[:, None], sims_nr[:, 1:chain_k + 1], sims_nr[:, :chain_k])
        new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
        rad_next = np.concatenate([rad_cur, new_rad])
    else:
        I15_app = I15_cur
        rad_next = rad_cur
    t_app_search = time.monotonic() - t0

    t0 = time.monotonic()
    maj_stats = None
    if maj_side and len(C_nf) > 0:
        cutoff = K_prev if old_centroid_cutoff is None else int(old_centroid_cutoff)
        is_new_c = np.arange(len(C_next), dtype=np.int32) >= cutoff
        pos_arr, maj_stats = place_rows_majority_side(
            I15_app, I15_cur, X_arr, C_next, W_next, is_new_c, tag=tag, threads=12,
        )
    else:
        pos_arr = place_rows_ms10(I15_app, idx_arr(X_arr), W_next, C_next, threads=12)
    t_place_rows = time.monotonic() - t0

    new_share = float((I15_app[:, 0] >= K_prev).mean()) if len(C_nf) > 0 else 0.0
    final_rpc = float((I15_app[:, 0] >= K_prev).sum() / max(len(C_nf), 1)) if len(C_nf) > 0 else 0.0
    settings_used = snapshot_settings_used(
        frozen,
        novelty_mode=novelty_mode,
        novelty_ood_ratio_threshold=ratio_thr,
        novelty_cos1_percentile=cos1_pct,
        fit_all_margin=fit_all_margin,
        min_group_size=min_grp,
        placement_rule=placement_rule,
        chain_k=chain_k,
        chain_radius_frac=chain_rfrac,
        c3_undersupply_variant=c3_var,
        c3_trigger_rows_per_new_fine=c3_thr,
        majority_side_placement=maj_side,
    )
    return {
        'C_next': C_next, 'W_next': W_next, 'rad_next': rad_next,
        'C_nf': C_nf, 'W_nf': W_nf, 'C_nc': C_nc, 'W_nc': W_nc,
        'I15_app': I15_app, 'I15_cur': I15_cur, 'pos_arr': pos_arr,
        'kept_nov_mask': kept_nov_mask,
        'settings_used': settings_used,
        'maj_side_stats': maj_stats,
        'meta': {
            'n_rows': int(n_arr),
            'novelty_mode': novelty_mode,
            'raw_flag_rate': round(raw_flag_rate, 4),
            'kept_nov_share': round(float(kept_nov_mask.mean()), 4),
            'k_nf_pass1': int(k_nf_pass1),
            'k_nf_final': int(len(C_nf)),
            'k_nf_added_c3': int(k_nf_added_c3),
            'k_nc': int(len(C_nc)),
            'pass1_rpc': round(pass1_rpc, 2),
            'final_rpc': round(final_rpc, 2),
            'c3_fired': bool(c3_fired),
            'new_centroid_share': round(new_share, 4),
            'existing_centroid_share': round(1.0 - new_share, 4),
        },
        'timings': {
            'scan_s': round(t_scan, 2),
            'fit_cand_s': round(t_fit_cand, 2),
            'filt_s': round(t_filt, 2),
            'coarse_place_s': round(t_coarse_place, 2),
            'top_up_s': round(t_top_up, 2),
            'app_search_s': round(t_app_search, 2),
            'place_rows_s': round(t_place_rows, 2),
            'total_s': round(time.monotonic() - t_total0, 2),
        },
    }
