"""Round 2 — B2: Rooms that creep (24-round replay on Tier 1's 3.77M arriving batch).

First finding verified from code inspection (s6_growth_replay.py:478 + common.py:192):
  In Round 1, space_rooms() set `orig = pos.copy()` from `init_sp`, which held round (r-1)'s
  already-displaced room centers — so every round's spring pulled T0 rooms toward round (r-1)
  rather than round 0, causing steady creep (~0.36 radii/round).

This script cuts Tier 1's 3.77M arriving batch into 24 rounds (seed 0, same arrival rule for when
domains start) and evaluates all 4 spacing rules across all 24 rounds:
  - baseline: Round 1's spring toward round r-1 (as run in S6)
  - home:     spring always pulls untouched R0 rooms toward their Round-0 positions
  - pinned:   untouched R0 rooms cannot move at all (alpha=0); new & split rooms find space around them
  - reset:    baseline, plus every 8 rounds (R8, R16, R24) re-solve spacing with untouched R0 rooms
              returned to their Round-0 positions and pulled toward Round 0

Reports per-round displacement (med, p95, max in radii), 5-NN kept, Spearman rho, remaining shell
overlap (at both spacing scale=1.5*gap=1.3 and raw radius=1.0), and verifies row scores at R8/R16/R24.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    M1,
    OUT,
    T1,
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
from experiments.local_surgery_20261123.s1_tier1 import (
    COARSE_GROUPS,
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)

R2_B2 = OUT / 'r2' / 'b2_creep_24r'


def space_rooms_r2(
    init_centers: np.ndarray,
    radii: np.ndarray,
    scale: float = 1.5,
    gap: float = 1.3,
    fixed_mask: np.ndarray | None = None,
    spring_weight: float = 1.0,
    home_targets: np.ndarray | None = None,
    hard_pin: bool = False,
    max_iter: int = 300,
) -> np.ndarray:
    """Extended overlap removal supporting:
    - baseline (home_targets=None, hard_pin=False): pulls fixed_mask toward init_centers (Round 1 behavior)
    - home (home_targets=R0_centers, hard_pin=False): pulls fixed_mask toward Round-0 home_targets
    - pinned (hard_pin=True): fixed_mask rooms NEVER move (0 displacement); non-fixed rooms absorb 100% of pushes
    """
    pos = np.asarray(init_centers, np.float64).copy()
    orig = np.asarray(home_targets, np.float64).copy() if home_targets is not None else pos.copy()
    rad = np.asarray(radii, np.float64) * scale
    n = len(pos)
    fm = np.zeros(n, dtype=bool) if fixed_mask is None else np.asarray(fixed_mask, dtype=bool)
    f_i = fm[:, None]
    f_j = fm[None, :]

    for _ in range(max_iter):
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        min_d = (rad[:, None] + rad[None, :]) * gap
        np.fill_diagonal(dist, np.inf)
        overlap = min_d - dist
        if hard_pin:
            # Ignore fixed-vs-fixed pairs so solver terminates once all movable rooms clear overlap
            movable_pair = (~f_i) | (~f_j)
            mask = (overlap > 0) & movable_pair
        else:
            mask = overlap > 0
        if not mask.any():
            break
        safe_d = np.where(mask, np.maximum(dist, 1e-9), 1.0)
        safe_ov = np.where(mask, overlap, 0.0)
        unit = np.where(mask[:, :, None], diff / safe_d[:, :, None], 0.0)
        push = safe_ov[:, :, None] * unit

        if hard_pin:
            # Fixed rooms absorb 0.0; non-fixed against fixed absorbs 1.0; non-fixed vs non-fixed splits 0.5/0.5
            w = np.where(f_i, 0.0, np.where(f_j, 1.0, 0.5))
        elif spring_weight > 0:
            alpha = 1.0 / (1.0 + 4.0 * spring_weight)
            w = np.where(f_i & ~f_j, alpha, np.where(~f_i & f_j, 1.0 - alpha, 0.5))
        else:
            w = np.full((n, n), 0.5, dtype=np.float64)

        step = (push * w[:, :, None]).sum(axis=1)
        if hard_pin:
            step[fm] = 0.0
        max_step = np.linalg.norm(step, axis=1)
        cap = np.maximum(rad, 1e-6) * 0.5
        shrink = np.where(max_step > cap, cap / np.maximum(max_step, 1e-12), 1.0)
        pos += step * shrink[:, None]
        if (not hard_pin) and spring_weight > 0 and fm.any():
            pos[fm] += spring_weight * 0.25 * (orig[fm] - pos[fm])
    return pos


def measure_overlap(pos: np.ndarray, radii: np.ndarray, scale: float = 1.5, gap: float = 1.3) -> dict:
    """Measure remaining pairwise shell overlap at spacing target (scale*gap) and at raw sphere (1.0*1.0)."""
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    n = len(pos)
    iu = np.triu_indices(n, k=1)
    d_u = dist[iu]
    r_sum_raw = radii[iu[0]] + radii[iu[1]]
    r_sum_sp = r_sum_raw * scale * gap

    ov_sp = r_sum_sp - d_u
    ov_raw = r_sum_raw - d_u
    m_sp = ov_sp > 1e-4
    m_raw = ov_raw > 1e-4
    # Fraction of rooms participating in >= 1 overlap
    sp_pairs = int(m_sp.sum())
    raw_pairs = int(m_raw.sum())
    room_has_raw_ov = np.zeros(n, dtype=bool)
    if raw_pairs:
        room_has_raw_ov[iu[0][m_raw]] = True
        room_has_raw_ov[iu[1][m_raw]] = True
    room_has_sp_ov = np.zeros(n, dtype=bool)
    if sp_pairs:
        room_has_sp_ov[iu[0][m_sp]] = True
        room_has_sp_ov[iu[1][m_sp]] = True
    return {
        'spacing_overlap_pairs': sp_pairs,
        'spacing_overlap_room_share': round(float(room_has_sp_ov.mean()), 4),
        'spacing_overlap_max_rad': round(float((ov_sp[m_sp] / np.maximum(r_sum_raw[m_sp] * 0.5, 1e-6)).max()), 4) if sp_pairs else 0.0,
        'raw_sphere_overlap_pairs': raw_pairs,
        'raw_sphere_overlap_room_share': round(float(room_has_raw_ov.mean()), 4),
    }


def build_schedule_24() -> tuple[np.ndarray, dict]:
    """Cut Tier 1's 3.77M arriving batch into 24 rounds (seed 0), mirroring S6's arrival pattern:
    - Regular familiar: evenly across rounds 1..24 (~74.5K/round)
    - 3 doubled domains: evenly across rounds 5..16 (12 rounds, ~17.6K/round)
    - 12 withheld domains: 1 domain starts every 2 rounds (starts 1, 3, 5, ..., 21, plus 12th at 22),
      each arriving in 3 equal waves over [s, s+1, s+2], so rounds span 1..24 with mixed new+growth rounds.
    """
    R2_B2.mkdir(parents=True, exist_ok=True)
    sp = R2_B2 / 'schedule24.json'
    ap = R2_B2 / 't1_round24.u8.npy'
    if sp.exists() and ap.exists():
        return np.load(ap), json.loads(sp.read_text())

    split = json.loads((T1 / 'split.json').read_text())
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_dom = np.load(T1 / 't1_domain.i16.npy')
    n1 = len(t1_kind)
    rng = np.random.default_rng(0)
    t1_r = np.zeros(n1, dtype=np.uint8)

    for r_i, ch in enumerate(np.array_split(rng.permutation(np.flatnonzero(t1_kind == 0)), 24), start=1):
        t1_r[ch] = r_i
    for r_i, ch in enumerate(np.array_split(rng.permutation(np.flatnonzero(t1_kind == 1)), 12), start=5):
        t1_r[ch] = r_i

    most_ids = [x['id'] for x in split['withheld_by_tier']['most_isolated']]
    mid_ids = [x['id'] for x in split['withheld_by_tier']['middle_isolated']]
    least_ids = [x['id'] for x in split['withheld_by_tier']['least_isolated']]
    rng.shuffle(most_ids); rng.shuffle(mid_ids); rng.shuffle(least_ids)
    ordered_12 = [most_ids[0], least_ids[0], mid_ids[0], most_ids[1], least_ids[1], mid_ids[1],
                  most_ids[2], least_ids[2], mid_ids[2], most_ids[3], least_ids[3], mid_ids[3]]
    starts = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 22]
    dom_sched = {}
    for did, st in zip(ordered_12, starts):
        d_rows = np.flatnonzero((t1_kind == 2) & (t1_dom == did))
        rlist = [st, st + 1, st + 2]
        for rv, ch in zip(rlist, np.array_split(rng.permutation(d_rows), 3)):
            t1_r[ch] = rv
        dom_sched[str(did)] = {'start_round': st, 'rounds': rlist, 'n_rows': int(len(d_rows))}

    assert (t1_r >= 1).all() and (t1_r <= 24).all()
    np.save(ap, t1_r)
    sched = {'seed': 0, 'n_rounds': 24, 'domains': dom_sched}
    sp.write_text(json.dumps(sched, indent=1))
    return t1_r, sched


def main():
    R2_B2.mkdir(parents=True, exist_ok=True)
    out_p = R2_B2 / 'b2_24r_results.json'
    if out_p.exists():
        log('B2 24-round replay already done')
        return
    check_disk(forecast_gib=4.0, tag='r2_b2')
    t0_all = time.monotonic()

    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    overload_factor = float(frozen['overload_factor'])
    min_group_size = int(frozen['min_group_size'])
    spr = float(frozen['spring_weight'])

    t1_round, sched = build_schedule_24()
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    n0, n1 = len(t0_pos), len(t1_pos)
    N_full = n0 + n1
    X_mm, _ = _load_m1_vecs_reader()
    L1_dom = np.load(M1 / 'labels-l1.i32.npy')

    qz = np.load(T1 / 'queries.npz')
    q_m1_pos, q_group = qz['q_m1_pos'], qz['q_group']
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    q_vecs_all = np.asarray(X_mm[q_m1_pos], np.float32)
    q_coarse = _group_coarse(q_group)
    q_arr_round = np.where(q_concat_pos < n0, 0, t1_round[np.maximum(q_concat_pos - n0, 0)]).astype(np.uint8)
    tt_full = np.load(T1 / 'truth_full.i32.npy')

    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    cos1_p01 = float(t0_sum['cos1_t0_p01'])
    med_c18_t0 = float(t0_sum['median_c18_mass_t0'])
    med_room_t0 = float(t0_sum['median_room_mass_t0'])
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'

    C_cur = np.load(t0_dir / 'c18.npy').astype(np.float32)
    W_cur = np.load(t0_dir / 'w18_t0.npy').astype(np.float64)
    c_radii_cur = np.load(t0_dir / 'c18_radii.f32.npy').astype(np.float32)
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    c_mass_cur = rz0['c18_mass'].astype(np.int64).copy()
    node_room_cur = rz0['node_room'].astype(np.int32).copy()
    rcen_t0, rrad_t0, rspaced_t0 = rz0['rcen'].copy(), rz0['rrad'].copy(), rz0['rspaced'].copy()
    n_r0 = len(rcen_t0)
    rcen_cur, rrad_cur, rmass_cur = rcen_t0.copy(), rrad_t0.copy(), rz0['rmass'].copy()
    ever_split_t0 = set()

    # Maintain 4 parallel spaced-center trajectories!
    VARIANTS = ('baseline', 'home', 'pinned', 'reset')
    rspaced_by_var = {v: rspaced_t0.copy() for v in VARIANTS}
    r0_overlap = measure_overlap(rspaced_t0, rrad_t0)

    pos_t0_orig = np.load(t0_dir / 'pos_t0.f32.npy')
    pos_all = np.zeros((N_full, 3), dtype=np.float32)
    pos_all[:n0] = pos_t0_orig
    c0_all = np.full(N_full, -1, dtype=np.int32)
    c0_all[:n0] = np.asarray(np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')[:, 0])
    all_m1_pos = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    dom_all = L1_dom[all_m1_pos].astype(np.int32)
    present_mask = np.zeros(N_full, dtype=bool); present_mask[:n0] = True

    wdir = R2_B2 / 'work'
    wdir.mkdir(exist_ok=True)
    per_round = []

    for r in range(1, 25):
        t_r0 = time.monotonic()
        r_t1_idx = np.flatnonzero(t1_round == r).astype(np.int32)
        r_concat_idx = n0 + r_t1_idx
        r_m1_idx = t1_pos[r_t1_idx]
        n_batch = len(r_t1_idx)

        g = lease(f'b2-r{r}-scan')
        try:
            I15_cur, S15_cur = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx), n_batch, C_cur, k=15, tag=f'b2-r{r}-scan')
        finally:
            g.release()
        cos1_b = S15_cur[:, 0]
        ood_b = compute_ood_ratio(S15_cur, I15_cur, c_radii_cur)
        raw_nov_loc = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr))

        C_nov_fine = np.zeros((0, 768), np.float32)
        W_nf = np.zeros((0, 3), np.float64)
        kept_nov_mask = np.zeros(n_batch, dtype=bool)
        if len(raw_nov_loc) >= min_group_size:
            raw_p = wdir / f'r{r}_raw.i32.npy'
            np.save(raw_p, r_m1_idx[raw_nov_loc])
            k_cand = max(4, int(round(len(raw_nov_loc) / 64.0)))
            C_cand = run_emeans_subproc({'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_p)},
                                        k_cand, wdir / f'r{r}_ccand.npy', seed=20264000 + r, epochs=3, tag=f'b2-r{r}-nf')
            g = lease(f'b2-r{r}-filt')
            try:
                Ic, Sc = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx[raw_nov_loc]), len(raw_nov_loc), C_cand, k=1, tag=f'b2-r{r}-fa')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_b[raw_nov_loc]
            cnt_c = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt_c >= min_group_size)
            if len(keep_c) > 0:
                C_nov_fine = C_cand[keep_c]
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = raw_nov_loc[beats & km[Ic[:, 0]]]
                kept_nov_mask[kept_loc] = True
                kept_p = wdir / f'r{r}_kept.i32.npy'
                np.save(kept_p, r_m1_idx[kept_loc])
                k_nc = max(4, min(len(C_nov_fine), max(8 if len(kept_loc) > 100_000 else 4, int(round(len(C_nov_fine) / 32.0)))))
                C_nc = run_emeans_subproc({'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(kept_p)},
                                          k_nc, wdir / f'r{r}_cnc.npy', seed=20264100 + r, epochs=3, tag=f'b2-r{r}-nc')
                g = lease(f'b2-r{r}-par')
                try:
                    par_fc, _ = exact_topk_gpu(C_nov_fine, len(C_nov_fine), C_nc, k=min(15, len(C_nc)), tag=f'b2-r{r}-par')
                finally:
                    g.release()
                W_nc = project_net(net_p, C_nc)
                W_nc, _ = push_outside_spheres(W_nc, rcen_cur, rrad_cur, margin=1.2)
                W_nf = chain_step(C_nov_fine, C_nc, W_nc, par_fc, rfrac=0.45, K=min(15, len(C_nc)))

        # Overloaded cell splits
        non_nov_c0 = I15_cur[~kept_nov_mask, 0]
        add_c = np.bincount(non_nov_c0, minlength=len(C_cur))
        mass_after_c = c_mass_cur + add_c
        over_cells = np.flatnonzero((add_c > 0) & (mass_after_c > overload_factor * med_c18_t0) & (add_c >= 0.25 * np.maximum(c_mass_cur, 1)))
        C_split = np.zeros((0, 768), np.float32)
        W_sp = np.zeros((0, 3), np.float64)
        split_par = np.zeros(0, np.int32)
        if len(over_cells) > 0:
            is_oc = np.zeros(len(C_cur), bool); is_oc[over_cells] = True
            pres_oc = np.flatnonzero(present_mask & (c0_all >= 0) & is_oc[np.maximum(c0_all, 0)])
            arr_oc_loc = np.flatnonzero((~kept_nov_mask) & is_oc[I15_cur[:, 0]])
            all_oc_m1 = np.concatenate([all_m1_pos[pres_oc], r_m1_idx[arr_oc_loc]])
            all_oc_cell = np.concatenate([c0_all[pres_oc], I15_cur[arr_oc_loc, 0]])
            u_m1, inv_m1 = np.unique(all_oc_m1, return_inverse=True)
            X_oc = np.asarray(X_mm[u_m1], np.float32)
            o_c = np.argsort(all_oc_cell, kind='stable')
            cs_s = all_oc_cell[o_c]; inv_s = inv_m1[o_c]
            uc, sc = np.unique(cs_s, return_index=True)
            ec = np.r_[sc[1:], len(cs_s)]
            rng_sp = np.random.default_rng(20264200 + r)
            sp_v, sp_p = [], []
            for c_id, a_i, b_i in zip(uc, sc, ec):
                loc = inv_s[a_i:b_i]
                if len(loc) < 8: continue
                parts = min(len(loc) // 2, int(np.clip(round(len(loc) / max(med_c18_t0, 1.0)), 2, 4)))
                if parts < 2: continue
                Xc = X_oc[loc]
                K_i = Xc[rng_sp.choice(len(Xc), parts, replace=False)].copy()
                K_i = K_i / np.maximum(np.linalg.norm(K_i, axis=1, keepdims=True), 1e-12)
                for _ in range(15):
                    ass = (Xc @ K_i.T).argmax(axis=1)
                    S = np.zeros_like(K_i); np.add.at(S, ass, Xc)
                    nr_ = np.linalg.norm(S, axis=1); lv = nr_ > 1e-8
                    K_i[lv] = S[lv] / nr_[lv, None]
                for v_i in K_i: sp_v.append(v_i); sp_p.append(int(c_id))
            if sp_v:
                C_split = np.asarray(sp_v, np.float32); split_par = np.asarray(sp_p, np.int32)
                g = lease(f'b2-r{r}-sppar')
                try:
                    par_sp, _ = exact_topk_gpu(C_split, len(C_split), C_cur, k=15, tag=f'b2-r{r}-sppar')
                finally:
                    g.release()
                for i, pid in enumerate(split_par):
                    if par_sp[i, 0] != pid:
                        par_sp[i] = [pid] + [x for x in par_sp[i] if x != pid][:14]
                W_sp = chain_step(C_split, C_cur, W_cur, par_sp, rfrac=0.45, K=15)

        prev_k = len(C_cur)
        nov_start = prev_k; split_start = prev_k + len(C_nov_fine)
        C_next = np.concatenate([C_cur, C_nov_fine, C_split], 0)
        W_next = np.concatenate([W_cur, W_nf, W_sp], 0)
        if len(C_next) > prev_k:
            g = lease(f'b2-r{r}-app')
            try:
                I15_app, _ = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx), n_batch, C_next, k=15, tag=f'b2-r{r}-app')
                ids_nr, sims_nr = exact_topk_gpu(C_next[prev_k:], len(C_next) - prev_k, C_next, k=16, tag=f'b2-r{r}-nr')
            finally:
                g.release()
            idx_a = np.arange(prev_k, len(C_next), dtype=np.int32)
            sm = ids_nr[:, 0] == idx_a
            so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
            new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
            c_radii_next = np.concatenate([c_radii_cur, new_rad])
        else:
            I15_app = I15_cur
            c_radii_next = c_radii_cur

        pos_batch = place_rows_ms10(I15_app, _indexed_slice_reader(X_mm, r_m1_idx), W_next, C_next, threads=12)
        pos_all[r_concat_idx] = pos_batch
        c0_batch = I15_app[:, 0]
        c0_all[r_concat_idx] = c0_batch
        present_mask[r_concat_idx] = True

        c_mass_next = np.zeros(len(C_next), np.int64); c_mass_next[:prev_k] = c_mass_cur; np.add.at(c_mass_next, c0_batch, 1)

        # Rooms cut (identical across all 4 spacing rules)
        prev_nr = len(rcen_cur)
        node_room_next = np.full(len(C_next), -1, np.int32)
        node_room_next[:prev_k] = node_room_cur
        if len(split_par) > 0:
            node_room_next[split_start:] = node_room_cur[split_par]

        old_and_sp = np.ones(len(C_next), bool); old_and_sp[nov_start:split_start] = False
        rmass_check = np.bincount(node_room_next[old_and_sp], weights=c_mass_next[old_and_sp], minlength=prev_nr)
        over_rooms = np.flatnonzero((rmass_check > rmass_cur + 0.15 * np.maximum(rmass_cur, 1.0)) & (rmass_check > overload_factor * med_room_t0))
        next_rid = prev_nr
        for rid in over_rooms:
            rid = int(rid)
            mem = np.flatnonzero(node_room_next == rid)
            parts = min(len(mem), max(2, int(round(rmass_check[rid] / max(med_room_t0, 1.0)))))
            if parts >= 2:
                sl, _ = cut_rooms_kmeans(W_next[mem], np.maximum(c_mass_next[mem], 1), parts, seed=r)
                if rid < n_r0:
                    ever_split_t0.add(rid)
                for pi in range(1, int(sl.max()) + 1):
                    node_room_next[mem[sl == pi]] = next_rid
                    next_rid += 1
        if len(C_nov_fine) > 0:
            nov_nodes = np.arange(nov_start, split_start)
            kn = max(1, int(round(c_mass_next[nov_nodes].sum() / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_next[nov_nodes], np.maximum(c_mass_next[nov_nodes], 1), kn, seed=r)
            node_room_next[nov_nodes] = next_rid + nl
            next_rid += int(nl.max()) + 1

        n_rooms_next = next_rid
        rmass_next, rcen_next, rrad_next = room_stats(W_next, c_mass_next, node_room_next, n_rooms_next)
        untouched_t0 = np.array([i for i in range(n_r0) if i not in ever_split_t0], dtype=np.int32)
        fm = np.zeros(n_rooms_next, dtype=bool); fm[untouched_t0] = True

        # ---- Run all 4 spacing variants on round r ----
        var_metrics = {}
        for v in VARIANTS:
            init_sp = rcen_next.copy()
            init_sp[:prev_nr] = rspaced_by_var[v]
            if v == 'baseline':
                rsp_v = space_rooms_r2(init_sp, rrad_next, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=None, hard_pin=False)
            elif v == 'home':
                home_t = init_sp.copy()
                home_t[untouched_t0] = rspaced_t0[untouched_t0]
                rsp_v = space_rooms_r2(init_sp, rrad_next, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=home_t, hard_pin=False)
            elif v == 'pinned':
                init_sp[untouched_t0] = rspaced_t0[untouched_t0]
                rsp_v = space_rooms_r2(init_sp, rrad_next, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=None, hard_pin=True)
            elif v == 'reset':
                if r % 8 == 0:
                    init_sp[untouched_t0] = rspaced_t0[untouched_t0]
                    home_t = init_sp.copy(); home_t[untouched_t0] = rspaced_t0[untouched_t0]
                    rsp_v = space_rooms_r2(init_sp, rrad_next, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=home_t, hard_pin=False)
                else:
                    rsp_v = space_rooms_r2(init_sp, rrad_next, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr, home_targets=None, hard_pin=False)
            rspaced_by_var[v] = rsp_v
            stab_v = stability_metrics(pos_t0_orig, pos_all[:n0], rspaced_t0, rrad_t0, rsp_v, untouched_t0)
            ov_v = measure_overlap(rsp_v, rrad_next)
            var_metrics[v] = {
                'disp_med_rad': stab_v['room_disp_med_radii'],
                'disp_p95_rad': stab_v['room_disp_p95_radii'],
                'rho': stab_v['room_dist_spearman'],
                'nn5_kept': stab_v['room_nn5_kept'],
                **ov_v,
            }

        # Advance shared centroid/room state
        C_cur, W_cur, c_radii_cur, c_mass_cur = C_next, W_next, c_radii_next, c_mass_next
        node_room_cur, rmass_cur, rcen_cur, rrad_cur = node_room_next, rmass_next, rcen_next, rrad_next

        # Verify row scores at checkpoints R8, R16, R24 (identical across all 4 spacing variants!)
        scores_ckpt = None
        if r in (8, 16, 24):
            pres_idx = np.flatnonzero(present_mask)
            q_act_m = q_arr_round <= r
            if r == 24:
                sc_r = score_map_gpu(pos_all, q_concat_pos, tt_full, tag='b2-r24')
                scores_ckpt = summarize_scores_by_group(sc_r, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            else:
                inv_p = np.full(N_full, -1, np.int32); inv_p[pres_idx] = np.arange(len(pres_idx), dtype=np.int32)
                ql = inv_p[q_concat_pos[q_act_m]]
                tt_r, _ = compute_truth_gpu(_indexed_reader(X_mm, all_m1_pos[pres_idx]), len(pres_idx), ql, q_vecs_all[q_act_m], tag=f'b2-r{r}')
                sc_r = score_map_gpu(pos_all[pres_idx], ql, tt_r, tag=f'b2-r{r}')
                scores_ckpt = summarize_scores_by_group(sc_r, q_coarse[q_act_m], COARSE_GROUPS, labels=dom_all[pres_idx], q_pos=ql)

        rec = {
            'round': r, 'rows_total': int(present_mask.sum()), 'rooms_total': int(n_rooms_next),
            'rooms_unchanged_t0': int(len(untouched_t0)),
            'variants': var_metrics, 'scores_checkpoint': scores_ckpt,
            'wall_s': round(time.monotonic() - t_r0, 1),
        }
        per_round.append(rec)
        log(f'B2 R{r:02d} (rooms={n_rooms_next}): ' + ' | '.join(
            f'{v}: d95={var_metrics[v]["disp_p95_rad"]:.3f} nn5={var_metrics[v]["nn5_kept"]:.4f} ov={var_metrics[v]["spacing_overlap_pairs"]}'
            for v in VARIANTS
        ))

    doc = {
        'root_cause_verified': 'Round 1 space_rooms() set orig = pos.copy() from init_sp (round r-1 positions), pulling T0 rooms toward round r-1 instead of round 0.',
        'r0_overlap': r0_overlap,
        'schedule': sched,
        'total_wall_s': round(time.monotonic() - t0_all, 1),
        'rounds': per_round,
    }
    out_p.write_text(json.dumps(doc, indent=1))
    log_ledger('cpu', 'r2-b2-24r', doc['total_wall_s'])
    log(f'B2 24-ROUND REPLAY COMPLETE in {doc["total_wall_s"]}s')


if __name__ == '__main__':
    main()
