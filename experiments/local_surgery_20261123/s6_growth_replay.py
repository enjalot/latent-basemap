"""Step S6: Growth replay — 8 rounds of sequential local surgery on Tier 1's 3.77M arriving batch.

Schedule (plan-local-surgery-map-updates-20261123.md, seed 0):
- Round 0: Tier 1's T0 map (15,560,408 rows, 262,144 fine centroids, 1,556 rooms).
- Arriving batch (3,773,745 rows) cut into 8 rounds with seed 0:
  - Regular familiar rows (1,788,288): spread evenly across rounds 1..8 (~223.5K/round).
  - 12 withheld domains: shuffled with seed 0 -> 2 domains start in each of rounds 1..6; each domain
    arrives in 3 equal parts over rounds s, s+1, s+2 (so rounds 1..6 introduce new domains + grow prior
    ones; rounds 7..8 only grow domains started in rounds 5 & 6).
  - 3 doubled domains (211,712 T1 rows): spread evenly across rounds 2..5 (1/4 per round).
- After each round r = 1..8:
  - Apply local surgery with frozen-settings.json unchanged (ood_ratio=1.15, cos1_pct=1.0, min_group_size=30,
    overload_factor=2.0, placement_rule=1b, spring_weight=1.0, 1-pin), starting from round r-1's map!
  - Record: centroids added, splits, new row positions, room table (id, center, radius, count, state,
    birth_round, parent_room), exact GPU scores on the fixed query set (old rows, familiar arrivals so far,
    novel arrivals so far — using exact truth over rows present up to round r; plus round 8 scored against
    Tier 1's full-corpus truth_full for direct apples-to-apples comparison with single-shot Arm 1 & Arm 2!),
    and stability measures against round 0.
- Outputs under /data2/latent-basemap-research/local-surgery-20261123/growth/:
  - rounds.json (per-round tables, schedules, scores, drift vs single-shot Arm 1 and Arm 2)
  - sample2m.npz (2,000,000-row sample of final positions + arrival_round + room_id + kind)
  - pos_final.f32.npy, row_room_final.i32.npy, arrival_round_all.u8.npy, rooms_final.npz
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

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
    KS,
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
from experiments.local_surgery_20261123.s1_tier1 import (
    COARSE_GROUPS,
    GROUP_NAMES,
    TARGET_ROOM_SIZE,
    _group_coarse,
    _indexed_reader,
    _indexed_slice_reader,
    _load_m1_vecs_reader,
)

GROWTH = OUT / 'growth'


def build_schedule() -> tuple[np.ndarray, dict]:
    """Assign every T1 row to round 1..8 deterministically (seed 0)."""
    sched_path = GROWTH / 'schedule.json'
    arr_path = GROWTH / 't1_round.u8.npy'
    if sched_path.exists() and arr_path.exists():
        return np.load(arr_path), json.loads(sched_path.read_text())

    GROWTH.mkdir(parents=True, exist_ok=True)
    split = json.loads((T1 / 'split.json').read_text())
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    t1_dom = np.load(T1 / 't1_domain.i16.npy')
    n1 = len(t1_kind)
    rng = np.random.default_rng(0)

    t1_round = np.zeros(n1, dtype=np.uint8)

    # 1. Regular familiar rows (kind == 0): evenly across rounds 1..8
    reg_idx = np.flatnonzero(t1_kind == 0)
    perm_reg = rng.permutation(reg_idx)
    for r_i, chunk in enumerate(np.array_split(perm_reg, 8), start=1):
        t1_round[chunk] = r_i

    # 2. Doubled domains (kind == 1): arrive in rounds 2..5
    dbl_idx = np.flatnonzero(t1_kind == 1)
    perm_dbl = rng.permutation(dbl_idx)
    for r_i, chunk in enumerate(np.array_split(perm_dbl, 4), start=2):
        t1_round[chunk] = r_i

    # 3. 12 withheld domains (kind == 2): 2 start in each of rounds 1..6, arriving over s, s+1, s+2
    withheld_ids = sorted(x['id'] for lst in split['withheld_by_tier'].values() for x in lst)
    assert len(withheld_ids) == 12
    # Stratified shuffle so each start round gets a mix of isolation tiers
    most_ids = [x['id'] for x in split['withheld_by_tier']['most_isolated']]
    mid_ids = [x['id'] for x in split['withheld_by_tier']['middle_isolated']]
    least_ids = [x['id'] for x in split['withheld_by_tier']['least_isolated']]
    rng.shuffle(most_ids); rng.shuffle(mid_ids); rng.shuffle(least_ids)
    ordered_12 = [
        most_ids[0], least_ids[0],  # R1
        mid_ids[0], most_ids[1],    # R2
        least_ids[1], mid_ids[1],   # R3
        most_ids[2], least_ids[2],  # R4
        mid_ids[2], most_ids[3],    # R5
        least_ids[3], mid_ids[3],   # R6
    ]
    dom_schedule = {}
    for idx_d, dom_id in enumerate(ordered_12):
        start_r = (idx_d // 2) + 1  # 1..6
        rounds_for_dom = [start_r, start_r + 1, start_r + 2]
        d_rows = np.flatnonzero((t1_kind == 2) & (t1_dom == dom_id))
        perm_d = rng.permutation(d_rows)
        for r_val, chunk in zip(rounds_for_dom, np.array_split(perm_d, 3)):
            t1_round[chunk] = r_val
        dom_schedule[str(dom_id)] = {'start_round': start_r, 'rounds': rounds_for_dom, 'n_rows': int(len(d_rows))}

    assert (t1_round >= 1).all() and (t1_round <= 8).all()
    np.save(arr_path, t1_round)
    per_round = {}
    for r in range(1, 9):
        m = t1_round == r
        per_round[str(r)] = {
            'total': int(m.sum()),
            'familiar_regular': int((m & (t1_kind == 0)).sum()),
            'familiar_doubled': int((m & (t1_kind == 1)).sum()),
            'novel': int((m & (t1_kind == 2)).sum()),
            'new_domains_starting': [int(k) for k, v in dom_schedule.items() if v['start_round'] == r],
        }
    sched = {'seed': 0, 'domains': dom_schedule, 'per_round': per_round}
    sched_path.write_text(json.dumps(sched, indent=1))
    log('S6 schedule built:', json.dumps(per_round))
    return t1_round, sched


def main():
    GROWTH.mkdir(parents=True, exist_ok=True)
    if (GROWTH / 'rounds.json').exists() and (GROWTH / 'sample2m.npz').exists():
        log('S6 growth replay already complete')
        return
    check_disk(forecast_gib=8.0, tag='s6_growth')

    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    overload_factor = float(frozen['overload_factor'])
    min_group_size = int(frozen['min_group_size'])
    spr = float(frozen['spring_weight'])
    rule = str(frozen['placement_rule'])
    assert rule == '1b', f'Expected frozen rule 1b, got {rule}'

    t1_round, sched = build_schedule()
    t0_dir = T1 / 't0'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    n0, n1 = len(t0_pos), len(t1_pos)
    N_full = n0 + n1
    X_mm, _ = _load_m1_vecs_reader()
    L1_dom = np.load(M1 / 'labels-l1.i32.npy')

    # Fixed query set from Tier 1 (4,096 queries in concat order)
    qz = np.load(T1 / 'queries.npz')
    q_m1_pos, q_group = qz['q_m1_pos'], qz['q_group']
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    q_vecs_all = np.asarray(X_mm[q_m1_pos], np.float32)
    q_coarse = _group_coarse(q_group)
    # Arrival round of every query (0 for old T0 queries; t1_round[q_concat_pos - n0] for T1 queries)
    q_arr_round = np.where(q_concat_pos < n0, 0, t1_round[np.maximum(q_concat_pos - n0, 0)]).astype(np.uint8)

    # Load Round 0 (T0) state
    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    cos1_p01 = float(t0_sum['cos1_t0_p01'])
    med_c18_t0 = float(t0_sum['median_c18_mass_t0'])
    med_room_t0 = float(t0_sum['median_room_mass_t0'])
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'

    C_cur = np.load(t0_dir / 'c18.npy').astype(np.float32)
    W_cur = np.load(t0_dir / 'w18_t0.npy').astype(np.float64)
    c_radii_cur = np.load(t0_dir / 'c18_radii.f32.npy').astype(np.float32)
    c_mass_cur = np.load(t0_dir / 'rooms_t0.npz')['c18_mass'].astype(np.int64)
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    node_room_cur = rz0['node_room'].astype(np.int32).copy()
    rcen_t0, rrad_t0, rspaced_t0 = rz0['rcen'].copy(), rz0['rrad'].copy(), rz0['rspaced'].copy()
    n_r0 = len(rcen_t0)

    rcen_cur, rrad_cur, rspaced_cur = rcen_t0.copy(), rrad_t0.copy(), rspaced_t0.copy()
    rmass_cur = rz0['rmass'].copy()
    # Room provenance tracking
    room_state = ['unchanged'] * n_r0
    room_birth = [0] * n_r0
    room_parent = [-1] * n_r0
    ever_split_t0 = set()

    # Accumulated per-row arrays in [T0 (0..n0-1), T1 (n0..N_full-1)] order
    pos_all = np.zeros((N_full, 3), dtype=np.float32)
    pos_t0_orig = np.load(t0_dir / 'pos_t0.f32.npy')
    pos_all[:n0] = pos_t0_orig
    row_room_all = np.full(N_full, -1, dtype=np.int32)
    row_room_all[:n0] = np.load(t0_dir / 'row_room_t0.i32.npy')
    c0_all = np.full(N_full, -1, dtype=np.int32)
    c0_all[:n0] = np.asarray(np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')[:, 0])
    arrival_round_all = np.zeros(N_full, dtype=np.uint8)
    arrival_round_all[n0:] = t1_round

    all_m1_pos = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    dom_all = L1_dom[all_m1_pos].astype(np.int32)
    present_mask = np.zeros(N_full, dtype=bool)
    present_mask[:n0] = True

    rounds_records = []
    # Round 0 baseline record
    rounds_records.append({
        'round': 0,
        'rows_added': 0,
        'rows_total': int(n0),
        'centroids_total': int(len(C_cur)),
        'centroids_added_novel': 0,
        'centroids_added_split': 0,
        'rooms_total': int(n_r0),
        'rooms_unchanged_t0': int(n_r0),
        'rooms_split_total': 0,
        'rooms_new_total': 0,
        'scores': {'old': t0_sum['score_t0_net0']},
        'stability_vs_r0': {
            't0_unmoved_share': 1.0, 'room_disp_med_radii': 0.0, 'room_disp_p95_radii': 0.0,
            'room_dist_spearman': 1.0, 'room_nn5_kept': 1.0,
        },
        'containment': {'voxel_purity_512': t0_sum['voxel_purity_512_t0']},
        'rooms_table': [
            {
                'id': i, 'center': [round(float(x), 4) for x in rspaced_cur[i]],
                'radius': round(float(rrad_cur[i]), 4), 'count': int(rmass_cur[i]),
                'state': 'unchanged', 'birth_round': 0, 'parent_room': -1,
            }
            for i in range(n_r0)
        ],
    })

    t_campaign0 = time.monotonic()
    gpu_s_total = 0.0

    for r in range(1, 9):
        t_r0 = time.monotonic()
        r_gpu_s = 0.0
        r_t1_idx = np.flatnonzero(t1_round == r).astype(np.int32)
        r_concat_idx = n0 + r_t1_idx
        r_m1_idx = t1_pos[r_t1_idx]
        r_kind = t1_kind[r_t1_idx]
        n_batch = len(r_t1_idx)
        log(f'=== S6 ROUND {r}/8: +{n_batch:,} rows (fam={int((r_kind<2).sum()):,}, nov={int((r_kind==2).sum()):,}), C_cur={len(C_cur):,} ===')

        # Step 1: Score arriving round against CURRENT centroid table C_cur
        g = lease(f's6-r{r}-scan')
        ts = time.monotonic()
        try:
            I15_cur, S15_cur = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx), n_batch, C_cur, k=15, tag=f's6-r{r}-scan')
            r_gpu_s += time.monotonic() - ts
        finally:
            g.release()

        cos1_b = S15_cur[:, 0]
        ood_b = compute_ood_ratio(S15_cur, I15_cur, c_radii_cur)
        raw_nov_mask = (cos1_b < cos1_p01) | (ood_b > ratio_thr)
        raw_nov_loc = np.flatnonzero(raw_nov_mask)

        # Step 2a: Candidate novel centroids + straggler filter (beats_cur + >= 30)
        C_nov_fine = np.zeros((0, 768), np.float32)
        W_nf = np.zeros((0, 3), np.float64)
        k_nov_c = 0
        pushed_c = 0
        kept_nov_mask = np.zeros(n_batch, dtype=bool)

        if len(raw_nov_loc) >= min_group_size:
            rcache = GROWTH / f'r{r}_cache'
            rcache.mkdir(exist_ok=True)
            raw_m1_p = rcache / 'raw_nov_m1.i32.npy'
            np.save(raw_m1_p, r_m1_idx[raw_nov_loc])
            k_cand = max(4, int(round(len(raw_nov_loc) / 64.0)))
            spec_n = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_m1_p)}
            C_cand = run_emeans_subproc(spec_n, k_cand, rcache / 'c_cand.npy', seed=20261300 + r, epochs=3, tag=f's6-r{r}-nf')

            g = lease(f's6-r{r}-filt')
            ts = time.monotonic()
            try:
                Ic, Sc = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx[raw_nov_loc]), len(raw_nov_loc), C_cand, k=1, tag=f's6-r{r}-fa')
                r_gpu_s += time.monotonic() - ts
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_b[raw_nov_loc]
            cnt_c = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt_c >= min_group_size)
            if len(keep_c) > 0:
                C_nov_fine = C_cand[keep_c]
                km = np.zeros(len(C_cand), dtype=bool); km[keep_c] = True
                kept_loc = raw_nov_loc[beats & km[Ic[:, 0]]]
                kept_nov_mask[kept_loc] = True
                kept_m1_p = rcache / 'kept_nov_m1.i32.npy'
                np.save(kept_m1_p, r_m1_idx[kept_loc])

                k_nov_c = max(4, min(len(C_nov_fine), max(8 if len(kept_loc) > 100_000 else 4, int(round(len(C_nov_fine) / 32.0)))))
                spec_k = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(kept_m1_p)}
                C_nov_coarse = run_emeans_subproc(spec_k, k_nov_c, rcache / 'c_nc.npy', seed=20261320 + r, epochs=3, tag=f's6-r{r}-nc')

                g = lease(f's6-r{r}-par')
                ts = time.monotonic()
                try:
                    par_nf_nc, _ = exact_topk_gpu(C_nov_fine, len(C_nov_fine), C_nov_coarse, k=min(15, len(C_nov_coarse)), tag=f's6-r{r}-par')
                    r_gpu_s += time.monotonic() - ts
                finally:
                    g.release()

                # Rule 1b: frozen net-t0 + push outside ALL current rooms' bounding spheres!
                W_nc = project_net(net_p, C_nov_coarse)
                W_nc, pushed_c = push_outside_spheres(W_nc, rcen_cur, rrad_cur, margin=1.2)
                W_nf = chain_step(C_nov_fine, C_nov_coarse, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nov_coarse)))

        # Step 2b: Overloaded existing cells -> split into 2..4 children under existing parent
        non_nov_c0 = I15_cur[~kept_nov_mask, 0]
        add_c = np.bincount(non_nov_c0, minlength=len(C_cur))
        mass_after_c = c_mass_cur + add_c
        over_cells = np.flatnonzero((add_c > 0) & (mass_after_c > overload_factor * med_c18_t0) & (add_c >= 0.25 * np.maximum(c_mass_cur, 1)))

        C_split = np.zeros((0, 768), np.float32)
        W_sp = np.zeros((0, 3), np.float64)
        split_par = np.zeros(0, np.int32)
        if len(over_cells) > 0:
            is_oc = np.zeros(len(C_cur), bool); is_oc[over_cells] = True
            # Existing present rows in overloaded cells + arriving non-novel rows in overloaded cells
            pres_idx = np.flatnonzero(present_mask & (c0_all >= 0) & is_oc[np.maximum(c0_all, 0)])
            arr_oc_loc = np.flatnonzero((~kept_nov_mask) & is_oc[I15_cur[:, 0]])
            all_oc_m1 = np.concatenate([all_m1_pos[pres_idx], r_m1_idx[arr_oc_loc]])
            all_oc_cell = np.concatenate([c0_all[pres_idx], I15_cur[arr_oc_loc, 0]])
            u_m1, inv_m1 = np.unique(all_oc_m1, return_inverse=True)
            X_oc = np.asarray(X_mm[u_m1], np.float32)
            o_c = np.argsort(all_oc_cell, kind='stable')
            cs_s = all_oc_cell[o_c]; inv_s = inv_m1[o_c]
            uc, sc = np.unique(cs_s, return_index=True)
            ec = np.r_[sc[1:], len(cs_s)]
            rng_sp = np.random.default_rng(20261340 + r)
            sp_vecs, sp_pars = [], []
            for c_id, a_i, b_i in zip(uc, sc, ec):
                loc = inv_s[a_i:b_i]
                if len(loc) < 8:
                    continue
                parts = min(len(loc) // 2, int(np.clip(round(len(loc) / max(med_c18_t0, 1.0)), 2, 4)))
                if parts < 2:
                    continue
                Xc = X_oc[loc]
                K_i = Xc[rng_sp.choice(len(Xc), parts, replace=False)].copy()
                K_i = K_i / np.maximum(np.linalg.norm(K_i, axis=1, keepdims=True), 1e-12)
                for _ in range(15):
                    ass = (Xc @ K_i.T).argmax(axis=1)
                    S = np.zeros_like(K_i); np.add.at(S, ass, Xc)
                    nr = np.linalg.norm(S, axis=1); lv = nr > 1e-8
                    K_i[lv] = S[lv] / nr[lv, None]
                for v_i in K_i:
                    sp_vecs.append(v_i); sp_pars.append(int(c_id))
            if sp_vecs:
                C_split = np.asarray(sp_vecs, np.float32)
                split_par = np.asarray(sp_pars, np.int32)
                g = lease(f's6-r{r}-sppar')
                ts = time.monotonic()
                try:
                    par_sp, _ = exact_topk_gpu(C_split, len(C_split), C_cur, k=15, tag=f's6-r{r}-sppar')
                    r_gpu_s += time.monotonic() - ts
                finally:
                    g.release()
                for i, pid in enumerate(split_par):
                    if par_sp[i, 0] != pid:
                        par_sp[i] = [pid] + [x for x in par_sp[i] if x != pid][:14]
                W_sp = chain_step(C_split, C_cur, W_cur, par_sp, rfrac=0.45, K=15)

        # Append new centroids (NO prior centroid id changes!)
        prev_k = len(C_cur)
        nov_start = prev_k
        split_start = prev_k + len(C_nov_fine)
        C_next = np.concatenate([C_cur, C_nov_fine, C_split], axis=0)
        W_next = np.concatenate([W_cur, W_nf, W_sp], axis=0)

        # Update centroid radii for newly added centroids only (so next round's OOD ratio stays exact!)
        if len(C_next) > prev_k:
            g = lease(f's6-r{r}-app')
            ts = time.monotonic()
            try:
                I15_app, _ = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx), n_batch, C_next, k=15, tag=f's6-r{r}-app')
                # Radii for new centroids against C_next
                ids_nr, sims_nr = exact_topk_gpu(C_next[prev_k:], len(C_next) - prev_k, C_next, k=16, tag=f's6-r{r}-nr')
                r_gpu_s += time.monotonic() - ts
            finally:
                g.release()
            new_idx_arr = np.arange(prev_k, len(C_next), dtype=np.int32)
            sm = ids_nr[:, 0] == new_idx_arr
            so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
            new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
            c_radii_next = np.concatenate([c_radii_cur, new_rad])
        else:
            I15_app = I15_cur
            c_radii_next = c_radii_cur

        # Place arriving batch rows via micro_source10 (1-pin: ALL prior rows stay 100% unmoved!)
        pos_batch = place_rows_ms10(I15_app, _indexed_slice_reader(X_mm, r_m1_idx), W_next, C_next, threads=12)
        pos_all[r_concat_idx] = pos_batch
        c0_batch = I15_app[:, 0]
        c0_all[r_concat_idx] = c0_batch
        present_mask[r_concat_idx] = True

        # Update centroid masses
        c_mass_next = np.zeros(len(C_next), dtype=np.int64)
        c_mass_next[:prev_k] = c_mass_cur
        np.add.at(c_mass_next, c0_batch, 1)

        # Step 4: Rooms — preserve all untouched rooms, split overloaded rooms, create new rooms on new novel centroids
        prev_nr = len(rcen_cur)
        node_room_next = np.full(len(C_next), -1, dtype=np.int32)
        node_room_next[:prev_k] = node_room_cur
        if len(split_par) > 0:
            node_room_next[split_start:] = node_room_cur[split_par]

        # Check overloaded existing rooms (received new mass AND mass > 2.0 * med_room_t0)
        old_and_sp = np.ones(len(C_next), dtype=bool)
        old_and_sp[nov_start:split_start] = False
        rmass_check = np.bincount(node_room_next[old_and_sp], weights=c_mass_next[old_and_sp], minlength=prev_nr)
        grew_r = rmass_check > rmass_cur + 0.15 * np.maximum(rmass_cur, 1.0)
        over_rooms = np.flatnonzero(grew_r & (rmass_check > overload_factor * med_room_t0))

        next_rid = prev_nr
        rooms_split_this_round = 0
        for rid in over_rooms:
            rid = int(rid)
            mem = np.flatnonzero(node_room_next == rid)
            parts = min(len(mem), max(2, int(round(rmass_check[rid] / max(med_room_t0, 1.0)))))
            if parts >= 2:
                sl, _ = cut_rooms_kmeans(W_next[mem], np.maximum(c_mass_next[mem], 1), parts, seed=r)
                if rid < n_r0:
                    ever_split_t0.add(rid)
                room_state[rid] = 'split'
                rooms_split_this_round += 1
                for p_i in range(1, int(sl.max()) + 1):
                    node_room_next[mem[sl == p_i]] = next_rid
                    room_state.append('split')
                    room_birth.append(r)
                    room_parent.append(rid)
                    next_rid += 1

        # New rooms on novel centroids added in this round
        rooms_new_this_round = 0
        if len(C_nov_fine) > 0:
            nov_nodes = np.arange(nov_start, split_start)
            nov_mass = int(c_mass_next[nov_nodes].sum())
            k_new_r = max(1, int(round(nov_mass / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_next[nov_nodes], np.maximum(c_mass_next[nov_nodes], 1), k_new_r, seed=r)
            k_actual = int(nl.max()) + 1
            node_room_next[nov_nodes] = next_rid + nl
            for _ in range(k_actual):
                room_state.append('new')
                room_birth.append(r)
                room_parent.append(-1)
            next_rid += k_actual
            rooms_new_this_round = k_actual

        n_rooms_next = next_rid
        rmass_next, rcen_next, rrad_next = room_stats(W_next, c_mass_next, node_room_next, n_rooms_next)
        # Warm-start spacing from round r-1's spaced centers, spring holding all untouched T0 rooms!
        untouched_t0 = np.array([i for i in range(n_r0) if i not in ever_split_t0], dtype=np.int32)
        init_sp = rcen_next.copy()
        init_sp[:prev_nr] = rspaced_cur
        fixed_m = np.zeros(n_rooms_next, dtype=bool)
        fixed_m[untouched_t0] = True
        rspaced_next = space_rooms(init_sp, rrad_next, scale=1.5, gap=1.3, fixed_mask=fixed_m, spring_weight=spr)

        # Update row_room_all for present rows
        pres_all_idx = np.flatnonzero(present_mask)
        row_room_all[pres_all_idx] = node_room_next[c0_all[pres_all_idx]].astype(np.int32)

        # Advance state
        C_cur, W_cur, c_radii_cur, c_mass_cur = C_next, W_next, c_radii_next, c_mass_next
        node_room_cur, rmass_cur, rcen_cur, rrad_cur, rspaced_cur = node_room_next, rmass_next, rcen_next, rrad_next, rspaced_next

        # ---- Exact GPU scoring on all queries present so far (arrival_round <= r) ----
        q_act_m = q_arr_round <= r
        q_act_concat = q_concat_pos[q_act_m]
        q_act_vecs = q_vecs_all[q_act_m]
        q_act_coarse = q_coarse[q_act_m]

        # Build compact view of present rows for scoring (0..n_pres-1)
        n_pres = len(pres_all_idx)
        pos_pres = pos_all[pres_all_idx]
        dom_pres = dom_all[pres_all_idx]
        # Map concat index -> position in pres_all_idx
        inv_pres = np.full(N_full, -1, dtype=np.int32)
        inv_pres[pres_all_idx] = np.arange(n_pres, dtype=np.int32)
        q_act_local = inv_pres[q_act_concat]
        assert (q_act_local >= 0).all()

        if r == 8:
            # At round 8 ALL rows are present -> use Tier 1's exact truth_full directly (apples-to-apples!)
            assert n_pres == N_full
            tt_r = np.load(T1 / 'truth_full.i32.npy')
            sc_r = score_map_gpu(pos_all, q_concat_pos, tt_r, tag='s6-r8-full')
            by_c = summarize_scores_by_group(sc_r, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            by_f = summarize_scores_by_group(sc_r, q_group, GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)
        else:
            pres_m1_idx = all_m1_pos[pres_all_idx]
            tt_r, _ = compute_truth_gpu(_indexed_reader(X_mm, pres_m1_idx), n_pres, q_act_local, q_act_vecs, tag=f's6-r{r}')
            sc_r = score_map_gpu(pos_pres, q_act_local, tt_r, tag=f's6-r{r}')
            by_c = summarize_scores_by_group(sc_r, q_act_coarse, COARSE_GROUPS, labels=dom_pres, q_pos=q_act_local)
            by_f = {}

        # Stability vs Round 0
        stab = stability_metrics(pos_t0_orig, pos_all[:n0], rspaced_t0, rrad_t0, rspaced_cur, untouched_t0)
        U_pres, _ = compute_lab_frame(pos_pres)
        vp512 = voxel_purity_512(U_pres, row_room_all[pres_all_idx])

        # Novel containment across all novel rows arrived so far
        arr_nov_concat = n0 + np.flatnonzero((t1_round <= r) & (t1_kind == 2))
        nov_rooms_now = row_room_all[arr_nov_concat]
        is_new_room_id = np.array([st == 'new' for st in room_state], dtype=bool)
        nov_in_new = float(is_new_room_id[nov_rooms_now].mean()) if len(nov_rooms_now) else 0.0
        fam_ff_r = float(kept_nov_mask[r_kind < 2].mean()) if (r_kind < 2).any() else 0.0

        wall_r = time.monotonic() - t_r0
        gpu_s_total += r_gpu_s
        log_ledger('cpu', f's6-round{r}', wall_r - r_gpu_s, gpu_s=round(r_gpu_s, 1), new_rooms=rooms_new_this_round, split_rooms=rooms_split_this_round)

        rec_r = {
            'round': r,
            'rows_added': int(n_batch),
            'rows_total': int(n_pres),
            'centroids_total': int(len(C_cur)),
            'centroids_added_novel': int(len(C_nov_fine)),
            'centroids_added_coarse': int(k_nov_c),
            'centroids_added_split': int(len(C_split)),
            'pushed_coarse_anchors': int(pushed_c),
            'rooms_total': int(n_rooms_next),
            'rooms_unchanged_t0': int(len(untouched_t0)),
            'rooms_split_this_round': int(rooms_split_this_round),
            'rooms_split_total': int(sum(1 for s in room_state if s == 'split')),
            'rooms_new_this_round': int(rooms_new_this_round),
            'rooms_new_total': int(sum(1 for s in room_state if s == 'new')),
            'scores': by_c,
            'scores_fine': by_f if r == 8 else None,
            'stability_vs_r0': stab,
            'containment': {
                'novel_in_new_rooms': round(nov_in_new, 4),
                'batch_familiar_false_flag': round(fam_ff_r, 5),
                'voxel_purity_512': round(vp512, 4),
            },
            'wall_s': round(wall_r, 1),
            'gpu_s': round(r_gpu_s, 1),
            'rooms_table': [
                {
                    'id': i, 'center': [round(float(x), 4) for x in rspaced_cur[i]],
                    'radius': round(float(rrad_cur[i]), 4), 'count': int(rmass_cur[i]),
                    'state': room_state[i], 'birth_round': int(room_birth[i]), 'parent_room': int(room_parent[i]),
                }
                for i in range(n_rooms_next)
            ],
        }
        rounds_records.append(rec_r)
        log(f'S6 ROUND {r} DONE ({wall_r:.0f}s):', json.dumps({
            'old': [by_c['old']['wide15'], by_c['old']['wide100'], by_c['old']['wide400']],
            'fam': [by_c['new_familiar']['wide15'], by_c['new_familiar']['wide100']],
            'nov': [by_c['new_novel']['wide15'], by_c['new_novel']['wide100'], by_c['new_novel']['wide400']],
            'unm': stab['t0_unmoved_share'], 'd95': stab['room_disp_p95_radii'], 'rho': stab['room_dist_spearman'],
            'inNew': round(nov_in_new, 4), 'ff': round(fam_ff_r, 4), 'rooms': n_rooms_next, 'newR': rooms_new_this_round, 'splR': rooms_split_this_round,
        }))

    # Save final arrays + 2M sample for 3D viewer!
    np.save(GROWTH / 'pos_final.f32.npy', pos_all)
    np.save(GROWTH / 'row_room_final.i32.npy', row_room_all)
    np.save(GROWTH / 'arrival_round_all.u8.npy', arrival_round_all)
    np.savez(
        GROWTH / 'rooms_final.npz',
        node_room=node_room_cur, rmass=rmass_cur, rcen=rcen_cur, rrad=rrad_cur, rspaced=rspaced_cur,
        room_birth=np.array(room_birth, np.int16), room_parent=np.array(room_parent, np.int32),
        room_state=np.array(room_state), untouched_rooms=np.array([i for i in range(n_r0) if i not in ever_split_t0], np.int32),
    )

    # 2M-row uniform sample with arrival round + room id + kind (0=old, 1=fam_reg, 2=fam_dbl, 3=novel)
    rng_s = np.random.default_rng(0)
    samp_idx = np.sort(rng_s.choice(N_full, 2_000_000, replace=False)).astype(np.int32)
    kind_all = np.zeros(N_full, dtype=np.uint8)
    kind_all[n0:] = t1_kind + 1  # 1=fam_reg, 2=fam_dbl, 3=novel
    np.savez(
        GROWTH / 'sample2m.npz',
        row_idx=samp_idx,
        pos=pos_all[samp_idx],
        arrival_round=arrival_round_all[samp_idx],
        room_id=row_room_all[samp_idx],
        kind=kind_all[samp_idx],
    )

    # Compare Round 8 end state with single-shot Arm 1 and Arm 2
    t1_all = json.loads((T1 / 'all_summaries.json').read_text())
    s_arm1 = t1_all.get('arm1_1b_thr1.15_spr1.00_s0')
    s_arm2 = t1_all.get('arm2_net0')
    r8 = rounds_records[-1]
    comparison = {
        'round8_vs_single_shot_arm1': {
            'nov_wide15_delta': round(r8['scores']['new_novel']['wide15'] - s_arm1['scores_coarse']['new_novel']['wide15'], 2),
            'nov_wide100_delta': round(r8['scores']['new_novel']['wide100'] - s_arm1['scores_coarse']['new_novel']['wide100'], 2),
            'nov_wide400_delta': round(r8['scores']['new_novel']['wide400'] - s_arm1['scores_coarse']['new_novel']['wide400'], 2),
            'nov_B15_delta': round(r8['scores']['new_novel']['B15'] - s_arm1['scores_coarse']['new_novel']['B15'], 2),
            'rooms_total_r8': r8['rooms_total'],
            'rooms_total_single_shot': s_arm1['visitor']['total_rooms_after'],
            'disp_p95_r8': r8['stability_vs_r0']['room_disp_p95_radii'],
            'disp_p95_single_shot': s_arm1['stability']['room_disp_p95_radii'],
        },
        'round8_vs_arm2_net0': {
            'nov_wide15_delta': round(r8['scores']['new_novel']['wide15'] - s_arm2['scores_coarse']['new_novel']['wide15'], 2),
            'nov_wide100_delta': round(r8['scores']['new_novel']['wide100'] - s_arm2['scores_coarse']['new_novel']['wide100'], 2),
            'nov_wide400_delta': round(r8['scores']['new_novel']['wide400'] - s_arm2['scores_coarse']['new_novel']['wide400'], 2),
        },
    }

    out_doc = {
        'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'frozen_settings_sha256': frozen['settings_sha256'],
        'schedule': sched,
        'total_wall_s': round(time.monotonic() - t_campaign0, 1),
        'total_gpu_s': round(gpu_s_total, 1),
        'comparison': comparison,
        'rounds': rounds_records,
    }
    (GROWTH / 'rounds.json').write_text(json.dumps(out_doc, indent=1))
    log('S6 GROWTH REPLAY COMPLETE:', json.dumps(comparison, indent=1))


if __name__ == '__main__':
    main()
