"""Round 2 — B1: Growing regions in the 8-round replay (baseline, every, grown 1.5x, final).

Same 8-round Tier 1 schedule and seed 0 as Round 1 S6 (read-only reuse of growth/t1_round.u8.npy).
Round-0 rows and Round-0 centroids NEVER move (verified with exact assertion == 1.00000).
New-origin regions (connected components of new-origin centroids added after round 0) are
refitted on all rows they hold so far according to each variant:
  - baseline: never refit (Round 1 replay, rerun cleanly with moved-row accounting)
  - every:    refit any new-origin region that received rows in round r
  - grown:    refit any new-origin region whose row count reached >= 1.5x its count at last fit
  - final:    baseline through round 8, then refit all new-origin regions once after round 8

Outputs under /data2/latent-basemap-research/local-surgery-20261123/r2/b1_growth/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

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

R2_B1 = OUT / 'r2' / 'b1_growth'
GROWTH_R1 = OUT / 'growth'


def ensure_round_truths(X_mm, all_m1_pos, t1_round, n0, q_concat_pos, q_vecs_all, q_arr_round):
    """Precompute and cache exact GPU truth for rounds 1..7 once (shared across all 4 B1 variants)."""
    tdir = R2_B1 / 'truth_cache'
    tdir.mkdir(parents=True, exist_ok=True)
    N_full = len(all_m1_pos)
    present_mask = np.zeros(N_full, dtype=bool)
    present_mask[:n0] = True
    for r in range(1, 8):
        r_t1 = np.flatnonzero(t1_round == r)
        present_mask[n0 + r_t1] = True
        tp = tdir / f'truth_r{r}.i32.npy'
        if tp.exists():
            continue
        pres_idx = np.flatnonzero(present_mask)
        inv_pres = np.full(N_full, -1, dtype=np.int32)
        inv_pres[pres_idx] = np.arange(len(pres_idx), dtype=np.int32)
        q_act_m = q_arr_round <= r
        q_act_loc = inv_pres[q_concat_pos[q_act_m]]
        tt_r, _ = compute_truth_gpu(_indexed_reader(X_mm, all_m1_pos[pres_idx]), len(pres_idx), q_act_loc, q_vecs_all[q_act_m], tag=f'r2-b1-r{r}')
        np.save(tp, tt_r)
    return tdir


def partition_new_centroids_into_regions(C_nov: np.ndarray, cos_thr: float = 0.50) -> np.ndarray:
    """Group new-origin centroids into vector-space regions via connected components of 5-NN graph (cos >= cos_thr)."""
    m = len(C_nov)
    if m == 0:
        return np.zeros(0, dtype=np.int32)
    if m <= 8:
        return np.zeros(m, dtype=np.int32)
    g = lease('r2-b1-reg-cc')
    try:
        ids, sims = exact_topk_gpu(C_nov, m, C_nov, k=min(6, m), tag='r2-b1-reg-cc')
    finally:
        g.release()
    rows, cols = [], []
    for k in range(1, ids.shape[1]):
        ok = sims[:, k] >= cos_thr
        if ok.any():
            rows.append(np.flatnonzero(ok))
            cols.append(ids[ok, k])
    if rows:
        rr = np.concatenate(rows); cc = np.concatenate(cols)
        mat = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(m, m))
        _, labels = connected_components(mat, directed=False)
        return labels.astype(np.int32)
    return np.zeros(m, dtype=np.int32)


def run_b1_variant(variant: str, tdir: Path) -> dict:
    assert variant in ('baseline', 'every', 'grown', 'final')
    out_p = R2_B1 / f'{variant}.json'
    if out_p.exists():
        log(f'B1 {variant} already done')
        return json.loads(out_p.read_text())

    t_v0 = time.monotonic()
    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    overload_factor = float(frozen['overload_factor'])
    min_group_size = int(frozen['min_group_size'])
    spr = float(frozen['spring_weight'])

    t1_round = np.load(GROWTH_R1 / 't1_round.u8.npy')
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
    q_coarse = _group_coarse(q_group)
    q_arr_round = np.where(q_concat_pos < n0, 0, t1_round[np.maximum(q_concat_pos - n0, 0)]).astype(np.uint8)
    tt_full = np.load(T1 / 'truth_full.i32.npy')

    t0_sum = json.loads((t0_dir / 't0_summary.json').read_text())
    cos1_p01 = float(t0_sum['cos1_t0_p01'])
    med_c18_t0 = float(t0_sum['median_c18_mass_t0'])
    med_room_t0 = float(t0_sum['median_room_mass_t0'])
    net_p = t0_dir / 'net-t0' / 'model-u100000.pt'

    C18_t0 = np.load(t0_dir / 'c18.npy').astype(np.float32)
    W18_t0 = np.load(t0_dir / 'w18_t0.npy').astype(np.float64)
    c18_rad_t0 = np.load(t0_dir / 'c18_radii.f32.npy').astype(np.float32)
    rz0 = np.load(t0_dir / 'rooms_t0.npz')
    K18_0 = len(C18_t0)
    node_room_t0 = rz0['node_room'].astype(np.int32)
    rcen_t0, rrad_t0, rspaced_t0, rmass_t0 = rz0['rcen'].copy(), rz0['rrad'].copy(), rz0['rspaced'].copy(), rz0['rmass'].copy()
    n_r0 = len(rcen_t0)

    # Mutable state:
    # We keep T0 + T0-splits at the front (NEVER removed/reindexed) and new-origin centroids in a managed list of regions!
    # Layout of C_cur: [C18_t0 (0..K18_0-1), C_t0_splits, C_new_origin]
    # Wait: to keep T0-split IDs stable too, we store:
    #   C_fixed = [C18_t0, C_t0_splits] (grows only by appending T0 splits)
    #   regions = list of dicts: {'id', 'C_nf', 'W_nf', 'rad', 'rows_concat', 'last_fit_count', 'birth_round'}
    C_fixed = C18_t0.copy()
    W_fixed = W18_t0.copy()
    rad_fixed = c18_rad_t0.copy()
    mass_fixed = rz0['c18_mass'].astype(np.int64).copy()
    nr_fixed = node_room_t0.copy()  # room id for fixed centroids (T0 + T0-splits)
    # For baseline, split children of new-origin centroids are kept inside regions as well; for every/grown, refitting replaces them!
    regions: list[dict] = []
    next_reg_id = 1

    # Room state
    room_state = ['unchanged'] * n_r0
    room_birth = [0] * n_r0
    room_parent = [-1] * n_r0
    ever_split_t0 = set()
    rspaced_cur = rspaced_t0.copy()
    rcen_cur = rcen_t0.copy()
    rrad_cur = rrad_t0.copy()
    rmass_cur = rmass_t0.copy()

    pos_t0_orig = np.load(t0_dir / 'pos_t0.f32.npy')
    pos_all = np.zeros((N_full, 3), dtype=np.float32)
    pos_all[:n0] = pos_t0_orig
    row_room_all = np.full(N_full, -1, dtype=np.int32)
    row_room_all[:n0] = np.load(t0_dir / 'row_room_t0.i32.npy')
    c0_all = np.full(N_full, -1, dtype=np.int32)
    c0_all[:n0] = np.asarray(np.load(t0_dir / 'top15_t0.i32.npy', mmap_mode='r')[:, 0])
    # Track which rows belong to new-origin centroids (vs T0-origin)
    row_is_new_origin = np.zeros(N_full, dtype=bool)
    row_reg_id = np.zeros(N_full, dtype=np.int32)  # 0 = T0-origin, >0 = new-origin region id

    all_m1_pos = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    dom_all = L1_dom[all_m1_pos].astype(np.int32)
    present_mask = np.zeros(N_full, dtype=bool)
    present_mask[:n0] = True

    def assemble_table():
        """Build contiguous (C_all, W_all, rad_all, reg_of_c, reg_offsets) from fixed + active regions."""
        Cs = [C_fixed]; Ws = [W_fixed]; Rads = [rad_fixed]
        regs = [np.zeros(len(C_fixed), dtype=np.int32)]
        offsets = {}
        cur = len(C_fixed)
        for reg in regions:
            k = len(reg['C_nf'])
            if k == 0:
                continue
            offsets[reg['id']] = (cur, cur + k)
            Cs.append(reg['C_nf']); Ws.append(reg['W_nf']); Rads.append(reg['rad'])
            regs.append(np.full(k, reg['id'], dtype=np.int32))
            cur += k
        return np.concatenate(Cs, 0), np.concatenate(Ws, 0), np.concatenate(Rads, 0), np.concatenate(regs, 0), offsets

    def refit_regions(refit_ids: set[int], r_num: int, refit_tag: str, wdir: Path) -> tuple[int, float, float, float]:
        """Refit coarse+fine centroids of every region in refit_ids on all rows it holds so far,
        place with rule 1b, and re-place ONLY those regions' rows. Returns (n_moved, move_share, disp_med, disp_p95)."""
        if not refit_ids:
            return 0, 0.0, 0.0, 0.0
        # Snapshot previous positions of prior new-origin rows
        prior_new_rows = np.flatnonzero(present_mask & row_is_new_origin)
        pos_before = pos_all[prior_new_rows].copy() if len(prior_new_rows) else np.zeros((0, 3), np.float32)

        # Build existing room spheres excluding regions being refitted (so refitted anchors don't push against their own old ghosts)
        # Always include all T0 rooms (0..n_r0-1) plus rooms of non-refitted regions!
        obs_cen = rcen_t0.copy()
        obs_rad = rrad_t0.copy()
        other_pts, other_rads = [obs_cen], [obs_rad]
        for reg in regions:
            if reg['id'] not in refit_ids and len(reg['W_nf']) > 0:
                rc = reg['W_nf'].mean(axis=0, keepdims=True)
                rr = np.array([max(float(np.linalg.norm(reg['W_nf'] - rc, axis=1).mean()) * 1.5, 0.5)])
                other_pts.append(rc); other_rads.append(rr)
        sph_cen = np.concatenate(other_pts, 0)
        sph_rad = np.concatenate(other_rads, 0)

        rows_to_replace = []
        for reg in regions:
            if reg['id'] not in refit_ids:
                continue
            r_rows = np.flatnonzero(present_mask & (row_reg_id == reg['id']))
            if len(r_rows) < min_group_size:
                continue
            rows_to_replace.append(r_rows)
            m1_rows = all_m1_pos[r_rows]
            m1_p = wdir / f'refit_{refit_tag}_reg{reg["id"]}_m1.i32.npy'
            np.save(m1_p, m1_rows)
            k_f = max(4, int(round(len(r_rows) / 64.0)))
            k_c = max(4, min(k_f, max(8 if len(r_rows) > 100_000 else 4, int(round(k_f / 32.0)))))
            spec = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(m1_p)}
            C_nf = run_emeans_subproc(spec, k_f, wdir / f'refit_{refit_tag}_reg{reg["id"]}_nf.npy', seed=20263000 + r_num * 100 + reg['id'], epochs=3, tag=f'b1-{variant}-r{r_num}-g{reg["id"]}-f')
            C_nc = run_emeans_subproc(spec, k_c, wdir / f'refit_{refit_tag}_reg{reg["id"]}_nc.npy', seed=20263500 + r_num * 100 + reg['id'], epochs=3, tag=f'b1-{variant}-r{r_num}-g{reg["id"]}-c')
            g = lease(f'b1-{variant}-r{r_num}-par-{reg["id"]}')
            try:
                par_fc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'b1-par-{reg["id"]}')
            finally:
                g.release()
            W_nc = project_net(net_p, C_nc)
            W_nc, _ = push_outside_spheres(W_nc, sph_cen, sph_rad, margin=1.2)
            W_nf = chain_step(C_nf, C_nc, W_nc, par_fc, rfrac=0.45, K=min(15, len(C_nc)))
            reg['C_nf'] = C_nf
            reg['W_nf'] = W_nf
            reg['last_fit_count'] = int(len(r_rows))
            reg['refit_count'] = reg.get('refit_count', 0) + 1
            # Update obstacle list with newly placed region
            rc = W_nf.mean(axis=0, keepdims=True)
            rr = np.array([max(float(np.linalg.norm(W_nf - rc, axis=1).mean()) * 1.5, 0.5)])
            sph_cen = np.concatenate([sph_cen, rc], 0)
            sph_rad = np.concatenate([sph_rad, rr], 0)

        if not rows_to_replace:
            return 0, 0.0, 0.0, 0.0

        # Refresh radii for all refitted centroids against full assembled table & re-place ONLY rows_to_replace!
        # First assign placeholder radii so assemble_table works
        for reg in regions:
            if reg['id'] in refit_ids:
                reg['rad'] = np.ones(len(reg['C_nf']), dtype=np.float32) * 0.5
        C_all, W_all, _, reg_of_c, offsets = assemble_table()
        rep_rows = np.concatenate(rows_to_replace)
        rep_m1 = all_m1_pos[rep_rows]

        # Collect all refitted centroid indices to update their radii
        refit_c_idx = np.concatenate([np.arange(offsets[rid][0], offsets[rid][1], dtype=np.int32) for rid in refit_ids if rid in offsets])
        g = lease(f'b1-{variant}-r{r_num}-replace')
        try:
            I15_rep, _ = exact_topk_gpu(_indexed_reader(X_mm, rep_m1), len(rep_rows), C_all, k=15, tag=f'b1-rep-r{r_num}')
            ids_nr, sims_nr = exact_topk_gpu(C_all[refit_c_idx], len(refit_c_idx), C_all, k=16, tag=f'b1-rad-r{r_num}')
        finally:
            g.release()

        sm = ids_nr[:, 0] == refit_c_idx
        so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
        new_rads = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
        pos_cursor = 0
        for rid in refit_ids:
            if rid in offsets:
                a, b = offsets[rid]
                for reg in regions:
                    if reg['id'] == rid:
                        reg['rad'] = new_rads[pos_cursor:pos_cursor + (b - a)]
                        pos_cursor += (b - a)

        pos_rep = place_rows_ms10(I15_rep, _indexed_slice_reader(X_mm, rep_m1), W_all, C_all, threads=12)
        pos_all[rep_rows] = pos_rep
        c0_all[rep_rows] = I15_rep[:, 0]
        # Keep row_reg_id consistent with nearest centroid (if a row moved to a different region, update)
        new_regs = reg_of_c[I15_rep[:, 0]]
        row_reg_id[rep_rows] = new_regs
        row_is_new_origin[rep_rows] = new_regs > 0

        # Verify ZERO Round-0 rows moved!
        assert float(np.max(np.abs(pos_all[:n0] - pos_t0_orig))) == 0.0, 'BUG: Round-0 row moved!'

        # Measure how many prior new-origin rows moved & how far
        if len(prior_new_rows) > 0:
            disp = np.linalg.norm(pos_all[prior_new_rows] - pos_before, axis=1)
            moved_m = disp > 1e-6
            n_moved = int(moved_m.sum())
            move_share = float(moved_m.mean())
            d_med = float(np.median(disp[moved_m])) if n_moved > 0 else 0.0
            d_p95 = float(np.percentile(disp[moved_m], 95)) if n_moved > 0 else 0.0
            return n_moved, move_share, d_med, d_p95
        return 0, 0.0, 0.0, 0.0

    wdir = R2_B1 / f'{variant}_work'
    wdir.mkdir(parents=True, exist_ok=True)
    rounds_out = []
    cum_moved_events = 0

    for r in range(1, 9):
        t_r0 = time.monotonic()
        r_t1_idx = np.flatnonzero(t1_round == r).astype(np.int32)
        r_concat_idx = n0 + r_t1_idx
        r_m1_idx = t1_pos[r_t1_idx]
        r_kind = t1_kind[r_t1_idx]
        n_batch = len(r_t1_idx)

        C_cur, W_cur, rad_cur, reg_of_c, offsets = assemble_table()
        # Update c0_all indices? Wait: if regions changed last round, non-refitted region c0_all indices might shift if offsets shifted!
        # Let's prevent index drift cleanly: store per-row (reg_id, local_c_id) OR remap c0_all whenever offsets change!
        # Even simpler: maintain a persistent mapping before/after refit! Let's ensure c0_all stays exact by remapping right below.

        # Step 1: Scan arriving batch against C_cur
        g = lease(f'b1-{variant}-r{r}-scan')
        try:
            I15_cur, S15_cur = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx), n_batch, C_cur, k=15, tag=f'b1-{variant}-r{r}-scan')
        finally:
            g.release()
        cos1_b = S15_cur[:, 0]
        ood_b = compute_ood_ratio(S15_cur, I15_cur, rad_cur)
        raw_nov_loc = np.flatnonzero((cos1_b < cos1_p01) | (ood_b > ratio_thr))

        # Step 2a: Candidate novel centroids + straggler filter (beats_cur + >=30)
        kept_nov_mask = np.zeros(n_batch, dtype=bool)
        new_regions_added = []
        if len(raw_nov_loc) >= min_group_size:
            raw_m1_p = wdir / f'r{r}_raw_nov_m1.i32.npy'
            np.save(raw_m1_p, r_m1_idx[raw_nov_loc])
            k_cand = max(4, int(round(len(raw_nov_loc) / 64.0)))
            spec_n = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(raw_m1_p)}
            C_cand = run_emeans_subproc(spec_n, k_cand, wdir / f'r{r}_c_cand.npy', seed=20261300 + r, epochs=3, tag=f'b1-{variant}-r{r}-nf')
            g = lease(f'b1-{variant}-r{r}-filt')
            try:
                Ic, Sc = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx[raw_nov_loc]), len(raw_nov_loc), C_cand, k=1, tag=f'b1-r{r}-fa')
            finally:
                g.release()
            beats = Sc[:, 0] >= cos1_b[raw_nov_loc]
            cnt_c = np.bincount(Ic[beats, 0], minlength=len(C_cand))
            keep_c = np.flatnonzero(cnt_c >= min_group_size)
            if len(keep_c) > 0:
                C_nf_new = C_cand[keep_c]
                km = np.zeros(len(C_cand), bool); km[keep_c] = True
                kept_loc = raw_nov_loc[beats & km[Ic[:, 0]]]
                kept_nov_mask[kept_loc] = True
                kept_m1_p = wdir / f'r{r}_kept_nov_m1.i32.npy'
                np.save(kept_m1_p, r_m1_idx[kept_loc])

                k_nc = max(4, min(len(C_nf_new), max(8 if len(kept_loc) > 100_000 else 4, int(round(len(C_nf_new) / 32.0)))))
                spec_k = {'mode': 'npy', 'path': str(M1 / 'pca768.f16.npy'), 'indices_path': str(kept_m1_p)}
                C_nc_new = run_emeans_subproc(spec_k, k_nc, wdir / f'r{r}_c_nc.npy', seed=20261320 + r, epochs=3, tag=f'b1-{variant}-r{r}-nc')
                g = lease(f'b1-{variant}-r{r}-par')
                try:
                    par_nf_nc, _ = exact_topk_gpu(C_nf_new, len(C_nf_new), C_nc_new, k=min(15, len(C_nc_new)), tag=f'b1-r{r}-par')
                finally:
                    g.release()
                W_nc_new = project_net(net_p, C_nc_new)
                W_nc_new, _ = push_outside_spheres(W_nc_new, rcen_cur, rrad_cur, margin=1.2)
                W_nf_new = chain_step(C_nf_new, C_nc_new, W_nc_new, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc_new)))

                # Split C_nf_new into connected vector-space regions (or merge into existing region if very close!)
                cc_lab = partition_new_centroids_into_regions(C_nf_new, cos_thr=0.55)
                # Check if any newly formed component is closely adjacent (cos >= 0.65) to an existing region -> attach to that region!
                exist_nov_c = [reg['C_nf'] for reg in regions if len(reg['C_nf']) > 0]
                exist_nov_r = [np.full(len(reg['C_nf']), reg['id'], np.int32) for reg in regions if len(reg['C_nf']) > 0]
                C_exist_nov = np.concatenate(exist_nov_c, 0) if exist_nov_c else np.zeros((0, 768), np.float32)
                R_exist_nov = np.concatenate(exist_nov_r, 0) if exist_nov_r else np.zeros(0, np.int32)

                for cid_cc in np.unique(cc_lab):
                    cm = cc_lab == cid_cc
                    c_sub = C_nf_new[cm]; w_sub = W_nf_new[cm]
                    merged_into = None
                    if len(C_exist_nov) > 0:
                        # Check mean vector similarity to nearest existing new-origin centroid
                        mean_v = c_sub.mean(axis=0); mean_v /= max(float(np.linalg.norm(mean_v)), 1e-12)
                        sims_e = C_exist_nov @ mean_v
                        best_e = int(np.argmax(sims_e))
                        if float(sims_e[best_e]) >= 0.60:
                            merged_into = int(R_exist_nov[best_e])
                    if merged_into is not None and variant != 'baseline':
                        for reg in regions:
                            if reg['id'] == merged_into:
                                reg['C_nf'] = np.concatenate([reg['C_nf'], c_sub], 0)
                                reg['W_nf'] = np.concatenate([reg['W_nf'], w_sub], 0)
                                reg['rad'] = np.concatenate([reg['rad'], np.ones(len(c_sub), np.float32) * 0.5])
                                break
                    else:
                        reg_obj = {
                            'id': next_reg_id, 'C_nf': c_sub, 'W_nf': w_sub,
                            'rad': np.ones(len(c_sub), np.float32) * 0.5,
                            'last_fit_count': 0, 'birth_round': r, 'refit_count': 0,
                        }
                        regions.append(reg_obj)
                        new_regions_added.append(next_reg_id)
                        next_reg_id += 1

        # Step 2b: Overloaded cells -> split into 2..4 children
        # For baseline: split BOTH overloaded T0 cells AND overloaded new-origin cells (exact Round 1 S6 behavior).
        # For every/grown: split overloaded T0 cells only (growing new-origin regions get refitted instead of fragmented by splits!).
        # For final: split like baseline during rounds 1..8, then refit all new-origin regions once after round 8!
        non_nov_c0 = I15_cur[~kept_nov_mask, 0]
        add_c = np.bincount(non_nov_c0, minlength=len(C_cur))
        # Current mass of every centroid in C_cur
        pres_idx_before = np.flatnonzero(present_mask)
        cur_c_mass = np.bincount(c0_all[pres_idx_before], minlength=len(C_cur)).astype(np.int64)
        mass_after_c = cur_c_mass + add_c
        over_mask = (add_c > 0) & (mass_after_c > overload_factor * med_c18_t0) & (add_c >= 0.25 * np.maximum(cur_c_mass, 1))
        if variant in ('every', 'grown'):
            over_mask[len(C_fixed):] = False  # new-origin cells handled by region refit!
        over_cells = np.flatnonzero(over_mask)

        old_fixed_len = len(C_fixed)
        if len(over_cells) > 0:
            is_oc = np.zeros(len(C_cur), bool); is_oc[over_cells] = True
            pres_oc = np.flatnonzero(present_mask & is_oc[c0_all])
            arr_oc_loc = np.flatnonzero((~kept_nov_mask) & is_oc[I15_cur[:, 0]])
            all_oc_m1 = np.concatenate([all_m1_pos[pres_oc], r_m1_idx[arr_oc_loc]])
            all_oc_cell = np.concatenate([c0_all[pres_oc], I15_cur[arr_oc_loc, 0]])
            u_m1, inv_m1 = np.unique(all_oc_m1, return_inverse=True)
            X_oc = np.asarray(X_mm[u_m1], np.float32)
            o_c = np.argsort(all_oc_cell, kind='stable')
            cs_s = all_oc_cell[o_c]; inv_s = inv_m1[o_c]
            uc, sc = np.unique(cs_s, return_index=True)
            ec = np.r_[sc[1:], len(cs_s)]
            rng_sp = np.random.default_rng(20261340 + r)
            sp_t0_v, sp_t0_p = [], []
            sp_nov_by_reg = {}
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
                cid_i = int(c_id)
                if cid_i < old_fixed_len:
                    for v_i in K_i: sp_t0_v.append(v_i); sp_t0_p.append(cid_i)
                else:
                    rg = int(reg_of_c[cid_i])
                    sp_nov_by_reg.setdefault(rg, []).extend([(v_i, cid_i) for v_i in K_i])

            if sp_t0_v:
                C_sp0 = np.asarray(sp_t0_v, np.float32)
                par_p0 = np.asarray(sp_t0_p, np.int32)
                g = lease(f'b1-{variant}-r{r}-sp0')
                try:
                    par_sp0, _ = exact_topk_gpu(C_sp0, len(C_sp0), C_cur, k=15, tag=f'b1-r{r}-sp0')
                finally:
                    g.release()
                for i, pid in enumerate(par_p0):
                    if par_sp0[i, 0] != pid:
                        par_sp0[i] = [pid] + [x for x in par_sp0[i] if x != pid][:14]
                W_sp0 = chain_step(C_sp0, C_cur, W_cur, par_sp0, rfrac=0.45, K=15)
                C_fixed = np.concatenate([C_fixed, C_sp0], 0)
                W_fixed = np.concatenate([W_fixed, W_sp0], 0)
                rad_fixed = np.concatenate([rad_fixed, np.ones(len(C_sp0), np.float32) * 0.5])
                nr_fixed = np.concatenate([nr_fixed, nr_fixed[par_p0]])
                # Shift existing c0_all for new-origin rows by +len(C_sp0) because C_fixed grew!
                m_shift = present_mask & (c0_all >= old_fixed_len)
                c0_all[m_shift] += len(C_sp0)

            if sp_nov_by_reg:
                all_v = np.asarray([x[0] for lst in sp_nov_by_reg.values() for x in lst], np.float32)
                all_p = np.asarray([x[1] for lst in sp_nov_by_reg.values() for x in lst], np.int32)
                g = lease(f'b1-{variant}-r{r}-spn')
                try:
                    par_spn, _ = exact_topk_gpu(all_v, len(all_v), C_cur, k=15, tag=f'b1-r{r}-spn')
                finally:
                    g.release()
                for i, pid in enumerate(all_p):
                    if par_spn[i, 0] != pid:
                        par_spn[i] = [pid] + [x for x in par_spn[i] if x != pid][:14]
                W_spn = chain_step(all_v, C_cur, W_cur, par_spn, rfrac=0.45, K=15)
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

        # Re-assemble table and refresh radii for newly added centroids, then search arriving batch against full table!
        C_next, W_next, _, reg_of_next, offsets_next = assemble_table()
        # Note: if regions appended centroids in place, existing c0_all for OTHER regions could have shifted; remap cleanly if needed!
        # Wait: simpler and 100% bug-free: we only need exact c0_all for present rows in T0 (never shifted!) and for new-origin rows
        # we know their region via row_reg_id, and we only need c0_all for baseline's room assignment. Let's remap c0_all whenever offsets shift!
        if len(regions) > 0 and variant in ('baseline', 'final'):
            # Track old offsets -> new offsets for every region
            c0_new = c0_all.copy()
            for reg in regions:
                rid_g = reg['id']
                if rid_g in offsets and rid_g in offsets_next:
                    oa, ob = offsets[rid_g]
                    na, _ = offsets_next[rid_g]
                    # Account for any C_fixed shift already applied above
                    oa_adj = oa + (len(C_fixed) - old_fixed_len)
                    ob_adj = ob + (len(C_fixed) - old_fixed_len)
                    if na != oa_adj:
                        ms = present_mask & (c0_all >= oa_adj) & (c0_all < ob_adj)
                        c0_new[ms] = c0_all[ms] - oa_adj + na
            c0_all = c0_new

        g = lease(f'b1-{variant}-r{r}-app')
        try:
            I15_app, _ = exact_topk_gpu(_indexed_reader(X_mm, r_m1_idx), n_batch, C_next, k=15, tag=f'b1-{variant}-r{r}-app')
            # Recompute radii for all centroids >= K18_0 (fast: only ~1K-25K centroids!)
            if len(C_next) > K18_0:
                ids_nr, sims_nr = exact_topk_gpu(C_next[K18_0:], len(C_next) - K18_0, C_next, k=16, tag=f'b1-r{r}-rad')
        finally:
            g.release()
        if len(C_next) > K18_0:
            idx_a = np.arange(K18_0, len(C_next), dtype=np.int32)
            sm = ids_nr[:, 0] == idx_a
            so = np.where(sm[:, None], sims_nr[:, 1:16], sims_nr[:, :15])
            all_new_rad = np.sqrt(np.maximum(2.0 - 2.0 * so.astype(np.float64), 0.0)).mean(axis=1).astype(np.float32)
            if len(C_fixed) > K18_0:
                rad_fixed[K18_0:] = all_new_rad[:len(C_fixed) - K18_0]
            for reg in regions:
                if reg['id'] in offsets_next:
                    a, b = offsets_next[reg['id']]
                    reg['rad'] = all_new_rad[a - K18_0:b - K18_0]

        # Place arriving batch (1-pin: Round-0 rows NEVER move)
        pos_batch = place_rows_ms10(I15_app, _indexed_slice_reader(X_mm, r_m1_idx), W_next, C_next, threads=12)
        pos_all[r_concat_idx] = pos_batch
        c0_batch = I15_app[:, 0]
        c0_all[r_concat_idx] = c0_batch
        present_mask[r_concat_idx] = True
        b_regs = reg_of_next[c0_batch]
        row_reg_id[r_concat_idx] = b_regs
        row_is_new_origin[r_concat_idx] = b_regs > 0

        # Update last_fit_count for brand-new regions born this round
        for reg in regions:
            if reg['id'] in new_regions_added and reg['last_fit_count'] == 0:
                reg['last_fit_count'] = int((present_mask & (row_reg_id == reg['id'])).sum())

        # ---- B1 Refit trigger check! ----
        refit_ids = set()
        if variant == 'every':
            # Any pre-existing new-origin region that received rows in round r
            received_regs = set(int(x) for x in np.unique(b_regs[b_regs > 0]))
            for reg in regions:
                if reg['id'] in received_regs and reg['id'] not in new_regions_added:
                    if int((b_regs == reg['id']).sum()) >= min_group_size:
                        refit_ids.add(reg['id'])
        elif variant == 'grown':
            # Any pre-existing new-origin region whose total row count reached >= 1.5x its count at last fit
            for reg in regions:
                if reg['id'] in new_regions_added:
                    continue
                cur_cnt = int((present_mask & (row_reg_id == reg['id'])).sum())
                if reg['last_fit_count'] > 0 and cur_cnt >= 1.5 * reg['last_fit_count']:
                    refit_ids.add(reg['id'])
        elif variant == 'final' and r == 8:
            # Refit EVERY new-origin region once after round 8!
            refit_ids = {reg['id'] for reg in regions if len(reg['C_nf']) > 0}

        n_moved, move_share, move_d_med, move_d_p95 = 0, 0.0, 0.0, 0.0
        if refit_ids:
            # Save old offsets so non-refitted regions' c0_all stay exact after refit!
            old_c0_reg_local = {}
            for reg in regions:
                if reg['id'] not in refit_ids and reg['id'] in offsets_next:
                    oa, ob = offsets_next[reg['id']]
                    m_r = present_mask & (row_reg_id == reg['id'])
                    old_c0_reg_local[reg['id']] = (m_r, c0_all[m_r] - oa)
            n_moved, move_share, move_d_med, move_d_p95 = refit_regions(refit_ids, r, f'r{r}', wdir)
            cum_moved_events += n_moved
            # Remap non-refitted regions' c0_all to new offsets
            C_next, W_next, _, reg_of_next, offsets_next = assemble_table()
            for rg, (m_r, loc_c) in old_c0_reg_local.items():
                if rg in offsets_next:
                    na, _ = offsets_next[rg]
                    c0_all[m_r] = na + loc_c

        # Re-assemble final table for round r and cut rooms
        C_fin, W_fin, _, reg_of_fin, offsets_fin = assemble_table()
        pres_idx = np.flatnonzero(present_mask)
        c_mass_fin = np.bincount(c0_all[pres_idx], minlength=len(C_fin)).astype(np.int64)

        # Rooms: keep untouched T0 rooms, split overloaded T0 rooms, cut balanced rooms on new-origin regions
        node_room = np.full(len(C_fin), -1, dtype=np.int32)
        node_room[:len(C_fixed)] = nr_fixed
        rmass_t0_check = np.bincount(nr_fixed, weights=c_mass_fin[:len(C_fixed)], minlength=n_r0)
        over_t0_r = np.flatnonzero((rmass_t0_check > rmass_t0 + 0.15 * np.maximum(rmass_t0, 1.0)) & (rmass_t0_check > overload_factor * med_room_t0))
        next_rid = n_r0
        split_t0_set = set()
        t0_split_children = 0
        for rid in over_t0_r:
            rid = int(rid)
            mem = np.flatnonzero(node_room[:len(C_fixed)] == rid)
            parts = min(len(mem), max(2, int(round(rmass_t0_check[rid] / max(med_room_t0, 1.0)))))
            if parts >= 2:
                sl, _ = cut_rooms_kmeans(W_fin[mem], np.maximum(c_mass_fin[mem], 1), parts, seed=r)
                split_t0_set.add(rid)
                for pi in range(1, int(sl.max()) + 1):
                    node_room[mem[sl == pi]] = next_rid
                    next_rid += 1
                    t0_split_children += 1

        new_room_start = next_rid
        nov_nodes = np.arange(len(C_fixed), len(C_fin))
        k_new_rooms = 0
        if len(nov_nodes) > 0:
            nov_mass = int(c_mass_fin[nov_nodes].sum())
            k_nr = max(1, int(round(nov_mass / TARGET_ROOM_SIZE)))
            nl, _ = cut_rooms_kmeans(W_fin[nov_nodes], np.maximum(c_mass_fin[nov_nodes], 1), k_nr, seed=r)
            k_new_rooms = int(nl.max()) + 1
            node_room[nov_nodes] = new_room_start + nl
            next_rid += k_new_rooms

        n_rooms_r = next_rid
        rmass_r, rcen_r, rrad_r = room_stats(W_fin, c_mass_fin, node_room, n_rooms_r)
        untouched_t0 = np.array([i for i in range(n_r0) if i not in split_t0_set], dtype=np.int32)
        init_sp = rcen_r.copy()
        init_sp[:min(len(rspaced_cur), n_r0)] = rspaced_cur[:min(len(rspaced_cur), n_r0)]
        fm = np.zeros(n_rooms_r, dtype=bool); fm[untouched_t0] = True
        rspaced_r = space_rooms(init_sp, rrad_r, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)
        rcen_cur, rrad_cur, rspaced_cur = rcen_r, rrad_r, rspaced_r

        row_room_all[pres_idx] = node_room[c0_all[pres_idx]].astype(np.int32)

        # Score round r
        q_act_m = q_arr_round <= r
        q_act_concat = q_concat_pos[q_act_m]
        q_act_coarse = q_coarse[q_act_m]
        pos_pres = pos_all[pres_idx]
        dom_pres = dom_all[pres_idx]
        inv_pres = np.full(N_full, -1, dtype=np.int32)
        inv_pres[pres_idx] = np.arange(len(pres_idx), dtype=np.int32)
        q_act_loc = inv_pres[q_act_concat]

        if r == 8:
            sc_r = score_map_gpu(pos_all, q_concat_pos, tt_full, tag=f'b1-{variant}-r8')
            by_c = summarize_scores_by_group(sc_r, q_coarse, COARSE_GROUPS, labels=dom_all, q_pos=q_concat_pos)
            by_f = summarize_scores_by_group(sc_r, q_group, GROUP_NAMES, labels=dom_all, q_pos=q_concat_pos)
        else:
            tt_r = np.load(tdir / f'truth_r{r}.i32.npy')
            sc_r = score_map_gpu(pos_pres, q_act_loc, tt_r, tag=f'b1-{variant}-r{r}')
            by_c = summarize_scores_by_group(sc_r, q_act_coarse, COARSE_GROUPS, labels=dom_pres, q_pos=q_act_loc)
            by_f = None

        stab = stability_metrics(pos_t0_orig, pos_all[:n0], rspaced_t0, rrad_t0, rspaced_r, untouched_t0)
        assert stab['t0_unmoved_share'] == 1.0, f'Round-0 row moved in {variant} r={r}!'
        U_pres, _ = compute_lab_frame(pos_pres)
        vp = voxel_purity_512(U_pres, row_room_all[pres_idx])

        arr_nov_concat = n0 + np.flatnonzero((t1_round <= r) & (t1_kind == 2))
        nov_in_new = float((row_room_all[arr_nov_concat] >= new_room_start).mean()) if len(arr_nov_concat) else 0.0
        wall_r = time.monotonic() - t_r0

        rec = {
            'round': r, 'rows_total': int(len(pres_idx)), 'centroids_total': int(len(C_fin)),
            'new_origin_centroids': int(len(nov_nodes)), 'n_regions': int(len(regions)),
            'refit_regions_count': int(len(refit_ids)),
            'rooms_total': int(n_rooms_r), 'rooms_unchanged_t0': int(len(untouched_t0)),
            'rooms_t0_split_total': int(len(split_t0_set) + t0_split_children), 'rooms_new_origin': int(k_new_rooms),
            'new_origin_rows_moved': int(n_moved), 'new_origin_move_share': round(move_share, 4),
            'new_origin_move_disp_med': round(move_d_med, 4), 'new_origin_move_disp_p95': round(move_d_p95, 4),
            'scores': by_c, 'scores_fine': by_f, 'stability_vs_r0': stab,
            'containment': {'novel_in_new_origin_rooms': round(nov_in_new, 4), 'voxel_purity_512': round(vp, 4)},
            'wall_s': round(wall_r, 1),
        }
        rounds_out.append(rec)
        n_s = by_c['new_novel']
        log(f'B1 [{variant}] R{r}: nov={n_s["wide15"]}/{n_s["wide100"]}/{n_s["wide400"]}/{n_s["wide2000"]} B15={n_s["B15"]} '
            f'refit={len(refit_ids)} moved={n_moved:,} ({100*move_share:.1f}%, dMed={move_d_med:.2f}) '
            f'rooms={n_rooms_r} (new={k_new_rooms}) d95={stab["room_disp_p95_radii"]} ({wall_r:.0f}s)')

    doc = {
        'variant': variant,
        'total_wall_s': round(time.monotonic() - t_v0, 1),
        'cum_new_origin_row_moves': int(cum_moved_events),
        'rounds': rounds_out,
    }
    out_p.write_text(json.dumps(doc, indent=1))
    log_ledger('cpu', f'r2-b1-{variant}', doc['total_wall_s'], r8_w100=rounds_out[-1]['scores']['new_novel']['wide100'], r8_w400=rounds_out[-1]['scores']['new_novel']['wide400'])
    return doc


def main():
    R2_B1.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=4.0, tag='r2_b1')
    t0 = time.monotonic()

    t1_round = np.load(GROWTH_R1 / 't1_round.u8.npy')
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    n0 = len(t0_pos)
    all_m1_pos = np.concatenate([t0_pos, t1_pos]).astype(np.int32)
    X_mm, _ = _load_m1_vecs_reader()
    qz = np.load(T1 / 'queries.npz')
    q_concat_pos = np.load(T1 / 'q_concat_pos.i32.npy')
    q_vecs_all = np.asarray(X_mm[qz['q_m1_pos']], np.float32)
    q_arr_round = np.where(q_concat_pos < n0, 0, t1_round[np.maximum(q_concat_pos - n0, 0)]).astype(np.uint8)

    tdir = ensure_round_truths(X_mm, all_m1_pos, t1_round, n0, q_concat_pos, q_vecs_all, q_arr_round)
    all_res = {}
    for var in ('baseline', 'every', 'grown', 'final'):
        all_res[var] = run_b1_variant(var, tdir)

    (R2_B1 / 'b1_summary.json').write_text(json.dumps({'wall_s': round(time.monotonic() - t0, 1), 'variants': {k: {
        'total_wall_s': v['total_wall_s'],
        'cum_new_origin_row_moves': v['cum_new_origin_row_moves'],
        'r8': v['rounds'][-1],
    } for k, v in all_res.items()}}, indent=1))
    log(f'B1 ALL VARIANTS COMPLETE in {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
