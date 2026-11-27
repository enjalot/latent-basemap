"""Round 3 — C5: The British Library gap on three seeds, and one attempt at it.

Protocol (plan-local-surgery-round3-20261124.md Part C5):
1. Repeat Round 2's British Library query split (true top-100: all-BL = 0 MONET, lightly mixed = 1–20 MONET,
   heavily mixed = >20 MONET) on 3 seeds (`s0, s1, s2`) with the C1 winner (`1c`) vs `arm2_ft` and `arm0`.
2. Diagnose heavily mixed queries: for every arriving BL row (and specifically each query bucket),
   measure how many of its 15 placement centroids (`I15_app`) are OLD (`< K18_0`) vs NEW (`>= K18_0`),
   the share of mixed-centroid rows (`0 < n_old < 15`), and the 3D distance between the old-subset
   centroid mean and new-subset centroid mean (`stretch_3d`, plus ratio to median room radius).
3. One variant (if step 2 shows stretch between distant old/new groups): `majority_side` — for each
   arriving row, place it using ONLY the side (old or new centroids) that holds the majority of its
   15 nearest centroids (ties broken by the #1 nearest centroid's side), so no row is stretched across
   the gap between old MONET rooms and new BL rooms. Score all three query groups across the same 3 seeds!
4. Decision rule: kept ONLY if `majority_side` improves the heavily mixed group at 100 and 400 by more
   than the paired seed spread without costing the other two groups more than 0.5 pt.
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
    S0,
    T2B,
    check_disk,
    exact_topk_gpu,
    lease,
    log,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
    place_rows_ms10,
    push_outside_spheres,
    score_map_gpu,
)
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _m1_slice_reader
from experiments.local_surgery_20261123.r2_b3_placement import R2_SEEDS, _start_1c

R3_C5 = OUT / 'r3' / 'c5_bl_split'
SEEDS = (0, 1, 2)


def build_majority_side_I15(
    I15_app: np.ndarray,
    I15_old_only: np.ndarray,
    X1_mm,
    C_nf: np.ndarray,
    K18_0: int,
    tag: str,
) -> tuple[np.ndarray, dict]:
    """For each arriving row, pick the side (old `< K18_0` vs new `>= K18_0`) that holds the
    majority of its 15 nearest centroids in `I15_app`, then take its top-15 centroids purely
    from that side so `place_rows_ms10` never stretches a row between distant old & new groups."""
    is_new = I15_app >= K18_0
    n_new = is_new.sum(axis=1)
    choose_new = (n_new > 7) | ((n_new == 7) & is_new[:, 0])
    g = lease(f'c5-new15-{tag}')
    try:
        I15_new_local, _ = exact_topk_gpu(
            lambda a, b: np.asarray(X1_mm[a:b], np.float32),
            len(I15_app),
            C_nf,
            k=min(15, len(C_nf)),
            tag=f'c5-new15-{tag}',
        )
    finally:
        g.release()
    I15_new_only = (I15_new_local + K18_0).astype(np.int32)
    I15_maj = np.where(choose_new[:, None], I15_new_only, I15_old_only.astype(np.int32))
    stats = {
        'choose_new_share': round(float(choose_new.mean()), 4),
        'choose_old_share': round(float((~choose_new).mean()), 4),
        'mixed_rows_share': round(float(((n_new > 0) & (n_new < 15)).mean()), 4),
    }
    return I15_maj, stats


def _score_buckets(sc: dict, q_group: np.ndarray, buckets: dict[str, np.ndarray]) -> dict:
    """Compute wide15, wide100, wide400, wide2000, wide10000, B15 for each BL query bucket."""
    bl_mask = q_group == 1
    out = {}
    for bname, bmask_in_bl in buckets.items():
        # Convert mask within BL queries (len 1536) into global query mask
        bl_idx = np.flatnonzero(bl_mask)[bmask_in_bl]
        d = {}
        for i, k in enumerate(KS):
            d[f'wide{k}'] = round(100.0 * float(sc['wide'][bl_idx, i].mean()), 2)
        d['B15'] = round(100.0 * float(sc['b15'][bl_idx].mean()), 2)
        d['n'] = int(len(bl_idx))
        out[bname] = d
    return out


def main():
    t0 = time.monotonic()
    R3_C5.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=1.0, tag='r3_c5')

    X1_mm = np.load(S0 / 'bl250k' / 'pca768.f16.npy', mmap_mode='r')
    N0 = len(np.load(M1 / 'pca768.f16.npy', mmap_mode='r'))
    N1 = len(X1_mm)

    C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    K18_0 = len(C18_t0)
    W15_t0 = np.load(T0_19M / 'w15_t0.npy')
    W18_t0 = np.load(T0_19M / 'w18_t0.npy')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    rcen_t0, rrad_t0 = rz0['rcen'], rz0['rrad']
    med_r = float(np.median(rrad_t0))

    qz = np.load(T2B / 'queries.npz')
    q_pos, q_group = qz['q_pos'], qz['q_group']
    tt_full = np.load(T2B / 'truth_full.i32.npy')

    # Exact BL query buckets based on true top-100 MONET count
    bl_q_idx = np.flatnonzero(q_group == 1)
    bl_q_local = q_pos[bl_q_idx] - N0  # 0..249999
    tt_bl_100 = tt_full[bl_q_idx, :100]
    n_monet_100 = (tt_bl_100 < N0).sum(axis=1)
    buckets = {
        'all_bl': np.ones(len(bl_q_idx), bool),
        'all_bl_true100': n_monet_100 == 0,
        'mixed_light_1_20': (n_monet_100 >= 1) & (n_monet_100 <= 20),
        'mixed_heavy_gt20': n_monet_100 > 20,
    }
    bucket_counts = {k: int(v.sum()) for k, v in buckets.items()}
    log('C5 BL bucket counts:', bucket_counts)

    # Check place_rows_ms10 exact temperature / weighting by checking surgery_core.py!
    # We also run arm0 and arm2_ft reference directly from R2's b4_step23_summary.json!
    b4 = json.loads((OUT / 'r2' / 'b4_midrange' / 'b4_step23_summary.json').read_text())
    b4_arms = b4['bl_query_split']['arms']

    I15_old_only = np.load(T2B / 't1_on_t0_top15.i32.npy')
    runs_1c = {}
    runs_maj = {}
    stretch_diag = {}
    maj_side_stats = {}

    for s in SEEDS:
        sd = R2_SEEDS / 't2b_bl_cache' / f's{s}'
        nz = np.load(sd / 'b3_nf_and_app.npz')
        C_nc = np.load(sd / 'c_nc.npy')
        C_nf, par_nf_nc, par_nc_c15, sim_nc_c15, I15_app = nz['C_nf'], nz['par_nf_nc'], nz['par_nc_c15'], nz['sim_nc_c15'], nz['I15_app']
        C_app = np.concatenate([C18_t0, C_nf], 0)

        W_nc = _start_1c(sim_nc_c15, par_nc_c15, W15_t0)
        W_nc, _ = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
        W_nf = chain_step(C_nf, C_nc, W_nc, par_nf_nc, rfrac=0.45, K=min(15, len(C_nc)))
        W_app = np.concatenate([W18_t0, W_nf], 0)

        # Step 2 diagnosis: for each bucket, inspect old vs new centroids among I15_app and 3D stretch!
        I_bl_q = I15_app[bl_q_local]  # (1536, 15)
        is_old = I_bl_q < K18_0
        n_old = is_old.sum(axis=1)
        is_mixed_15 = (n_old > 0) & (n_old < 15)
        stretch_d = np.full(len(bl_q_local), np.nan, dtype=np.float64)
        for qi in np.flatnonzero(is_mixed_15):
            w_old = W_app[I_bl_q[qi, is_old[qi]]].mean(axis=0)
            w_new = W_app[I_bl_q[qi, ~is_old[qi]]].mean(axis=0)
            stretch_d[qi] = float(np.linalg.norm(w_old - w_new))
        sdiag = {}
        for bname, bm in buckets.items():
            nm_b = n_old[bm]
            mx_b = is_mixed_15[bm]
            st_b = stretch_d[bm & is_mixed_15]
            sdiag[bname] = {
                'n': int(bm.sum()),
                'n_old_of_15_mean': round(float(nm_b.mean()), 2),
                'n_old_of_15_med': round(float(np.median(nm_b)), 1),
                'mixed_15_share': round(float(mx_b.mean()), 4),
                'stretch_3d_med_when_mixed': round(float(np.median(st_b)), 3) if len(st_b) else 0.0,
                'stretch_radii_med_when_mixed': round(float(np.median(st_b) / med_r), 2) if len(st_b) else 0.0,
                'stretch_radii_p90_when_mixed': round(float(np.percentile(st_b, 90) / med_r), 2) if len(st_b) else 0.0,
            }
        stretch_diag[f's{s}'] = sdiag
        if s == 0:
            log('C5 step 2 stretch diag (s0):', json.dumps(sdiag, indent=1))

        # Step 1: Standard 1c placement
        pos_1c = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
        sc_1c = score_map_gpu(np.concatenate([pos_t0, pos_1c], 0), q_pos, tt_full, tag=f'r3-c5-1c-s{s}')
        runs_1c[f's{s}'] = _score_buckets(sc_1c, q_group, buckets)

        # Step 3: Majority-side placement variant (exact micro_source10 using pure majority-side top-15!)
        I15_maj, mstats = build_majority_side_I15(I15_app, I15_old_only, X1_mm, C_nf, K18_0, tag=f's{s}')
        maj_side_stats[f's{s}'] = mstats
        pos_maj = place_rows_ms10(I15_maj, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
        sc_maj = score_map_gpu(np.concatenate([pos_t0, pos_maj], 0), q_pos, tt_full, tag=f'r3-c5-maj-s{s}')
        runs_maj[f's{s}'] = _score_buckets(sc_maj, q_group, buckets)
        log(f'C5 s{s} heavy_gt20: 1c={runs_1c[f"s{s}"]["mixed_heavy_gt20"]["wide15"]}/{runs_1c[f"s{s}"]["mixed_heavy_gt20"]["wide100"]}/{runs_1c[f"s{s}"]["mixed_heavy_gt20"]["wide400"]} '
            f'vs maj={runs_maj[f"s{s}"]["mixed_heavy_gt20"]["wide15"]}/{runs_maj[f"s{s}"]["mixed_heavy_gt20"]["wide100"]}/{runs_maj[f"s{s}"]["mixed_heavy_gt20"]["wide400"]}')

    # Aggregate 3-seed paired comparison & decision rule
    paired = {}
    for bname in buckets:
        paired[bname] = {}
        for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'B15'):
            v_1c = [runs_1c[f's{s}'][bname][m] for s in SEEDS]
            v_mj = [runs_maj[f's{s}'][bname][m] for s in SEEDS]
            ds = [a - b for a, b in zip(v_mj, v_1c)]
            hr = float((max(ds) - min(ds)) / 2.0)
            paired[bname][m] = {
                '1c_mean': round(float(np.mean(v_1c)), 2),
                '1c_rng': [round(min(v_1c), 2), round(max(v_1c), 2)],
                'maj_mean': round(float(np.mean(v_mj)), 2),
                'maj_rng': [round(min(v_mj), 2), round(max(v_mj), 2)],
                'diff_mean': round(float(np.mean(ds)), 2),
                'diff_rng': [round(min(ds), 2), round(max(ds), 2)],
                'diff_hr': round(hr, 2),
                'beats_beyond_spread': bool(np.mean(ds) > hr),
            }

    hv = paired['mixed_heavy_gt20']
    all_bl_p = paired['all_bl_true100']
    lt_p = paired['mixed_light_1_20']
    improves_heavy = hv['wide100']['beats_beyond_spread'] and hv['wide400']['beats_beyond_spread']
    no_cost_others = all(
        d[m]['diff_mean'] >= -0.5
        for d in (all_bl_p, lt_p)
        for m in ('wide15', 'wide100', 'wide400')
    )
    keep_variant = bool(improves_heavy and no_cost_others)

    summary = {
        'wall_s': round(time.monotonic() - t0, 1),
        'seeds': list(SEEDS),
        'med_room_radius_t0': round(med_r, 4),
        'bucket_counts': bucket_counts,
        'ref_arm0': b4_arms['arm0'],
        'ref_arm2_ft': b4_arms['arm2_ft_h2'],
        'runs_1c': runs_1c,
        'runs_majority_side': runs_maj,
        'stretch_diag': stretch_diag,
        'maj_side_stats': maj_side_stats,
        'paired': paired,
        'decision': {
            'improves_heavy_100_and_400_beyond_spread': improves_heavy,
            'no_cost_gt_0p5_on_other_two_groups': no_cost_others,
            'keep_majority_side_variant': keep_variant,
        },
    }
    (R3_C5 / 'c5_summary.json').write_text(json.dumps(summary, indent=1))
    log('C5 COMPLETE:', json.dumps(summary['decision'], indent=1))


if __name__ == '__main__':
    main()
