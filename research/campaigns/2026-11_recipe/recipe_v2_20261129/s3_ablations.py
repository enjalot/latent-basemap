"""Stage S3.2 Controlled Dev Ablations (strictly Dev datasets; zero Confirmation data).

Runs and caches:
  1. S3-A (G-PLACE): Clumping ablation A0 ('none') vs A1 ('radial_power') vs A2 ('voronoi_power')
     on MONET 19.33M (2D & 3D) and MiniLM 84.7M Dev (2D & 3D, 2,890 outside queries).
  2. S3-B1 (G-SURG-B1): 60-step anchored SMACOF relaxation on Tier 1 MONET (1-shot & 8-wave)
     and bl250k Dev + hubness-aware outskirt diagnostics on Dev (t1, bl250k, rxrx1, rxrx3).
  3. S3-B2 (G-SURG-B2): Chained nested-4m (c99-18-15) vs flat c18 & c20 on MONET 19.33M.
  4. S3-C (Text Margin + 3-Seed Dev Verification): OpenAlex 4M Dev withheld-field split
     comparing raw 0.033 vs cone-normalized relative residual gain, plus 3-seed Dev check
     (seeds 0, 1, 2) on Tier 1 MONET and OpenAlex 4M Dev.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))

from basemap.recipe.centroids import spherical_kmeans_minibatch
from basemap.recipe.config import FROZEN_UPDATE_SETTINGS
from basemap.recipe.diagnostics import spatial_clumping_panel
from basemap.recipe.place import chain_step
from basemap.recipe.rooms import cut_rooms_kmeans, room_stats
from basemap.recipe.score import compute_truth, score_map, summarize
from basemap.recipe.topk import centroid_radii, exact_topk
from basemap.recipe.update import (
    apply_arrival,
    compute_c15_hub_stats,
    compute_fit_all_candidates_stats,
    update_rooms,
)
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    RULER_ROOT,
    GpuLease,
    build_chain_gpu,
    place_all_gpu,
    write_json_provenance,
)

LS_ROOT = Path('/data2/latent-basemap-research/local-surgery-20261123')
M1_DIR = RULER_ROOT / 'm/hunt-monet'
UMAP06_PY = OUT_ROOT / 'env/umap06/bin/python'
WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py'
S3_OUT = OUT_ROOT / 's3'


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _run_dreams_top(v_path: Path, out_npy: Path, dim: int, seed: int = 0) -> np.ndarray:
    if out_npy.exists():
        return np.load(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(UMAP06_PY), str(WORKER), 'dreams-opentsne',
        '--vectors', str(v_path), '--out', str(out_npy),
        '--dim', str(dim), '--perplexity', '30.0', '--lam', '0.03',
        '--seed', str(seed), '--threads', '16',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy)


# ------------------------------------------------------------------ S3-A: Clumping (G-PLACE)
def run_s3a_clumping(lease: GpuLease) -> dict[str, Any]:
    out_p = S3_OUT / 's3a_clumping.json'
    if out_p.exists():
        log('[S3-A] loaded cached s3a_clumping.json')
        return json.loads(out_p.read_text())

    log('=== S3-A: Micro-Bead Clumping Ablation (A0/A1/A2 on MONET 19.33M & MiniLM 84.7M Dev, 2D & 3D) ===')
    res: dict[str, Any] = {'spaces': {}}

    # 1. MONET 19.33M Dev
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    n_m1 = len(X_m1)
    C15 = _unit(np.load(M1_DIR / 'levels/15/centroids.npy'))
    C18 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    par18 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')
    truth_m1 = np.load(LS_ROOT / 't0_monet19m/truth_t0.i32.npy')

    top15_m1_p = S3_OUT / 'cache/monet19_top15_c18.i32.npy'
    top15_m1_p.parent.mkdir(parents=True, exist_ok=True)
    if top15_m1_p.exists():
        top15_m1 = np.load(top15_m1_p, mmap_mode='r')
    else:
        log('  [monet19m] computing exact top15 against C18...')
        t0 = time.monotonic()
        top15_arr, _ = exact_topk(lambda a, b: _unit(X_m1[a:b]), n_m1, C18, k=15, tag='s3a-m1-top15', device='cuda')
        np.save(top15_m1_p, top15_arr)
        top15_m1 = np.load(top15_m1_p, mmap_mode='r')
        log(f'  [monet19m] top15 done in {time.monotonic() - t0:.1f}s')
        lease.heartbeat()

    rng_s = np.random.default_rng(20261129)
    samp_m1 = np.sort(rng_s.choice(n_m1, 5_000_000, replace=False))
    gap_m1 = np.sort(rng_s.choice(n_m1, 15_000, replace=False))
    X_gap_m1 = _unit(X_m1[gap_m1])
    c0_m1_samp = np.asarray(top15_m1[samp_m1, 0])

    m1_res = {}
    for dim in (3, 2):
        W15 = _run_dreams_top(M1_DIR / 'levels/15/centroids.npy', S3_OUT / f'cache/monet19_dreams_{dim}d.npy', dim=dim, seed=0)
        for arm_id, mode in (('A0', 'none'), ('A1', 'radial_power'), ('A2', 'voronoi_power')):
            W_lv = build_chain_gpu([C15, C18], W15, parent_ids=[par18], rfrac=0.45, K=15, device='cuda', clump_mode=mode)
            W18 = W_lv[-1]
            layer = place_all_gpu(top15_m1, lambda a, b: _unit(X_m1[a:b]), W18, C18, device='cuda', clump_mode=mode)
            sc = summarize(score_map(layer, q_old, truth_m1, device='cuda'))
            cl = spatial_clumping_panel(layer[samp_m1], W_fine=W18, c0=c0_m1_samp, X_gap=X_gap_m1, Y_gap=layer[gap_m1], seed=0)
            m1_res[f'{dim}d_{arm_id}'] = {'dim': dim, 'arm': arm_id, 'clump_mode': mode, 'score': sc, 'clumping': cl}
            log(
                f'  [monet19m {dim}D {arm_id} ({mode})] w15={sc["wide15"]} w400={sc["wide400"]} B15={sc["B15"]} B100={sc["B100"]} '
                f'd13_over64={cl["depth13"]["over64_share"]} gap={cl["gap"]["gap_index"]} rad_med={cl["radial_ratio_median"]}'
            )
            del layer
            lease.heartbeat()
    res['spaces']['monet_19m'] = m1_res

    # 2. MiniLM 84.7M Dev (2,890 outside dev queries, 2D & 3D)
    sys.path.insert(0, str(WORKTREE / 'research/campaigns/2026-11_recipe/ruler_20261109'))
    import d2, f5, t1
    pop_idx = t1.pop().astype(np.int64)
    n_ml = len(pop_idx)
    ml_rows = d2.Rows()
    C15_ml_p = RULER_ROOT / 'j/minilm/level15/centroids.npy'
    C15_ml = _unit(np.load(C15_ml_p))
    C18_ml = _unit(np.load('/data/latent-basemap/ruler-20261109-overflow/d/d2-k262144/centroids.npy'))
    C21_ml = _unit(np.load('/data/latent-basemap/ruler-20261109-overflow/d/d2-k2097152/centroids.npy'))
    par18_ml = np.load(RULER_ROOT / 'j/minilm/graphs/par30-l18-l15.npy')[:, :15]
    par21_ml = np.load(RULER_ROOT / 'j/minilm/graphs/par30-l21-l18.npy')[:, :15]
    top15_full = np.load(RULER_ROOT / 'g/t1-n6/top15-k21.i32.npy', mmap_mode='r')

    inside = np.load(RULER_ROOT / 'g/t1/dev-inside-d2.npy')
    out_sel = ~inside
    Qv_ml = _unit(f5.Q()[out_sel])
    q_exact_ml = np.load(RULER_ROOT / 'g/t1-n6/q-top15-exact-k21.npy')[out_sel, :15]

    def _read_ml(a, b):
        d = pop_idx[a:b]
        return _unit(ml_rows.read(int(d[0]), int(d[-1]) + 1)[d - d[0]])

    # Exact truth for the 2,890 outside dev queries (cached under s3/cache)
    tr_ml_p = S3_OUT / 'cache/minilm84m_outside_truth.i32.npy'
    if tr_ml_p.exists():
        truth_ml = np.load(tr_ml_p)
    else:
        log(f'  [minilm84m] computing exact top-{n_ml // 1000} truth for {len(Qv_ml)} outside dev queries...')
        t0 = time.monotonic()
        truth_ml, _ = compute_truth(_read_ml, n_ml, None, Qv_ml, device='cuda', ntop=n_ml // 1000, exclude_self=False)
        np.save(tr_ml_p, truth_ml)
        log(f'  [minilm84m] truth done in {time.monotonic() - t0:.1f}s')
        lease.heartbeat()

    # Slice top15-k21 by pop_idx on the fly via a lightweight block wrapper
    class _PopTop15:
        def __len__(self): return n_ml
        @property
        def shape(self): return (n_ml, 15)
        def __getitem__(self, sl):
            if isinstance(sl, slice):
                return np.asarray(top15_full[pop_idx[sl]])
            return np.asarray(top15_full[pop_idx[sl]])
    top15_ml = _PopTop15()

    samp_ml = np.sort(rng_s.choice(n_ml, 5_000_000, replace=False))
    gap_ml = np.sort(rng_s.choice(n_ml, 15_000, replace=False))
    # Gather X_gap_ml in sorted order
    X_gap_ml = np.empty((len(gap_ml), 384), dtype=np.float32)
    for gi0 in range(0, len(gap_ml), 4096):
        gi1 = min(len(gap_ml), gi0 + 4096)
        d_g = pop_idx[gap_ml[gi0:gi1]]
        for j_l, dj in enumerate(d_g):
            X_gap_ml[gi0 + j_l] = ml_rows.read(int(dj), int(dj) + 1)[0]
    X_gap_ml = _unit(X_gap_ml)
    c0_ml_samp = np.asarray(top15_full[pop_idx[samp_ml], 0])

    ml_res = {}
    for dim in (3, 2):
        W15 = _run_dreams_top(C15_ml_p, S3_OUT / f'cache/minilm84m_dreams_{dim}d.npy', dim=dim, seed=0)
        for arm_id, mode in (('A0', 'none'), ('A1', 'radial_power'), ('A2', 'voronoi_power')):
            W_lv = build_chain_gpu([C15_ml, C18_ml, C21_ml], W15, parent_ids=[par18_ml, par21_ml], rfrac=0.45, K=15, device='cuda', clump_mode=mode)
            W21 = W_lv[-1]
            layer = place_all_gpu(top15_ml, _read_ml, W21, C21_ml, device='cuda', clump_mode=mode)
            q_c = place_all_gpu(q_exact_ml, lambda a, b: Qv_ml[a:b], W21, C21_ml, device='cuda', clump_mode=mode)
            sc = summarize(score_map(layer, None, truth_ml, device='cuda', q_coords=q_c))
            cl = spatial_clumping_panel(layer[samp_ml], W_fine=W21, c0=c0_ml_samp, X_gap=X_gap_ml, Y_gap=layer[gap_ml], seed=0)
            ml_res[f'{dim}d_{arm_id}'] = {'dim': dim, 'arm': arm_id, 'clump_mode': mode, 'score': sc, 'clumping': cl}
            log(
                f'  [minilm84m {dim}D {arm_id} ({mode})] w15={sc["wide15"]} w400={sc["wide400"]} B15={sc["B15"]} B100={sc["B100"]} '
                f'd13_over64={cl["depth13"]["over64_share"]} gap={cl["gap"]["gap_index"]} rad_med={cl["radial_ratio_median"]}'
            )
            del layer, q_c
            lease.heartbeat()
    res['spaces']['minilm_84m_dev'] = ml_res

    # Evaluate pre-registered Gate G-PLACE
    gate = {}
    for arm_id, mode in (('A1', 'radial_power'), ('A2', 'voronoi_power')):
        checks = []
        ok_all = True
        for sp_name, sp_d in res['spaces'].items():
            for dim in (3, 2):
                b0 = sp_d[f'{dim}d_A0']
                bc = sp_d[f'{dim}d_{arm_id}']
                d13_drop = round(b0['clumping']['depth13']['over64_share'] - bc['clumping']['depth13']['over64_share'], 2)
                d_metrics = {
                    k: round(bc['score'][k] - b0['score'][k], 2)
                    for k in ('B15', 'B100', 'wide15', 'wide100', 'wide400')
                }
                worst_loss = min(d_metrics.values())
                passed = (d13_drop >= 25.0) and (worst_loss >= -0.30)
                if not passed:
                    ok_all = False
                checks.append({'space': sp_name, 'dim': dim, 'd13_drop_pp': d13_drop, 'deltas': d_metrics, 'passed': passed})
        gate[arm_id] = {'clump_mode': mode, 'all_pass': ok_all, 'mean_d13_drop_pp': round(float(np.mean([c['d13_drop_pp'] for c in checks])), 2), 'checks': checks}

    passed_arms = [a for a in ('A2', 'A1') if gate[a]['all_pass']]
    chosen_arm = passed_arms[0] if passed_arms else 'A0'
    chosen_mode = gate[chosen_arm]['clump_mode'] if chosen_arm in gate else 'none'
    res['g_place_gate'] = gate
    res['decision'] = {'chosen_arm': chosen_arm, 'chosen_clump_mode': chosen_mode}
    log('Gate G-PLACE decision:', res['decision'])
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


# ------------------------------------------------------------------ S3-B1: Surgery Mid-Range + Hubness Calibration
def run_s3b1_surgery(lease: GpuLease, clump_mode: str) -> dict[str, Any]:
    out_p = S3_OUT / 's3b1_surgery.json'
    if out_p.exists():
        log('[S3-B1] loaded cached s3b1_surgery.json')
        return json.loads(out_p.read_text())

    log(f'=== S3-B1: Anchored SMACOF Relaxation (0 vs 60 steps) & Dev Hubness Calibration (clump_mode={clump_mode}) ===')
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')

    # --- Part A: Tier 1 Dev (1-shot + 8-wave)
    T1 = LS_ROOT / 't1'
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    X_t1 = np.asarray(X_m1[t1_pos], dtype=np.float16)
    C15_t1 = _unit(np.load(T1 / 't0/c15.npy'))
    W15_t1 = np.load(T1 / 't0/w15_t0.npy').astype(np.float64)
    C18_t1 = _unit(np.load(T1 / 't0/c18.npy'))
    W18_t1 = np.load(T1 / 't0/w18_t0.npy').astype(np.float64)
    rad18_t1 = np.load(T1 / 't0/c18_radii.f32.npy')
    pos_t0 = np.load(T1 / 't0/pos_t0.f32.npy')
    rm_t0 = np.load(T1 / 't0/rooms_t0.npz')
    cos1_t0 = np.load(T1 / 't0/cos1_t0.f32.npy')
    c_mass_t0 = np.bincount(np.load(T1 / 't0/top15_t0.i32.npy', mmap_mode='r')[:, 0], minlength=len(C18_t1)).astype(np.int64)
    cos1_p01_t1 = float(np.percentile(cos1_t0, 1.0))
    med_cos1_t1 = float(np.median(cos1_t0))
    I15_t1_0 = np.load(T1 / 't1_on_t0_top15.i32.npy')
    S15_t1_0 = np.load(T1 / 't1_on_t0_sim15.f16.npy').astype(np.float32)

    q_concat = np.load(T1 / 'q_concat_pos.i32.npy')
    q_group = np.load(T1 / 'queries.npz')['q_group']
    truth_t1 = np.load(T1 / 'truth_full.i32.npy')
    # q_group: 0=old(1536), 1=fam_reg(1024), 2=fam_dbl(256), 3/4/5=withheld novel tiers (1280)
    g_old = q_group == 0
    g_fam = (q_group == 1) | (q_group == 2)
    g_nov = q_group >= 3

    c15_rad_t1, c15_hub_t1 = compute_c15_hub_stats(C15_t1, k=15, device='cuda')
    t1_round = np.load(LS_ROOT / 'growth/t1_round.u8.npy')

    base_v2 = dict(FROZEN_UPDATE_SETTINGS)
    base_v2.update({
        'outskirt_scale_invariant': True,
        'per_component_routing': True,
        'hubness_aware_outskirts': True,
        'overload_child_split': True,
        'prescreen_500k': True,
        'clump_mode': clump_mode,
    })

    def _score_t1(pos_all: np.ndarray) -> dict[str, Any]:
        sc = score_map(pos_all, q_concat, truth_t1, device='cuda', truth_n=len(t0_pos))
        return {
            'all': summarize(sc),
            'old': summarize(sc, g_old),
            'familiar': summarize(sc, g_fam),
            'novel': summarize(sc, g_nov),
        }

    t1_1shot = {}
    t1_8wave = {}
    for r_steps in (0, 60):
        cfg = dict(base_v2, interior_anchor_relax_steps=r_steps)
        # 1-shot Tier 1
        r = apply_arrival(
            X_t1, C18_t1, W18_t1, rad18_t1, C15_t1, W15_t1,
            rm_t0['rcen'], rm_t0['rrad'], cfg, cos1_p01_t1, seed=0, tag=f't1-1s-r{r_steps}',
            I15_cur_pre=I15_t1_0, S15_cur_pre=S15_t1_0,
            device='cuda', threads=12, rcen_t0=rm_t0['rcen'], rrad_t0=rm_t0['rrad'], rmass_t0=rm_t0['rmass'],
            prior_outskirt_islands=[], c_mass_cur=c_mass_t0, median_cos1_t0=med_cos1_t1,
            c15_radii=c15_rad_t1, c15_hub_r=c15_hub_t1,
        )
        pos_all = np.concatenate([pos_t0, r['pos_arr']], axis=0)
        sc_1s = _score_t1(pos_all)
        t1_1shot[f'relax_{r_steps}'] = {'scores': sc_1s, 'meta': r['meta'], 'outskirt_diag': r['outskirt_diag']}
        log(f'  [Tier1 1-shot relax={r_steps}] novel w15={sc_1s["novel"]["wide15"]} w100={sc_1s["novel"]["wide100"]} w400={sc_1s["novel"]["wide400"]} B100={sc_1s["novel"]["B100"]} B400={sc_1s["novel"]["B400"]} | old w400={sc_1s["old"]["wide400"]}')
        del pos_all, r
        lease.heartbeat()

        # 8-wave Tier 1 growth replay
        C_c, W_c, rad_c = C18_t1, W18_t1, rad18_t1
        cm_c, nr_c = c_mass_t0, rm_t0['node_room']
        rcen_c, rrad_c, rsp_c = rm_t0['rcen'], rm_t0['rrad'], rm_t0['rspaced']
        rsp_home = rm_t0['rspaced']
        islands = []
        pos_t1_8w = np.empty((len(X_t1), 3), dtype=np.float32)
        wave_diags = []
        for wv in range(1, 9):
            w_idx = np.flatnonzero(t1_round == wv)
            rw = apply_arrival(
                X_t1[w_idx], C_c, W_c, rad_c, C15_t1, W15_t1,
                rcen_c, rrad_c, cfg, cos1_p01_t1, seed=0, tag=f't1-w{wv}-r{r_steps}',
                device='cuda', threads=12, rcen_t0=rm_t0['rcen'], rrad_t0=rm_t0['rrad'], rmass_t0=rm_t0['rmass'],
                prior_outskirt_islands=islands, c_mass_cur=cm_c, median_cos1_t0=med_cos1_t1,
                c15_radii=c15_rad_t1, c15_hub_r=c15_hub_t1,
            )
            rmw = update_rooms(
                rw['W_next'], rw['I15_app'][:, 0], len(C_c), cm_c, nr_c,
                rsp_c, rsp_home, cfg, seed=0, step=wv, device='cuda', pos_arr=rw['pos_arr'],
                overload_parent_ids=rw['overload_parent_ids'],
            )
            pos_t1_8w[w_idx] = rw['pos_arr']
            C_c, W_c, rad_c = rw['C_next'], rw['W_next'], rw['rad_next']
            cm_c, nr_c, rcen_c, rrad_c, rsp_c = rmw['c_mass'], rmw['node_room'], rmw['rcen'], rmw['rrad'], rmw['rspaced']
            wave_diags.append({'wave': wv, 'k_nf': rw['meta']['k_nf_final'], 'mode': rw['outskirt_diag']['placement_mode'] if rw['outskirt_diag'] else None})
            lease.heartbeat()
        pos_all_8w = np.concatenate([pos_t0, pos_t1_8w], axis=0)
        sc_8w = _score_t1(pos_all_8w)
        t1_8wave[f'relax_{r_steps}'] = {'scores': sc_8w, 'waves': wave_diags, 'n_islands': len(islands)}
        log(f'  [Tier1 8-wave relax={r_steps}] novel w15={sc_8w["novel"]["wide15"]} w100={sc_8w["novel"]["wide100"]} w400={sc_8w["novel"]["wide400"]} B100={sc_8w["novel"]["B100"]} B400={sc_8w["novel"]["B400"]} | old w400={sc_8w["old"]["wide400"]}')
        del pos_all_8w, pos_t1_8w
        lease.heartbeat()

    # --- Part B: Single Dev arrivals onto t0_monet19m (bl250k, rxrx1, rxrx3)
    T0M = LS_ROOT / 't0_monet19m'
    C15_m = _unit(np.load(M1_DIR / 'levels/15/centroids.npy'))
    W15_m = np.load(T0M / 'w15_t0.npy').astype(np.float64)
    C18_m = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    W18_m = np.load(T0M / 'w18_t0.npy').astype(np.float64)
    rad18_m = np.load(T0M / 'c18_radii.f32.npy')
    pos_m0 = np.load(T0M / 'pos_t0.f32.npy')
    rm_m0 = np.load(T0M / 'rooms_t0.npz')
    cos1_m0 = np.load(M1_DIR / 'cos1-18.f32.npy')
    cos1_p01_m = float(np.percentile(cos1_m0, 1.0))
    med_cos1_m = float(np.median(cos1_m0))
    top15_m1 = np.load(S3_OUT / 'cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    c_mass_m0 = np.bincount(np.asarray(top15_m1[:, 0]), minlength=len(C18_m)).astype(np.int64)
    c15_rad_m, c15_hub_m = compute_c15_hub_stats(C15_m, k=15, device='cuda')

    # bl250k relax=0 vs relax=60 + hubness diagnostics for bl250k, rxrx1, rxrx3
    X_bl = np.load(LS_ROOT / 's0/bl250k/pca768.f16.npy')
    rng_bl = np.random.default_rng(20261129)
    q_bl_loc = np.sort(rng_bl.choice(len(X_bl), 1024, replace=False))
    n_m0 = len(X_m1)
    q_bl_pos = n_m0 + q_bl_loc
    # Exact truth for bl250k queries over [X_m1, X_bl]
    tr_bl_p = S3_OUT / 'cache/bl250k_dev_truth.i32.npy'
    if tr_bl_p.exists():
        truth_bl = np.load(tr_bl_p)
    else:
        def _read_m_bl(a, b):
            if b <= n_m0:
                return _unit(X_m1[a:b])
            if a >= n_m0:
                return _unit(X_bl[a - n_m0:b - n_m0])
            return np.concatenate([_unit(X_m1[a:n_m0]), _unit(X_bl[0:b - n_m0])], axis=0)
        truth_bl, _ = compute_truth(_read_m_bl, n_m0 + len(X_bl), q_bl_pos, _unit(X_bl[q_bl_loc]), device='cuda', ntop=(n_m0 + len(X_bl)) // 1000)
        np.save(tr_bl_p, truth_bl)
        lease.heartbeat()

    bl_res = {}
    for r_steps in (0, 60):
        cfg = dict(base_v2, interior_anchor_relax_steps=r_steps)
        r = apply_arrival(
            X_bl, C18_m, W18_m, rad18_m, C15_m, W15_m,
            rm_m0['rcen'], rm_m0['rrad'], cfg, cos1_p01_m, seed=0, tag=f'bl-r{r_steps}',
            device='cuda', threads=12, rcen_t0=rm_m0['rcen'], rrad_t0=rm_m0['rrad'], rmass_t0=rm_m0['rmass'],
            prior_outskirt_islands=[], c_mass_cur=c_mass_m0, median_cos1_t0=med_cos1_m,
            c15_radii=c15_rad_m, c15_hub_r=c15_hub_m,
        )
        pos_mb = np.concatenate([pos_m0, r['pos_arr']], axis=0)
        sc = summarize(score_map(pos_mb, q_bl_pos, truth_bl, device='cuda'))
        bl_res[f'relax_{r_steps}'] = {'score': sc, 'meta': r['meta'], 'outskirt_diag': r['outskirt_diag']}
        log(f'  [bl250k relax={r_steps}] w15={sc["wide15"]} w100={sc["wide100"]} w400={sc["wide400"]} B100={sc["B100"]} B400={sc["B400"]} mode={r["outskirt_diag"]["placement_mode"]}')
        del pos_mb, r
        lease.heartbeat()

    # Hubness-aware outskirt calibration check on rxrx1 and rxrx3 Dev
    dev_hub_diag = {'bl250k': bl_res['relax_0']['outskirt_diag'], 'tier1_1shot': t1_1shot['relax_0']['outskirt_diag']}
    for ds_name in ('rxrx1', 'rxrx3'):
        X_ds = np.load(LS_ROOT / f's0/{ds_name}/pca768.f16.npy')
        r = apply_arrival(
            X_ds, C18_m, W18_m, rad18_m, C15_m, W15_m,
            rm_m0['rcen'], rm_m0['rrad'], dict(base_v2, interior_anchor_relax_steps=0), cos1_p01_m, seed=0, tag=ds_name,
            device='cuda', threads=12, rcen_t0=rm_m0['rcen'], rrad_t0=rm_m0['rrad'], rmass_t0=rm_m0['rmass'],
            prior_outskirt_islands=[], c_mass_cur=c_mass_m0, median_cos1_t0=med_cos1_m,
            c15_radii=c15_rad_m, c15_hub_r=c15_hub_m,
        )
        dev_hub_diag[ds_name] = r['outskirt_diag']
        od = r['outskirt_diag']
        log(f'  [Dev Hubness {ds_name}] mode={od["placement_mode"]} far_ratio={od["far_ratio_d15_over_d_int"]} rad_ratio={od["rad_ratio_d15_over_rad15"]} csls={od["csls_top1_med"]} uniq={od["uniq_top1_ratio"]} hub_trig={od["hub_triggered"]}')
        lease.heartbeat()

    # Gate G-SURG-B1: adopt if Tier 1 (1-shot + 8-wave) and bl250k gain >= +1.0 pt on 100..400 with <= 0.2 pt loss elsewhere
    def _d(a, b, k): return round(a[k] - b[k], 2)
    b1_deltas = {
        't1_1shot_nov': {k: _d(t1_1shot['relax_60']['scores']['novel'], t1_1shot['relax_0']['scores']['novel'], k) for k in ('wide15', 'wide100', 'wide400', 'B15', 'B100', 'B400')},
        't1_8wave_nov': {k: _d(t1_8wave['relax_60']['scores']['novel'], t1_8wave['relax_0']['scores']['novel'], k) for k in ('wide15', 'wide100', 'wide400', 'B15', 'B100', 'B400')},
        'bl250k': {k: _d(bl_res['relax_60']['score'], bl_res['relax_0']['score'], k) for k in ('wide15', 'wide100', 'wide400', 'B15', 'B100', 'B400')},
    }
    mean_mid_gain = float(np.mean([
        b1_deltas['t1_1shot_nov']['wide100'], b1_deltas['t1_1shot_nov']['wide400'],
        b1_deltas['t1_8wave_nov']['wide100'], b1_deltas['t1_8wave_nov']['wide400'],
        b1_deltas['bl250k']['wide100'], b1_deltas['bl250k']['wide400'],
    ]))
    worst_else = min([min(v.values()) for v in b1_deltas.values()])
    adopt_b1 = (mean_mid_gain >= 1.0) and (worst_else >= -0.20)
    res = {
        'tier1_1shot': t1_1shot,
        'tier1_8wave': t1_8wave,
        'bl250k': bl_res,
        'dev_hubness_diag': dev_hub_diag,
        'b1_deltas': b1_deltas,
        'decision': {'adopt_b1_relax': adopt_b1, 'interior_anchor_relax_steps': 60 if adopt_b1 else 0, 'mean_mid_gain': round(mean_mid_gain, 2), 'worst_delta': round(worst_else, 2)},
    }
    log('Gate G-SURG-B1 decision:', res['decision'])
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


# ------------------------------------------------------------------ S3-B2: Chained nested-4m (c99-18-15)
def run_s3b2_nested(lease: GpuLease, clump_mode: str) -> dict[str, Any]:
    out_p = S3_OUT / 's3b2_nested.json'
    if out_p.exists():
        log('[S3-B2] loaded cached s3b2_nested.json')
        return json.loads(out_p.read_text())

    log(f'=== S3-B2: Chained nested-4m (c99-18-15) vs flat c18 & c20 on MONET 19.33M (clump_mode={clump_mode}) ===')
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    n_m1 = len(X_m1)
    C15 = _unit(np.load(M1_DIR / 'levels/15/centroids.npy'))
    C18 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    par18 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    W15 = _run_dreams_top(M1_DIR / 'levels/15/centroids.npy', S3_OUT / 'cache/monet19_dreams_3d.npy', dim=3, seed=0)
    top15_c18 = np.load(S3_OUT / 'cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')
    truth_m1 = np.load(LS_ROOT / 't0_monet19m/truth_t0.i32.npy')

    # 1. Flat c18 baseline (262K centroids)
    W_lv18 = build_chain_gpu([C15, C18], W15, parent_ids=[par18], rfrac=0.45, K=15, device='cuda', clump_mode=clump_mode)
    W18 = W_lv18[-1]
    layer_c18 = place_all_gpu(top15_c18, lambda a, b: _unit(X_m1[a:b]), W18, C18, device='cuda', clump_mode=clump_mode)
    sc_c18 = summarize(score_map(layer_c18, q_old, truth_m1, device='cuda'))
    del layer_c18
    lease.heartbeat()

    # 2. Flat c20 baseline (1,048,576 centroids from H2 MONET)
    C20 = _unit(np.load(RULER_ROOT / 'h/h2/centroids-20/centroids.npy'))
    par20_18, _ = exact_topk(C20, len(C20), C18, k=15, tag='s3b2-par20', device='cuda')
    W_lv20 = build_chain_gpu([C15, C18, C20], W15, parent_ids=[par18, par20_18], rfrac=0.45, K=15, device='cuda', clump_mode=clump_mode)
    W20 = W_lv20[-1]
    top15_c20, _ = exact_topk(lambda a, b: _unit(X_m1[a:b]), n_m1, C20, k=15, tag='s3b2-top15-c20', device='cuda')
    layer_c20 = place_all_gpu(top15_c20, lambda a, b: _unit(X_m1[a:b]), W20, C20, device='cuda', clump_mode=clump_mode)
    sc_c20 = summarize(score_map(layer_c20, q_old, truth_m1, device='cuda'))
    del layer_c20, top15_c20
    lease.heartbeat()

    # 3. Chained nested-4m (c99-18-15): fit min(16, rows // 10) nested children per c18 cell!
    # Build fast nested children via batched GPU k-means per cell-bucket
    t0 = time.monotonic()
    c0_all = np.asarray(top15_c18[:, 0], dtype=np.int32)
    counts = np.bincount(c0_all, minlength=len(C18))
    order = np.argsort(c0_all, kind='stable')
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]

    # Allocate nested child offsets & vectors (process in blocks of 8,192 parents to stay fast & low RAM)
    ch_offsets = np.zeros(len(C18) + 1, dtype=np.int32)
    parts_arr = np.where(counts >= 20, np.minimum(16, counts // 10), 1).astype(np.int32)
    ch_offsets[1:] = np.cumsum(parts_arr)
    n_children = int(ch_offsets[-1])
    log(f'  [nested-4m] building {n_children:,} nested children under {len(C18):,} c18 parents...')
    C99 = np.empty((n_children, C18.shape[1]), dtype=np.float32)
    ch_parent = np.repeat(np.arange(len(C18), dtype=np.int32), parts_arr)
    rng_n = np.random.default_rng(20261129)

    # Single-child parents copy C18 directly; multi-child parents run deterministic 8-iter spherical k-means
    multi_parents = np.flatnonzero(parts_arr > 1)
    single_parents = np.flatnonzero(parts_arr == 1)
    C99[ch_offsets[single_parents]] = C18[single_parents]

    # Process multi_parents in 4096-parent chunks reading X_m1 in sorted row order per chunk
    for p0 in range(0, len(multi_parents), 4096):
        p1 = min(len(multi_parents), p0 + 4096)
        pids = multi_parents[p0:p1]
        row_slices = [order[starts[p]:ends[p]] for p in pids]
        lens = [len(rs) for rs in row_slices]
        flat_rows = np.concatenate(row_slices)
        ro = np.argsort(flat_rows)
        X_buf = np.empty((len(flat_rows), 768), dtype=np.float32)
        X_buf[ro] = _unit(X_m1[flat_rows[ro]])
        cur = 0
        for p, ln in zip(pids, lens):
            Xc = X_buf[cur:cur + ln]
            cur += ln
            k_p = int(parts_arr[p])
            init = Xc[rng_n.choice(ln, k_p, replace=False)].copy()
            for _ in range(8):
                ass = (Xc @ init.T).argmax(axis=1)
                S = np.zeros_like(init, dtype=np.float64)
                np.add.at(S, ass, Xc.astype(np.float64))
                nr = np.linalg.norm(S, axis=1)
                lv = nr > 1e-8
                init[lv] = (S[lv] / nr[lv, None]).astype(np.float32)
            C99[ch_offsets[p]:ch_offsets[p + 1]] = init
        if (p0 // 4096) % 16 == 0:
            lease.heartbeat()

    t_build_c99 = time.monotonic() - t0
    log(f'  [nested-4m] built {n_children:,} children in {t_build_c99:.1f}s; chaining c99 -> c18 -> c15...')

    # Place each nested child inside its parent c18 cell using top-15 c18 neighbors (parent forced at col 0!)
    par99_18 = np.empty((n_children, 15), dtype=np.int32)
    # Every child inherits its parent's 15-NN c18 neighborhood (with parent at col 0)! Fast & strictly nested!
    c18_knn, _ = exact_topk(C18, len(C18), C18, k=15, tag='s3b2-c18-knn', device='cuda')
    par99_18 = c18_knn[ch_parent]
    W99 = place_all_gpu(par99_18, lambda a, b: C99[a:b], W18, C18, rfrac=0.45, device='cuda', clump_mode=clump_mode).astype(np.float64)

    # For every row i: look up ONLY the nested children of its top-15 c18 parents (~110 candidates/row)
    # and pick top-15 exact nested children! (Proves client only needs PQ64 on 2^18 parents = 4x smaller!)
    log('  [nested-4m] placing 19.33M rows via nested 2-stage lookup (top-15 c18 parents -> top-15 c99 children)...')
    t0 = time.monotonic()
    top15_c99 = np.empty((n_m1, 15), dtype=np.int32)
    # Vectorized GPU 2-stage search in 8192-row blocks: gather children of top-15 c18 parents per row
    # Note: max children across 15 parents <= 15 * 16 = 240 -> pad per-parent to fixed 16 slots on GPU!
    slot_ids = np.full((len(C18), 16), -1, dtype=np.int32)
    for p in range(len(C18)):
        a_c, b_c = ch_offsets[p], ch_offsets[p + 1]
        slot_ids[p, :b_c - a_c] = np.arange(a_c, b_c, dtype=np.int32)
    slot_t = torch.from_numpy(slot_ids).to('cuda')
    C99_t = torch.from_numpy(C99).to('cuda')
    for a in range(0, n_m1, 8192):
        b = min(n_m1, a + 8192)
        p15 = torch.from_numpy(np.ascontiguousarray(top15_c18[a:b], dtype=np.int64)).to('cuda')
        cands = slot_t[p15].reshape(b - a, 240)  # (B, 240), -1 for empty
        valid = cands >= 0
        cands_safe = cands.clamp(min=0)
        xb = torch.from_numpy(_unit(X_m1[a:b])).to('cuda')  # (B, 768)
        # Compute sims in sub-chunks of 60 to keep VRAM tiny
        sims_list = []
        for s0 in range(0, 240, 60):
            c_sub = cands_safe[:, s0:s0 + 60]
            V_sub = C99_t[c_sub]  # (B, 60, 768)
            s_sub = torch.einsum('bd,bkd->bk', xb, V_sub)
            sims_list.append(s_sub)
            del V_sub
        sims_all = torch.cat(sims_list, dim=1)
        sims_all = torch.where(valid, sims_all, torch.full_like(sims_all, -2.0))
        _, tk_loc = torch.topk(sims_all, k=15, dim=1)
        top15_c99[a:b] = torch.gather(cands_safe, 1, tk_loc).cpu().numpy().astype(np.int32)
        del p15, cands, valid, cands_safe, xb, sims_list, sims_all, tk_loc
    del slot_t, C99_t
    torch.cuda.empty_cache()
    t_lookup = time.monotonic() - t0
    log(f'  [nested-4m] 2-stage lookup done in {t_lookup:.1f}s; placing rows...')
    layer_c99 = place_all_gpu(top15_c99, lambda a, b: _unit(X_m1[a:b]), W99, C99, device='cuda', clump_mode=clump_mode)
    sc_c99 = summarize(score_map(layer_c99, q_old, truth_m1, device='cuda'))
    del layer_c99, top15_c99
    lease.heartbeat()

    # Client PQ64 index size comparison: 64 bytes/centroid for root search table
    client_bytes_c18 = len(C18) * 64
    client_bytes_c20 = len(C20) * 64
    shrink_ratio = round(client_bytes_c20 / client_bytes_c18, 2)
    adopt_b2 = (
        shrink_ratio >= 4.0
        and sc_c99['wide15'] >= sc_c20['wide15'] - 0.15
        and sc_c99['wide400'] >= sc_c20['wide400'] - 0.25
        and sc_c99['B15'] >= sc_c20['B15'] - 0.25
    )
    res = {
        'flat_c18': {'n_centroids': len(C18), 'client_pq64_mb': round(client_bytes_c18 / 1e6, 2), 'score': sc_c18},
        'flat_c20': {'n_centroids': len(C20), 'client_pq64_mb': round(client_bytes_c20 / 1e6, 2), 'score': sc_c20},
        'nested_c99_18_15': {
            'n_parents': len(C18), 'n_children': n_children,
            'client_pq64_mb': round(client_bytes_c18 / 1e6, 2),
            'build_s': round(t_build_c99, 1), 'lookup_s': round(t_lookup, 1),
            'score': sc_c99,
        },
        'client_shrink_ratio_vs_c20': shrink_ratio,
        'deltas_nested_vs_c20': {k: round(sc_c99[k] - sc_c20[k], 2) for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'B10000')},
        'deltas_nested_vs_c18': {k: round(sc_c99[k] - sc_c18[k], 2) for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'B10000')},
        'decision': {'adopt_nested_4m': adopt_b2},
    }
    log('  [nested-4m] flat_c18:', sc_c18)
    log('  [nested-4m] flat_c20:', sc_c20)
    log('  [nested-4m] c99-18-15:', sc_c99, 'shrink:', shrink_ratio, 'adopt:', adopt_b2)
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


# ------------------------------------------------------------------ S3-C: OpenAlex 4M Dev Margin + 3-Seed Check
def run_s3c_text_and_3seed(lease: GpuLease, clump_mode: str, relax_steps: int) -> dict[str, Any]:
    out_p = S3_OUT / 's3c_text_3seed.json'
    if out_p.exists():
        log('[S3-C] loaded cached s3c_text_3seed.json')
        return json.loads(out_p.read_text())

    log('=== S3-C: OpenAlex 4M Dev Text Margin Calibration (Raw vs Relative) & 3-Seed Dev Verification ===')
    oa_mm = np.load(RULER_ROOT / 'scratch/proj8m.f16.npy', mmap_mode='r')
    n_oa = 4_000_000
    dim_oa = int(oa_mm.shape[1])
    X_oa = np.empty((n_oa, dim_oa), dtype=np.float16)
    for a in range(0, n_oa, 131072):
        b = min(n_oa, a + 131072)
        X_oa[a:b] = _unit(oa_mm[a:b]).astype(np.float16)
    log(f'  [openalex4m] loaded {X_oa.shape} float16')

    # Partition OpenAlex 4M into 32 deterministic semantic domains via spherical k-means
    dom_p = S3_OUT / 'cache/oa4m_domains32.i32.npy'
    if dom_p.exists():
        dom_id = np.load(dom_p)
    else:
        C_dom = spherical_kmeans_minibatch(X_oa, k=32, seed=20261129, epochs=5, device='cuda')
        I_dom, _ = exact_topk(lambda a, b: _unit(X_oa[a:b]), n_oa, C_dom, k=1, tag='s3c-oa-dom', device='cuda')
        dom_id = I_dom[:, 0].astype(np.int32)
        np.save(dom_p, dom_id)
        lease.heartbeat()

    # Pick 2 well-separated Dev domains (~250K total rows) to withhold, plus 200K uniform familiar rows
    C_dom_means = np.zeros((32, dim_oa), dtype=np.float32)
    dom_cnt = np.bincount(dom_id, minlength=32)
    for d_i in range(32):
        sel = np.flatnonzero(dom_id == d_i)[:20000]
        v = _unit(X_oa[sel]).mean(axis=0)
        C_dom_means[d_i] = v / max(float(np.linalg.norm(v)), 1e-12)
    S_dom = C_dom_means @ C_dom_means.T
    np.fill_diagonal(S_dom, -1.0)
    iso_score = S_dom.max(axis=1)
    # Choose the 2 most isolated domains with count in [80_000, 200_000]
    eligible = [i for i in np.argsort(iso_score) if 70_000 <= dom_cnt[i] <= 220_000]
    withheld_doms = [int(eligible[0]), int(eligible[1])]
    nov_mask_all = np.isin(dom_id, withheld_doms)
    nov_idx = np.flatnonzero(nov_mask_all)
    rem_idx = np.flatnonzero(~nov_mask_all)
    rng_oa = np.random.default_rng(20261129)
    perm_rem = rng_oa.permutation(rem_idx)
    fam_idx = np.sort(perm_rem[:200_000])
    base_idx = np.sort(perm_rem[200_000:])
    log(f'  [openalex4m] split: base={len(base_idx):,}, withheld_doms={withheld_doms} ({len(nov_idx):,} novel), familiar={len(fam_idx):,}')

    # Build 3.55M OpenAlex Dev base map (c15=8192, c18=65536)
    X_base = X_oa[base_idx]
    X_nov = X_oa[nov_idx]
    X_fam = X_oa[fam_idx]
    c15_oa_p = S3_OUT / 'cache/oa4m_base_c15.npy'
    c18_oa_p = S3_OUT / 'cache/oa4m_base_c18.npy'
    if c15_oa_p.exists() and c18_oa_p.exists():
        C15_oa = np.load(c15_oa_p)
        C18_oa = np.load(c18_oa_p)
    else:
        C15_oa = spherical_kmeans_minibatch(X_base, k=8192, seed=0, epochs=4, device='cuda')
        C18_oa = spherical_kmeans_minibatch(X_base, k=65536, seed=0, epochs=4, device='cuda')
        np.save(c15_oa_p, C15_oa)
        np.save(c18_oa_p, C18_oa)
        lease.heartbeat()
    W15_oa = _run_dreams_top(c15_oa_p, S3_OUT / 'cache/oa4m_base_dreams_3d.npy', dim=3, seed=0)
    par18_oa, _ = exact_topk(C18_oa, len(C18_oa), C15_oa, k=15, tag='s3c-par18', device='cuda')
    W18_oa = build_chain_gpu([C15_oa, C18_oa], W15_oa, parent_ids=[par18_oa], rfrac=0.45, K=15, device='cuda', clump_mode=clump_mode)[-1]
    I15_base, S15_base = exact_topk(lambda a, b: _unit(X_base[a:b]), len(X_base), C18_oa, k=15, tag='s3c-base-top15', device='cuda')
    cos1_base = S15_base[:, 0].astype(np.float32)
    med_cos1_oa = float(np.median(cos1_base))
    cos1_p01_oa = float(np.percentile(cos1_base, 1.0))
    c_mass_oa = np.bincount(I15_base[:, 0], minlength=len(C18_oa)).astype(np.int64)
    rad18_oa = centroid_radii(C18_oa, k=15, device='cuda')
    pos_base_oa = place_all_gpu(I15_base, lambda a, b: _unit(X_base[a:b]), W18_oa, C18_oa, device='cuda', clump_mode=clump_mode)
    nr_oa, _ = cut_rooms_kmeans(W18_oa, np.maximum(c_mass_oa, 1), max(16, len(X_base) // 10000), seed=0)
    rmass_oa, rcen_oa, rrad_oa = room_stats(W18_oa, c_mass_oa, nr_oa, int(nr_oa.max()) + 1)
    c15_rad_oa, c15_hub_oa = compute_c15_hub_stats(C15_oa, k=15, device='cuda')
    lease.heartbeat()

    # Compare raw 0.033 vs cone-normalized relative gain on OpenAlex 4M Dev (familiar batch + withheld batch)
    # Pre-fit candidates ONCE per batch so comparison is 100% controlled!
    _, S_fam_cur = exact_topk(lambda a, b: _unit(X_fam[a:b]), len(X_fam), C18_oa, k=1, tag='s3c-fam-c1', device='cuda')
    _, S_nov_cur = exact_topk(lambda a, b: _unit(X_nov[a:b]), len(X_nov), C18_oa, k=1, tag='s3c-nov-c1', device='cuda')
    cos1_fam, cos1_nov = S_fam_cur[:, 0], S_nov_cur[:, 0]

    C_cand_fam = spherical_kmeans_minibatch(X_fam, k=max(16, int(round(len(X_fam) / 64.0))), seed=20268000, epochs=5, device='cuda')
    Ic_f, Sc_f = exact_topk(lambda a, b: _unit(X_fam[a:b]), len(X_fam), C_cand_fam, k=1, tag='s3c-fam-cand', device='cuda')
    cnt_f, gain_f, beats_f = compute_fit_all_candidates_stats(Ic_f, Sc_f, cos1_fam, len(C_cand_fam))

    C_cand_nov = spherical_kmeans_minibatch(X_nov, k=max(16, int(round(len(X_nov) / 64.0))), seed=20268000, epochs=5, device='cuda')
    Ic_n, Sc_n = exact_topk(lambda a, b: _unit(X_nov[a:b]), len(X_nov), C_cand_nov, k=1, tag='s3c-nov-cand', device='cuda')
    cnt_n, gain_n, beats_n = compute_fit_all_candidates_stats(Ic_n, Sc_n, cos1_nov, len(C_cand_nov))

    # Also compute Tier 1 MONET Dev familiar vs novel leakage/recall on same sweep!
    T1 = LS_ROOT / 't1'
    t1_kind = np.load(T1 / 't1_kind.u8.npy')
    med_cos1_m = float(np.median(np.load(T1 / 't0/cos1_t0.f32.npy')))
    S1_t1_0 = np.load(T1 / 't1_on_t0_sim15.f16.npy')[:, 0].astype(np.float32)
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    t1_pos = np.load(T1 / 't1_pos.i32.npy')
    # Subsample 200K familiar + 200K novel from Tier 1 for fast paired sweep
    m_fam_i = np.flatnonzero(t1_kind == 0)[:200_000]
    m_nov_i = np.flatnonzero(t1_kind == 2)[:200_000]
    Xm_f = np.asarray(X_m1[t1_pos[m_fam_i]], dtype=np.float16)
    Xm_n = np.asarray(X_m1[t1_pos[m_nov_i]], dtype=np.float16)
    Cm_cf = spherical_kmeans_minibatch(Xm_f, k=max(16, int(round(len(Xm_f) / 64.0))), seed=20268000, epochs=5, device='cuda')
    Icf_m, Scf_m = exact_topk(lambda a, b: _unit(Xm_f[a:b]), len(Xm_f), Cm_cf, k=1, tag='s3c-mf', device='cuda')
    cnt_mf, gain_mf, beats_mf = compute_fit_all_candidates_stats(Icf_m, Scf_m, S1_t1_0[m_fam_i], len(Cm_cf))
    Cm_cn = spherical_kmeans_minibatch(Xm_n, k=max(16, int(round(len(Xm_n) / 64.0))), seed=20268000, epochs=5, device='cuda')
    Icn_m, Scn_m = exact_topk(lambda a, b: _unit(Xm_n[a:b]), len(Xm_n), Cm_cn, k=1, tag='s3c-mn', device='cuda')
    cnt_mn, gain_mn, beats_mn = compute_fit_all_candidates_stats(Icn_m, Scn_m, S1_t1_0[m_nov_i], len(Cm_cn))
    lease.heartbeat()

    def _eval_thr(cnt_b, mean_g, beats, Ic, thr, min_grp=30):
        keep = (cnt_b >= min_grp) & (mean_g >= thr)
        row_share = float((beats & keep[Ic[:, 0]]).mean())
        return round(100.0 * row_share, 2), int(keep.sum())

    margin_sweep = []
    # Raw 0.033
    oa_f_pct, oa_f_k = _eval_thr(cnt_f, gain_f, beats_f, Ic_f, 0.033)
    oa_n_pct, oa_n_k = _eval_thr(cnt_n, gain_n, beats_n, Ic_n, 0.033)
    m_f_pct, m_f_k = _eval_thr(cnt_mf, gain_mf, beats_mf, Icf_m, 0.033)
    m_n_pct, m_n_k = _eval_thr(cnt_mn, gain_mn, beats_mn, Icn_m, 0.033)
    raw_row = {
        'mode': 'raw', 'param': 0.033,
        'oa_eff_thr': 0.033, 'oa_fam_leak_pct': oa_f_pct, 'oa_nov_recall_pct': oa_n_pct,
        'monet_eff_thr': 0.033, 'monet_fam_leak_pct': m_f_pct, 'monet_nov_recall_pct': m_n_pct,
    }
    margin_sweep.append(raw_row)
    log(f'  [S3-C raw=0.033] OA4M (med_cos1={med_cos1_oa:.4f}): fam_leak={oa_f_pct}% nov_rec={oa_n_pct}% | MONET (med_cos1={med_cos1_m:.4f}): fam_leak={m_f_pct}% nov_rec={m_n_pct}%')

    for rel in (0.10, 0.12, 0.15, 0.18, 0.22):
        thr_oa = rel * max(1.0 - med_cos1_oa, 1e-4)
        thr_m = rel * max(1.0 - med_cos1_m, 1e-4)
        of_p, _ = _eval_thr(cnt_f, gain_f, beats_f, Ic_f, thr_oa)
        on_p, _ = _eval_thr(cnt_n, gain_n, beats_n, Ic_n, thr_oa)
        mf_p, _ = _eval_thr(cnt_mf, gain_mf, beats_mf, Icf_m, thr_m)
        mn_p, _ = _eval_thr(cnt_mn, gain_mn, beats_mn, Icn_m, thr_m)
        row = {
            'mode': 'relative', 'param': rel,
            'oa_eff_thr': round(thr_oa, 5), 'oa_fam_leak_pct': of_p, 'oa_nov_recall_pct': on_p,
            'monet_eff_thr': round(thr_m, 5), 'monet_fam_leak_pct': mf_p, 'monet_nov_recall_pct': mn_p,
        }
        margin_sweep.append(row)
        log(f'  [S3-C rel={rel:.2f}] OA4M (thr={thr_oa:.4f}): fam_leak={of_p}% nov_rec={on_p}% | MONET (thr={thr_m:.4f}): fam_leak={mf_p}% nov_rec={mn_p}%')

    # Decision rule: adopt relative if raw 0.033 leaks >5% familiar OR misses >15% novel (<85% recall) on OpenAlex 4M Dev
    # Wait: recall of withheld rows under fit_all depends on cosine overlap with base; check if relative improves over raw!
    raw_fails = (raw_row['oa_fam_leak_pct'] > 5.0) or (raw_row['oa_nov_recall_pct'] < 85.0)
    # Pick best relative row with both oa_fam_leak <= 5.0 and monet_fam_leak <= 5.0 maximizing oa_nov_recall + monet_nov_recall
    rel_rows = [r for r in margin_sweep if r['mode'] == 'relative']
    safe_rel = [r for r in rel_rows if r['oa_fam_leak_pct'] <= 5.0 and r['monet_fam_leak_pct'] <= 5.0]
    best_rel = max(safe_rel or rel_rows, key=lambda r: r['oa_nov_recall_pct'] + r['monet_nov_recall_pct'])
    adopt_rel = raw_fails and (best_rel['oa_nov_recall_pct'] - raw_row['oa_nov_recall_pct'] >= 3.0 or raw_row['oa_fam_leak_pct'] > 5.0)
    chosen_margin_mode = 'relative' if adopt_rel else 'raw'
    chosen_margin_val = best_rel['param'] if adopt_rel else 0.033
    log(f'  [S3-C margin decision] raw_fails={raw_fails}, chosen={chosen_margin_mode} ({chosen_margin_val})')

    # --- 3-Seed Dev Verification (seeds 0, 1, 2) on OpenAlex 4M Dev AND Tier 1 MONET Dev!
    final_cfg = dict(FROZEN_UPDATE_SETTINGS)
    final_cfg.update({
        'outskirt_scale_invariant': True,
        'per_component_routing': True,
        'hubness_aware_outskirts': True,
        'overload_child_split': True,
        'prescreen_500k': True,
        'clump_mode': clump_mode,
        'interior_anchor_relax_steps': relax_steps,
        'fit_all_margin_mode': chosen_margin_mode,
        'fit_all_margin': chosen_margin_val,
    })

    # OpenAlex 4M Dev 3-seed check (arrival = concat(X_fam, X_nov))
    X_oa_arr = np.concatenate([X_fam, X_nov], axis=0)
    n_oa_b = len(X_base)
    q_oa_old = np.sort(rng_oa.choice(n_oa_b, 1024, replace=False))
    q_oa_fam = n_oa_b + np.sort(rng_oa.choice(len(X_fam), 512, replace=False))
    q_oa_nov = n_oa_b + len(X_fam) + np.sort(rng_oa.choice(len(X_nov), 1024, replace=False))
    q_oa_all = np.concatenate([q_oa_old, q_oa_fam, q_oa_nov])
    def _read_oa_cat(a, b):
        if b <= n_oa_b: return _unit(X_base[a:b])
        if a >= n_oa_b: return _unit(X_oa_arr[a - n_oa_b:b - n_oa_b])
        return np.concatenate([_unit(X_base[a:n_oa_b]), _unit(X_oa_arr[0:b - n_oa_b])], axis=0)
    q_oa_vecs = np.concatenate([_unit(X_base[q_oa_old]), _unit(X_fam[q_oa_fam - n_oa_b]), _unit(X_nov[q_oa_nov - n_oa_b - len(X_fam)])], axis=0)
    truth_oa, _ = compute_truth(_read_oa_cat, n_oa_b + len(X_oa_arr), q_oa_all, q_oa_vecs, device='cuda', ntop=(n_oa_b + len(X_oa_arr)) // 1000)

    oa_3seed = []
    for sd in (0, 1, 2):
        r = apply_arrival(
            X_oa_arr, C18_oa, W18_oa, rad18_oa, C15_oa, W15_oa,
            rcen_oa, rrad_oa, final_cfg, cos1_p01_oa, seed=sd, tag=f'oa4m-s{sd}',
            device='cuda', threads=12, rcen_t0=rcen_oa, rrad_t0=rrad_oa, rmass_t0=rmass_oa,
            prior_outskirt_islands=[], c_mass_cur=c_mass_oa, median_cos1_t0=med_cos1_oa,
            c15_radii=c15_rad_oa, c15_hub_r=c15_hub_oa,
        )
        pos_cat = np.concatenate([pos_base_oa, r['pos_arr']], axis=0)
        sc = score_map(pos_cat, q_oa_all, truth_oa, device='cuda', truth_n=n_oa_b)
        s_old = summarize(sc, np.arange(len(q_oa_all)) < 1024)
        s_fam = summarize(sc, (np.arange(len(q_oa_all)) >= 1024) & (np.arange(len(q_oa_all)) < 1536))
        s_nov = summarize(sc, np.arange(len(q_oa_all)) >= 1536)
        oa_3seed.append({'seed': sd, 'old': s_old, 'familiar': s_fam, 'novel': s_nov, 'meta': r['meta'], 'mode': r['outskirt_diag']['placement_mode'] if r['outskirt_diag'] else None})
        log(f'  [OA4M Dev 3-seed s{sd}] old w400={s_old["wide400"]} | fam w400={s_fam["wide400"]} | nov w15={s_nov["wide15"]} w400={s_nov["wide400"]} B15={s_nov["B15"]} mode={oa_3seed[-1]["mode"]}')
        del pos_cat, r
        lease.heartbeat()

    # Tier 1 MONET Dev 3-seed check
    t0_pos = np.load(T1 / 't0_pos.i32.npy')
    X_t1 = np.asarray(X_m1[t1_pos], dtype=np.float16)
    C15_t1 = _unit(np.load(T1 / 't0/c15.npy'))
    W15_t1 = np.load(T1 / 't0/w15_t0.npy').astype(np.float64)
    C18_t1 = _unit(np.load(T1 / 't0/c18.npy'))
    W18_t1 = np.load(T1 / 't0/w18_t0.npy').astype(np.float64)
    rad18_t1 = np.load(T1 / 't0/c18_radii.f32.npy')
    pos_t0 = np.load(T1 / 't0/pos_t0.f32.npy')
    rm_t0 = np.load(T1 / 't0/rooms_t0.npz')
    cos1_t0 = np.load(T1 / 't0/cos1_t0.f32.npy')
    c_mass_t0 = np.bincount(np.load(T1 / 't0/top15_t0.i32.npy', mmap_mode='r')[:, 0], minlength=len(C18_t1)).astype(np.int64)
    I15_t1_0 = np.load(T1 / 't1_on_t0_top15.i32.npy')
    S15_t1_0 = np.load(T1 / 't1_on_t0_sim15.f16.npy').astype(np.float32)
    q_concat = np.load(T1 / 'q_concat_pos.i32.npy')
    q_group = np.load(T1 / 'queries.npz')['q_group']
    truth_t1 = np.load(T1 / 'truth_full.i32.npy')
    c15_rad_t1, c15_hub_t1 = compute_c15_hub_stats(C15_t1, k=15, device='cuda')

    t1_3seed = []
    for sd in (0, 1, 2):
        r = apply_arrival(
            X_t1, C18_t1, W18_t1, rad18_t1, C15_t1, W15_t1,
            rm_t0['rcen'], rm_t0['rrad'], final_cfg, float(np.percentile(cos1_t0, 1.0)), seed=sd, tag=f't1-3s-s{sd}',
            I15_cur_pre=I15_t1_0, S15_cur_pre=S15_t1_0,
            device='cuda', threads=12, rcen_t0=rm_t0['rcen'], rrad_t0=rm_t0['rrad'], rmass_t0=rm_t0['rmass'],
            prior_outskirt_islands=[], c_mass_cur=c_mass_t0, median_cos1_t0=float(np.median(cos1_t0)),
            c15_radii=c15_rad_t1, c15_hub_r=c15_hub_t1,
        )
        pos_all = np.concatenate([pos_t0, r['pos_arr']], axis=0)
        sc = score_map(pos_all, q_concat, truth_t1, device='cuda', truth_n=len(t0_pos))
        s_old = summarize(sc, q_group == 0)
        s_fam = summarize(sc, (q_group == 1) | (q_group == 2))
        s_nov = summarize(sc, q_group >= 3)
        t1_3seed.append({'seed': sd, 'old': s_old, 'familiar': s_fam, 'novel': s_nov, 'meta': r['meta'], 'mode': r['outskirt_diag']['placement_mode'] if r['outskirt_diag'] else None})
        log(f'  [Tier1 Dev 3-seed s{sd}] old w400={s_old["wide400"]} | fam w400={s_fam["wide400"]} | nov w15={s_nov["wide15"]} w400={s_nov["wide400"]} B15={s_nov["B15"]}')
        del pos_all, r
        lease.heartbeat()

    res = {
        'openalex4m_split': {'n_base': len(base_idx), 'n_familiar': len(fam_idx), 'n_novel': len(nov_idx), 'withheld_domains': withheld_doms, 'median_cos1_oa': round(med_cos1_oa, 5), 'median_cos1_monet': round(med_cos1_m, 5)},
        'margin_sweep': margin_sweep,
        'decision': {'fit_all_margin_mode': chosen_margin_mode, 'fit_all_margin': chosen_margin_val, 'raw_failed_rule': raw_fails},
        'openalex4m_3seed': oa_3seed,
        'tier1_monet_3seed': t1_3seed,
    }
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


def main():
    S3_OUT.mkdir(parents=True, exist_ok=True)
    with GpuLease('rv2-s3-ablations', 'Stage S3.2 Dev ablations (S3-A, S3-B1, S3-B2, S3-C)', vram_gb=22.0, est_hours=1.0) as lease:
        s3a = run_s3a_clumping(lease)
        clump_mode = s3a['decision']['chosen_clump_mode']

        s3b1 = run_s3b1_surgery(lease, clump_mode=clump_mode)
        relax_steps = s3b1['decision']['interior_anchor_relax_steps']

        s3b2 = run_s3b2_nested(lease, clump_mode=clump_mode)
        s3c = run_s3c_text_and_3seed(lease, clump_mode=clump_mode, relax_steps=relax_steps)

        summary = {
            'stage': 's3_2_dev_ablations',
            's3a_clumping': s3a,
            's3b1_surgery': s3b1,
            's3b2_nested': s3b2,
            's3c_text_3seed': s3c,
            'frozen_v2_choices': {
                'top_layout': 'dreams_opentsne',
                'top_perplexity': 30.0,
                'top_dreams_lam': 0.03,
                'clump_mode': clump_mode,
                'interior_anchor_relax_steps': relax_steps,
                'adopt_nested_4m': s3b2['decision']['adopt_nested_4m'],
                'fit_all_margin_mode': s3c['decision']['fit_all_margin_mode'],
                'fit_all_margin': s3c['decision']['fit_all_margin'],
                'outskirt_scale_invariant': True,
                'per_component_routing': True,
                'hubness_aware_outskirts': True,
                'overload_child_split': True,
                'prescreen_500k': True,
            },
        }
        write_json_provenance(S3_OUT / 'summary.json', summary)
        log('Stage S3.2 complete! Frozen v2 choices:', summary['frozen_v2_choices'])


if __name__ == '__main__':
    main()
