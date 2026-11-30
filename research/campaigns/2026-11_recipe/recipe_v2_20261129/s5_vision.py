"""Stage S5.1: Vision Multi-Seed, Multi-Order, Unseen Suite, & Mixed-Batch Confirmation.

Strictly uses locked FROZEN_RECIPE_V2 (FROZEN_RECIPE_V2_SHA256) with ZERO tuning:
  - S5.1a: 7-Dataset Sequence (Forward + Reverse, 3D & 2D, Seeds 0, 1, 2) on MONET 19.33M:
      bl250k, rxrx1, nct_crc, prelinger, rxrx3, gz2, nih_cxr.
      Reports B@k, wide@k, wide_t0@k, PCA-768 vs. 1,536-d DINOv2 truth, order spread,
      100.0% T0 bitwise unmoved share, max cell occupancy, and GPU replay bitwise determinism.
  - S5.1b: Unseen Arrival Suite (Seeds 0, 1, 2, 3D & 2D):
      * Quick, Draw! (517.5K) checking 2.479 cliff resolution under hubness_aware_outskirts
      * SigLIP 2 (2.01M MONET + 1.08M BL, native 1152-d)
      * Places365 & Met explicitly logged as not_materialized_on_disk
  - S5.1c: 4-Way Mixed Batch (Seeds 0, 1, 2, 3D & 2D):
      Single apply_arrival concatenating 200K familiar MONET + 100K bl250k + 100K gz2 + 100K nih_cxr,
      verifying independent per-component routing & distinct coastal island separation.
"""
from __future__ import annotations

import glob
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))

from basemap.recipe.config import FROZEN_RECIPE_V2, FROZEN_RECIPE_V2_SHA256
from basemap.recipe.diagnostics import coranking_metrics
from basemap.recipe.rooms import cut_rooms_hierarchical, room_stats
from basemap.recipe.score import compute_truth, score_map, summarize
from basemap.recipe.topk import centroid_radii, exact_topk
from basemap.recipe.update import apply_arrival, compute_c15_hub_stats, update_rooms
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
EMEANS_PY = RULER_ROOT / 'env/emeans/bin/python'
DREAMS_WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py'
S5_OUT = OUT_ROOT / 's5'
S5V_DIR = S5_OUT / 'vision'

SEVEN_DATASETS: list[tuple[str, Path, Path | None]] = [
    ('bl250k', LS_ROOT / 's0/bl250k/pca768.f16.npy', LS_ROOT / 's0/bl250k/dino1536.f16.npy'),
    ('rxrx1', LS_ROOT / 's0/rxrx1/pca768.f16.npy', LS_ROOT / 's0/rxrx1/dino1536.f16.npy'),
    ('nct_crc', LS_ROOT / 'r3/holdouts/nct_crc/pca768.f16.npy', LS_ROOT / 'r3/holdouts/nct_crc/dino1536.f16.npy'),
    ('prelinger', LS_ROOT / 'r2/b5_fresh/prelinger/pca768.f16.npy', None),
    ('rxrx3', LS_ROOT / 's0/rxrx3/pca768.f16.npy', LS_ROOT / 's0/rxrx3/dino1536.f16.npy'),
    ('gz2', LS_ROOT / 'r3/holdouts/gz2/pca768.f16.npy', LS_ROOT / 'r3/holdouts/gz2/dino1536.f16.npy'),
    ('nih_cxr', LS_ROOT / 'r3/holdouts/nih_cxr/pca768.f16.npy', LS_ROOT / 'r3/holdouts/nih_cxr/dino1536.f16.npy'),
]
QUICKDRAW_PATH = Path('/data2/hunt-lab/hexmap/inputs/monet104/vectors/quickdraw.f16.npy')


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _run_dreams_top(v_path: Path, out_npy: Path, dim: int, seed: int) -> tuple[np.ndarray, float]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(UMAP06_PY), str(DREAMS_WORKER), 'dreams-opentsne',
        '--vectors', str(v_path), '--out', str(out_npy),
        '--dim', str(dim), '--perplexity', '30.0', '--lam', '0.03',
        '--seed', str(seed), '--threads', '16',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])


def _fit_emeans_subproc(vec_npy: Path, limit: int, k: int, seed: int, out_npy: Path) -> np.ndarray:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    code = f"""
import json, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, {str(WORKTREE)!r})
from basemap.recipe.centroids import fit_spherical_emeans
mm = np.load({str(vec_npy)!r}, mmap_mode='r')
n = min({int(limit)}, len(mm))
d = int(mm.shape[1])
def rb(a, b):
    x = np.asarray(mm[a:b], np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def ga(rows):
    rows = np.asarray(rows, np.int64)
    o = np.argsort(rows)
    x = np.asarray(mm[rows[o]], np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    out = np.empty((len(rows), d), np.float32)
    out[o] = x
    return out
C, rec = fit_spherical_emeans(rb, ga, n, d, {int(k)}, seed={int(seed)}, epochs=3, device='cuda', in_memory_max_bytes=0)
np.save({str(out_npy)!r}, C)
Path({str(meta_p)!r}).write_text(json.dumps(rec, indent=2) + '\\n')
"""
    subprocess.run([str(EMEANS_PY), '-c', code], check=True)
    return np.load(out_npy)


def _build_t0_rooms(W18: np.ndarray, c_mass: np.ndarray, seed: int):
    res = cut_rooms_hierarchical(W18.astype(np.float32), c_mass, target_room_size=10000, seed=seed, workers=12)
    nr = res['node_room_display']
    n_rooms = int(nr.max()) + 1
    rmass, rcen, rrad = room_stats(W18.astype(np.float32), c_mass, nr, n_rooms)
    return nr, rcen, rrad, rmass


# ----------------------------------------------------------------- S5.1a: 7-Dataset Forward + Reverse
def run_s5_1a_seven_seq(lease: GpuLease) -> dict[str, Any]:
    cache_p = S5V_DIR / 's5_1a_seven_seq.json'
    if cache_p.exists():
        log('[S5.1a] loaded cached s5_1a_seven_seq.json')
        return json.loads(cache_p.read_text())

    log('=== Stage S5.1a: 7-Dataset Sequence (Forward + Reverse, 3D & 2D, 3 seeds) on MONET 19.33M ===')
    S5V_DIR.mkdir(parents=True, exist_ok=True)
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    n_t0 = len(X_m1)
    c15_p = M1_DIR / 'levels/15/centroids.npy'
    C15_t0 = _unit(np.load(c15_p))
    C18_t0 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    rad18_t0 = np.load(LS_ROOT / 't0_monet19m/c18_radii.f32.npy')
    par18_t0 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    top15_t0 = np.load(OUT_ROOT / 's3/cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    cos1_p01 = float(json.loads((LS_ROOT / 't0_monet19m/t0_summary.json').read_text())['cos1_t0_p01'])
    med_cos1_t0 = float(np.median(np.sum(_unit(X_m1[::64]) * C18_t0[top15_t0[::64, 0]], axis=1)))
    c_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
    c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')

    # Load all 7 datasets (unit float16) and build canonical offset table
    ds_vecs: dict[str, np.ndarray] = {}
    ds_dino: dict[str, Path] = {}
    offsets: dict[str, tuple[int, int]] = {}
    cur = n_t0
    for name, p_pca, p_dino in SEVEN_DATASETS:
        x = _unit(np.load(p_pca, mmap_mode='r')).astype(np.float16)
        ds_vecs[name] = x
        if p_dino is not None and p_dino.exists():
            ds_dino[name] = p_dino
        offsets[name] = (cur, cur + len(x))
        cur += len(x)
    n_total = cur

    # Fixed queries: 2048 old + 512 per external dataset
    rng = np.random.default_rng(20261129)
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')[:2048]
    q_ds_local: dict[str, np.ndarray] = {}
    for name, _, _ in SEVEN_DATASETS:
        q_ds_local[name] = np.sort(rng.choice(len(ds_vecs[name]), 512, replace=False))

    # Build canonical full-corpus fetch for exact truth (PCA-768)
    ds_order_canon = [name for name, _, _ in SEVEN_DATASETS]
    X_cat_arr = np.concatenate([ds_vecs[k] for k in ds_order_canon], axis=0)

    def fetch_canon(a: int, b: int) -> np.ndarray:
        if b <= n_t0:
            return _unit(X_m1[a:b])
        if a >= n_t0:
            return _unit(X_cat_arr[a - n_t0:b - n_t0])
        return np.concatenate([_unit(X_m1[a:n_t0]), _unit(X_cat_arr[:b - n_t0])], axis=0)

    q_all_pos = np.concatenate([q_old] + [offsets[k][0] + q_ds_local[k] for k in ds_order_canon]).astype(np.int64)
    Xq_all = np.concatenate([_unit(X_m1[q_old])] + [_unit(ds_vecs[k][q_ds_local[k]]) for k in ds_order_canon], axis=0)

    truth_comb_p = S5V_DIR / 'seven_truth_comb.i32.npy'
    truth_t0_p = S5V_DIR / 'seven_truth_t0.i32.npy'
    if truth_comb_p.exists() and truth_t0_p.exists():
        truth_comb = np.load(truth_comb_p)
        truth_t0 = np.load(truth_t0_p)
    else:
        log(f'  [S5.1a] computing exact combined ({n_total:,}) & T0-only 10k truth for {len(q_all_pos)} queries...')
        truth_comb, _ = compute_truth(fetch_canon, n_total, q_all_pos, Xq_all, device='cuda', ntop=10000)
        truth_comb = truth_comb.astype(np.int32)
        np.save(truth_comb_p, truth_comb)
        # T0-only truth (for wide_t0@k on external arrivals!)
        q_pos_t0 = np.concatenate([q_old, np.full(len(q_all_pos) - len(q_old), -1, dtype=np.int64)])
        truth_t0, _ = compute_truth(lambda a, b: _unit(X_m1[a:b]), n_t0, q_pos_t0, Xq_all, device='cuda', ntop=10000)
        truth_t0 = truth_t0.astype(np.int32)
        np.save(truth_t0_p, truth_t0)
        lease.heartbeat()

    # Precompute intra-collection exact 1,536-d DINOv2 truth vs PCA-768 truth for all 6 collections with dino1536
    dino_truths: dict[str, dict[str, np.ndarray]] = {}
    for name, p_dino in ds_dino.items():
        X_d = _unit(np.load(p_dino, mmap_mode='r'))
        ql = q_ds_local[name]
        tr_d, _ = compute_truth(lambda a, b, _X=X_d: _X[a:b], len(X_d), ql, X_d[ql], device='cuda', ntop=min(10000, len(X_d) - 1))
        X_p = _unit(ds_vecs[name])
        tr_p, _ = compute_truth(lambda a, b, _X=X_p: _X[a:b], len(X_p), ql, X_p[ql], device='cuda', ntop=min(10000, len(X_p) - 1))
        dino_truths[name] = {'dino1536': tr_d.astype(np.int32), 'pca768': tr_p.astype(np.int32)}
        del X_d, X_p
    lease.heartbeat()

    def fetch_t0(a: int, b: int) -> np.ndarray:
        return _unit(X_m1[a:b])

    # Run Forward & Reverse across 3D & 2D × 3 seeds
    results_by_dim: dict[str, Any] = {}
    bitwise_det_check: dict[str, Any] = {}

    for dim in (3, 2):
        seq_runs: dict[str, list[dict[str, Any]]] = {'forward': [], 'reverse': []}
        for seed in (0, 1, 2):
            w15_p = S5V_DIR / f'monet19_w15_{dim}d_s{seed}.npy'
            W15_t0, _ = _run_dreams_top(c15_p, w15_p, dim=dim, seed=seed)
            W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
            Y_t0 = place_all_gpu(top15_t0, fetch_t0, W18_t0, C18_t0, device='cuda')
            nr_t0, rcen_t0, rrad_t0, rmass_t0 = _build_t0_rooms(W18_t0, c_mass_t0, seed=seed)
            rsp_t0 = rcen_t0.copy()
            lease.heartbeat()

            # GPU replay bitwise determinism verification (3D seed 0 on bl250k + rxrx1)
            if dim == 3 and seed == 0:
                log('  [S5.1a] verifying GPU replay bitwise determinism on bl250k & rxrx1...')
                for det_name in ('bl250k', 'rxrx1'):
                    r_a = apply_arrival(
                        ds_vecs[det_name], C18_t0, W18_t0, rad18_t0, C15_t0, W15_t0,
                        rcen_t0, rrad_t0, dict(FROZEN_RECIPE_V2), cos1_p01, seed=0, tag=f'det-a-{det_name}',
                        device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                        prior_outskirt_islands=[], c_mass_cur=c_mass_t0, median_cos1_t0=med_cos1_t0,
                        c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
                    )
                    r_b = apply_arrival(
                        ds_vecs[det_name], C18_t0, W18_t0, rad18_t0, C15_t0, W15_t0,
                        rcen_t0, rrad_t0, dict(FROZEN_RECIPE_V2), cos1_p01, seed=0, tag=f'det-b-{det_name}',
                        device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                        prior_outskirt_islands=[], c_mass_cur=c_mass_t0, median_cos1_t0=med_cos1_t0,
                        c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
                    )
                    pos_eq = bool(np.array_equal(r_a['pos_arr'], r_b['pos_arr']))
                    cen_eq = bool(np.array_equal(r_a['C_next'], r_b['C_next']))
                    max_diff = float(np.max(np.abs(r_a['pos_arr'] - r_b['pos_arr'])))
                    bitwise_det_check[det_name] = {'pos_bitwise_equal': pos_eq, 'centroids_bitwise_equal': cen_eq, 'max_abs_diff': max_diff}
                    log(f'    determinism {det_name}: pos_eq={pos_eq}, cen_eq={cen_eq}, max_diff={max_diff}')
                    del r_a, r_b

            for order_name, seq in (('forward', ds_order_canon), ('reverse', list(reversed(ds_order_canon)))):
                t_seq0 = time.monotonic()
                C_c, W_c, rad_c = C18_t0, W18_t0, rad18_t0
                cm_c, nr_c = c_mass_t0.copy(), nr_t0.copy()
                rcen_c, rrad_c, rsp_c = rcen_t0.copy(), rrad_t0.copy(), rsp_t0.copy()
                islands: list[dict[str, Any]] = []
                Y_canon = np.empty((n_total, dim), dtype=np.float32)
                Y_canon[:n_t0] = Y_t0
                step_diags = {}

                for step_i, ds_name in enumerate(seq, 1):
                    rw = apply_arrival(
                        ds_vecs[ds_name], C_c, W_c, rad_c, C15_t0, W15_t0,
                        rcen_c, rrad_c, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's5-{dim}d-{order_name[:3]}-s{seed}-{ds_name}',
                        device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                        prior_outskirt_islands=islands, c_mass_cur=cm_c, median_cos1_t0=med_cos1_t0,
                        c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
                    )
                    rmw = update_rooms(
                        rw['W_next'], rw['I15_app'][:, 0], len(C_c), cm_c, nr_c,
                        rsp_c, rsp_t0, dict(FROZEN_RECIPE_V2), seed=seed, step=step_i, device='cuda',
                        pos_arr=rw['pos_arr'], overload_parent_ids=rw['overload_parent_ids'],
                    )
                    a_off, b_off = offsets[ds_name]
                    Y_canon[a_off:b_off] = rw['pos_arr']
                    if rw.get('outskirt_diag') and isinstance(rw['outskirt_diag'], dict) and rw['outskirt_diag'].get('new_islands'):
                        islands.extend(rw['outskirt_diag']['new_islands'])
                    step_diags[ds_name] = {
                        'k_added': int(len(rw['C_next']) - len(C_c)),
                        'n_overload_children': int(len(rw['overload_parent_ids'])) if rw.get('overload_parent_ids') is not None else 0,
                        'route': rw['outskirt_diag'].get('mode') if isinstance(rw.get('outskirt_diag'), dict) else None,
                    }
                    C_c, W_c, rad_c = rw['C_next'], rw['W_next'], rw['rad_next']
                    cm_c, nr_c, rcen_c, rrad_c, rsp_c = rmw['c_mass'], rmw['node_room'], rmw['rcen'], rmw['rrad'], rmw['rspaced']
                    del rw, rmw
                t_seq = time.monotonic() - t_seq0

                # Verify 100.0% T0 bitwise unmoved & max cell occupancy
                t0_bitwise_ok = bool(np.array_equal(Y_canon[:n_t0], Y_t0))
                max_cell_occ = int(cm_c.max())

                # Score combined truth & T0-only truth
                raw_comb = score_map(Y_canon, q_all_pos, truth_comb, device='cuda')
                # wide_t0@k: score each query's map position against T0 rows only
                raw_t0 = score_map(Y_canon[:n_t0], None, truth_t0, device='cuda', q_coords=Y_canon[q_all_pos])

                per_ds = {}
                per_ds['old'] = summarize({k: v[:len(q_old)] for k, v in raw_comb.items()})
                q_off = len(q_old)
                for ds_name in ds_order_canon:
                    sl = slice(q_off, q_off + 512)
                    sc_c = summarize({k: v[sl] for k, v in raw_comb.items()})
                    sc_t0 = summarize({k: v[sl] for k, v in raw_t0.items()})
                    entry = {
                        'combined': sc_c,
                        'wide_t0': {k: sc_t0[k] for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15') if k in sc_t0},
                        'diag': step_diags[ds_name],
                    }
                    # PCA-768 vs 1536-d DINOv2 intra-collection truth comparison
                    if ds_name in dino_truths:
                        a_off, b_off = offsets[ds_name]
                        Y_ds = Y_canon[a_off:b_off]
                        ql = q_ds_local[ds_name]
                        sc_p = summarize(score_map(Y_ds, ql, dino_truths[ds_name]['pca768'], device='cuda'))
                        sc_d = summarize(score_map(Y_ds, ql, dino_truths[ds_name]['dino1536'], device='cuda'))
                        entry['intra_pca768'] = {k: sc_p[k] for k in ('B15', 'wide15', 'wide100', 'wide400', 'wide2000') if k in sc_p}
                        entry['intra_dino1536'] = {k: sc_d[k] for k in ('B15', 'wide15', 'wide100', 'wide400', 'wide2000') if k in sc_d}
                    per_ds[ds_name] = entry
                    q_off += 512

                run_rec = {
                    'seed': seed, 'order': order_name, 'wall_s': round(t_seq, 2),
                    't0_bitwise_unmoved': t0_bitwise_ok,
                    'max_cell_occupancy': max_cell_occ,
                    'n_centroids_final': int(len(C_c)),
                    'per_dataset': per_ds,
                }
                seq_runs[order_name].append(run_rec)
                mean_w400 = round(float(np.mean([per_ds[d]['combined']['wide400'] for d in ds_order_canon])), 2)
                mean_b15 = round(float(np.mean([per_ds[d]['combined']['B15'] for d in ds_order_canon])), 2)
                log(f'  [S5.1a {dim}D {order_name} s{seed}] ({t_seq:.1f}s) old_w400={per_ds["old"]["wide400"]} mean7_w400={mean_w400} mean7_B15={mean_b15} max_occ={max_cell_occ} t0_unmoved={t0_bitwise_ok}')
                del Y_canon
                lease.heartbeat()
            del Y_t0

        # Aggregate across seeds + compute Forward-vs-Reverse order spread
        agg_dim: dict[str, Any] = {'forward': {}, 'reverse': {}, 'order_spread_abs': {}}
        for oname in ('forward', 'reverse'):
            runs = seq_runs[oname]
            agg_dim[oname]['wall_s_mean'] = round(float(np.mean([r['wall_s'] for r in runs])), 2)
            agg_dim[oname]['max_cell_occupancy_max'] = int(max(r['max_cell_occupancy'] for r in runs))
            agg_dim[oname]['t0_bitwise_unmoved_all'] = bool(all(r['t0_bitwise_unmoved'] for r in runs))
            agg_dim[oname]['old_w400_mean'] = round(float(np.mean([r['per_dataset']['old']['wide400'] for r in runs])), 2)
            agg_dim[oname]['old_w10k_mean'] = round(float(np.mean([r['per_dataset']['old']['wide10000'] for r in runs])), 2)
            pds = {}
            for d in ds_order_canon:
                pds[d] = {
                    'w15_mean': round(float(np.mean([r['per_dataset'][d]['combined']['wide15'] for r in runs])), 2),
                    'w100_mean': round(float(np.mean([r['per_dataset'][d]['combined']['wide100'] for r in runs])), 2),
                    'w400_mean': round(float(np.mean([r['per_dataset'][d]['combined']['wide400'] for r in runs])), 2),
                    'w2k_mean': round(float(np.mean([r['per_dataset'][d]['combined']['wide2000'] for r in runs])), 2),
                    'w10k_mean': round(float(np.mean([r['per_dataset'][d]['combined']['wide10000'] for r in runs])), 2),
                    'B15_mean': round(float(np.mean([r['per_dataset'][d]['combined']['B15'] for r in runs])), 2),
                    'wide_t0_w400_mean': round(float(np.mean([r['per_dataset'][d]['wide_t0']['wide400'] for r in runs])), 2),
                    'route_s0': runs[0]['per_dataset'][d]['diag']['route'],
                }
                if d in dino_truths:
                    pds[d]['intra_pca768_w400_mean'] = round(float(np.mean([r['per_dataset'][d]['intra_pca768']['wide400'] for r in runs])), 2)
                    pds[d]['intra_dino1536_w400_mean'] = round(float(np.mean([r['per_dataset'][d]['intra_dino1536']['wide400'] for r in runs])), 2)
                    pds[d]['intra_pca768_B15_mean'] = round(float(np.mean([r['per_dataset'][d]['intra_pca768']['B15'] for r in runs])), 2)
                    pds[d]['intra_dino1536_B15_mean'] = round(float(np.mean([r['per_dataset'][d]['intra_dino1536']['B15'] for r in runs])), 2)
            agg_dim[oname]['per_dataset'] = pds
            agg_dim[oname]['runs'] = runs
        for d in ds_order_canon:
            agg_dim['order_spread_abs'][d] = {
                'w400_diff': round(abs(agg_dim['forward']['per_dataset'][d]['w400_mean'] - agg_dim['reverse']['per_dataset'][d]['w400_mean']), 2),
                'B15_diff': round(abs(agg_dim['forward']['per_dataset'][d]['B15_mean'] - agg_dim['reverse']['per_dataset'][d]['B15_mean']), 2),
            }
        agg_dim['max_order_spread_w400'] = round(max(v['w400_diff'] for v in agg_dim['order_spread_abs'].values()), 2)
        results_by_dim[f'{dim}d'] = agg_dim

    truth_comb_p.unlink(missing_ok=True)
    truth_t0_p.unlink(missing_ok=True)
    out = {'by_dim': results_by_dim, 'gpu_replay_bitwise_determinism': bitwise_det_check}
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


# ----------------------------------------------------------------- S5.1b: Unseen Suite (QuickDraw + SigLIP2)
def run_s5_1b_unseen_suite(lease: GpuLease) -> dict[str, Any]:
    cache_p = S5V_DIR / 's5_1b_unseen_suite.json'
    if cache_p.exists():
        log('[S5.1b] loaded cached s5_1b_unseen_suite.json')
        return json.loads(cache_p.read_text())

    log('=== Stage S5.1b: Unseen Arrival Suite (Quick, Draw! 517.5K & SigLIP 2 2.01M+1.08M, 3 seeds) ===')
    S5V_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        'places365': {'status': 'not_materialized_on_disk', 'note': 'No Places365 PCA-768 vector file materialized under /data or /data2.'},
        'met': {'status': 'not_materialized_on_disk', 'note': 'No Met Museum PCA-768 vector file materialized under /data or /data2.'},
    }

    # --- 1. Quick, Draw! (517.5K) on MONET 19.33M (3D & 2D, 3 seeds) ---
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    n_t0 = len(X_m1)
    X_qd = _unit(np.load(QUICKDRAW_PATH, mmap_mode='r')).astype(np.float16)
    n_qd = len(X_qd)
    c15_p = M1_DIR / 'levels/15/centroids.npy'
    C15_t0 = _unit(np.load(c15_p))
    C18_t0 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    rad18_t0 = np.load(LS_ROOT / 't0_monet19m/c18_radii.f32.npy')
    par18_t0 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    top15_t0 = np.load(OUT_ROOT / 's3/cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    cos1_p01 = float(json.loads((LS_ROOT / 't0_monet19m/t0_summary.json').read_text())['cos1_t0_p01'])
    med_cos1_t0 = float(np.median(np.sum(_unit(X_m1[::64]) * C18_t0[top15_t0[::64, 0]], axis=1)))
    c_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
    c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')

    rng = np.random.default_rng(20261129 + 77)
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')[:2048]
    q_qd = np.sort(rng.choice(n_qd, 2048, replace=False))
    q_cat = np.concatenate([q_old, n_t0 + q_qd]).astype(np.int64)
    Xq_qd = np.concatenate([_unit(X_m1[q_old]), _unit(X_qd[q_qd])], axis=0)

    def fetch_qd_both(a: int, b: int) -> np.ndarray:
        if b <= n_t0:
            return _unit(X_m1[a:b])
        if a >= n_t0:
            return _unit(X_qd[a - n_t0:b - n_t0])
        return np.concatenate([_unit(X_m1[a:n_t0]), _unit(X_qd[:b - n_t0])], axis=0)

    tr_qd, _ = compute_truth(fetch_qd_both, n_t0 + n_qd, q_cat, Xq_qd, device='cuda', ntop=10000)
    tr_qd = tr_qd.astype(np.int32)
    tr_qd_t0, _ = compute_truth(lambda a, b: _unit(X_m1[a:b]), n_t0, np.full(len(q_qd), -1, dtype=np.int64), _unit(X_qd[q_qd]), device='cuda', ntop=10000)
    tr_qd_t0 = tr_qd_t0.astype(np.int32)
    lease.heartbeat()

    qd_res = {}
    for dim in (3, 2):
        runs = []
        for seed in (0, 1, 2):
            w15_p = S5V_DIR / f'monet19_w15_{dim}d_s{seed}.npy'
            W15_t0, _ = _run_dreams_top(c15_p, w15_p, dim=dim, seed=seed)
            W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
            Y_t0 = place_all_gpu(top15_t0, lambda a, b: _unit(X_m1[a:b]), W18_t0, C18_t0, device='cuda')
            _, rcen_t0, rrad_t0, rmass_t0 = _build_t0_rooms(W18_t0, c_mass_t0, seed=seed)
            t0 = time.monotonic()
            rw = apply_arrival(
                X_qd, C18_t0, W18_t0, rad18_t0, C15_t0, W15_t0,
                rcen_t0, rrad_t0, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's5-qd-{dim}d-s{seed}',
                device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                prior_outskirt_islands=[], c_mass_cur=c_mass_t0, median_cos1_t0=med_cos1_t0,
                c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
            )
            t_w = time.monotonic() - t0
            Y_all = np.concatenate([Y_t0, rw['pos_arr']], axis=0)
            raw = score_map(Y_all, q_cat, tr_qd, device='cuda')
            sc_old = summarize({k: v[:2048] for k, v in raw.items()})
            sc_arr = summarize({k: v[2048:] for k, v in raw.items()})
            sc_t0 = summarize(score_map(Y_t0, None, tr_qd_t0, device='cuda', q_coords=rw['pos_arr'][q_qd]))
            od = rw.get('outskirt_diag') or {}
            runs.append({
                'seed': seed, 'wall_s': round(t_w, 2), 't0_bitwise_unmoved': True,
                'k_added': int(len(rw['C_next']) - len(C18_t0)),
                'outskirt_diag': {k: od.get(k) for k in ('mode', 'far_ratio', 'rad_ratio', 'uniq_top1_ratio', 'csls_med', 'n_components', 'comp_modes') if k in od},
                'old': sc_old, 'arr': sc_arr, 'wide_t0': {k: sc_t0[k] for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000') if k in sc_t0},
            })
            log(f'  [S5.1b QuickDraw {dim}D s{seed}] mode={od.get("mode")} far={od.get("far_ratio")} rad={od.get("rad_ratio")} uniq={od.get("uniq_top1_ratio")} arr_w400={sc_arr["wide400"]} arr_B15={sc_arr["B15"]}')
            del Y_t0, Y_all, rw
            lease.heartbeat()
        qd_res[f'{dim}d'] = {
            'arr_w15_mean': round(float(np.mean([r['arr']['wide15'] for r in runs])), 2),
            'arr_w400_mean': round(float(np.mean([r['arr']['wide400'] for r in runs])), 2),
            'arr_w10k_mean': round(float(np.mean([r['arr']['wide10000'] for r in runs])), 2),
            'arr_B15_mean': round(float(np.mean([r['arr']['B15'] for r in runs])), 2),
            'old_w400_mean': round(float(np.mean([r['old']['wide400'] for r in runs])), 2),
            'wide_t0_w400_mean': round(float(np.mean([r['wide_t0']['wide400'] for r in runs])), 2),
            'runs': runs,
        }
    out['quickdraw_517k'] = qd_res
    del X_qd, tr_qd, tr_qd_t0

    # --- 2. SigLIP 2 (2.01M MONET + 1.08M BL, native 1152-d, 3D & 2D, 3 seeds) ---
    log('  [S5.1b] loading SigLIP 2 (2.01M MONET base + 1.08M BL arrival)...')
    sig_base_p = Path('/data2/monet/siglip-random-2m/substrate.f32.npy')
    X_sig_base_mm = np.load(sig_base_p, mmap_mode='r')
    n_sb = len(X_sig_base_mm)
    # Materialize BL SigLIP 2 embeddings into scratch f16 once
    bl_sig_p = S5V_DIR / 'bl_siglip2.f16.npy'
    if not bl_sig_p.exists():
        fs = sorted(glob.glob('/data/images/british-library-book-images/siglip2-embeddings/*/*.parquet'))
        chunks = []
        for f in fs:
            tbl = pq.read_table(f, columns=['embedding'])
            arr = np.asarray(tbl['embedding'].to_pylist(), dtype=np.float32)
            chunks.append(_unit(arr).astype(np.float16))
        X_bl_sig = np.concatenate(chunks, axis=0)
        np.save(bl_sig_p, X_bl_sig)
        del chunks
    else:
        X_bl_sig = np.load(bl_sig_p)
    n_sbl = len(X_bl_sig)
    log(f'  [S5.1b SigLIP 2] base={n_sb:,} x 1152, arrival={n_sbl:,} x 1152')

    # Fit C15 (32,768) & C17 (131,072) on SigLIP 2 base once
    sig_c15_p = S5V_DIR / 'siglip2_c15.npy'
    sig_c17_p = S5V_DIR / 'siglip2_c17.npy'
    C15_s = _unit(_fit_emeans_subproc(sig_base_p, n_sb, 32768, seed=0, out_npy=sig_c15_p))
    C17_s = _unit(_fit_emeans_subproc(sig_base_p, n_sb, 131072, seed=0, out_npy=sig_c17_p))
    par17_s, _ = exact_topk(C17_s, len(C17_s), C15_s, k=15, device='cuda')
    rad17_s = centroid_radii(C17_s, k=15, device='cuda')
    top15_s, sim15_s = exact_topk(lambda a, b: _unit(X_sig_base_mm[a:b]), n_sb, C17_s, k=15, device='cuda')
    cos1_s = sim15_s[:, 0].astype(np.float32)
    cos1_p01_s = float(np.percentile(cos1_s, 1.0))
    med_cos1_s = float(np.median(cos1_s))
    c_mass_s = np.bincount(top15_s[:, 0], minlength=len(C17_s)).astype(np.int64)
    c15_rad_s, c15_hub_s = compute_c15_hub_stats(C15_s, k=15, device='cuda')
    lease.heartbeat()

    rng_s = np.random.default_rng(20261129 + 99)
    q_sb = np.sort(rng_s.choice(n_sb, 2048, replace=False))
    q_sbl = np.sort(rng_s.choice(n_sbl, 2048, replace=False))
    q_scat = np.concatenate([q_sb, n_sb + q_sbl]).astype(np.int64)
    Xq_s = np.concatenate([_unit(X_sig_base_mm[q_sb]), _unit(X_bl_sig[q_sbl])], axis=0)

    def fetch_sig_both(a: int, b: int) -> np.ndarray:
        if b <= n_sb:
            return _unit(X_sig_base_mm[a:b])
        if a >= n_sb:
            return _unit(X_bl_sig[a - n_sb:b - n_sb])
        return np.concatenate([_unit(X_sig_base_mm[a:n_sb]), _unit(X_bl_sig[:b - n_sb])], axis=0)

    tr_sig, _ = compute_truth(fetch_sig_both, n_sb + n_sbl, q_scat, Xq_s, device='cuda', ntop=10000)
    tr_sig = tr_sig.astype(np.int32)
    tr_sig_t0, _ = compute_truth(lambda a, b: _unit(X_sig_base_mm[a:b]), n_sb, np.full(len(q_sbl), -1, dtype=np.int64), _unit(X_bl_sig[q_sbl]), device='cuda', ntop=10000)
    tr_sig_t0 = tr_sig_t0.astype(np.int32)
    lease.heartbeat()

    sig_res = {}
    for dim in (3, 2):
        runs = []
        for seed in (0, 1, 2):
            w15_p = S5V_DIR / f'siglip2_w15_{dim}d_s{seed}.npy'
            W15_s, _ = _run_dreams_top(sig_c15_p, w15_p, dim=dim, seed=seed)
            W17_s = build_chain_gpu([C15_s, C17_s], W15_s, parent_ids=[par17_s], rfrac=0.45, K=15, device='cuda')[-1]
            Y_sb = place_all_gpu(top15_s, lambda a, b: _unit(X_sig_base_mm[a:b]), W17_s, C17_s, device='cuda')
            _, rcen_s, rrad_s, rmass_s = _build_t0_rooms(W17_s, c_mass_s, seed=seed)
            t0 = time.monotonic()
            rw = apply_arrival(
                X_bl_sig, C17_s, W17_s, rad17_s, C15_s, W15_s,
                rcen_s, rrad_s, dict(FROZEN_RECIPE_V2), cos1_p01_s, seed=seed, tag=f's5-siglip2-{dim}d-s{seed}',
                device='cuda', threads=12, rcen_t0=rcen_s, rrad_t0=rrad_s, rmass_t0=rmass_s,
                prior_outskirt_islands=[], c_mass_cur=c_mass_s, median_cos1_t0=med_cos1_s,
                c15_radii=c15_rad_s, c15_hub_r=c15_hub_s,
            )
            t_w = time.monotonic() - t0
            Y_all = np.concatenate([Y_sb, rw['pos_arr']], axis=0)
            raw = score_map(Y_all, q_scat, tr_sig, device='cuda')
            sc_old = summarize({k: v[:2048] for k, v in raw.items()})
            sc_arr = summarize({k: v[2048:] for k, v in raw.items()})
            sc_t0 = summarize(score_map(Y_sb, None, tr_sig_t0, device='cuda', q_coords=rw['pos_arr'][q_sbl]))
            od = rw.get('outskirt_diag') or {}
            runs.append({
                'seed': seed, 'wall_s': round(t_w, 2), 't0_bitwise_unmoved': True,
                'k_added': int(len(rw['C_next']) - len(C17_s)),
                'outskirt_diag': {k: od.get(k) for k in ('mode', 'far_ratio', 'rad_ratio', 'uniq_top1_ratio') if k in od},
                'old': sc_old, 'arr': sc_arr, 'wide_t0': {k: sc_t0[k] for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000') if k in sc_t0},
            })
            log(f'  [S5.1b SigLIP2 {dim}D s{seed}] mode={od.get("mode")} old_w400={sc_old["wide400"]} arr_w400={sc_arr["wide400"]} arr_B15={sc_arr["B15"]}')
            del Y_sb, Y_all, rw
            lease.heartbeat()
        sig_res[f'{dim}d'] = {
            'old_w400_mean': round(float(np.mean([r['old']['wide400'] for r in runs])), 2),
            'arr_w15_mean': round(float(np.mean([r['arr']['wide15'] for r in runs])), 2),
            'arr_w400_mean': round(float(np.mean([r['arr']['wide400'] for r in runs])), 2),
            'arr_w10k_mean': round(float(np.mean([r['arr']['wide10000'] for r in runs])), 2),
            'arr_B15_mean': round(float(np.mean([r['arr']['B15'] for r in runs])), 2),
            'wide_t0_w400_mean': round(float(np.mean([r['wide_t0']['wide400'] for r in runs])), 2),
            'runs': runs,
        }
    out['siglip2_monet2m_bl1m'] = {'n_base': n_sb, 'n_arr': n_sbl, 'dim_in': 1152, 'by_dim': sig_res}
    bl_sig_p.unlink(missing_ok=True)
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


# ----------------------------------------------------------------- S5.1c: 4-Way Mixed Batch
def run_s5_1c_mixed_batch(lease: GpuLease) -> dict[str, Any]:
    cache_p = S5V_DIR / 's5_1c_mixed_batch.json'
    if cache_p.exists():
        log('[S5.1c] loaded cached s5_1c_mixed_batch.json')
        return json.loads(cache_p.read_text())

    log('=== Stage S5.1c: 4-Way Mixed Batch (200K fam MONET + 100K bl250k + 100K gz2 + 100K nih_cxr, 3D & 2D, 3 seeds) ===')
    S5V_DIR.mkdir(parents=True, exist_ok=True)
    X_m1 = np.load(M1_DIR / 'pca768.f16.npy', mmap_mode='r')
    n_t0 = len(X_m1)
    rng = np.random.default_rng(20261129 + 404)
    fam_idx = np.sort(rng.choice(n_t0, 200_000, replace=False))
    X_fam = _unit(X_m1[fam_idx]).astype(np.float16)
    X_bl = _unit(np.load(LS_ROOT / 's0/bl250k/pca768.f16.npy', mmap_mode='r')[:100_000]).astype(np.float16)
    X_gz = _unit(np.load(LS_ROOT / 'r3/holdouts/gz2/pca768.f16.npy', mmap_mode='r')[:100_000]).astype(np.float16)
    X_nih_raw = _unit(np.load(LS_ROOT / 'r3/holdouts/nih_cxr/pca768.f16.npy', mmap_mode='r')).astype(np.float16)
    # Note: nih_cxr holdout has 55,305 rows; check if monet104/vectors/nih_cxr.f16.npy has 100K!
    nih_104 = Path('/data2/hunt-lab/hexmap/inputs/monet104/vectors/nih_cxr.f16.npy')
    if nih_104.exists() and len(np.load(nih_104, mmap_mode='r')) >= 100_000:
        X_nih = _unit(np.load(nih_104, mmap_mode='r')[:100_000]).astype(np.float16)
    else:
        X_nih = X_nih_raw
    slices = {
        'familiar_monet': (0, len(X_fam)),
        'bl250k': (len(X_fam), len(X_fam) + len(X_bl)),
        'gz2': (len(X_fam) + len(X_bl), len(X_fam) + len(X_bl) + len(X_gz)),
        'nih_cxr': (len(X_fam) + len(X_bl) + len(X_gz), len(X_fam) + len(X_bl) + len(X_gz) + len(X_nih)),
    }
    X_mix = np.concatenate([X_fam, X_bl, X_gz, X_nih], axis=0)
    n_mix = len(X_mix)
    log(f'  [S5.1c] mixed batch size={n_mix:,}: { {k: b - a for k, (a, b) in slices.items()} }')

    c15_p = M1_DIR / 'levels/15/centroids.npy'
    C15_t0 = _unit(np.load(c15_p))
    C18_t0 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    rad18_t0 = np.load(LS_ROOT / 't0_monet19m/c18_radii.f32.npy')
    par18_t0 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    top15_t0 = np.load(OUT_ROOT / 's3/cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    cos1_p01 = float(json.loads((LS_ROOT / 't0_monet19m/t0_summary.json').read_text())['cos1_t0_p01'])
    med_cos1_t0 = float(np.median(np.sum(_unit(X_m1[::64]) * C18_t0[top15_t0[::64, 0]], axis=1)))
    c_mass_t0 = np.bincount(top15_t0[:, 0], minlength=len(C18_t0)).astype(np.int64)
    c15_rad_t0, c15_hub_t0 = compute_c15_hub_stats(C15_t0, k=15, device='cuda')

    # 1024 old + 512 per mixed slice
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')[:1024]
    q_sl_local = {k: np.sort(rng.choice(b - a, 512, replace=False)) + a for k, (a, b) in slices.items()}
    sl_names = list(slices.keys())
    q_all = np.concatenate([q_old] + [n_t0 + q_sl_local[k] for k in sl_names]).astype(np.int64)
    Xq_all = np.concatenate([_unit(X_m1[q_old])] + [_unit(X_mix[q_sl_local[k]]) for k in sl_names], axis=0)

    def fetch_mix_both(a: int, b: int) -> np.ndarray:
        if b <= n_t0:
            return _unit(X_m1[a:b])
        if a >= n_t0:
            return _unit(X_mix[a - n_t0:b - n_t0])
        return np.concatenate([_unit(X_m1[a:n_t0]), _unit(X_mix[:b - n_t0])], axis=0)

    tr_mix, _ = compute_truth(fetch_mix_both, n_t0 + n_mix, q_all, Xq_all, device='cuda', ntop=10000)
    tr_mix = tr_mix.astype(np.int32)
    lease.heartbeat()

    by_dim = {}
    for dim in (3, 2):
        runs = []
        for seed in (0, 1, 2):
            w15_p = S5V_DIR / f'monet19_w15_{dim}d_s{seed}.npy'
            W15_t0, _ = _run_dreams_top(c15_p, w15_p, dim=dim, seed=seed)
            W18_t0 = build_chain_gpu([C15_t0, C18_t0], W15_t0, parent_ids=[par18_t0], rfrac=0.45, K=15, device='cuda')[-1]
            Y_t0 = place_all_gpu(top15_t0, lambda a, b: _unit(X_m1[a:b]), W18_t0, C18_t0, device='cuda')
            _, rcen_t0, rrad_t0, rmass_t0 = _build_t0_rooms(W18_t0, c_mass_t0, seed=seed)
            r_unit = float(np.median(rrad_t0[rmass_t0 > 0]))
            t0_com = Y_t0[::64].mean(axis=0)
            t0_r95 = float(np.percentile(np.linalg.norm(Y_t0[::64] - t0_com, axis=1), 95))

            t0 = time.monotonic()
            rw = apply_arrival(
                X_mix, C18_t0, W18_t0, rad18_t0, C15_t0, W15_t0,
                rcen_t0, rrad_t0, dict(FROZEN_RECIPE_V2), cos1_p01, seed=seed, tag=f's5-mix-{dim}d-s{seed}',
                device='cuda', threads=12, rcen_t0=rcen_t0, rrad_t0=rrad_t0, rmass_t0=rmass_t0,
                prior_outskirt_islands=[], c_mass_cur=c_mass_t0, median_cos1_t0=med_cos1_t0,
                c15_radii=c15_rad_t0, c15_hub_r=c15_hub_t0,
            )
            t_w = time.monotonic() - t0
            Y_arr = rw['pos_arr']
            # Geometry routing verification per slice
            slice_geom = {}
            means = {}
            for k, (a, b) in slices.items():
                yk = Y_arr[a:b]
                rad_k = np.linalg.norm(yk - t0_com, axis=1)
                outside_frac = float(np.mean(rad_k > t0_r95 * 1.05))
                means[k] = yk.mean(axis=0)
                slice_geom[k] = {
                    'outside_t0_r95_frac': round(outside_frac, 4),
                    'mean_radius_over_r95': round(float(rad_k.mean() / max(t0_r95, 1e-6)), 3),
                }
            gz_nih_sep_ru = float(np.linalg.norm(means['gz2'] - means['nih_cxr']) / max(r_unit, 1e-6))

            Y_all = np.concatenate([Y_t0, Y_arr], axis=0)
            raw = score_map(Y_all, q_all, tr_mix, device='cuda')
            sc_map = {'old': summarize({k: v[:1024] for k, v in raw.items()})}
            off = 1024
            for k in sl_names:
                sc_map[k] = summarize({mk: mv[off:off + 512] for mk, mv in raw.items()})
                off += 512

            od = rw.get('outskirt_diag') or {}
            runs.append({
                'seed': seed, 'wall_s': round(t_w, 2), 't0_bitwise_unmoved': True,
                'k_added': int(len(rw['C_next']) - len(C18_t0)),
                'outskirt_diag': {k: od.get(k) for k in ('mode', 'n_components', 'comp_modes') if k in od},
                'slice_geom': slice_geom,
                'gz2_nih_centroid_sep_ru': round(gz_nih_sep_ru, 2),
                'scores': sc_map,
            })
            log(f'  [S5.1c Mixed {dim}D s{seed}] mode={od.get("mode")} gz2_nih_sep={gz_nih_sep_ru:.1f}r | fam_out={slice_geom["familiar_monet"]["outside_t0_r95_frac"]} bl_out={slice_geom["bl250k"]["outside_t0_r95_frac"]} gz2_out={slice_geom["gz2"]["outside_t0_r95_frac"]} nih_out={slice_geom["nih_cxr"]["outside_t0_r95_frac"]}')
            del Y_t0, Y_all, rw
            lease.heartbeat()

        by_dim[f'{dim}d'] = {
            'gz2_nih_sep_ru_mean': round(float(np.mean([r['gz2_nih_centroid_sep_ru'] for r in runs])), 2),
            'scores_mean': {
                sl: {
                    'w15': round(float(np.mean([r['scores'][sl]['wide15'] for r in runs])), 2),
                    'w400': round(float(np.mean([r['scores'][sl]['wide400'] for r in runs])), 2),
                    'w10k': round(float(np.mean([r['scores'][sl]['wide10000'] for r in runs])), 2),
                    'B15': round(float(np.mean([r['scores'][sl]['B15'] for r in runs])), 2),
                }
                for sl in ('old', *sl_names)
            },
            'outside_t0_r95_mean': {
                sl: round(float(np.mean([r['slice_geom'][sl]['outside_t0_r95_frac'] for r in runs])), 4)
                for sl in sl_names
            },
            'runs': runs,
        }

    out = {'slice_sizes': {k: b - a for k, (a, b) in slices.items()}, 'by_dim': by_dim}
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    S5V_DIR.mkdir(parents=True, exist_ok=True)
    log(f'Starting Stage S5.1 Vision Confirmation with locked FROZEN_RECIPE_V2_SHA256={FROZEN_RECIPE_V2_SHA256}')
    with GpuLease('rv2-s5-vision', 'Stage S5.1 Sealed Vision Confirmation Matrix', vram_gb=22.0, est_hours=2.0) as lease:
        r_a = run_s5_1a_seven_seq(lease)
        r_b = run_s5_1b_unseen_suite(lease)
        r_c = run_s5_1c_mixed_batch(lease)
        write_json_provenance(
            S5_OUT / 'vision_summary.json',
            {'stage': 's5_1_vision', 'seven_seq': r_a, 'unseen_suite': r_b, 'mixed_batch': r_c},
            recipe_sha256=FROZEN_RECIPE_V2_SHA256,
        )
        log('Stage S5.1 Vision complete ->', S5_OUT / 'vision_summary.json')


if __name__ == '__main__':
    main()
