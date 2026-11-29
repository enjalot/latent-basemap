"""Stage S2: Network-Free Top-Level Benchmark (DREAMS vs UMAP 0.6 vs 3D SOM vs N6).

Phase 1 (--phase screen):
  Screens all 8 candidate top-level layout families on 2^15 = 32,768 centroids across the 3 Dev
  spaces (MiniLM 84.7M, MONET 69.7M, OpenAlex 18.27M) in 2D and 3D, chaining to 2^18 (262,144)
  and scoring wide@15..10000, B@15..10000, R0.1%, spearman_global, and wall time.
  Selects at most 2 finalists per dimension (best U06, best DREAMS / U06-DREAMS) strictly on Dev.

Phase 2 (--phase confirm):
  Runs full-row placement (chain -> place_rows using existing disk top15) and full S1 scoring
  for the Dev finalists + Ctrl-N6 + Ctrl-U05 on:
    - Dev (3 seeds): OpenAlex 18.27M, MONET 4M / 69.7M, MiniLM 4M / 84.7M
    - Confirmation (3 seeds): fineweb-jina 25.9M (checking L2's -2.8 pt @2k drop), jina30m 30M,
      wiki-minilm 42M, and MONET 103.65M (in-map 4,096 + N8 4,096 OOS).
  Evaluates pre-registered Gate G-TOP.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import umap as umap05

from basemap.recipe.build import build_chain
from basemap.recipe.diagnostics import (
    coranking_metrics,
    false_neighbor_excess,
    global_shepard_spearman,
    paired_bootstrap_ci,
    spatial_clumping_panel,
)
from basemap.recipe.dreams import _symmetric_knn_edges, dreams_cne_positions, som_cosine_positions
from basemap.recipe.place import place_all, step_place
from basemap.recipe.score import compute_truth, score_map, summarize
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    RULER_ROOT,
    WORKTREE,
    GpuLease,
    build_chain_gpu,
    place_all_gpu,
    place_many_gpu,
    write_json_provenance,
)

S2_OUT = OUT_ROOT / 's2'
UMAP06_PY = str(OUT_ROOT / 'env/umap06/bin/python')
UMAP06_WORKER = str(WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py')
OVER_D = Path('/data/latent-basemap/ruler-20261109-overflow/d')

DEV_SPACES = {
    'minilm': {
        'c15': RULER_ROOT / 'j/minilm/level15/centroids.npy',
        'c18': OVER_D / 'd2-k262144/centroids.npy',
        'par18_15': RULER_ROOT / 'j/minilm/graphs/par30-l18-l15.npy',
        'n6_world': RULER_ROOT / 'j/minilm/worlds/c21-18-15.npz',
    },
    'monet': {
        'c15': RULER_ROOT / 'j/monet/level15/centroids.npy',
        'c18': RULER_ROOT / 'h/h2/centroids-18/centroids.npy',
        'par18_15': RULER_ROOT / 'j/monet/graphs/par30-l18-l15.npy',
        'n6_world': RULER_ROOT / 'j/monet/worlds/c20-18-15.npz',
    },
    'openalex': {
        'c15': RULER_ROOT / 'q25/openalex-chain/level15.npy',
        'c18': RULER_ROOT / 'g/t2/openalex/emeans-k262144-n6000000/centroids.npy',
        'par18_15': RULER_ROOT / 'q25/openalex-chain/par-18-15.i32.npy',
        'n6_world': RULER_ROOT / 'q25/openalex-chain/world.npz',
    },
}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _run_u06_subproc(
    c15_path: Path,
    out_npy: Path,
    dim: int,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    init: str = 'recursive',
    optimizer: str = 'adam',
    seed: int = 0,
    init_npy: Path | None = None,
    post_tether_lam: float = 0.0,
) -> tuple[np.ndarray, dict]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), json.loads(meta_p.read_text())
    cmd = [
        UMAP06_PY, UMAP06_WORKER, 'umap06',
        '--vectors', str(c15_path),
        '--out', str(out_npy),
        '--dim', str(dim),
        '--n-neighbors', str(n_neighbors),
        '--min-dist', str(min_dist),
        '--init', str(init),
        '--optimizer', str(optimizer),
        '--seed', str(seed),
        '--post-tether-lam', str(post_tether_lam),
    ]
    if init_npy is not None:
        cmd += ['--init-npy', str(init_npy)]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy), json.loads(meta_p.read_text())


def _run_opentsne_subproc(c15_path: Path, out_npy: Path, lam: float = 0.03, seed: int = 0) -> tuple[np.ndarray, dict]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), json.loads(meta_p.read_text())
    cmd = [
        UMAP06_PY, UMAP06_WORKER, 'dreams-opentsne',
        '--vectors', str(c15_path),
        '--out', str(out_npy),
        '--dim', '2',
        '--lam', str(lam),
        '--seed', str(seed),
        '--threads', '8',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy), json.loads(meta_p.read_text())


def _run_u05(V: np.ndarray, out_npy: Path, dim: int, seed: int = 0) -> tuple[np.ndarray, dict]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), json.loads(meta_p.read_text())
    t0 = time.monotonic()
    W = umap05.UMAP(
        n_components=int(dim), metric='cosine', n_neighbors=15, min_dist=0.1,
        init='spectral', random_state=int(seed),
    ).fit_transform(V).astype(np.float64)
    W -= W.mean(axis=0, keepdims=True)
    wall = time.monotonic() - t0
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, W)
    meta = {
        'method': 'umap05', 'umap_version': getattr(umap05, '__version__', '0.5.12'),
        'dim': int(dim), 'n_neighbors': 15, 'min_dist': 0.1, 'init': 'spectral',
        'seed': int(seed), 'wall_s': round(wall, 2),
    }
    meta_p.write_text(json.dumps(meta, indent=2) + '\n')
    return W, meta


def _score_top_on_c18(
    W15: np.ndarray,
    C15: np.ndarray,
    C18: np.ndarray,
    par18_15: np.ndarray,
    q18_pos: np.ndarray,
    truth18: np.ndarray,
    sh_c15_idx: np.ndarray,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Chain W15 -> W18 and score W18 (wide@15..10000, B@15..10000, R0.1%) + Shepard on C15."""
    W18 = step_place(C18, C15, np.asarray(W15, np.float64), par18_15[:, :15], 0.45, 15)
    sc18 = score_map(W18.astype(np.float32), q18_pos, truth18, device=device)
    s18 = summarize(sc18)
    sh15 = global_shepard_spearman(C15[sh_c15_idx], W15[sh_c15_idx])
    return {
        **s18,
        'spearman_c15': sh15['spearman_global'],
        'pearson_c15': sh15['pearson_global'],
    }


def run_screen():
    out_dir = S2_OUT / 'screen'
    out_dir.mkdir(parents=True, exist_ok=True)
    log('=== Stage S2.1: Dev Centroid-Level Top Screening (3 spaces x 2D/3D) ===')

    with GpuLease('rv2-s2-screen', 'Stage S2.1 Dev top-level screening (DREAMS/UMAP06/SOM/N6)', vram_gb=16.0, est_hours=0.8) as lease:
        all_records: list[dict[str, Any]] = []

        for sp_name, spec in DEV_SPACES.items():
            sp_dir = out_dir / sp_name
            sp_dir.mkdir(parents=True, exist_ok=True)
            log(f'--- Dev space: {sp_name} ---')
            C15 = _unit(np.load(spec['c15']))
            C18 = _unit(np.load(spec['c18']))
            par18 = np.load(spec['par18_15'])[:, :15]
            c15_path = spec['c15']

            # Precompute exact 15-NN symmetric graph on C15 and exact C18 truth (2,048 queries, ntop=10,000)
            edges_p = sp_dir / 'edges_c15.npz'
            if edges_p.exists():
                ze = np.load(edges_p)
                edges = (ze['src'], ze['dst'])
            else:
                src, dst = _symmetric_knn_edges(C15, k=15, device='cuda')
                np.savez(edges_p, src=src, dst=dst)
                edges = (src, dst)

            rng = np.random.default_rng(20261129)
            q18_pos = np.sort(rng.choice(len(C18), 2048, replace=False)).astype(np.int64)
            sh_c15_idx = np.sort(rng.choice(len(C15), 2048, replace=False)).astype(np.int64)
            tr18_p = sp_dir / 'truth18.i32.npy'
            if tr18_p.exists():
                truth18 = np.load(tr18_p)
            else:
                truth18, _ = compute_truth(lambda a, b: C18[a:b], len(C18), q18_pos, C18[q18_pos], device='cuda', ntop=10_000)
                np.save(tr18_p, truth18)

            def _eval_and_log(arm_name: str, dim: int, seed: int, W15: np.ndarray, meta: dict):
                metrics = _score_top_on_c18(W15, C15, C18, par18, q18_pos, truth18, sh_c15_idx, device='cuda')
                rec = {
                    'space': sp_name, 'arm': arm_name, 'dim': int(dim), 'seed': int(seed),
                    'wall_s': meta.get('wall_s', 0.0), 'meta': meta, 'metrics': metrics,
                }
                all_records.append(rec)
                log(
                    f'  [{sp_name} {dim}D s{seed}] {arm_name:24s} wall={rec["wall_s"]:5.1f}s | '
                    f'w15={metrics["wide15"]:5.2f} w400={metrics["wide400"]:5.2f} w2k={metrics["wide2000"]:5.2f} w10k={metrics["wide10000"]:5.2f} | '
                    f'B15={metrics["B15"]:5.2f} B2k={metrics["B2000"]:5.2f} B10k={metrics["B10000"]:5.2f} | rho={metrics["spearman_c15"]:.3f}'
                )
                return rec

            # 1. Ctrl-N6 (3D saved baseline)
            W_n6 = np.load(spec['n6_world'])['l15'].astype(np.float64)
            _eval_and_log('ctrl_n6', 3, 0, W_n6, {'method': 'ctrl_n6', 'wall_s': 11072.0})

            for dim in (3, 2):
                # 2. DREAMS-CNE sweep (GPU, fast: ~5-10s each!)
                best_dreams_score = -1e9
                best_dreams_cfg = None
                best_dreams_npy = None
                for kernel in ('cauchy', 'umap'):
                    for lam in (0.01, 0.03, 0.10, 0.25):
                        arm = f'dreams_{kernel}_l{lam:.2f}'
                        npy_p = sp_dir / f'{arm}_{dim}d_s0.npy'
                        meta_p = npy_p.with_suffix('.json')
                        if npy_p.exists() and meta_p.exists():
                            W, meta = np.load(npy_p), json.loads(meta_p.read_text())
                        else:
                            W, meta = dreams_cne_positions(
                                C15, dim=dim, lam=lam, k=15, epochs=750, n_neg=500,
                                kernel=kernel, batch_edges=16384, seed=0, device='cuda',
                                edges=edges, return_meta=True,
                            )
                            np.save(npy_p, W)
                            meta_p.write_text(json.dumps(meta, indent=2) + '\n')
                        rec = _eval_and_log(arm, dim, 0, W, meta)
                        # Composite screen score prioritizing mid/long range + global order
                        sc_val = (
                            0.25 * rec['metrics']['wide2000']
                            + 0.35 * rec['metrics']['wide10000']
                            + 0.25 * rec['metrics']['B10000']
                            + 15.0 * rec['metrics']['spearman_c15']
                        )
                        if sc_val > best_dreams_score:
                            best_dreams_score = sc_val
                            best_dreams_cfg = (kernel, lam, arm)
                            best_dreams_npy = npy_p
                lease.heartbeat()

                # Run seeds 1, 2 for best DREAMS-CNE config
                bk, bl, barm = best_dreams_cfg
                for sd in (1, 2):
                    npy_p = sp_dir / f'{barm}_{dim}d_s{sd}.npy'
                    meta_p = npy_p.with_suffix('.json')
                    if npy_p.exists() and meta_p.exists():
                        W, meta = np.load(npy_p), json.loads(meta_p.read_text())
                    else:
                        W, meta = dreams_cne_positions(
                            C15, dim=dim, lam=bl, k=15, epochs=750, n_neg=500,
                            kernel=bk, batch_edges=16384, seed=sd, device='cuda',
                            edges=edges, return_meta=True,
                        )
                        np.save(npy_p, W)
                        meta_p.write_text(json.dumps(meta, indent=2) + '\n')
                    _eval_and_log(barm, dim, sd, W, meta)

                # 3. SOM32 (exact 32^3/181^2 and canyon-carved 38^3/215^2 on GPU)
                g_exact = 32 if dim == 3 else 181
                g_canyon = 38 if dim == 3 else 215
                som_exact_npy = sp_dir / f'som_exact_{dim}d_s0.npy'
                for tag_som, gside in (('som_exact', g_exact), ('som_canyon', g_canyon)):
                    npy_p = sp_dir / f'{tag_som}_{dim}d_s0.npy'
                    meta_p = npy_p.with_suffix('.json')
                    if npy_p.exists() and meta_p.exists():
                        W, meta = np.load(npy_p), json.loads(meta_p.read_text())
                    else:
                        W, meta = som_cosine_positions(C15, dim=dim, grid_side=gside, epochs=25, seed=0, device='cuda', return_meta=True)
                        np.save(npy_p, W)
                        meta_p.write_text(json.dumps(meta, indent=2) + '\n')
                    _eval_and_log(tag_som, dim, 0, W, meta)
                lease.heartbeat()

                # 4. CPU-parallel batch of UMAP 0.5, UMAP 0.6 sweep, U06-DREAMS, SOM+U06, and openTSNE-DREAMS (2D)
                cpu_jobs = []
                # Ctrl-U05 (seed 0; seeds 1,2 below)
                cpu_jobs.append(('ctrl_u05', 0, 'u05', {}))
                # U06-Rec-Adam sweep (n_neighbors in {15, 30, 50} x min_dist in {0.1, 0.3})
                for nn in (15, 30, 50):
                    for md in (0.1, 0.3):
                        cpu_jobs.append((f'u06_rec_adam_k{nn}_m{md:.1f}', 0, 'u06', dict(n_neighbors=nn, min_dist=md, init='recursive', optimizer='adam')))
                # U06-Rec-Mom & U06-PCA-Adam controls
                cpu_jobs.append(('u06_rec_mom_k15_m0.1', 0, 'u06', dict(n_neighbors=15, min_dist=0.1, init='recursive', optimizer='momentum')))
                cpu_jobs.append(('u06_pca_adam_k15_m0.1', 0, 'u06', dict(n_neighbors=15, min_dist=0.1, init='pca', optimizer='adam')))
                # U06-DREAMS hybrid (warm-started from best DREAMS, with post_tether 0.0 and 0.05)
                cpu_jobs.append(('u06_dreams_t0.00', 0, 'u06', dict(n_neighbors=15, min_dist=0.1, init='custom', init_npy=best_dreams_npy, optimizer='adam', post_tether_lam=0.0)))
                cpu_jobs.append(('u06_dreams_t0.05', 0, 'u06', dict(n_neighbors=15, min_dist=0.1, init='custom', init_npy=best_dreams_npy, optimizer='adam', post_tether_lam=0.05)))
                # SOM-initialized U06-Rec-Adam
                cpu_jobs.append(('som_u06_adam', 0, 'u06', dict(n_neighbors=15, min_dist=0.1, init='custom', init_npy=som_exact_npy, optimizer='adam')))
                # DREAMS-openTSNE-2D parity check
                if dim == 2:
                    cpu_jobs.append(('dreams_opentsne_2d', 0, 'opentsne', dict(lam=0.03)))

                def _exec_cpu_job(item):
                    arm_name, sd, kind, kw = item
                    out_p = sp_dir / f'{arm_name}_{dim}d_s{sd}.npy'
                    if kind == 'u05':
                        W, m = _run_u05(C15, out_p, dim=dim, seed=sd)
                    elif kind == 'u06':
                        W, m = _run_u06_subproc(c15_path, out_p, dim=dim, seed=sd, **kw)
                    elif kind == 'opentsne':
                        W, m = _run_opentsne_subproc(c15_path, out_p, seed=sd, **kw)
                    else:
                        raise ValueError(kind)
                    return arm_name, sd, W, m

                # Run up to 4 UMAP/openTSNE CPU workers concurrently (16c/32t box, each uses 1 thread when seeded)
                results_cpu = []
                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [ex.submit(_exec_cpu_job, j) for j in cpu_jobs]
                    for fut in as_completed(futs):
                        results_cpu.append(fut.result())

                u06_scores = {}
                for arm_name, sd, W, m in sorted(results_cpu, key=lambda x: x[0]):
                    rec = _eval_and_log(arm_name, dim, sd, W, m)
                    if arm_name.startswith('u06_rec_adam_') or arm_name.startswith('u06_rec_mom_'):
                        u06_scores[arm_name] = (
                            0.25 * rec['metrics']['wide2000']
                            + 0.35 * rec['metrics']['wide10000']
                            + 0.25 * rec['metrics']['B10000']
                            + 15.0 * rec['metrics']['spearman_c15']
                        )
                lease.heartbeat()

                # Run seeds 1, 2 for Ctrl-U05, best U06, and U06-DREAMS (best post_tether)
                best_u06_arm = max(u06_scores, key=u06_scores.get)
                # Parse kw back from cpu_jobs
                job_map = {j[0]: (j[2], j[3]) for j in cpu_jobs}
                seed_jobs = []
                for rep_arm in ('ctrl_u05', best_u06_arm, 'u06_dreams_t0.00', 'u06_dreams_t0.05'):
                    kind, kw = job_map[rep_arm]
                    for sd in (1, 2):
                        seed_jobs.append((rep_arm, sd, kind, kw))
                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [ex.submit(_exec_cpu_job, j) for j in seed_jobs]
                    for fut in as_completed(futs):
                        arm_name, sd, W, m = fut.result()
                        _eval_and_log(arm_name, dim, sd, W, m)
                lease.heartbeat()

        # Select at most 2 finalists per dim strictly on Dev mean across the 3 Dev spaces!
        finalists = {}
        for dim in (3, 2):
            by_arm: dict[str, list[dict]] = {}
            for r in all_records:
                if r['dim'] != dim:
                    continue
                by_arm.setdefault(r['arm'], []).append(r)

            def _arm_agg(recs):
                # Average over spaces (using seed 0 if multi-seed not run on all, or mean over seeds per space)
                by_sp = {}
                for r in recs:
                    by_sp.setdefault(r['space'], []).append(r)
                if len(by_sp) < 3:
                    return None
                keys = ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'B2000', 'B10000', 'spearman_c15')
                sp_means = {sp: {k: float(np.mean([x['metrics'][k] for x in rs])) for k in keys} for sp, rs in by_sp.items()}
                agg = {k: round(float(np.mean([sp_means[sp][k] for sp in sp_means])), 3) for k in keys}
                agg['wall_s_mean'] = round(float(np.mean([x['wall_s'] for x in recs])), 2)
                agg['composite'] = round(0.25 * agg['wide2000'] + 0.35 * agg['wide10000'] + 0.25 * agg['B10000'] + 15.0 * agg['spearman_c15'], 3)
                return agg

            agg_all = {arm: _arm_agg(recs) for arm, recs in by_arm.items()}
            agg_all = {k: v for k, v in agg_all.items() if v is not None}

            u06_cands = {k: v for k, v in agg_all.items() if k.startswith('u06_rec_') or k.startswith('u06_pca_')}
            dreams_cands = {k: v for k, v in agg_all.items() if k.startswith('dreams_') or k.startswith('u06_dreams_')}
            best_u06 = max(u06_cands, key=lambda k: u06_cands[k]['composite'])
            best_dreams = max(dreams_cands, key=lambda k: dreams_cands[k]['composite'])
            finalists[f'{dim}d'] = {
                'best_u06': {'arm': best_u06, **agg_all[best_u06]},
                'best_dreams_or_hybrid': {'arm': best_dreams, **agg_all[best_dreams]},
                'all_aggregated': agg_all,
            }
            log(f'=== {dim}D Dev Finalists ===')
            log('  best_u06:', best_u06, agg_all[best_u06])
            log('  best_dreams_or_hybrid:', best_dreams, agg_all[best_dreams])
            if dim == 3 and 'ctrl_n6' in agg_all:
                log('  ctrl_n6:', agg_all['ctrl_n6'])

        write_json_provenance(out_dir / 'summary.json', {
            'stage': 's2_1_dev_screen',
            'records': all_records,
            'finalists': finalists,
        })
        log('Stage S2.1 screening complete ->', out_dir / 'summary.json')


def _make_top_for_arm(arm: str, V: np.ndarray, v_path: Path, out_npy: Path, dim: int, seed: int, edges=None) -> tuple[np.ndarray, dict]:
    """Dispatch a named finalist arm on any space's 2^15 centroids."""
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), json.loads(meta_p.read_text())
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    if arm == 'ctrl_u05':
        return _run_u05(V, out_npy, dim=dim, seed=seed)
    if arm == 'dreams_opentsne_2d':
        return _run_opentsne_subproc(v_path, out_npy, lam=0.03, seed=seed)
    if arm in ('som_exact', 'som_canyon'):
        gside = (32 if dim == 3 else 181) if arm == 'som_exact' else (38 if dim == 3 else 215)
        W, meta = som_cosine_positions(V, dim=dim, grid_side=gside, epochs=25, seed=seed, device='cuda', return_meta=True)
        np.save(out_npy, W)
        meta_p.write_text(json.dumps(meta, indent=2) + '\n')
        return W, meta
    if arm.startswith('dreams_'):
        # Format: dreams_<kernel>_l<lam>
        parts = arm.split('_')
        kernel = parts[1]
        lam = float(parts[2][1:])
        W, meta = dreams_cne_positions(
            V, dim=dim, lam=lam, k=15, epochs=750, n_neg=500,
            kernel=kernel, batch_edges=16384, seed=seed, device='cuda',
            edges=edges, return_meta=True,
        )
        np.save(out_npy, W)
        meta_p.write_text(json.dumps(meta, indent=2) + '\n')
        return W, meta
    if arm.startswith('u06_rec_'):
        # Format: u06_rec_<opt>_k<nn>_m<md>
        parts = arm.split('_')
        opt = 'adam' if parts[2] == 'adam' else 'momentum'
        nn = int(parts[3][1:])
        md = float(parts[4][1:])
        return _run_u06_subproc(v_path, out_npy, dim=dim, n_neighbors=nn, min_dist=md, init='recursive', optimizer=opt, seed=seed)
    if arm.startswith('u06_pca_'):
        parts = arm.split('_')
        nn = int(parts[3][1:])
        md = float(parts[4][1:])
        return _run_u06_subproc(v_path, out_npy, dim=dim, n_neighbors=nn, min_dist=md, init='pca', optimizer='adam', seed=seed)
    if arm.startswith('u06_dreams_'):
        t_lam = float(arm.split('_t')[1])
        # First run DREAMS-CNE cauchy lam=0.03 (or cached best) as init
        init_npy = out_npy.with_name(f'_dreams_init_{dim}d_s{seed}.npy')
        if not init_npy.exists():
            W_d, m_d = dreams_cne_positions(V, dim=dim, lam=0.03, k=15, epochs=750, n_neg=500, kernel='cauchy', batch_edges=16384, seed=seed, device='cuda', edges=edges, return_meta=True)
            np.save(init_npy, W_d)
            init_npy.with_suffix('.json').write_text(json.dumps(m_d, indent=2) + '\n')
        else:
            m_d = json.loads(init_npy.with_suffix('.json').read_text())
        W, meta = _run_u06_subproc(v_path, out_npy, dim=dim, n_neighbors=15, min_dist=0.1, init='custom', init_npy=init_npy, optimizer='adam', post_tether_lam=t_lam, seed=seed)
        meta['wall_s'] = round(float(meta['wall_s']) + float(m_d['wall_s']), 2)
        meta['dreams_init_wall_s'] = m_d['wall_s']
        meta_p.write_text(json.dumps(meta, indent=2) + '\n')
        return W, meta
    raise ValueError(f'Unknown finalist arm: {arm}')


def _eval_l2_space(space: str, arms_by_dim: dict[int, list[str]], out_dir: Path, lease: GpuLease) -> dict[str, Any]:
    """Full-row evaluation on an L2 confirmation space (fineweb-jina 25.9M, jina30m 30M, wiki-minilm 42M)
    using single-pass multi-map GPU placement (12x less disk I/O + GPU chaining)."""
    import sys
    sys.path.insert(0, str(WORKTREE / 'research/campaigns/2026-11_recipe/ruler_20261109'))
    import l2fresh

    sp_out = out_dir / space
    sp_out.mkdir(parents=True, exist_ok=True)
    cache_p = sp_out / 'space_result.json'
    if cache_p.exists():
        log(f'  [{space}] loaded cached space_result.json')
        return json.loads(cache_p.read_text())

    sdir = RULER_ROOT / 'l/l2' / space
    finest = 19 if space == 'fineweb-jina' else 20
    c15_p = sdir / 'level15/centroids.npy'
    C15 = _unit(np.load(c15_p))
    C18 = _unit(np.load(sdir / 'level18/centroids.npy'))
    Cf = _unit(np.load(sdir / f'level{finest}/centroids.npy'))
    par18 = np.load(sdir / 'par-18-15.i32.npy')[:, :15]
    parf = np.load(sdir / f'par-{finest}-18.i32.npy')[:, :15]
    top15 = np.load(sdir / f'top15-{finest}.i32.npy', mmap_mode='r')
    q_exact = np.load(sdir / 'q-exact.i32.npy')[:, :15]
    q_vecs = _unit(np.load(sdir / 'queries.f32.npy'))
    true_top = np.load(sdir / 'true-top.i32.npy')

    pop = l2fresh.Pop(space)
    n_pop = pop.n
    assert len(top15) == n_pop
    edges = _symmetric_knn_edges(C15, k=15, device='cuda')
    sh_idx = np.sort(np.random.default_rng(20261129).choice(len(C15), 2048, replace=False))
    res: dict[str, Any] = {'space': space, 'n_rows': int(n_pop), 'finest_level': finest, 'arms': {}}

    # Score saved N6 network-topped baseline if present (fineweb-jina & jina30m)
    net15_p = sdir / 'net-15.npy'
    if net15_p.exists():
        W_n6_15 = np.load(net15_p).astype(np.float64)
        layer_n6 = np.load(sdir / 'layer-net-15.f32.npy', mmap_mode='r')
        q_n6 = np.load(sdir / 'query-net-15.npy')
        sc = score_map(layer_n6, None, true_top, device='cuda', q_coords=q_n6)
        sh = global_shepard_spearman(C15[sh_idx], W_n6_15[sh_idx])
        res['arms']['ctrl_n6_3d'] = {'dim': 3, 'seed': 0, 'wall_s': 11072.0, 'score': summarize(sc), 'spearman_c15': sh['spearman_global']}
        log(f'  [{space} 3D] ctrl_n6: {res["arms"]["ctrl_n6_3d"]["score"]} rho={sh["spearman_global"]}')

    # Score L2's saved cuML UMAP top-15 (3D)
    if (sdir / 'layer-top-15.f32.npy').exists():
        W_l2_15 = np.load(sdir / 'top-15.npy').astype(np.float64)
        layer_l2 = np.load(sdir / 'layer-top-15.f32.npy', mmap_mode='r')
        q_l2 = np.load(sdir / 'query-top-15.npy')
        sc = score_map(layer_l2, None, true_top, device='cuda', q_coords=q_l2)
        sh = global_shepard_spearman(C15[sh_idx], W_l2_15[sh_idx])
        res['arms']['l2_cuml_u05_3d'] = {'dim': 3, 'seed': 0, 'wall_s': 20.0, 'score': summarize(sc), 'spearman_c15': sh['spearman_global']}
        log(f'  [{space} 3D] l2_cuml_u05: {res["arms"]["l2_cuml_u05_3d"]["score"]} rho={sh["spearman_global"]}')

    # 1. Build all 12 top layouts + GPU chains first (fast!)
    plan_items = []
    Wf_list = []
    for dim, arms in arms_by_dim.items():
        for arm in arms:
            for sd in (0, 1, 2):
                top_npy = sp_out / f'{arm}_{dim}d_s{sd}.npy'
                W15, meta = _make_top_for_arm(arm, C15, c15_p, top_npy, dim=dim, seed=sd, edges=edges)
                W_levels = build_chain_gpu([C15, C18, Cf], W15, parent_ids=[par18, parf], rfrac=0.45, K=15, device='cuda')
                sh = global_shepard_spearman(C15[sh_idx], W15[sh_idx])
                plan_items.append((arm, dim, sd, meta['wall_s'], sh['spearman_global']))
                Wf_list.append(W_levels[-1])
                lease.heartbeat()

    # 2. Single streaming pass over all n_pop vectors for all 12 maps!
    log(f'  [{space}] single-pass multi-map GPU placement for {len(Wf_list)} maps over {n_pop:,} rows...')
    t_pl = time.monotonic()
    layers = place_many_gpu(top15, pop.read, Wf_list, Cf, device='cuda')
    q_coords_list = place_many_gpu(q_exact, lambda a, b: q_vecs[a:b], Wf_list, Cf, device='cuda')
    pl_s = time.monotonic() - t_pl
    log(f'  [{space}] placed all {len(Wf_list)} maps in {pl_s:.1f}s ({pl_s/len(Wf_list):.1f}s/map)')
    lease.heartbeat()

    # 3. Score each map on GPU and aggregate by (arm, dim)
    grouped: dict[tuple[str, int], list[dict]] = {}
    for idx, (arm, dim, sd, top_w, rho) in enumerate(plan_items):
        sc = score_map(layers[idx], None, true_top, device='cuda', q_coords=q_coords_list[idx])
        summ = summarize(sc)
        grouped.setdefault((arm, dim), []).append({
            'seed': sd, 'top_wall_s': top_w, 'place_s': round(pl_s / len(Wf_list), 1),
            'score': summ, 'spearman_c15': rho,
        })
        log(f'  [{space} {dim}D s{sd}] {arm}: w15={summ["wide15"]} w400={summ["wide400"]} w2k={summ["wide2000"]} w10k={summ["wide10000"]} B15={summ["B15"]} B10k={summ.get("B10000")} rho={rho}')
        layers[idx] = None
        lease.heartbeat()

    for (arm, dim), seed_runs in grouped.items():
        keys = list(seed_runs[0]['score'].keys())
        res['arms'][f'{arm}_{dim}d'] = {
            'arm': arm, 'dim': dim,
            'top_wall_s_mean': round(float(np.mean([r['top_wall_s'] for r in seed_runs])), 2),
            'score_mean': {k: round(float(np.mean([r['score'][k] for r in seed_runs])), 2) for k in keys if k != 'n_queries'},
            'score_std': {k: round(float(np.std([r['score'][k] for r in seed_runs])), 2) for k in keys if k != 'n_queries'},
            'spearman_c15_mean': round(float(np.mean([r['spearman_c15'] for r in seed_runs])), 4),
            'seeds': seed_runs,
        }
    cache_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


def _eval_openalex_dev(arms_by_dim: dict[int, list[str]], out_dir: Path, lease: GpuLease) -> dict[str, Any]:
    """Full-row Dev evaluation on OpenAlex 18.27M using single-pass multi-map GPU placement."""
    import sys
    sys.path.insert(0, str(WORKTREE / 'research/campaigns/2026-11_recipe/ruler_20261109'))
    import q19

    sp_out = out_dir / 'openalex_18m_dev'
    sp_out.mkdir(parents=True, exist_ok=True)
    cache_p = sp_out / 'space_result.json'
    if cache_p.exists():
        log('  [openalex_18m_dev] loaded cached space_result.json')
        return json.loads(cache_p.read_text())

    oac = RULER_ROOT / 'q25/openalex-chain'
    iq19 = RULER_ROOT / 'i/q19'
    c15_p = oac / 'level15.npy'
    C15 = _unit(np.load(c15_p))
    C18 = _unit(np.load(RULER_ROOT / 'g/t2/openalex/emeans-k262144-n6000000/centroids.npy'))
    C20 = _unit(np.load(RULER_ROOT / 'g/t2/openalex/emeans-k1048576-n6000000/centroids.npy'))
    par18 = np.load(oac / 'par-18-15.i32.npy')[:, :15]
    par20 = np.load(oac / 'par-20-18.i32.npy')[:, :15]
    top15 = np.load(iq19 / 'top15-k20.i32.npy', mmap_mode='r')
    R_rows = np.load(iq19 / 'rows.i64.npy')
    n_pop = len(R_rows)

    store = np.load(q19.STORE, mmap_mode='r')
    def _read_pop(a, b):
        return _unit(store[R_rows[a:b]])

    from basemap.recipe.topk import exact_topk
    q_npz = np.load('/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/evaluation-v1/queries.npz')
    q_vecs = _unit(q_npz['vectors'][:4096])

    tr_p = sp_out / 'truth_18m.i32.npy'
    if tr_p.exists():
        true_top = np.load(tr_p)
    else:
        true_top, _ = compute_truth(_read_pop, n_pop, None, q_vecs, device='cuda', ntop=n_pop // 1000, exclude_self=False)
        np.save(tr_p, true_top)
    q_exact, _ = exact_topk(q_vecs, len(q_vecs), C20, k=15, device='cuda')

    edges = _symmetric_knn_edges(C15, k=15, device='cuda')
    sh_idx = np.sort(np.random.default_rng(20261129).choice(len(C15), 2048, replace=False))
    res: dict[str, Any] = {'space': 'openalex_18m_dev', 'n_rows': int(n_pop), 'arms': {}}

    # Assemble N6 + all 12 finalist worlds
    W_n6 = np.load(oac / 'world.npz')
    W_n6_15, W_n6_20 = W_n6['l15'], W_n6['l20']
    sh_n6 = global_shepard_spearman(C15[sh_idx], W_n6_15[sh_idx])

    plan_items = [('ctrl_n6', 3, 0, 11072.0, sh_n6['spearman_global'])]
    Wf_list = [W_n6_20]
    for dim, arms in arms_by_dim.items():
        for arm in arms:
            for sd in (0, 1, 2):
                top_npy = sp_out / f'{arm}_{dim}d_s{sd}.npy'
                W15, meta = _make_top_for_arm(arm, C15, c15_p, top_npy, dim=dim, seed=sd, edges=edges)
                W_levels = build_chain_gpu([C15, C18, C20], W15, parent_ids=[par18, par20], rfrac=0.45, K=15, device='cuda')
                sh = global_shepard_spearman(C15[sh_idx], W15[sh_idx])
                plan_items.append((arm, dim, sd, meta['wall_s'], sh['spearman_global']))
                Wf_list.append(W_levels[-1])
                lease.heartbeat()

    log(f'  [openalex_18m_dev] single-pass multi-map GPU placement for {len(Wf_list)} maps over {n_pop:,} rows...')
    t_pl = time.monotonic()
    layers = place_many_gpu(top15, _read_pop, Wf_list, C20, device='cuda')
    q_coords_list = place_many_gpu(q_exact, lambda a, b: q_vecs[a:b], Wf_list, C20, device='cuda')
    pl_s = time.monotonic() - t_pl
    log(f'  [openalex_18m_dev] placed all {len(Wf_list)} maps in {pl_s:.1f}s ({pl_s/len(Wf_list):.1f}s/map)')
    lease.heartbeat()

    grouped: dict[tuple[str, int], list[dict]] = {}
    for idx, (arm, dim, sd, top_w, rho) in enumerate(plan_items):
        sc = score_map(layers[idx], None, true_top, device='cuda', q_coords=q_coords_list[idx])
        summ = summarize(sc)
        layers[idx] = None
        if arm == 'ctrl_n6':
            res['arms']['ctrl_n6_3d'] = {'dim': 3, 'seed': 0, 'wall_s': 11072.0, 'score': summ, 'spearman_c15': rho}
            log(f'  [openalex_18m_dev 3D] ctrl_n6: {summ} rho={rho}')
        else:
            grouped.setdefault((arm, dim), []).append({'seed': sd, 'top_wall_s': top_w, 'score': summ, 'spearman_c15': rho})
            log(f'  [openalex_18m_dev {dim}D s{sd}] {arm}: w15={summ["wide15"]} w400={summ["wide400"]} w2k={summ["wide2000"]} w10k={summ["wide10000"]} B15={summ["B15"]} B10k={summ.get("B10000")} rho={rho}')
        lease.heartbeat()

    for (arm, dim), seed_runs in grouped.items():
        keys = list(seed_runs[0]['score'].keys())
        res['arms'][f'{arm}_{dim}d'] = {
            'arm': arm, 'dim': dim,
            'top_wall_s_mean': round(float(np.mean([r['top_wall_s'] for r in seed_runs])), 2),
            'score_mean': {k: round(float(np.mean([r['score'][k] for r in seed_runs])), 2) for k in keys if k != 'n_queries'},
            'score_std': {k: round(float(np.std([r['score'][k] for r in seed_runs])), 2) for k in keys if k != 'n_queries'},
            'spearman_c15_mean': round(float(np.mean([r['spearman_c15'] for r in seed_runs])), 4),
            'seeds': seed_runs,
        }
    cache_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


def _eval_monet104_confirm(arms_by_dim: dict[int, list[str]], out_dir: Path, lease: GpuLease) -> dict[str, Any]:
    """Full-row Confirmation on MONET 103.65M (in-map 4,096 + N8 4,096 OOS) in a single streaming pass."""
    from experiments.recipe_v2_20261129.s1_audits import N104_DIR, Pop104OnTheFly

    sp_out = out_dir / 'monet_104m'
    sp_out.mkdir(parents=True, exist_ok=True)
    cache_p = sp_out / 'space_result.json'
    if cache_p.exists():
        log('  [monet_104m] loaded cached space_result.json')
        return json.loads(cache_p.read_text())

    c15_p = N104_DIR / 'levels/15/centroids.npy'
    C15 = _unit(np.load(c15_p))
    C18 = _unit(np.load(N104_DIR / 'levels/18/centroids.npy'))
    C20 = _unit(np.load(N104_DIR / 'levels/20/centroids.npy'))
    gr = np.load(N104_DIR / 'graphs.npz')
    par18, par20 = gr['par18_15'][:, :15], gr['par20_18'][:, :15]
    top15 = np.load(N104_DIR / 'top15-20.i32.npy', mmap_mode='r')

    q_in_pos = np.load(N104_DIR / 'queries-pos.npy')
    truth_in = np.load(N104_DIR / 'true-top.i32.npy')
    oos_sel = np.load(OUT_ROOT / 's1/monet104_oos/oos_4096_idx.npy')
    truth_oos = np.load(OUT_ROOT / 's1/monet104_oos/truth_oos_4096.i32.npy')
    z100 = np.load(N104_DIR / 'newimg-100k.npz')
    ex_oos = z100['exact'][oos_sel]

    pop = Pop104OnTheFly(device='cuda')
    Xq_oos = pop.newimg_vectors(subset=oos_sel)
    edges = _symmetric_knn_edges(C15, k=15, device='cuda')
    sh_idx = np.sort(np.random.default_rng(20261129).choice(len(C15), 2048, replace=False))
    res: dict[str, Any] = {'space': 'monet_104m', 'n_rows': int(pop.n), 'arms': {}}

    s1_sum = json.loads((OUT_ROOT / 's1/monet104_oos/summary.json').read_text())
    res['arms']['ctrl_n6_3d'] = {
        'dim': 3, 'seed': 0, 'wall_s': 11072.0,
        'inmap': s1_sum['results']['3d_inmap']['score'],
        'oos_exact': s1_sum['results']['3d_oos_exact']['score'],
        'spearman_global': s1_sum['shepard']['3d']['spearman_global'],
    }
    res['arms']['ctrl_u05_2d'] = {
        'dim': 2, 'seed': 0, 'wall_s': 35.0,
        'inmap': s1_sum['results']['2d_inmap']['score'],
        'oos_exact': s1_sum['results']['2d_oos_exact']['score'],
        'spearman_global': s1_sum['shepard']['2d']['spearman_global'],
    }

    plan_items = []
    Wf_list = []
    for dim, arms in arms_by_dim.items():
        for arm in arms:
            top_npy = sp_out / f'{arm}_{dim}d_s0.npy'
            W15, meta = _make_top_for_arm(arm, C15, c15_p, top_npy, dim=dim, seed=0, edges=edges)
            W_levels = build_chain_gpu([C15, C18, C20], W15, parent_ids=[par18, par20], rfrac=0.45, K=15, device='cuda')
            sh = global_shepard_spearman(C15[sh_idx], W15[sh_idx])
            plan_items.append((arm, dim, meta['wall_s'], sh['spearman_global']))
            Wf_list.append(W_levels[-1])
            lease.heartbeat()

    log(f'  [monet_104m] single-pass multi-map GPU placement for {len(Wf_list)} maps over {pop.n:,} rows...')
    t_pl = time.monotonic()
    layers = place_many_gpu(top15, pop.read, Wf_list, C20, device='cuda')
    q_oos_list = place_many_gpu(ex_oos, lambda a, b: Xq_oos[a:b], Wf_list, C20, device='cuda')
    pl_s = time.monotonic() - t_pl
    log(f'  [monet_104m] placed all {len(Wf_list)} maps in {pl_s:.1f}s')
    lease.heartbeat()

    for idx, (arm, dim, top_w, rho) in enumerate(plan_items):
        sc_in = score_map(layers[idx], q_in_pos, truth_in, device='cuda')
        sc_oos = score_map(layers[idx], None, truth_oos, device='cuda', q_coords=q_oos_list[idx])
        layers[idx] = None
        res['arms'][f'{arm}_{dim}d'] = {
            'arm': arm, 'dim': dim, 'seed': 0,
            'top_wall_s': top_w, 'place_s': round(pl_s / len(Wf_list), 1),
            'inmap': summarize(sc_in), 'oos_exact': summarize(sc_oos),
            'spearman_c15': rho,
        }
        log(f'  [monet_104m {dim}D s0] {arm}: inmap={res["arms"][f"{arm}_{dim}d"]["inmap"]} oos={res["arms"][f"{arm}_{dim}d"]["oos_exact"]} rho={rho}')
        lease.heartbeat()
    cache_p.write_text(json.dumps(res, indent=2) + '\n')
    return res


def run_confirm():
    screen_doc = json.loads((S2_OUT / 'screen/summary.json').read_text())
    fin = screen_doc['finalists']
    arms_by_dim = {
        3: list(dict.fromkeys([fin['3d']['best_u06']['arm'], fin['3d']['best_dreams_or_hybrid']['arm']])),
        2: list(dict.fromkeys([fin['2d']['best_u06']['arm'], fin['2d']['best_dreams_or_hybrid']['arm']])),
    }
    log('=== Stage S2.2: Full-Row Dev & Confirmation Finalist Evaluation ===')
    log('Selected finalists from Dev screening:', arms_by_dim)

    out_dir = S2_OUT / 'confirm'
    out_dir.mkdir(parents=True, exist_ok=True)

    with GpuLease('rv2-s2-confirm', 'Stage S2.2 full-row finalist evaluation & G-TOP gate', vram_gb=20.0, est_hours=1.5) as lease:
        space_results = {}
        # 1. OpenAlex 18.27M Dev (full rows, 3 seeds)
        space_results['openalex_18m_dev'] = _eval_openalex_dev(arms_by_dim, out_dir, lease)
        # 2. L2 Confirmation spaces: fineweb-jina (25.9M), jina30m (30M), wiki-minilm (42M), 3 seeds each
        for sp in ('fineweb-jina', 'jina30m', 'wiki-minilm'):
            space_results[sp] = _eval_l2_space(sp, arms_by_dim, out_dir, lease)
        # 3. MONET 103.65M Confirmation (in-map 4,096 + N8 4,096 OOS)
        space_results['monet_104m'] = _eval_monet104_confirm(arms_by_dim, out_dir, lease)

        # Evaluate pre-registered Gate G-TOP for each 3D finalist against Ctrl-N6
        g_top = {}
        for arm in arms_by_dim[3]:
            key = f'{arm}_3d'
            checks = {}
            all_pass = True
            for sp in ('openalex_18m_dev', 'fineweb-jina', 'jina30m', 'monet_104m'):
                sr = space_results[sp]['arms']
                if 'ctrl_n6_3d' not in sr or key not in sr:
                    continue
                n6 = sr['ctrl_n6_3d']['inmap'] if sp == 'monet_104m' else sr['ctrl_n6_3d']['score']
                cand = sr[key]['inmap'] if sp == 'monet_104m' else sr[key]['score_mean']
                wall = sr[key]['top_wall_s'] if sp == 'monet_104m' else sr[key]['top_wall_s_mean']
                deltas = {m: round(cand[m] - n6[m], 2) for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15') if m in cand and m in n6}
                if 'B10000' in cand and 'B10000' in n6:
                    deltas['B10000'] = round(cand['B10000'] - n6['B10000'], 2)
                ok_time = wall <= 120.0
                ok_near = all(deltas[m] >= -0.5 for m in ('wide15', 'wide100', 'wide400', 'wide2000', 'B15') if m in deltas)
                ok_far = deltas.get('wide10000', -99.0) >= -1.0 and deltas.get('B10000', 0.0) >= -1.0
                passed = ok_time and ok_near and ok_far
                if not passed:
                    all_pass = False
                checks[sp] = {'wall_s': wall, 'deltas_vs_n6': deltas, 'ok_time': ok_time, 'ok_near': ok_near, 'ok_far': ok_far, 'passed': passed}
            g_top[arm] = {'all_pass': all_pass, 'checks': checks}
            log(f'Gate G-TOP [{arm}]: all_pass={all_pass} -> {checks}')

        decision = {
            'g_top_passed_arms': [a for a, v in g_top.items() if v['all_pass']],
            'replace_n6_completely': any(v['all_pass'] for v in g_top.values()),
            'best_network_free_3d': max(arms_by_dim[3], key=lambda a: np.mean([c['deltas_vs_n6']['wide10000'] for c in g_top[a]['checks'].values()])),
            'best_network_free_2d': arms_by_dim[2][0],  # refined by 2D mean below
        }
        # Pick best 2D network-free finalist by mean wide2000+wide10000 across confirmation spaces
        def _score_2d(arm):
            vals = []
            for sp in ('openalex_18m_dev', 'fineweb-jina', 'jina30m', 'wiki-minilm', 'monet_104m'):
                sr = space_results[sp]['arms']
                k2 = f'{arm}_2d'
                if k2 in sr:
                    sc = sr[k2]['inmap'] if sp == 'monet_104m' else sr[k2]['score_mean']
                    vals.append(0.5 * sc['wide2000'] + 0.5 * sc['wide10000'])
            return float(np.mean(vals)) if vals else -1e9
        decision['best_network_free_2d'] = max(arms_by_dim[2], key=_score_2d)

        write_json_provenance(out_dir / 'summary.json', {
            'stage': 's2_2_confirm',
            'finalists': arms_by_dim,
            'space_results': space_results,
            'g_top_evaluation': g_top,
            'decision': decision,
        })
        log('Stage S2.2 complete! Decision:', decision)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('screen', 'confirm', 'all'), default='all')
    args = ap.parse_args()
    if args.phase in ('screen', 'all'):
        run_screen()
    if args.phase in ('confirm', 'all'):
        run_confirm()


if __name__ == '__main__':
    main()
