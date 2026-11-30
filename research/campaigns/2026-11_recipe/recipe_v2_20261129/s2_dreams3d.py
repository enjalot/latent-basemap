"""Stage S2.3 Follow-Up: 3D Barnes-Hut DREAMS-openTSNE (exact same lam=0.03, perplexity=30 as 2D).

Triggered by the Stage S2.2 finding that 2D DREAMS-openTSNE (18s CPU) outperformed 3-hour 3D neural
Ctrl-N6 on wide@2k-10k across all 5 corpora while UMAP 0.6 negative sampling missed G-TOP in 3D.
Zero hyperparameter tuning: reuses the exact S2.1 2D hyperparameters with dim=3, negative_gradient_method='bh'.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))

from basemap.recipe.diagnostics import global_shepard_spearman
from basemap.recipe.score import score_map, summarize
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    RULER_ROOT,
    GpuLease,
    build_chain_gpu,
    place_many_gpu,
    write_json_provenance,
)


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)

UMAP06_PY = OUT_ROOT / 'env/umap06/bin/python'
WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py'
OUT_DIR = OUT_ROOT / 's2/dreams3d'


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _run_dreams_3d(v_path: Path, out_npy: Path, seed: int) -> tuple[np.ndarray, dict]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), json.loads(meta_p.read_text())
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(UMAP06_PY), str(WORKER), 'dreams-opentsne',
        '--vectors', str(v_path), '--out', str(out_npy),
        '--dim', '3', '--perplexity', '30.0', '--lam', '0.03',
        '--seed', str(seed), '--threads', '16',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy), json.loads(meta_p.read_text())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfm = json.loads((OUT_ROOT / 's2/confirm/summary.json').read_text())
    results: dict[str, Any] = {}
    sh_idx = np.sort(np.random.default_rng(20261129).choice(32768, 2048, replace=False))

    with GpuLease('rv2-s2-dreams3d', 'Stage S2.3 3D Barnes-Hut DREAMS-openTSNE follow-up', vram_gb=18.0, est_hours=0.4) as lease:
        # 1. OpenAlex 18.27M Dev (3 seeds)
        sys.path.insert(0, str(WORKTREE / 'research/campaigns/2026-11_recipe/ruler_20261109'))
        import l2fresh, q19
        from basemap.recipe.topk import exact_topk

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
        store = np.load(q19.STORE, mmap_mode='r')
        def _read_oa(a, b):
            return _unit(store[R_rows[a:b]])
        q_vecs = _unit(np.load('/data2/latent-basemap-research/universality-capacity-20261028/data/openalex/evaluation-v1/queries.npz')['vectors'][:4096])
        true_top = np.load(OUT_ROOT / 's2/confirm/openalex_18m_dev/truth_18m.i32.npy')
        q_exact, _ = exact_topk(q_vecs, len(q_vecs), C20, k=15, device='cuda')

        Wfs, metas, rhos = [], [], []
        for sd in (0, 1, 2):
            W15, m = _run_dreams_3d(c15_p, OUT_DIR / f'openalex_s{sd}.npy', sd)
            W_lv = build_chain_gpu([C15, C18, C20], W15, parent_ids=[par18, par20], rfrac=0.45, K=15, device='cuda')
            Wfs.append(W_lv[-1]); metas.append(m)
            rhos.append(global_shepard_spearman(C15[sh_idx], W15[sh_idx])['spearman_global'])
            lease.heartbeat()
        layers = place_many_gpu(top15, _read_oa, Wfs, C20, device='cuda')
        qcs = place_many_gpu(q_exact, lambda a, b: q_vecs[a:b], Wfs, C20, device='cuda')
        seed_runs = []
        for sd in (0, 1, 2):
            sc = summarize(score_map(layers[sd], None, true_top, device='cuda', q_coords=qcs[sd]))
            seed_runs.append({'seed': sd, 'wall_s': metas[sd]['wall_s'], 'score': sc, 'spearman_c15': rhos[sd]})
            log(f'  [openalex_18m_dev 3D s{sd}] dreams_opentsne_3d ({metas[sd]["wall_s"]}s): w15={sc["wide15"]} w400={sc["wide400"]} w2k={sc["wide2000"]} w10k={sc["wide10000"]} B15={sc["B15"]} B10k={sc["B10000"]} rho={rhos[sd]}')
        keys = [k for k in seed_runs[0]['score'] if k != 'n_queries']
        results['openalex_18m_dev'] = {
            'wall_s_mean': round(float(np.mean([r['wall_s'] for r in seed_runs])), 2),
            'score_mean': {k: round(float(np.mean([r['score'][k] for r in seed_runs])), 2) for k in keys},
            'score_std': {k: round(float(np.std([r['score'][k] for r in seed_runs])), 2) for k in keys},
            'spearman_c15_mean': round(float(np.mean([r['spearman_c15'] for r in seed_runs])), 4),
            'seeds': seed_runs,
        }
        del layers, qcs, Wfs

        # 2. L2 spaces (fineweb-jina, jina30m, wiki-minilm)
        for space in ('fineweb-jina', 'jina30m', 'wiki-minilm'):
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

            Wfs, metas, rhos = [], [], []
            for sd in (0, 1, 2):
                W15, m = _run_dreams_3d(c15_p, OUT_DIR / f'{space}_s{sd}.npy', sd)
                W_lv = build_chain_gpu([C15, C18, Cf], W15, parent_ids=[par18, parf], rfrac=0.45, K=15, device='cuda')
                Wfs.append(W_lv[-1]); metas.append(m)
                rhos.append(global_shepard_spearman(C15[sh_idx], W15[sh_idx])['spearman_global'])
                lease.heartbeat()
            layers = place_many_gpu(top15, pop.read, Wfs, Cf, device='cuda')
            qcs = place_many_gpu(q_exact, lambda a, b: q_vecs[a:b], Wfs, Cf, device='cuda')
            seed_runs = []
            for sd in (0, 1, 2):
                sc = summarize(score_map(layers[sd], None, true_top, device='cuda', q_coords=qcs[sd]))
                seed_runs.append({'seed': sd, 'wall_s': metas[sd]['wall_s'], 'score': sc, 'spearman_c15': rhos[sd]})
                log(f'  [{space} 3D s{sd}] dreams_opentsne_3d ({metas[sd]["wall_s"]}s): w15={sc["wide15"]} w400={sc["wide400"]} w2k={sc["wide2000"]} w10k={sc["wide10000"]} B15={sc["B15"]} B10k={sc["B10000"]} rho={rhos[sd]}')
            results[space] = {
                'wall_s_mean': round(float(np.mean([r['wall_s'] for r in seed_runs])), 2),
                'score_mean': {k: round(float(np.mean([r['score'][k] for r in seed_runs])), 2) for k in keys},
                'score_std': {k: round(float(np.std([r['score'][k] for r in seed_runs])), 2) for k in keys},
                'spearman_c15_mean': round(float(np.mean([r['spearman_c15'] for r in seed_runs])), 4),
                'seeds': seed_runs,
            }
            del layers, qcs, Wfs

        # 3. MONET 103.65M Confirmation (in-map + OOS, seed 0)
        from experiments.recipe_v2_20261129.s1_audits import N104_DIR, Pop104OnTheFly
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
        ex_oos = np.load(N104_DIR / 'newimg-100k.npz')['exact'][oos_sel]
        pop = Pop104OnTheFly(device='cuda')
        Xq_oos = pop.newimg_vectors(subset=oos_sel)

        W15, m = _run_dreams_3d(c15_p, OUT_DIR / 'monet104_s0.npy', 0)
        W_lv = build_chain_gpu([C15, C18, C20], W15, parent_ids=[par18, par20], rfrac=0.45, K=15, device='cuda')
        rho = global_shepard_spearman(C15[sh_idx], W15[sh_idx])['spearman_global']
        lease.heartbeat()
        layers = place_many_gpu(top15, pop.read, [W_lv[-1]], C20, device='cuda')
        q_oos = place_many_gpu(ex_oos, lambda a, b: Xq_oos[a:b], [W_lv[-1]], C20, device='cuda')
        sc_in = summarize(score_map(layers[0], q_in_pos, truth_in, device='cuda'))
        sc_oos = summarize(score_map(layers[0], None, truth_oos, device='cuda', q_coords=q_oos[0]))
        results['monet_104m'] = {'wall_s': m['wall_s'], 'inmap': sc_in, 'oos_exact': sc_oos, 'spearman_c15': rho}
        log(f'  [monet_104m 3D s0] dreams_opentsne_3d ({m["wall_s"]}s): inmap={sc_in} oos={sc_oos} rho={rho}')

        # Evaluate G-TOP thresholds vs Ctrl-N6
        checks = {}
        all_pass = True
        for sp in ('openalex_18m_dev', 'fineweb-jina', 'jina30m', 'monet_104m'):
            sr = cfm['space_results'][sp]['arms']
            n6 = sr['ctrl_n6_3d']['inmap'] if sp == 'monet_104m' else sr['ctrl_n6_3d']['score']
            cand = results[sp]['inmap'] if sp == 'monet_104m' else results[sp]['score_mean']
            wall = results[sp]['wall_s'] if sp == 'monet_104m' else results[sp]['wall_s_mean']
            deltas = {k: round(cand[k] - n6[k], 2) for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'wide10000', 'B15', 'B10000') if k in cand and k in n6}
            ok_time = wall <= 120.0
            ok_near = all(deltas[k] >= -0.5 for k in ('wide15', 'wide100', 'wide400', 'wide2000', 'B15') if k in deltas)
            ok_far = deltas.get('wide10000', -99.0) >= -1.0 and deltas.get('B10000', 0.0) >= -1.0
            passed = ok_time and ok_near and ok_far
            if not passed:
                all_pass = False
            checks[sp] = {'wall_s': wall, 'deltas_vs_n6': deltas, 'ok_time': ok_time, 'ok_near': ok_near, 'ok_far': ok_far, 'passed': passed}
        log(f'S2.3 Follow-Up G-TOP check [dreams_opentsne_3d]: all_pass={all_pass} -> {checks}')

        write_json_provenance(OUT_DIR / 'summary.json', {
            'stage': 's2_3_dreams_opentsne_3d_followup',
            'results': results,
            'g_top_check': {'all_pass': all_pass, 'checks': checks},
        })
        log('S2.3 complete ->', OUT_DIR / 'summary.json')


if __name__ == '__main__':
    main()
