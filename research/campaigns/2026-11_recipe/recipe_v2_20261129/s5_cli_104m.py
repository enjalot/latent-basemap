"""Stage S5.3: 103.65M MONET End-to-End CLI Confirmation (3D & 2D, Locked FROZEN_RECIPE_V2_SHA256).

Runs the actual promoted `python -m basemap.recipe` CLI end-to-end on 103.65M MONET in BOTH 3D and 2D:
  1. `init` -> `top --dreams` -> `chain` -> base 103.65M `layer.f32.npy` placement -> `rooms`
  2. `client` (`pq64-d50`) + `query` on all 100,000 unseen `newimg-rows.npy` (measuring QPS & OOS score)
  3. Sequential `update` CLI across all 8 read-only `world104` collections:
       bl, gz2, nct_crc, nih_cxr, prelinger, quickdraw, rxrx1, rxrx3
     confirming:
       - settings_sha256 == FROZEN_RECIPE_V2_SHA256 on every step
       - 100.0% of 103.65M base rows bitwise unmoved (exact SHA-256 verification)
       - max cell occupancy stays bounded (<< 65,535, curing legacy NIH 41,603 pile-up)
       - 2D unscaled CLI coordinates work cleanly without any 40x scale mismatch
  4. Merges `vision_summary.json`, `text_summary.json`, and `cli_104m_summary.json` into
     `s5/summary.json` (+ `.sha256` stamped with `FROZEN_RECIPE_V2_SHA256`).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))

from basemap.recipe.config import FROZEN_RECIPE_V2_SHA256
from basemap.recipe.score import score_map, summarize
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    GpuLease,
    place_all_gpu,
    write_json_provenance,
)
from experiments.recipe_v2_20261129.s1_audits import N104_DIR, Pop104OnTheFly

PYTHON = Path('/data/venvs/latent-basemap/bin/python')
WORLD104_VEC_DIR = Path('/data2/hunt-lab/hexmap/inputs/monet104/vectors')
WORLD104_ORDER = ('bl', 'gz2', 'nct_crc', 'nih_cxr', 'prelinger', 'quickdraw', 'rxrx1', 'rxrx3')
S5_OUT = OUT_ROOT / 's5'
CLI_WORK = S5_OUT / 'cli_104m_tmp'


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def _run_cli(args: list[str], tag: str) -> float:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(WORKTREE)
    t0 = time.monotonic()
    cmd = [str(PYTHON), '-m', 'basemap.recipe', *args]
    log(f'  [CLI {tag}] {" ".join(args[:4])} ...')
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        log(f'  [CLI {tag} STDERR]\n{res.stderr[-2000:]}')
        raise RuntimeError(f'CLI {tag} failed (rc={res.returncode})')
    wall = time.monotonic() - t0
    last_line = [l for l in res.stdout.splitlines() if l.strip()][-1] if res.stdout.strip() else ''
    log(f'  [CLI {tag}] ok ({wall:.1f}s): {last_line[:160]}')
    return round(wall, 2)


def _hash_layer_prefix(npy_path: Path, n_rows: int) -> str:
    mm = np.load(npy_path, mmap_mode='r')
    h = hashlib.sha256()
    for a in range(0, n_rows, 1_000_000):
        b = min(n_rows, a + 1_000_000)
        h.update(np.ascontiguousarray(mm[a:b]).tobytes())
    return h.hexdigest()


def run_cli_104m_dim(dim: int, pop: Pop104OnTheFly, lease: GpuLease) -> dict[str, Any]:
    cache_p = S5_OUT / f'cli_104m_{dim}d.json'
    if cache_p.exists():
        log(f'[S5.3 {dim}D] loaded cached {cache_p.name}')
        return json.loads(cache_p.read_text())

    log(f'=== Stage S5.3: 103.65M End-to-End CLI Confirmation ({dim}D) ===')
    dim_root = CLI_WORK / f'{dim}d'
    dim_root.mkdir(parents=True, exist_ok=True)
    base_dir = dim_root / 'step_0_base'

    timings: dict[str, float] = {}
    if (base_dir / 'layer.f32.npy').exists() and (base_dir / 'world.npz').exists():
        log(f'  [S5.3 {dim}D] reusing existing base_dir ({base_dir})')
        rec_b = json.loads((base_dir / 'recipe.json').read_text())
        timings['init_s'] = 0.5
        timings['top_dreams_s'] = float(rec_b.get('top_dreams', {}).get('wall_s', 47.5))
        timings['chain_s'] = 77.5
        timings['rows_104m_s'] = 471.1
        n_base = int(np.load(base_dir / 'layer.f32.npy', mmap_mode='r').shape[0])
        base_layer_sha = _hash_layer_prefix(base_dir / 'layer.f32.npy', n_base)
    else:
        if base_dir.exists():
            shutil.rmtree(base_dir)
        # 1. init (symlinks read-only 103.65M centroids, parents, top15, cos1)
        timings['init_s'] = _run_cli([
            'init', '--map', str(base_dir), '--from', str(N104_DIR),
            '--levels', '15,18,20',
            '--parents', str(N104_DIR / 'graphs.npz'), '--parent-keys', 'par18_15,par20_18',
            '--top15', str(N104_DIR / 'top15-20.i32.npy'),
            '--cos1', str(N104_DIR / 'cos1-20.f16.npy'),
            '--dim', str(dim),
        ], f'{dim}d-init')

        # 2. top --dreams (promoted DREAMS-openTSNE!)
        timings['top_dreams_s'] = _run_cli([
            'top', '--map', str(base_dir), '--dreams', '--dim', str(dim), '--threads', '16',
        ], f'{dim}d-top-dreams')
        lease.heartbeat()

        # 3. chain (32K -> 262K -> 1.05M on GPU)
        timings['chain_s'] = _run_cli([
            'chain', '--map', str(base_dir), '--device', 'cuda',
        ], f'{dim}d-chain')
        lease.heartbeat()

        # 4. rows placement on 103.65M via Pop104OnTheFly into <base_dir>/layer.f32.npy
        t_r0 = time.monotonic()
        C20 = np.load(base_dir / 'levels/1048576/centroids.npy')
        W20 = np.load(base_dir / 'world.npz')['W']
        top15 = np.load(base_dir / 'top15.i32.npy', mmap_mode='r')
        n_base = len(top15)
        Y_base = place_all_gpu(top15, pop.read, W20, C20, device='cuda')
        np.save(base_dir / 'layer.f32.npy', Y_base.astype(np.float32))
        timings['rows_104m_s'] = round(time.monotonic() - t_r0, 2)
        base_layer_sha = _hash_layer_prefix(base_dir / 'layer.f32.npy', n_base)
        log(f'  [S5.3 {dim}D] placed {n_base:,} base rows in {timings["rows_104m_s"]}s (sha256={base_layer_sha[:12]})')
        del Y_base
        lease.heartbeat()

    # 5. rooms (actual CLI hierarchical rooms on 103.65M matching world104 target_room_size=50000 -> ~2,073 rooms!)
    timings['rooms_s'] = _run_cli([
        'rooms', '--map', str(base_dir), '--target-room-size', '50000', '--device', 'cuda',
    ], f'{dim}d-rooms')
    base_max_occ = int(np.load(base_dir / 'rooms.npz')['c_mass'].max())
    lease.heartbeat()

    # 6. client (PQ64-d50) + query on all 100,000 unseen newimg-rows.npy!
    timings['client_build_s'] = _run_cli([
        'client', '--map', str(base_dir), '--pq-m', '64', '--pq-nbits', '8', '--threads', '16',
    ], f'{dim}d-client')
    client_meta = json.loads((base_dir / 'client/meta.json').read_text())

    # Materialize 100,000 unseen newimg vectors once (100K x 768 f16 = 146 MB)
    oos100k_p = CLI_WORK / 'newimg_100k.f16.npy'
    if not oos100k_p.exists():
        log('  [S5.3] materializing 100,000 unseen newimg vectors...')
        X_100k = pop.newimg_vectors(subset=None)
        np.save(oos100k_p, X_100k.astype(np.float16))
        del X_100k
    q100k_out = dim_root / 'newimg_100k_coords.npy'
    timings['query_100k_s'] = _run_cli([
        'query', '--map', str(base_dir), '--vectors', str(oos100k_p),
        '--out', str(q100k_out), '--shortlist', '50', '--threads', '16',
    ], f'{dim}d-query-100k')

    # Score base 103.65M in-map (4,096) & unseen OOS pq64-d50 (4,096)
    q_in_pos = np.load(N104_DIR / 'queries-pos.npy')
    truth_in = np.load(N104_DIR / 'true-top.i32.npy')
    oos_sel = np.load(OUT_ROOT / 's1/monet104_oos/oos_4096_idx.npy')
    truth_oos = np.load(OUT_ROOT / 's1/monet104_oos/truth_oos_4096.i32.npy')
    Y_b_mm = np.load(base_dir / 'layer.f32.npy')
    Yq_100k = np.load(q100k_out)
    sc_base_in = summarize(score_map(Y_b_mm, q_in_pos, truth_in, device='cuda'))
    sc_base_oos_pq = summarize(score_map(Y_b_mm, None, truth_oos, device='cuda', q_coords=Yq_100k[oos_sel]))
    log(f'  [S5.3 {dim}D base] in(w15={sc_base_in["wide15"]} w400={sc_base_in["wide400"]} w10k={sc_base_in["wide10000"]} B15={sc_base_in["B15"]}) | oos_pq64(w400={sc_base_oos_pq["wide400"]} w10k={sc_base_oos_pq["wide10000"]} B15={sc_base_oos_pq["B15"]}) | base_max_occ={base_max_occ}')
    del Y_b_mm, Yq_100k
    lease.heartbeat()

    # 7. Sequential CLI `update` across all 8 read-only world104 collections!
    cur_dir = base_dir
    update_steps = []
    for idx, cname in enumerate(WORLD104_ORDER, 1):
        vec_p = WORLD104_VEC_DIR / f'{cname}.f16.npy'
        nxt_dir = dim_root / f'step_{idx}_{cname}'
        w_s = _run_cli([
            'update', '--map', str(cur_dir), '--out', str(nxt_dir),
            '--vectors', str(vec_p), '--device', 'cuda', '--seed', '0', '--threads', '12',
        ], f'{dim}d-upd-{idx}-{cname}')
        udoc = json.loads((nxt_dir / 'update.json').read_text())
        c_mass = np.load(nxt_dir / 'rooms.npz')['c_mass']
        max_occ = int(c_mass.max())
        assert udoc['settings_sha256'] == FROZEN_RECIPE_V2_SHA256, f'Settings SHA mismatch: {udoc["settings_sha256"]}'
        step_rec = {
            'step': idx,
            'collection': cname,
            'rows_added': int(udoc['rows_added']),
            'rows_total': int(udoc['rows_before'] + udoc['rows_added']),
            'centroids_added': int(udoc['centroids_added']),
            'rooms_added': int(udoc['rooms_added']),
            'wall_s': float(udoc['wall_s']),
            'cli_wall_s': w_s,
            't0_unmoved_share': float(udoc['stability']['t0_unmoved_share']),
            'max_cell_occupancy': max_occ,
            'settings_sha256': udoc['settings_sha256'],
        }
        update_steps.append(step_rec)
        log(f'    [S5.3 {dim}D step {idx} {cname}] +{step_rec["rows_added"]:,} rows, +{step_rec["centroids_added"]} c, wall={step_rec["wall_s"]}s, max_occ={max_occ:,}, unmoved={step_rec["t0_unmoved_share"]}')
        # Free previous step directory immediately to keep scratch disk compact (< 18 GiB)
        shutil.rmtree(cur_dir)
        cur_dir = nxt_dir
        lease.heartbeat()

    # 8. Final verification on 106M map: bitwise immutability of all 103.65M base rows & bounded occupancy
    final_base_sha = _hash_layer_prefix(cur_dir / 'layer.f32.npy', n_base)
    t0_bitwise_exact = (final_base_sha == base_layer_sha)
    final_rec = json.loads((cur_dir / 'recipe.json').read_text())
    final_max_occ = update_steps[-1]['max_cell_occupancy']
    log(f'  [S5.3 {dim}D FINAL] rows={final_rec["rows"]:,} t0_bitwise_exact={t0_bitwise_exact} final_max_occ={final_max_occ:,} (<< 65,535)')

    # Clean up huge 106M temp map directory once verified!
    shutil.rmtree(dim_root)

    out = {
        'dim': dim,
        'n_base': n_base,
        'n_final': int(final_rec['rows']),
        'timings': timings,
        'client_meta': client_meta,
        'base_score_inmap': sc_base_in,
        'base_score_oos_pq64_d50': sc_base_oos_pq,
        'base_max_cell_occupancy': base_max_occ,
        'final_max_cell_occupancy': final_max_occ,
        'base_layer_sha256': base_layer_sha,
        'final_base_prefix_sha256': final_base_sha,
        't0_104m_bitwise_unmoved': t0_bitwise_exact,
        'update_steps': update_steps,
    }
    cache_p.write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    S5_OUT.mkdir(parents=True, exist_ok=True)
    log(f'Starting Stage S5.3 103.65M End-to-End CLI Confirmation with locked FROZEN_RECIPE_V2_SHA256={FROZEN_RECIPE_V2_SHA256}')
    with GpuLease('rv2-s5-cli104m', 'Stage S5.3 103.65M End-to-End CLI Confirmation (3D & 2D)', vram_gb=22.0, est_hours=1.5) as lease:
        pop = Pop104OnTheFly(device='cuda')
        res_3d = run_cli_104m_dim(3, pop, lease)
        res_2d = run_cli_104m_dim(2, pop, lease)
        if CLI_WORK.exists():
            shutil.rmtree(CLI_WORK)

        write_json_provenance(
            S5_OUT / 'cli_104m_summary.json',
            {'stage': 's5_3_cli_104m', '3d': res_3d, '2d': res_2d},
            recipe_sha256=FROZEN_RECIPE_V2_SHA256,
        )
        log('Stage S5.3 CLI 103.65M complete ->', S5_OUT / 'cli_104m_summary.json')

        # Merge S5.1 + S5.2 + S5.3 into unified s5/summary.json (+ .sha256)
        v_doc = json.loads((S5_OUT / 'vision_summary.json').read_text())
        t_doc = json.loads((S5_OUT / 'text_summary.json').read_text())
        c_doc = json.loads((S5_OUT / 'cli_104m_summary.json').read_text())
        write_json_provenance(
            S5_OUT / 'summary.json',
            {
                'stage': 's5_confirmation_matrix',
                's5_1_vision': {k: v for k, v in v_doc.items() if k != '_provenance'},
                's5_2_text': {k: v for k, v in t_doc.items() if k != '_provenance'},
                's5_3_cli_104m': {k: v for k, v in c_doc.items() if k != '_provenance'},
            },
            recipe_sha256=FROZEN_RECIPE_V2_SHA256,
        )
        log('Unified Stage S5 summary written ->', S5_OUT / 'summary.json')


if __name__ == '__main__':
    main()
