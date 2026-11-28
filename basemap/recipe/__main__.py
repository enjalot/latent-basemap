"""Command line for the recipe: ``python -m basemap.recipe <step> ...``.

A map is a directory:

  recipe.json                 chain sizes (coarse to fine) and the parameters used
  levels/<size>/centroids.npy unit float32 centroids of one level, fit.json beside it
  world.npz                   ``l<size>`` float64 positions of each level, ``W`` = the finest
  top15.i32.npy, cos1.f32.npy each row's 15 nearest finest centroids and its cosine to the nearest
  layer.f32.npy               float32 (n, 3) row positions, in the order of the vectors
  queries-pos.npy, truth-top.i32.npy, scores.npz, scores.json     written by ``score``
  rooms.npz                   written by ``rooms`` and ``update``

Vectors are ``.npy`` files of unit rows (float16 or float32), opened as memmaps. Several files are
read as one concatenated array, in the order given.

Steps:  pca, levels, top, chain, rows, build (levels + top + chain + rows), score, rooms, update.
``--device auto`` uses CUDA when torch finds it; ``--device cpu`` runs everything on the CPU.
The ``levels`` step needs ``faiss.contrib.e_means``; the others need scipy and scikit-learn. Where one
environment does not have both, run ``levels`` with the other interpreter (``build --levels-python``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import KS
from . import config as cfg


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _device(name: str) -> str:
    if name != 'auto':
        return name
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


class Vectors:
    """Several ``.npy`` files read as one array of rows (slices and sorted index arrays)."""

    def __init__(self, paths):
        if not paths:
            raise ValueError('Vectors requires at least one .npy path')
        self.parts = [np.load(p, mmap_mode='r') for p in paths]
        for p, arr in zip(paths, self.parts):
            if arr.ndim != 2:
                raise ValueError(f'{p}: expected 2D array, got shape {arr.shape}')
        dim = int(self.parts[0].shape[1])
        for p, arr in zip(paths[1:], self.parts[1:]):
            if int(arr.shape[1]) != dim:
                raise ValueError(f'{p}: width {arr.shape[1]} != {dim} ({paths[0]})')
        self.dtype = np.result_type(*(p.dtype for p in self.parts))
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])
        self.shape = (int(self.starts[-1]), dim)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            assert step == 1
            out = [np.asarray(p[max(a, s) - s:min(b, e) - s], dtype=self.dtype)
                   for p, s, e in zip(self.parts, self.starts[:-1], self.starts[1:]) if max(a, s) < min(b, e)]
            return out[0] if len(out) == 1 else (np.concatenate(out) if out else np.zeros((0, self.shape[1]), self.dtype))
        rows = np.asarray(key, np.int64)
        n = len(self)
        rows = np.where(rows < 0, rows + n, rows)
        if len(rows) and (rows.min() < 0 or rows.max() >= n):
            raise IndexError(f'row index out of bounds for length {n}')
        out = np.empty((len(rows), self.shape[1]), self.dtype)
        for p, s, e in zip(self.parts, self.starts[:-1], self.starts[1:]):
            m = (rows >= s) & (rows < e)
            if m.any():
                loc = rows[m] - s
                o = np.argsort(loc)
                tmp = np.empty((len(loc), self.shape[1]), self.dtype)
                tmp[o] = np.asarray(p[loc[o]], dtype=self.dtype)
                out[m] = tmp
        return out


def _recipe(mapdir: Path) -> dict:
    return json.loads((mapdir / 'recipe.json').read_text())


def _centroids(mapdir: Path, size: int) -> np.ndarray:
    return np.load(mapdir / 'levels' / str(size) / 'centroids.npy')


def _load_outskirt_islands(mapdir: Path) -> list[dict]:
    meta_path = mapdir / 'outskirt_islands.json'
    arr_path = mapdir / 'outskirt_islands.npz'
    if not (meta_path.exists() and arr_path.exists()):
        return []
    metas = json.loads(meta_path.read_text(encoding='utf-8'))
    arrs = np.load(arr_path)
    islands: list[dict] = []
    for i, m in enumerate(metas):
        islands.append({
            'tag': m['tag'],
            'C_nc': np.asarray(arrs[f'C_{i}'], dtype=np.float32),
            'W_nc': np.asarray(arrs[f'W_{i}'], dtype=np.float64),
            'center': np.asarray(arrs[f'center_{i}'], dtype=np.float64),
            'dir': np.asarray(arrs[f'dir_{i}'], dtype=np.float64),
            'radius': float(m['radius']),
            'paired_with': m.get('paired_with'),
        })
    return islands


def _save_outskirt_islands(mapdir: Path, islands: list[dict]) -> None:
    if not islands:
        return
    metas = []
    arrs: dict[str, np.ndarray] = {}
    for i, isl in enumerate(islands):
        metas.append({
            'tag': str(isl['tag']),
            'radius': float(isl['radius']),
            'paired_with': isl.get('paired_with'),
        })
        arrs[f'C_{i}'] = np.asarray(isl['C_nc'], dtype=np.float32)
        arrs[f'W_{i}'] = np.asarray(isl['W_nc'], dtype=np.float64)
        arrs[f'center_{i}'] = np.asarray(isl['center'], dtype=np.float64)
        arrs[f'dir_{i}'] = np.asarray(isl['dir'], dtype=np.float64)
    (mapdir / 'outskirt_islands.json').write_text(json.dumps(metas, indent=1), encoding='utf-8')
    np.savez(mapdir / 'outskirt_islands.npz', **arrs)


# ---------------------------------------------------------------- steps
def step_pca(a):
    from .build import apply_frozen_pca
    m = np.load(a.model)
    mean = np.ascontiguousarray(m['mean'], np.float32)
    comps = np.ascontiguousarray(m['components'], np.float32)
    X = np.load(a.input, mmap_mode='r')
    if X.ndim != 2 or X.shape[1] != mean.shape[0] or comps.shape[0] != mean.shape[0]:
        raise SystemExit(f'pca: shape mismatch input={X.shape}, mean={mean.shape}, components={comps.shape}')
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(a.output, mode='w+', dtype=np.float16, shape=(len(X), comps.shape[1]))
    ret = []
    for s in range(0, len(X), 65536):
        y, r = apply_frozen_pca(X[s:s + 65536], mean, comps)
        out[s:s + len(y)] = y
        ret.append(r)
    out.flush()
    log('pca', len(X), 'rows; mean share of squared length kept', round(float(np.concatenate(ret).mean()), 4))


def step_levels(a):
    from .centroids import array_readers, fit_spherical_emeans
    mapdir = Path(a.map)
    X = Vectors(a.vectors)
    sizes = sorted(int(s) for s in a.sizes.split(','))
    if not sizes or len(set(sizes)) != len(sizes) or sizes[0] < 1:
        raise SystemExit(f'levels: --sizes must be distinct positive integers, got {a.sizes!r}')
    dev = _device(a.device)
    n, d, read_block, gather = array_readers(X)
    for i, k in enumerate(sizes):
        out = mapdir / 'levels' / str(k)
        if (out / 'centroids.npy').exists():
            log('levels', k, 'exists')
            continue
        out.mkdir(parents=True, exist_ok=True)
        C, rec = fit_spherical_emeans(read_block, gather, n, d, k, seed=a.seed + i, epochs=a.epochs, device=dev, log=log)
        np.save(out / 'centroids.npy', C)
        (out / 'fit.json').write_text(json.dumps(rec, indent=1))
        log('levels', rec)
    rec_path = mapdir / 'recipe.json'
    existing = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    existing.update({
        'sizes_coarse_to_fine': sizes, 'rows': n, 'dim': d, 'emeans_epochs': a.epochs, 'seed': a.seed,
        'chain_k': cfg.CHAIN_K, 'chain_radius_frac': cfg.CHAIN_RADIUS_FRAC, 'ridge_fraction': cfg.RIDGE_FRACTION,
    })
    rec_path.write_text(json.dumps(existing, indent=1))


def step_top(a):
    from .build import pca3_positions, project_net
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    top = rec['sizes_coarse_to_fine'][0]
    C = _centroids(mapdir, top)
    if a.model:
        W = project_net(a.model, C, threads=a.threads)
        src = f'network {a.model}'
    elif a.positions:
        W = np.load(a.positions).astype(np.float64)
        src = f'positions {a.positions}'
    elif a.pca3:
        W = pca3_positions(C)
        src = 'pca3 (stand-in, not a validated top)'
    else:
        raise SystemExit('top: give --model, --positions or --pca3')
    assert W.shape == (len(C), 3) and np.isfinite(W).all()
    np.save(mapdir / 'top.npy', W)
    rec['top'] = src
    (mapdir / 'recipe.json').write_text(json.dumps(rec, indent=1))
    log('top', src, W.shape)


def step_chain(a):
    from .build import build_chain
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    sizes = rec['sizes_coarse_to_fine']
    t = time.monotonic()
    W = build_chain([_centroids(mapdir, s) for s in sizes], np.load(mapdir / 'top.npy'),
                    rfrac=cfg.CHAIN_RADIUS_FRAC, K=cfg.CHAIN_K, device=_device(a.device))
    np.savez(mapdir / 'world.npz', W=W[-1], **{f'l{s}': w for s, w in zip(sizes, W)})
    log('chain', sizes, round(time.monotonic() - t, 1), 's')


def step_rows(a):
    from .build import place_rows_from_store
    from .topk import exact_topk
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    fine = rec['sizes_coarse_to_fine'][-1]
    X = Vectors(a.vectors)
    C = _centroids(mapdir, fine)
    W = np.load(mapdir / 'world.npz')['W']
    t = time.monotonic()
    I15, S15 = exact_topk(lambda s, e: np.asarray(X[s:e], np.float32), len(X), C, k=cfg.CHAIN_K, device=_device(a.device))
    np.save(mapdir / 'top15.i32.npy', I15)
    np.save(mapdir / 'cos1.f32.npy', S15[:, 0].copy())
    ts = time.monotonic() - t
    R = place_rows_from_store(I15, X, W, C, threads=a.threads)
    assert np.isfinite(R).all() and len(R) == len(X)
    np.save(mapdir / 'layer.f32.npy', R.astype(np.float32))
    log('rows', len(X), 'search', round(ts, 1), 's, place', round(time.monotonic() - t - ts, 1), 's')


def step_build(a):
    if a.levels_python:
        cmd = [a.levels_python, '-m', 'basemap.recipe', 'levels', '--map', a.map, '--sizes', a.sizes, '--epochs', str(a.epochs),
               '--seed', str(a.seed), '--device', a.device, '--vectors', *a.vectors]
        env = dict(os.environ)
        root = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = root + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        if a.device == 'cpu':
            env['CUDA_VISIBLE_DEVICES'] = ''
        subprocess.run(cmd, check=True, env=env)
    else:
        step_levels(a)
    step_top(a)
    step_chain(a)
    step_rows(a)


def step_score(a):
    from .score import compute_truth, score_map, summarize
    mapdir = Path(a.map)
    X = Vectors(a.vectors)
    R = np.load(mapdir / 'layer.f32.npy', mmap_mode='r')
    n = len(R)
    assert len(X) == n, f'{len(X)} vector rows, {n} map rows'
    dev = _device(a.device)
    qp_path = mapdir / 'queries-pos.npy'
    if a.queries_pos:
        q_pos = np.load(a.queries_pos).astype(np.int64)
    elif qp_path.exists() and not a.new_queries:
        q_pos = np.load(qp_path)
    else:
        q_pos = np.sort(np.random.default_rng(a.seed).choice(n, min(a.queries, n), replace=False)).astype(np.int64)
    np.save(qp_path, q_pos)
    t = time.monotonic()
    truth, _ = compute_truth(lambda s, e: np.asarray(X[s:e], np.float32), n, q_pos, np.asarray(X[q_pos], np.float32), device=dev)
    np.save(mapdir / 'truth-top.i32.npy', truth)
    tt = time.monotonic() - t
    sc = score_map(np.asarray(R), q_pos, truth, device=dev)
    np.savez(mapdir / 'scores.npz', **sc)
    out = {'rows': n, 'truth_size': int(truth.shape[1]), **summarize(sc), 'truth_seconds': round(tt, 1), 'score_seconds': round(time.monotonic() - t - tt, 1)}
    if a.groups:
        bounds = [int(b) for b in a.groups.split(',')]
        edges = [0] + bounds + [n]
        out['groups'] = {f'rows {lo}..{hi}': summarize(sc, (q_pos >= lo) & (q_pos < hi)) for lo, hi in zip(edges[:-1], edges[1:]) if ((q_pos >= lo) & (q_pos < hi)).any()}
    (mapdir / 'scores.json').write_text(json.dumps(out, indent=1))
    log('score', json.dumps(out))


def step_rooms(a):
    from .rooms import cut_rooms_hierarchical, cut_rooms_kmeans, room_stats, space_rooms_numpy
    from .topk import centroid_radii
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    fine = rec['sizes_coarse_to_fine'][-1]
    W = np.load(mapdir / 'world.npz')['W']
    I15 = np.load(mapdir / 'top15.i32.npy', mmap_mode='r')
    c_mass = np.bincount(np.asarray(I15[:, 0]), minlength=len(W)).astype(np.int64)
    node_container = None
    thresholds = None
    if a.labels:
        node_room = np.load(a.labels).astype(np.int32)
        node_room_display = node_room
        k_rooms = int(node_room.max()) + 1
    elif a.flat:
        k_rooms = max(1, int(round(len(I15) / a.target_room_size)))
        node_room, _ = cut_rooms_kmeans(W, c_mass, k_rooms, seed=a.seed)
        node_room_display = node_room
        k_rooms = int(node_room.max()) + 1
    else:
        cut = cut_rooms_hierarchical(
            W, c_mass,
            target_room_size=a.target_room_size,
            target_containers=a.containers,
            seed=a.seed,
        )
        node_container = cut['node_container']
        node_room = cut['node_room_raw']
        node_room_display = cut['node_room_display']
        k_rooms = cut['n_rooms_raw']
        thresholds = cut['thresholds']
    rmass, rcen, rrad = room_stats(W, c_mass, node_room, k_rooms)
    rspaced = space_rooms_numpy(rcen, rrad, scale=cfg.FROZEN_UPDATE_SETTINGS['spacing_scale'], gap=cfg.FROZEN_UPDATE_SETTINGS['spacing_gap'])
    rad = centroid_radii(_centroids(mapdir, fine), k=cfg.CHAIN_K, device=_device(a.device))
    save_kw = dict(
        c_mass=c_mass, node_room=node_room, node_room_display=node_room_display,
        rmass=rmass, rmass_home=rmass, rcen=rcen, rcen_home=rcen, rrad=rrad, rrad_home=rrad,
        rspaced=rspaced, rspaced_home=rspaced, centroid_radii=rad,
    )
    if node_container is not None:
        save_kw['node_container'] = node_container
    if thresholds is not None:
        save_kw['balance_thresholds'] = np.array(
            [thresholds['dwarf_min_rows'], thresholds['giant_max_rows'], thresholds['giant_part_rows']],
            dtype=np.int64,
        )
    np.savez(mapdir / 'rooms.npz', **save_kw)
    dmass = np.bincount(node_room_display, weights=c_mass)
    extra = f'; {int(node_container.max()) + 1} containers, {len(dmass)} display rooms' if node_container is not None else ''
    log('rooms', k_rooms, f'obstacle rooms{extra}; display rows min/median/max', int(dmass.min()), int(np.median(dmass)), int(dmass.max()))


def step_update(a):
    from .rooms import stability_metrics
    from .update import apply_arrival, update_rooms
    src, out = Path(a.map), Path(a.out)
    assert src.resolve() != out.resolve(), 'update writes a new map directory; the source is not modified'
    if not (src / 'rooms.npz').exists():
        raise SystemExit(f"update: {src / 'rooms.npz'} not found; run 'python -m basemap.recipe rooms --map {src}' first")
    rec = _recipe(src)
    sizes = rec['sizes_coarse_to_fine']
    fine, top = sizes[-1], sizes[0]
    frozen, sha = cfg.load_update_settings(a.settings, strict=not a.allow_variant)
    dev = _device(a.device)
    Xv = Vectors(a.vectors)
    X_arr = np.ascontiguousarray(Xv[0:len(Xv)])  # one arriving batch is held in memory
    world = dict(np.load(src / 'world.npz'))
    rooms = dict(np.load(src / 'rooms.npz'))
    C_cur = _centroids(src, fine)
    W_cur = world['W']
    R_old = np.load(src / 'layer.f32.npy')
    cos1_old = np.load(src / 'cos1.f32.npy')
    n_rows_t0 = int(rec.get('rows_t0', len(cos1_old)))
    step = int(rec.get('updates', 0)) + 1
    n_home = len(rooms['rspaced_home'])
    rcen_home = rooms['rcen_home'] if 'rcen_home' in rooms else rooms['rcen'][:n_home]
    rrad_home = rooms['rrad_home'] if 'rrad_home' in rooms else rooms['rrad'][:n_home]
    rmass_home = rooms['rmass_home'] if 'rmass_home' in rooms else rooms['rmass'][:n_home]
    prior_islands = _load_outskirt_islands(src)
    t = time.monotonic()
    res = apply_arrival(
        X_arr, C_cur, W_cur, rooms['centroid_radii'], _centroids(src, top), world[f'l{top}'], rooms['rcen'], rooms['rrad'], frozen,
        cos1_p01=float(np.percentile(cos1_old[:n_rows_t0], float(frozen['novelty_cos1_percentile']))), seed=a.seed, tag=f'update-{step}',
        device=dev, threads=a.threads, rcen_t0=rcen_home, rrad_t0=rrad_home, rmass_t0=rmass_home,
        prior_outskirt_islands=prior_islands,
    )
    c0 = res['I15_app'][:, 0]
    rm = update_rooms(res['W_next'], c0, len(C_cur), rooms['c_mass'], rooms['node_room'], rooms['rspaced'], rooms['rspaced_home'],
                      frozen, seed=a.seed, step=step, device=dev, pos_arr=res['pos_arr'])
    wall = time.monotonic() - t

    out.mkdir(parents=True, exist_ok=True)
    for s in sizes[:-1]:
        (out / 'levels' / str(s)).mkdir(parents=True, exist_ok=True)
        np.save(out / 'levels' / str(s) / 'centroids.npy', _centroids(src, s))
    (out / 'levels' / str(fine)).mkdir(parents=True, exist_ok=True)
    np.save(out / 'levels' / str(fine) / 'centroids.npy', res['C_next'])
    world['W'] = res['W_next']
    world[f'l{fine}'] = res['W_next']
    np.savez(out / 'world.npz', **world)
    np.save(out / 'top.npy', np.load(src / 'top.npy'))
    layer = np.concatenate([R_old, res['pos_arr']], axis=0)
    np.save(out / 'layer.f32.npy', layer)
    np.save(out / 'top15.i32.npy', np.concatenate([np.load(src / 'top15.i32.npy'), res['I15_app']], axis=0))
    S1 = np.einsum('nd,nd->n', np.asarray(X_arr, np.float32), res['C_next'][c0])
    np.save(out / 'cos1.f32.npy', np.concatenate([cos1_old, S1.astype(np.float32)]))
    disp = np.concatenate([rooms['node_room_display'], rm['node_room_display'][len(C_cur):] - rm['new_rooms'][0] + int(rooms['node_room_display'].max()) + 1])
    out_rooms = dict(
        c_mass=rm['c_mass'], node_room=rm['node_room'], node_room_display=disp, rmass=rm['rmass'], rmass_home=rmass_home,
        rcen=rm['rcen'], rcen_home=rcen_home, rrad=rm['rrad'], rrad_home=rrad_home, rspaced=rm['rspaced'],
        rspaced_home=rooms['rspaced_home'], centroid_radii=res['rad_next'],
    )
    if 'node_container' in rooms:
        nc_next = np.full(len(res['W_next']), -1, dtype=np.int32)
        nc_next[:len(C_cur)] = rooms['node_container']
        if len(res['W_next']) > len(C_cur):
            nc_next[len(C_cur):] = int(rooms['node_container'].max()) + 1
        out_rooms['node_container'] = nc_next
    if 'balance_thresholds' in rooms:
        out_rooms['balance_thresholds'] = rooms['balance_thresholds']
    np.savez(out / 'rooms.npz', **out_rooms)
    _save_outskirt_islands(out, res['outskirt_islands'])
    stab = stability_metrics(R_old, layer[:len(R_old)], rooms['rspaced_home'], rrad_home, rm['rspaced'], np.arange(n_home, dtype=np.int32))
    settings_used = dict(res['settings_used'])
    for k in ('spring_weight', 'spacing_scale', 'spacing_gap', 'target_room_size',
              'new_room_balance_enabled', 'new_room_balance_scope', 'new_room_balance_decoupled_from_obs_spheres',
              'new_room_balance_dwarf_min_rows', 'new_room_balance_giant_max_rows', 'new_room_balance_giant_part_rows'):
        if k in frozen:
            settings_used[k] = frozen[k]
    doc = {
        'step': step, 'rows_before': int(len(R_old)), 'rows_added': int(len(X_arr)), 'centroids_before': int(len(C_cur)),
        'centroids_added': int(len(res['C_nf'])), 'coarse_anchors_added': int(len(res['C_nc'])),
        'rooms_before': int(rm['new_rooms'][0]), 'rooms_added': int(rm['new_rooms'][1] - rm['new_rooms'][0]),
        'display_rooms_added': int(rm['n_rooms_display'] - rm['new_rooms'][0]), 'balance': rm['balance'],
        'outskirt_diag': res['outskirt_diag'],
        'meta': res['meta'], 'majority_side': res['maj_side_stats'], 'timings': res['timings'], 'wall_s': round(wall, 2),
        'stability': stab, 'settings_file': str(a.settings) if a.settings else 'built-in FROZEN_UPDATE_SETTINGS',
        'settings_sha256': sha or cfg.FROZEN_UPDATE_SETTINGS_SHA256, 'settings_used': settings_used, 'seed': a.seed, 'device': dev,
    }
    (out / 'update.json').write_text(json.dumps(doc, indent=1))
    rec['updates'] = step
    rec['rows_t0'] = n_rows_t0
    rec['rows'] = int(len(layer))
    (out / 'recipe.json').write_text(json.dumps(rec, indent=1))
    log('update', json.dumps({k: doc[k] for k in ('rows_added', 'centroids_added', 'rooms_added', 'wall_s')}), 'unmoved', stab['t0_unmoved_share'])


# ---------------------------------------------------------------- parser
def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m basemap.recipe', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='step', required=True)

    def common(q, vectors=False, device=True):
        q.add_argument('--map', required=True, help='map directory')
        if vectors:
            q.add_argument('--vectors', required=True, nargs='+', help='.npy file(s) of unit rows, concatenated in order')
        if device:
            q.add_argument('--device', default='auto', help='auto, cpu or cuda (default auto)')

    q = sub.add_parser('pca', help='frozen PCA and renormalization (MONET: 1536 to 768)')
    q.add_argument('--model', default=str(cfg.MACHINE_DEFAULTS['monet_pca_model']), help='npz with arrays mean and components')
    q.add_argument('--input', required=True); q.add_argument('--output', required=True)
    q.set_defaults(fn=step_pca)

    def levels_args(q):
        q.add_argument('--sizes', required=True, help='centroid counts, comma separated, e.g. 32768,262144,1048576')
        q.add_argument('--epochs', type=int, default=cfg.EMEANS_EPOCHS)
        q.add_argument('--seed', type=int, default=0)

    def top_args(q):
        g = q.add_mutually_exclusive_group()
        g.add_argument('--model', help='trained top network checkpoint')
        g.add_argument('--positions', help='.npy (k, 3) positions of the coarsest centroids')
        g.add_argument('--pca3', action='store_true', help='stand-in top from PCA (not validated; for tests)')
        q.add_argument('--threads', type=int, default=10)

    q = sub.add_parser('levels', help='fit centroid levels with spherical e-means'); common(q, vectors=True); levels_args(q); q.set_defaults(fn=step_levels)
    q = sub.add_parser('top', help='positions of the coarsest level'); common(q, device=False); top_args(q); q.set_defaults(fn=step_top)
    q = sub.add_parser('chain', help='place each finer level among its 15 nearest coarser centroids'); common(q); q.set_defaults(fn=step_chain)
    q = sub.add_parser('rows', help='place every row among its 15 nearest finest centroids'); common(q, vectors=True)
    q.add_argument('--threads', type=int, default=10); q.set_defaults(fn=step_rows)
    q = sub.add_parser('build', help='levels, top, chain, rows'); common(q, vectors=True); levels_args(q); top_args(q)
    q.add_argument('--levels-python', help='interpreter with faiss.contrib.e_means, used for the levels step only'); q.set_defaults(fn=step_build)
    q = sub.add_parser('score', help='wider score and B15'); common(q, vectors=True)
    q.add_argument('--queries', type=int, default=4096); q.add_argument('--seed', type=int, default=0)
    q.add_argument('--queries-pos', help='.npy of query row numbers (overrides sampling)')
    q.add_argument('--new-queries', action='store_true', help='resample even if queries-pos.npy exists')
    q.add_argument('--groups', help='row boundaries, comma separated, to report scores per row range (e.g. rows before and after an update)')
    q.set_defaults(fn=step_score)
    q = sub.add_parser('rooms', help='base room cut (unified hierarchical e3dbal by default), spheres and spacing'); common(q)
    q.add_argument('--target-room-size', type=int, default=cfg.FROZEN_UPDATE_SETTINGS['target_room_size'])
    q.add_argument('--containers', type=int, default=None, help='target Level-1 container count (default: auto from room count, 150 at scale)')
    q.add_argument('--flat', action='store_true', help='use legacy flat 1-level k-means cut instead of hierarchical containers + balanced rooms')
    q.add_argument('--labels', help='.npy room id per finest centroid, to use rooms cut elsewhere'); q.add_argument('--seed', type=int, default=0)
    q.set_defaults(fn=step_rooms)
    q = sub.add_parser('update', help='local surgery: add rows without moving existing ones'); common(q, vectors=True)
    q.add_argument('--out', required=True, help='new map directory (the source map is left as it is)')
    q.add_argument('--settings', help=f'frozen settings JSON (default: built-in copy; on gsv {cfg.MACHINE_DEFAULTS["frozen_update_settings"]})')
    q.add_argument('--allow-variant', action='store_true', help='accept a settings file that differs from the frozen recipe')
    q.add_argument('--seed', type=int, default=0); q.add_argument('--threads', type=int, default=10)
    q.set_defaults(fn=step_update)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
