"""Command line for the recipe: ``python -m basemap.recipe <step> ...``.

A map is a directory:

  recipe.json                 chain sizes (coarse to fine), map_dim (2 or 3) and the parameters used
  levels/<size>/centroids.npy unit float32 centroids of one level, fit.json beside it (may be links, see init)
  parents.npz                 optional ``p<size>`` int32 (k, 15) nearest coarser centroids per finer level (init)
  center.npy, center.json     optional mean of the base vectors, subtracted before every use (center)
  top.npy                     float64 (k, map_dim) positions of the coarsest level
  world.npz                   ``l<size>`` float64 positions of each level, ``W`` = the finest
  top15.i32.npy, cos1.f32.npy each row's 15 nearest finest centroids and its cosine to the nearest
  layer.f32.npy               float32 (n, map_dim) row positions, in the order of the vectors
  queries-pos.npy, truth-top.i32.npy, scores.npz, scores.json     written by ``score``
  rooms.npz                   written by ``rooms`` and ``update``

Vectors are ``.npy`` files of unit rows (float16 or float32), opened as memmaps. Each ``--vectors``
argument is one part; parts are read as one concatenated array, in the order given. A part may be
several files joined by commas (read as one array) and may end in ``@index.npy``: an int array whose
i-th entry is the row of that part that is the map's i-th row of the part (a storage-order mapping).

Steps:  pca, levels, init, center, top, chain, rows, build (levels + top + chain + rows), score, rooms, update.
``--dim 2`` makes a flat map (levels, init, top, build); every later step follows top.npy's width.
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


class _Files:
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


class _Indexed:
    """Rows ``index[i]`` of a ``_Files`` array: a slice reads one covering range when the index is increasing."""

    def __init__(self, base: _Files, index: np.ndarray):
        self.base, self.index = base, np.asarray(index, np.int64)
        if len(self.index) and (self.index.min() < 0 or self.index.max() >= len(base)):
            raise IndexError(f'index rows outside 0..{len(base) - 1}')
        self.dtype = base.dtype
        self.shape = (len(self.index), base.shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            assert step == 1
            idx = self.index[a:b]
            if len(idx) and np.all(np.diff(idx) > 0) and idx[-1] - idx[0] < 4 * len(idx) + 1024:
                return np.asarray(self.base[int(idx[0]):int(idx[-1]) + 1])[idx - idx[0]]
            return self.base[idx]
        return self.base[self.index[np.asarray(key, np.int64)]]


class Vectors:
    """The map's rows read from one or more parts (see the module doc), optionally centred.

    center: ``(d,)`` mean subtracted from every row, rows renormalised to unit length (the ``center``
    step); rows then come back as float32."""

    def __init__(self, specs, center: np.ndarray | None = None):
        if not specs:
            raise ValueError('Vectors requires at least one .npy path')
        self.parts = []
        for sp in specs:
            sp = str(sp)
            files, _, idx = sp.partition('@')
            base = _Files(files.split(','))
            self.parts.append(_Indexed(base, np.load(idx)) if idx else base)
        dim = int(self.parts[0].shape[1])
        for sp, part in zip(specs[1:], self.parts[1:]):
            if int(part.shape[1]) != dim:
                raise ValueError(f'{sp}: width {part.shape[1]} != {dim} ({specs[0]})')
        self.center = None if center is None else np.asarray(center, np.float32)
        self.dtype = np.float32 if self.center is not None else np.result_type(*(p.dtype for p in self.parts))
        self.starts = np.cumsum([0] + [len(p) for p in self.parts])
        self.shape = (int(self.starts[-1]), dim)

    def __len__(self):
        return self.shape[0]

    def _post(self, x):
        if self.center is None:
            return x
        x = np.asarray(x, np.float32) - self.center
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def __getitem__(self, key):
        if isinstance(key, slice):
            a, b, step = key.indices(len(self))
            assert step == 1
            out = [np.asarray(p[max(a, s) - s:min(b, e) - s], dtype=self.dtype if self.center is None else None)
                   for p, s, e in zip(self.parts, self.starts[:-1], self.starts[1:]) if max(a, s) < min(b, e)]
            x = out[0] if len(out) == 1 else (np.concatenate(out) if out else np.zeros((0, self.shape[1]), self.dtype))
            return self._post(x)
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
                tmp[o] = self._post(np.asarray(p[loc[o]]))
                out[m] = tmp
        return out


CONE_WARN = 0.3
"""Mean-vector norm of unit rows above which the space is a narrow cone: cosine neighbourhoods then follow the
cone more than content, and the ``center`` step is recommended."""


def cone_score(X, sample: int = 65536) -> float:
    """Norm of the mean of ``sample`` evenly spaced unit rows (0 for an isotropic space, near 1 for a narrow cone)."""
    n = len(X)
    rows = np.unique(np.linspace(0, n - 1, min(sample, n)).astype(np.int64))
    x = np.asarray(X[rows], np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return float(np.linalg.norm(x.mean(0)))


def _center_of(mapdir: Path):
    p = mapdir / 'center.npy'
    return np.load(p) if p.exists() else None


def _vectors(mapdir: Path, specs, check: bool = True) -> 'Vectors':
    """Vectors for a map: centred when the map has center.npy; otherwise warns when the rows form a narrow cone."""
    c = _center_of(mapdir)
    X = Vectors(specs, center=c)
    if c is None and check:
        cs = cone_score(X)
        if cs > CONE_WARN:
            log(f'WARNING: cone score {cs:.2f} > {CONE_WARN} (mean of unit rows); cosine neighbourhoods may follow the cone. '
                f"Consider 'python -m basemap.recipe center --map {mapdir} --vectors ...' before levels.")
    return X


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
    X = _vectors(mapdir, a.vectors)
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
        'map_dim': int(a.dim), 'centered': (mapdir / 'center.npy').exists(),
    })
    rec_path.write_text(json.dumps(existing, indent=1))


def _map_dim(rec: dict, a=None) -> int:
    d = getattr(a, 'dim', None) if a is not None else None
    return int(d if d is not None else rec.get('map_dim', 3))


def step_top(a):
    from .build import pca_positions, project_net, umap_positions
    from .dreams import dreams_opentsne_positions
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    dim = _map_dim(rec, a)
    top = rec['sizes_coarse_to_fine'][0]
    C = _centroids(mapdir, top)
    if a.model:
        W = project_net(a.model, C, threads=a.threads)
        src = f'network {a.model}'
    elif a.positions:
        W = np.load(a.positions).astype(np.float64)
        src = f'positions {a.positions}'
    elif a.umap:
        W = umap_positions(C, dim=dim, n_neighbors=a.umap_neighbors, min_dist=a.umap_min_dist, seed=a.umap_seed)
        import umap
        src = 'umap'
        rec['top_umap'] = dict(n_components=dim, metric='cosine', n_neighbors=a.umap_neighbors, min_dist=a.umap_min_dist,
                               random_state=a.umap_seed, init='spectral', umap_learn=umap.__version__)
    elif a.pca3 or a.pca:
        W = pca_positions(C, dim)
        src = f'pca{dim} (stand-in, not a validated top)'
    elif a.dreams or not (a.model or a.positions or a.umap or a.pca3 or a.pca):
        W, dmeta = dreams_opentsne_positions(
            C, dim=dim, perplexity=a.dreams_perplexity, lam=a.dreams_lam,
            seed=a.dreams_seed, threads=a.threads, python_exe=a.dreams_python,
        )
        src = 'dreams_opentsne'
        rec['top_dreams'] = dmeta
    else:
        raise SystemExit('top: give --dreams, --model, --positions, --umap or --pca')
    if W.shape != (len(C), dim) or not np.isfinite(W).all():
        raise SystemExit(f'top: positions have shape {W.shape}, expected ({len(C)}, {dim}) (--dim {dim})')
    np.save(mapdir / 'top.npy', W)
    rec['top'] = src
    rec['map_dim'] = dim
    (mapdir / 'recipe.json').write_text(json.dumps(rec, indent=1))
    log('top', src, W.shape)


def step_client(a):
    from .client import build_client_index
    mapdir = Path(a.map)
    X = _vectors(mapdir, a.vectors, check=False) if a.vectors else None
    meta = build_client_index(
        mapdir, train_vectors=X, m=a.pq_m, nbits=a.pq_nbits,
        train_sample=a.train_sample, seed=a.seed, threads=a.threads,
    )
    log('client', json.dumps(meta))


def step_query(a):
    from .client import query_client_positions
    mapdir = Path(a.map)
    Xv = Vectors(a.vectors)
    Xq = np.asarray(Xv[0:len(Xv)], dtype=np.float32)
    coords, ids, meta = query_client_positions(
        mapdir, Xq, shortlist=a.shortlist, k=a.k, threads=a.threads, exact=a.exact,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, coords)
    if a.out_ids:
        np.save(a.out_ids, ids)
    log('query', json.dumps(meta))


def step_chain(a):
    from .build import build_chain
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    sizes = rec['sizes_coarse_to_fine']
    t = time.monotonic()
    par = None
    if (mapdir / 'parents.npz').exists():          # parent lists given at init (an existing build's own)
        z = np.load(mapdir / 'parents.npz')
        par = [z[f'p{s}'] for s in sizes[1:]]
        log('chain: parent lists from parents.npz')
    W = build_chain([_centroids(mapdir, s) for s in sizes], np.load(mapdir / 'top.npy'), parent_ids=par,
                    rfrac=cfg.CHAIN_RADIUS_FRAC, K=cfg.CHAIN_K, device=_device(a.device))
    np.savez(mapdir / 'world.npz', W=W[-1], **{f'l{s}': w for s, w in zip(sizes, W)})
    log('chain', sizes, round(time.monotonic() - t, 1), 's')


def step_rows(a):
    from .build import place_rows_from_store
    from .topk import exact_topk
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    fine = rec['sizes_coarse_to_fine'][-1]
    X = _vectors(mapdir, a.vectors)
    C = _centroids(mapdir, fine)
    W = np.load(mapdir / 'world.npz')['W']
    t = time.monotonic()
    if (mapdir / 'top15.i32.npy').exists() and not a.search:      # given at init: an existing build's own search
        I15 = np.load(mapdir / 'top15.i32.npy', mmap_mode='r')
        if len(I15) != len(X) or I15.shape[1] < cfg.CHAIN_K:
            raise SystemExit(f'rows: top15.i32.npy has shape {I15.shape}, vectors {len(X)} rows')
        log('rows: nearest finest centroids from top15.i32.npy (no search; --search to redo it)')
        if not (mapdir / 'cos1.f32.npy').exists():
            cos1 = np.empty(len(X), np.float32)
            for s0 in range(0, len(X), 1 << 20):
                s1 = min(len(X), s0 + (1 << 20))
                cos1[s0:s1] = np.einsum('nd,nd->n', np.asarray(X[s0:s1], np.float32), C[np.asarray(I15[s0:s1, 0])])
            np.save(mapdir / 'cos1.f32.npy', cos1)
    else:
        I15, S15 = exact_topk(lambda s, e: np.asarray(X[s:e], np.float32), len(X), C, k=cfg.CHAIN_K, device=_device(a.device))
        np.save(mapdir / 'top15.i32.npy', I15)
        np.save(mapdir / 'cos1.f32.npy', S15[:, 0].copy())
    ts = time.monotonic() - t
    R = place_rows_from_store(I15, X, W, C, threads=a.threads)
    assert np.isfinite(R).all() and len(R) == len(X)
    np.save(mapdir / 'layer.f32.npy', R.astype(np.float32))
    log('rows', len(X), 'search', round(ts, 1), 's, place', round(time.monotonic() - t - ts, 1), 's')


def step_init(a):
    """A new map directory that starts from an existing one's levels (and, optionally, its row search and parent
    lists), so top / chain / rows can run without refitting. Files are symbolic links unless --copy."""
    import shutil
    src, out = Path(a.source), Path(a.map)
    if out.resolve() == src.resolve():
        raise SystemExit('init: --map must be a new directory')
    names = a.levels.split(',') if a.levels else sorted(p.name for p in (src / 'levels').iterdir() if (p / 'centroids.npy').exists())
    sizes = {}
    for nm in names:
        f = (src / 'levels' / nm / 'centroids.npy').resolve()
        k = int(np.load(f, mmap_mode='r').shape[0])
        if k in sizes:
            raise SystemExit(f'init: two source levels have {k} centroids')
        sizes[k] = f
    order = sorted(sizes)

    def put(f, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        shutil.copyfile(f, dst) if a.copy else os.symlink(Path(f).resolve(), dst)
    for k in order:
        put(sizes[k], out / 'levels' / str(k) / 'centroids.npy')
    rec = {'sizes_coarse_to_fine': order, 'dim': int(np.load(sizes[order[0]], mmap_mode='r').shape[1]), 'map_dim': int(a.dim),
           'chain_k': cfg.CHAIN_K, 'chain_radius_frac': cfg.CHAIN_RADIUS_FRAC, 'ridge_fraction': cfg.RIDGE_FRACTION,
           'levels_from': {str(k): str(sizes[k]) for k in order}}
    if a.top15:
        I = np.load(a.top15, mmap_mode='r')
        if I.dtype != np.int32 or I.ndim != 2 or I.shape[1] < cfg.CHAIN_K or int(I[:4096].max()) >= order[-1]:
            raise SystemExit(f'init: --top15 must be int32 (n, >=15) ids into the finest level, got {I.dtype} {I.shape}')
        put(a.top15, out / 'top15.i32.npy'); rec['rows'] = int(len(I)); rec['top15_from'] = str(Path(a.top15).resolve())
    if a.cos1:
        c = np.load(a.cos1, mmap_mode='r'); np.save(out / 'cos1.f32.npy', np.asarray(c, np.float32)); rec['cos1_from'] = str(Path(a.cos1).resolve())
    if a.parents:
        z = np.load(a.parents); keys = a.parent_keys.split(',')
        if len(keys) != len(order) - 1:
            raise SystemExit(f'init: --parent-keys needs {len(order) - 1} keys (one per finer level, coarse to fine)')
        par = {}
        for k, key in zip(order[1:], keys):
            P = np.asarray(z[key])
            if len(P) != k or P.shape[1] < cfg.CHAIN_K:
                raise SystemExit(f'init: {key} has shape {P.shape}, level {k} needs ({k}, >=15)')
            par[f'p{k}'] = np.ascontiguousarray(P[:, :cfg.CHAIN_K]).astype(np.int64)
        np.savez(out / 'parents.npz', **par); rec['parents_from'] = f'{Path(a.parents).resolve()} {a.parent_keys}'
    (out / 'recipe.json').write_text(json.dumps(rec, indent=1))
    log('init', out, 'levels', order, 'top15' if a.top15 else '', 'parents' if a.parents else '')


def step_center(a):
    """Mean of the base vectors (unit rows, float64 accumulation) stored as center.npy; every later step that reads
    vectors through this map subtracts it and renormalises, including the arrivals of ``update``."""
    mapdir = Path(a.map)
    mapdir.mkdir(parents=True, exist_ok=True)
    X = Vectors(a.vectors)
    s = np.zeros(X.shape[1], np.float64)
    for s0 in range(0, len(X), 1 << 18):
        x = np.asarray(X[s0:min(len(X), s0 + (1 << 18))], np.float32)
        s += (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).sum(0, dtype=np.float64)
    mu = (s / len(X)).astype(np.float32)
    after = cone_score(Vectors(a.vectors, center=mu))
    np.save(mapdir / 'center.npy', mu)
    doc = dict(rows=len(X), cone_score_before=round(float(np.linalg.norm(mu)), 4), cone_score_after=round(after, 4))
    (mapdir / 'center.json').write_text(json.dumps(doc, indent=1))
    rp = mapdir / 'recipe.json'
    if rp.exists():
        rec = json.loads(rp.read_text()); rec['centered'] = True; rp.write_text(json.dumps(rec, indent=1))
    log('center', json.dumps(doc))


def step_build(a):
    if a.levels_python:
        cmd = [a.levels_python, '-m', 'basemap.recipe', 'levels', '--map', a.map, '--sizes', a.sizes, '--epochs', str(a.epochs), '--dim', str(a.dim),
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
    X = _vectors(mapdir, a.vectors, check=False)
    R = np.load(mapdir / 'layer.f32.npy', mmap_mode='r')
    n = len(R)
    assert len(X) == n, f'{len(X)} vector rows, {n} map rows'
    dev = _device(a.device)
    inductive = bool(a.query_vectors or a.query_coords)
    if inductive:
        if not (a.query_vectors and a.query_coords):
            raise SystemExit('score: --query-vectors and --query-coords must both be provided for inductive OOS mode')
        Xq = _vectors(mapdir, [a.query_vectors], check=False)
        q_vecs = np.asarray(Xq[0:len(Xq)], np.float32)
        q_coords = np.asarray(np.load(a.query_coords), np.float32)
        assert len(q_vecs) == len(q_coords), f'{len(q_vecs)} query vectors, {len(q_coords)} query coords'
        q_pos = None
    else:
        q_coords = None
        qp_path = mapdir / 'queries-pos.npy'
        if a.queries_pos:
            q_pos = np.load(a.queries_pos).astype(np.int64)
        elif qp_path.exists() and not a.new_queries:
            q_pos = np.load(qp_path)
        else:
            q_pos = np.sort(np.random.default_rng(a.seed).choice(n, min(a.queries, n), replace=False)).astype(np.int64)
        np.save(qp_path, q_pos)
        q_vecs = np.asarray(X[q_pos], np.float32)

    ntop = max(15, n // 1000)
    if a.truth_n is not None:
        ntop = max(ntop, max(15, int(a.truth_n) // 1000))
    if a.full_bk:
        from . import KS
        ntop = max(ntop, min(max(KS), n - (0 if inductive else 1)))

    t = time.monotonic()
    truth, _ = compute_truth(lambda s, e: np.asarray(X[s:e], np.float32), n, q_pos, q_vecs, device=dev, ntop=ntop, exclude_self=not inductive)
    if not inductive:
        np.save(mapdir / 'truth-top.i32.npy', truth)
    tt = time.monotonic() - t
    sc = score_map(np.asarray(R), q_pos, truth, device=dev, q_coords=q_coords, truth_n=a.truth_n)
    out_prefix = a.out_prefix or ''
    np.savez(mapdir / f'{out_prefix}scores.npz', **sc)
    out = {'rows': n, 'truth_size': int(truth.shape[1]), 'inductive': inductive, **summarize(sc), 'truth_seconds': round(tt, 1), 'score_seconds': round(time.monotonic() - t - tt, 1)}
    if a.truth_n is not None:
        out['truth_n'] = int(a.truth_n)
    if a.groups and not inductive:
        bounds = [int(b) for b in a.groups.split(',')]
        edges = [0] + bounds + [n]
        out['groups'] = {f'rows {lo}..{hi}': summarize(sc, (q_pos >= lo) & (q_pos < hi)) for lo, hi in zip(edges[:-1], edges[1:]) if ((q_pos >= lo) & (q_pos < hi)).any()}
    if a.diagnostics:
        from .diagnostics import coranking_metrics, false_neighbor_excess, global_shepard_spearman, spatial_clumping_panel
        rng = np.random.default_rng(a.seed)
        ref_n = min(100_000, n)
        ref_idx = np.sort(rng.choice(n, ref_n, replace=False))
        X_ref = np.asarray(X[ref_idx], np.float32)
        Y_ref = np.asarray(R[ref_idx], np.float32)
        q_ref_idx = None
        if not inductive:
            pos_in_ref = np.searchsorted(ref_idx, q_pos)
            in_ref = (pos_in_ref < ref_n) & (ref_idx[np.minimum(pos_in_ref, ref_n - 1)] == q_pos)
            q_ref_idx = np.where(in_ref, pos_in_ref, -1)
        q_c_eff = q_coords if inductive else np.asarray(R[q_pos], np.float32)
        cr = coranking_metrics(X_ref, Y_ref, q_vecs, q_c_eff, q_ref_idx=q_ref_idx, device=dev)
        cr_pub = {k: v for k, v in cr.items() if k != 'per_query'}
        ex = false_neighbor_excess(q_vecs, sc['top15'], truth[:, :15], lambda idx: np.asarray(X[idx], np.float32))
        ex_pub = {k: v for k, v in ex.items() if k != 'per_query'}
        sh_n = min(2048, ref_n)
        sh_idx = np.linspace(0, ref_n - 1, sh_n, dtype=np.int64)
        sh = global_shepard_spearman(X_ref[sh_idx], Y_ref[sh_idx])
        gap_n = min(50_000 if R.shape[1] == 2 else 15_000, ref_n)
        gap_sel = np.sort(rng.choice(ref_n, gap_n, replace=False))
        W_fine = np.load(mapdir / 'world.npz')['W'] if (mapdir / 'world.npz').exists() else None
        c0 = np.load(mapdir / 'top15.i32.npy', mmap_mode='r')[:, 0] if (mapdir / 'top15.i32.npy').exists() else None
        cl = spatial_clumping_panel(np.asarray(R), W_fine=W_fine, c0=c0, X_gap=X_ref[gap_sel], Y_gap=Y_ref[gap_sel], seed=a.seed)
        out['diagnostics'] = {'coranking': cr_pub, 'excess': ex_pub, 'shepard': sh, 'clumping': cl}
    (mapdir / f'{out_prefix}scores.json').write_text(json.dumps(out, indent=1))
    log('score', json.dumps(out))


def step_rooms(a):
    from .rooms import cut_rooms_hierarchical, cut_rooms_kmeans, room_stats, space_rooms
    from .topk import centroid_radii
    mapdir = Path(a.map)
    rec = _recipe(mapdir)
    fine = rec['sizes_coarse_to_fine'][-1]
    W = np.load(mapdir / 'world.npz')['W']
    I15 = np.load(mapdir / 'top15.i32.npy', mmap_mode='r')
    c_mass = np.bincount(np.asarray(I15[:, 0]), minlength=len(W)).astype(np.int64)
    node_container = None
    thresholds = None
    dev = _device(a.device)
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
            workers=12,
        )
        node_container = cut['node_container']
        node_room = cut['node_room_raw']
        node_room_display = cut['node_room_display']
        k_rooms = cut['n_rooms_raw']
        thresholds = cut['thresholds']
    rmass, rcen, rrad = room_stats(W, c_mass, node_room, k_rooms)
    rspaced = space_rooms(rcen, rrad, scale=cfg.FROZEN_RECIPE_V2['spacing_scale'], gap=cfg.FROZEN_RECIPE_V2['spacing_gap'], device=dev)
    rad = centroid_radii(_centroids(mapdir, fine), k=cfg.CHAIN_K, device=dev)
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
    Xv = _vectors(src, a.vectors, check=False)   # the base map's center (if any) is applied to the arrivals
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
        c_mass_cur=rooms['c_mass'],
        median_cos1_t0=float(np.median(cos1_old[:n_rows_t0])),
    )
    c0 = res['I15_app'][:, 0]
    rm = update_rooms(res['W_next'], c0, len(C_cur), rooms['c_mass'], rooms['node_room'], rooms['rspaced'], rooms['rspaced_home'],
                      frozen, seed=a.seed, step=step, device=dev, pos_arr=res['pos_arr'],
                      overload_parent_ids=res['overload_parent_ids'])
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
    if (src / 'center.npy').exists():
        np.save(out / 'center.npy', np.load(src / 'center.npy'))
        if (src / 'center.json').exists():
            (out / 'center.json').write_text((src / 'center.json').read_text())
    layer = np.concatenate([R_old, res['pos_arr']], axis=0)
    np.save(out / 'layer.f32.npy', layer)
    np.save(out / 'top15.i32.npy', np.concatenate([np.load(src / 'top15.i32.npy'), res['I15_app']], axis=0))
    S1 = np.einsum('nd,nd->n', np.asarray(X_arr, np.float32), res['C_next'][c0])
    np.save(out / 'cos1.f32.npy', np.concatenate([cos1_old, S1.astype(np.float32)]))
    k_nov = int(res['k_nf_nov'])
    ov_par = res['overload_parent_ids']
    old_disp = rooms['node_room_display']
    disp = np.full(len(res['W_next']), -1, dtype=np.int32)
    disp[:len(C_cur)] = old_disp
    if k_nov > 0:
        disp[len(C_cur):len(C_cur) + k_nov] = rm['node_room_display'][len(C_cur):len(C_cur) + k_nov] - rm['new_rooms'][0] + int(old_disp.max()) + 1
    if len(ov_par) > 0:
        disp[len(C_cur) + k_nov:] = old_disp[ov_par]
    out_rooms = dict(
        c_mass=rm['c_mass'], node_room=rm['node_room'], node_room_display=disp, rmass=rm['rmass'], rmass_home=rmass_home,
        rcen=rm['rcen'], rcen_home=rcen_home, rrad=rm['rrad'], rrad_home=rrad_home, rspaced=rm['rspaced'],
        rspaced_home=rooms['rspaced_home'], centroid_radii=res['rad_next'],
    )
    if 'node_container' in rooms:
        from scipy.spatial import cKDTree
        from sklearn.cluster import KMeans
        old_nc = rooms['node_container'].astype(np.int32)
        nc_next = np.full(len(res['W_next']), -1, dtype=np.int32)
        nc_next[:len(C_cur)] = old_nc
        nxt_cid = int(old_nc.max()) + 1 if len(old_nc) else 0
        if len(ov_par) > 0:
            nc_next[len(C_cur) + k_nov:] = old_nc[ov_par]
        if k_nov > 0:
            od = res['outskirt_diag']
            nf_anc = res['nf_anchor_idx']
            anc_modes = od.get('anchor_modes') if isinstance(od, dict) else None
            anc_tags = od.get('anchor_tags') if isinstance(od, dict) else None
            if anc_modes is None:
                anc_modes = ['interior_1c'] * max(len(res['C_nc']), 1)
                anc_tags = [f'update-{step}'] * max(len(res['C_nc']), 1)
            t0_tree = cKDTree(W_cur)
            tag_to_cid: dict[str, int] = {}
            # Map existing island tags to their container ids if present on prior islands
            for isl in prior_islands:
                if 'container_id' in isl:
                    tag_to_cid[isl['tag']] = int(isl['container_id'])
            for i_nf in range(k_nov):
                a_id = int(nf_anc[i_nf]) if i_nf < len(nf_anc) else 0
                mode = anc_modes[a_id] if a_id < len(anc_modes) else 'interior_1c'
                atag = anc_tags[a_id] if a_id < len(anc_tags) else f'update-{step}'
                if mode == 'interior_1c':
                    _, nn_i = t0_tree.query(res['W_next'][len(C_cur) + i_nf])
                    nc_next[len(C_cur) + i_nf] = int(old_nc[int(nn_i)])
                else:
                    paired = (od.get('anchor_paired')[a_id] if (isinstance(od, dict) and od.get('anchor_paired') is not None and a_id < len(od['anchor_paired'])) else None)
                    key = paired if (paired is not None and paired in tag_to_cid) else atag
                    if key not in tag_to_cid:
                        tag_to_cid[key] = nxt_cid
                        nxt_cid += 1
                    nc_next[len(C_cur) + i_nf] = tag_to_cid[key]
            # Split any interior container pushed over 2.5x median container mass
            c_sz = np.bincount(nc_next, weights=rm['c_mass'].astype(np.float64), minlength=nxt_cid)
            nz_sz = c_sz[c_sz > 0]
            med_c = float(np.median(nz_sz)) if len(nz_sz) else 0.0
            if med_c > 0:
                for cid in range(int(old_nc.max()) + 1):
                    if c_sz[cid] > 2.5 * med_c:
                        # Split only newly added interior centroids in this container so T0 labels stay untouched
                        m_new = len(C_cur) + np.flatnonzero(nc_next[len(C_cur):len(C_cur) + k_nov] == cid)
                        parts = min(int(np.ceil(c_sz[cid] / (1.5 * med_c))), len(m_new))
                        if parts >= 2:
                            km_c = KMeans(n_clusters=parts, n_init=2, random_state=a.seed).fit(
                                res['W_next'][m_new], sample_weight=np.maximum(rm['c_mass'][m_new].astype(np.float64), 1.0)
                            )
                            lbl = km_c.labels_
                            for p_i in range(1, int(lbl.max()) + 1):
                                nc_next[m_new[lbl == p_i]] = nxt_cid
                                nxt_cid += 1
            for isl in res['outskirt_islands']:
                if isl['tag'] in tag_to_cid:
                    isl['container_id'] = tag_to_cid[isl['tag']]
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
        'stability': stab, 'settings_file': str(a.settings) if a.settings else 'built-in FROZEN_RECIPE_V2',
        'settings_sha256': sha or cfg.FROZEN_RECIPE_V2_SHA256, 'settings_used': settings_used, 'seed': a.seed, 'device': dev,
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

    q = sub.add_parser('pca', help='frozen PCA and renormalization (e.g. 1536 to 768)')
    q.add_argument('--model', required=True, help='npz with arrays mean and components')
    q.add_argument('--input', required=True); q.add_argument('--output', required=True)
    q.set_defaults(fn=step_pca)

    def levels_args(q):
        q.add_argument('--sizes', required=True, help='centroid counts, comma separated, e.g. 32768,262144,1048576')
        q.add_argument('--epochs', type=int, default=cfg.EMEANS_EPOCHS)
        q.add_argument('--seed', type=int, default=0)

    def dim_arg(q, default=None):
        q.add_argument('--dim', type=int, choices=(2, 3), default=default, help='map dimension (default: recipe.json map_dim, else 3)')

    def top_args(q):
        g = q.add_mutually_exclusive_group()
        g.add_argument('--dreams', action='store_true', help='DREAMS-openTSNE top layout (Recipe v2 default; 2D FFT / 3D Barnes-Hut)')
        g.add_argument('--model', help='trained top network checkpoint (3 outputs)')
        g.add_argument('--positions', help='.npy (k, dim) positions of the coarsest centroids, made elsewhere')
        g.add_argument('--umap', action='store_true', help='UMAP of the coarsest centroids (cosine, spectral init; needs umap-learn)')
        g.add_argument('--pca', action='store_true', help='stand-in top from PCA (not validated; for tests)')
        g.add_argument('--pca3', action='store_true', help='--pca (earlier name)')
        q.add_argument('--dreams-perplexity', type=float, default=cfg.FROZEN_RECIPE_V2['top_perplexity'])
        q.add_argument('--dreams-lam', type=float, default=cfg.FROZEN_RECIPE_V2['top_dreams_lam'])
        q.add_argument('--dreams-seed', type=int, default=0)
        q.add_argument('--dreams-python', default=None, help='optional Python executable with openTSNE installed')
        q.add_argument('--umap-neighbors', type=int, default=cfg.UMAP_TOP['n_neighbors'])
        q.add_argument('--umap-min-dist', type=float, default=cfg.UMAP_TOP['min_dist'])
        q.add_argument('--umap-seed', type=int, default=cfg.UMAP_TOP['seed'])
        q.add_argument('--threads', type=int, default=10)

    q = sub.add_parser('levels', help='fit centroid levels with spherical e-means'); common(q, vectors=True); levels_args(q); dim_arg(q, 3); q.set_defaults(fn=step_levels)
    q = sub.add_parser('init', help='new map directory starting from an existing one\'s levels (and its row search / parent lists)')
    q.add_argument('--map', required=True, help='new map directory'); q.add_argument('--from', dest='source', required=True, help='existing map or build directory with levels/<name>/centroids.npy')
    q.add_argument('--levels', help='level directory names to take, comma separated (default: all)')
    q.add_argument('--top15', help='int32 (n, >=15) nearest finest centroids of every row, in the order the vectors will be given')
    q.add_argument('--cos1', help='(n,) cosine of every row to its nearest finest centroid (optional; computed by rows otherwise)')
    q.add_argument('--parents', help='.npz with each finer level\'s nearest coarser centroids'); q.add_argument('--parent-keys', help='keys in --parents, one per finer level, coarse to fine')
    q.add_argument('--copy', action='store_true', help='copy files instead of linking them'); dim_arg(q, 3); q.set_defaults(fn=step_init)
    q = sub.add_parser('center', help='store the mean of the base vectors; later steps subtract it (narrow-cone encoders)'); common(q, vectors=True, device=False); q.set_defaults(fn=step_center)
    q = sub.add_parser('top', help='positions of the coarsest level'); common(q, device=False); top_args(q); dim_arg(q); q.set_defaults(fn=step_top)
    q = sub.add_parser('chain', help='place each finer level among its 15 nearest coarser centroids'); common(q); q.set_defaults(fn=step_chain)
    q = sub.add_parser('rows', help='place every row among its 15 nearest finest centroids'); common(q, vectors=True)
    q.add_argument('--search', action='store_true', help='search the 15 nearest even when top15.i32.npy exists')
    q.add_argument('--threads', type=int, default=10); q.set_defaults(fn=step_rows)
    q = sub.add_parser('build', help='levels, top, chain, rows'); common(q, vectors=True); levels_args(q); top_args(q); dim_arg(q, 3)
    q.add_argument('--search', action='store_true', help=argparse.SUPPRESS)
    q.add_argument('--levels-python', help='interpreter with faiss.contrib.e_means, used for the levels step only'); q.set_defaults(fn=step_build)
    q = sub.add_parser('score', help='wider score, B@k, frozen-T0, OOS, and diagnostics'); common(q, vectors=True)
    q.add_argument('--queries', type=int, default=4096); q.add_argument('--seed', type=int, default=0)
    q.add_argument('--queries-pos', help='.npy of query row numbers (overrides sampling)')
    q.add_argument('--new-queries', action='store_true', help='resample even if queries-pos.npy exists')
    q.add_argument('--groups', help='row boundaries, comma separated, to report scores per row range (e.g. rows before and after an update)')
    q.add_argument('--truth-n', type=int, default=None, help='frozen base population size N0 for wide_t0@k / R01_t0')
    q.add_argument('--query-vectors', help='.npy of inductive out-of-sample query vectors (no self-exclusion)')
    q.add_argument('--query-coords', help='.npy of inductive out-of-sample query map positions')
    q.add_argument('--full-bk', action='store_true', help='compute truth up to max(KS)=10000 for exact B@15..10000')
    q.add_argument('--diagnostics', action='store_true', help='also compute co-ranking T/C/Rnx, excess15, Shepard, and clumping panel')
    q.add_argument('--out-prefix', default='', help='optional prefix for scores.{npz,json}')
    q.set_defaults(fn=step_score)
    q = sub.add_parser('rooms', help='base room cut (unified hierarchical e3dbal by default), spheres and spacing'); common(q)
    q.add_argument('--target-room-size', type=int, default=cfg.FROZEN_UPDATE_SETTINGS['target_room_size'])
    q.add_argument('--containers', type=int, default=None, help='target Level-1 container count (default: auto from room count, 150 at scale)')
    q.add_argument('--flat', action='store_true', help='use legacy flat 1-level k-means cut instead of hierarchical containers + balanced rooms')
    q.add_argument('--labels', help='.npy room id per finest centroid, to use rooms cut elsewhere'); q.add_argument('--seed', type=int, default=0)
    q.set_defaults(fn=step_rooms)
    q = sub.add_parser('update', help='local surgery: add rows without moving existing ones'); common(q, vectors=True)
    q.add_argument('--out', required=True, help='new map directory (the source map is left as it is)')
    q.add_argument('--settings', help='frozen settings JSON, checked against the built-in copy (default: built-in FROZEN_RECIPE_V2)')
    q.add_argument('--allow-variant', action='store_true', help='accept a settings file that differs from the frozen recipe')
    q.add_argument('--seed', type=int, default=0); q.add_argument('--threads', type=int, default=10)
    q.set_defaults(fn=step_update)

    q = sub.add_parser('client', help='build client PQ64-d50 + fp16 rerank lookup index inside <map>/client/')
    common(q, vectors=False, device=False)
    q.add_argument('--vectors', nargs='+', default=None, help='optional base vector .npy file(s) for PQ codebook training')
    q.add_argument('--pq-m', type=int, default=64, help='number of PQ subquantizers (default 64, falls back to largest divisor of d)')
    q.add_argument('--pq-nbits', type=int, default=8, help='bits per subquantizer (default 8)')
    q.add_argument('--train-sample', type=int, default=500000, help='max training vectors for PQ codebook')
    q.add_argument('--seed', type=int, default=0); q.add_argument('--threads', type=int, default=12)
    q.set_defaults(fn=step_client)

    q = sub.add_parser('query', help='place out-of-sample query vectors via client PQ64-d50 + micro_source10')
    common(q, vectors=True, device=False)
    q.add_argument('--out', required=True, help='output .npy float32 (nq, map_dim) placed coordinates')
    q.add_argument('--out-ids', default=None, help='optional output .npy int32 (nq, k) top-k centroid IDs')
    q.add_argument('--shortlist', type=int, default=50, help='PQ shortlist size before exact fp16 rerank (default 50)')
    q.add_argument('--k', type=int, default=cfg.CHAIN_K, help='number of local placement anchors (default 15)')
    q.add_argument('--exact', action='store_true', help='use exact fp16/fp32 search instead of PQ shortlist')
    q.add_argument('--threads', type=int, default=10)
    q.set_defaults(fn=step_query)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
