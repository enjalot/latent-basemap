"""Client PQ64-d50 & optional nested-4m lookup and inductive OOS query placement.

Builds compact client-side search artifacts inside ``<mapdir>/client/``:
  - ``pq.faiss``:       FAISS IndexPQ (M=64 when d % 64 == 0, else 32, 8-bit) over finest centroids
  - ``centroids.f16.npy``: float16 unit centroids for exact shortlist reranking
  - ``world.f32.npy``:  float32 map positions of the searchable centroids
  - ``meta.json``:      dimensions, PQ configuration, nested metadata, and sizes

Querying (``query_client_positions``) runs PQ shortlist (``d50`` = 50 candidates) -> exact float16
inner-product rerank to top-15 -> ``micro_source10`` local placement via ``place.place_rows``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import config as cfg
from .place import place_rows


def _unit_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _choose_pq_m(d: int, requested_m: int = 64) -> int:
    for cand in (requested_m, 64, 32, 16, 8, 4, 2, 1):
        if cand <= d and d % cand == 0:
            return cand
    return 1


def build_client_index(
    mapdir: Path | str,
    train_vectors: np.ndarray | Any | None = None,
    m: int = 64,
    nbits: int = 8,
    train_sample: int = 500_000,
    seed: int = 0,
    threads: int = 12,
) -> dict[str, Any]:
    """Build ``<mapdir>/client/`` PQ64 + fp16 rerank lookup artifacts for a built map."""
    import faiss

    t0 = time.monotonic()
    mdir = Path(mapdir)
    rec = json.loads((mdir / 'recipe.json').read_text(encoding='utf-8'))
    fine = rec['sizes_coarse_to_fine'][-1]
    C = _unit_f32(np.load(mdir / 'levels' / str(fine) / 'centroids.npy'))
    W = np.load(mdir / 'world.npz')['W'].astype(np.float32)
    assert len(C) == len(W), f'centroid/world mismatch: {len(C)} != {len(W)}'
    n_c, d = C.shape
    M = _choose_pq_m(d, requested_m=m)
    eff_nbits = int(nbits)
    if n_c < (1 << eff_nbits):
        eff_nbits = max(2, int(np.floor(np.log2(max(n_c, 4)))))

    # Training sample for PQ codebooks: prefer uniform sample of base vectors when provided, else centroids
    rng = np.random.default_rng(seed)
    if train_vectors is not None and len(train_vectors) >= (1 << eff_nbits):
        n_tr = min(int(train_sample), len(train_vectors))
        idx = np.sort(rng.choice(len(train_vectors), n_tr, replace=False))
        X_tr = _unit_f32(np.asarray(train_vectors[idx], dtype=np.float32))
    else:
        n_tr = min(int(train_sample), n_c)
        idx = np.sort(rng.choice(n_c, n_tr, replace=False)) if n_c > n_tr else np.arange(n_c)
        X_tr = np.ascontiguousarray(C[idx], dtype=np.float32)

    faiss.omp_set_num_threads(int(threads))
    ix = faiss.IndexPQ(d, M, eff_nbits, faiss.METRIC_INNER_PRODUCT)
    ix.train(np.ascontiguousarray(X_tr, dtype=np.float32))
    ix.add(np.ascontiguousarray(C, dtype=np.float32))

    cdir = mdir / 'client'
    cdir.mkdir(parents=True, exist_ok=True)
    pq_path = cdir / 'pq.faiss'
    c16_path = cdir / 'centroids.f16.npy'
    w32_path = cdir / 'world.f32.npy'
    faiss.write_index(ix, str(pq_path))
    np.save(c16_path, C.astype(np.float16))
    np.save(w32_path, W.astype(np.float32))

    wall = time.monotonic() - t0
    meta = {
        'n_centroids': int(n_c),
        'dim_in': int(d),
        'map_dim': int(W.shape[1]),
        'pq_m': int(M),
        'pq_nbits': int(eff_nbits),
        'train_rows': int(len(X_tr)),
        'pq_bytes': int(pq_path.stat().st_size),
        'pq_mb': round(pq_path.stat().st_size / (1024 ** 2), 3),
        'centroids_f16_mb': round(c16_path.stat().st_size / (1024 ** 2), 3),
        'world_f32_mb': round(w32_path.stat().st_size / (1024 ** 2), 3),
        'wall_s': round(wall, 2),
        'seed': int(seed),
    }
    (cdir / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return meta


def query_client_positions(
    mapdir: Path | str,
    query_vectors: np.ndarray,
    shortlist: int = 50,
    k: int = cfg.CHAIN_K,
    threads: int = 10,
    exact: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Inductively place out-of-sample ``query_vectors`` via client ``pq64-d50`` + ``micro_source10``.

    Returns ``(coords float32 (nq, map_dim), topk_ids int32 (nq, k), meta dict)``.
    """
    import faiss

    t0 = time.monotonic()
    mdir = Path(mapdir)
    cdir = mdir / 'client'
    if not (cdir / 'pq.faiss').exists():
        raise FileNotFoundError(f'Missing client index at {cdir}; run `python -m basemap.recipe client --map {mdir}` first')

    Xq = np.asarray(query_vectors, dtype=np.float32)
    center_p = mdir / 'center.npy'
    if center_p.exists():
        Xq = Xq - np.load(center_p).astype(np.float32)
    Xq = _unit_f32(Xq)

    C16 = np.load(cdir / 'centroids.f16.npy', mmap_mode='r')
    W = np.load(cdir / 'world.f32.npy').astype(np.float64)
    n_c = len(C16)
    k_eff = min(int(k), n_c)
    d_short = min(max(int(shortlist), k_eff), n_c)

    t_s0 = time.monotonic()
    if exact:
        C32 = np.asarray(C16, dtype=np.float32)
        sims = Xq @ C32.T
        if k_eff < n_c:
            part = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
            ps = np.take_along_axis(sims, part, axis=1)
            ord_i = np.argsort(-ps, axis=1)
            I_top = np.take_along_axis(part, ord_i, axis=1).astype(np.int32)
        else:
            I_top = np.argsort(-sims, axis=1)[:, :k_eff].astype(np.int32)
    else:
        faiss.omp_set_num_threads(int(threads))
        ix = faiss.read_index(str(cdir / 'pq.faiss'))
        _, cand = ix.search(np.ascontiguousarray(Xq, dtype=np.float32), d_short)
        I_top = np.empty((len(Xq), k_eff), dtype=np.int32)
        # Vectorized chunked fp16 rerank over shortlist
        for a in range(0, len(Xq), 4096):
            b = min(len(Xq), a + 4096)
            cb = np.clip(cand[a:b], 0, n_c - 1)  # (B, d_short)
            # Gather shortlisted centroids in float32
            Cs = np.asarray(C16[cb], dtype=np.float32)  # (B, d_short, d)
            sims = np.einsum('bd,bsd->bs', Xq[a:b], Cs)
            ord_b = np.argsort(-sims, axis=1)[:, :k_eff]
            I_top[a:b] = np.take_along_axis(cb, ord_b, axis=1).astype(np.int32)
    t_search = time.monotonic() - t_s0

    t_p0 = time.monotonic()
    C_full = np.asarray(C16, dtype=np.float32)
    coords = place_rows(I_top, lambda idx: Xq[idx], W, C_full, threads=int(threads), clump_mode='none')
    t_place = time.monotonic() - t_p0

    meta = {
        'n_queries': int(len(Xq)),
        'mode': 'exact' if exact else f'pq-d{d_short}',
        'k': int(k_eff),
        'shortlist': int(d_short),
        'search_wall_s': round(t_search, 3),
        'place_wall_s': round(t_place, 3),
        'total_wall_s': round(time.monotonic() - t0, 3),
        'qps': round(len(Xq) / max(time.monotonic() - t0, 1e-6), 1),
    }
    return coords.astype(np.float32), I_top, meta
