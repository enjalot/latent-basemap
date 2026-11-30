"""Local placement: a point is placed among the map positions of its K nearest anchors.

One rule serves both uses in the recipe: a finer centroid against its K nearest coarser centroids
(the chain), and a row against its K nearest finest centroids. Its working name in the logs is
``micro_source10`` (a ridge chart with ridge fraction 0.10).
"""
from __future__ import annotations

from multiprocessing import get_context

import numpy as np

TRI = np.tril_indices(15)
"""Lower-triangle index of a 15 x 15 Gram matrix (120 packed entries)."""


def pair_sum(x):
    """Sum over axis 1 by pairwise halving (pads to a power of two), so the float result does not
    depend on the BLAS in use. Moved from experiments/openalex_windows_20261024/scale_place_v2.py."""
    width = x.shape[1]; padded = 1 << (width - 1).bit_length()
    if padded != width:
        x = np.concatenate((x, np.zeros((len(x), padded - width, *x.shape[2:]), x.dtype)), axis=1)
    while x.shape[1] > 1: x = x[:, ::2] + x[:, 1::2]
    return x[:, 0]


def source_chart(packed, target, mask, ridge_fraction=.01):
    """Unit-ball offset of each query inside the chart of its 15 anchors (anchored ridge deformation).

    packed: ``(n, 120)`` lower triangle (``TRI``) of the Gram matrix of ``anchor_i - query`` in the
        source space, anchors ordered nearest first. target: ``(n, 15, m)`` float64 map positions of
        the anchors. mask: ``(n, 15)`` bool, valid anchors (all True in the recipe).
    The source-space offsets from the first valid anchor are regressed onto the anchors' map offsets
    with rank weights ``1 / (rank + 1)`` and a ridge of ``ridge_fraction x trace / (valid - 1)``;
    the query's own offset is mapped through that fit and normalized so its length is below 1.
    Returns float64 ``(n, m)``: direction times a length in [0, 1); the caller scales it by a radius
    and adds a center. The recipe calls it with ``ridge_fraction=0.1``.

    Moved from experiments/openalex_windows_20261024/source_micro_core.py. Frozen as the placement rule
    after 12 alternatives failed to beat it (latent-labs
    research/campaigns/basemap-ruler-20261109/t6-local-placement-learning.md).
    """
    n = len(packed)
    gram = np.zeros((n, 15, 15), np.float64)
    gram[:, TRI[0], TRI[1]] = packed
    gram[:, TRI[1], TRI[0]] = packed
    rows = np.arange(n)
    first = np.argmax(mask, axis=1)
    # Stored Gram is (source_i-query) dot (source_j-query).
    gf = gram[rows, :, first]
    gff = gram[rows, first, first]
    hessian = gram-gf[:, :, None]-gf[:, None, :]+gff[:, None, None]
    cross_query = gff[:, None]-gf
    weights = mask/(np.arange(15)[None, :]+1)
    weights /= pair_sum(weights).clip(1e-300)[:, None]
    root = np.sqrt(weights)
    system = hessian*root[:, :, None]*root[:, None, :]
    trace = np.trace(system, axis1=1, axis2=2).clip(0)
    rank_bound = np.maximum(mask.sum(axis=1)-1, 1)
    # A fixed tiny jitter covers FP32 Gram subtraction in duplicate fixtures.
    jitter = 1e-6*np.maximum(np.trace(gram, axis1=1, axis2=2)/15, 1e-12)
    ridge = np.maximum(ridge_fraction*trace/rank_bound, jitter)
    system[:, np.arange(15), np.arange(15)] += ridge[:, None]
    relative = target-target[rows, first, None]
    coefficient = np.linalg.solve(system, root[:, :, None]*relative)
    direction = pair_sum(coefficient*(root*cross_query)[:, :, None])
    scale2 = pair_sum(weights*(relative*relative).sum(axis=2))
    return direction/np.sqrt(np.maximum(scale2, 1e-24)+(direction*direction).sum(axis=1))[:, None]


def chart(gram, target, K, ridge_fraction=.1):
    """``source_chart`` for any number of anchors K (first anchor = nearest, all anchors valid).

    gram: ``(n, K, K)`` full Gram matrix of ``anchor_i - query``; target: ``(n, K, m)``. Returns
    ``(n, m)``. Used when K is not 15 (for example fewer than 15 coarse centroids exist).
    Moved from experiments/ruler_20261109/t3.py (ruler Part G, T3).
    """
    n = len(gram); rows = np.arange(n); first = 0
    gf = gram[:, :, first]; gff = gram[:, first, first]
    hessian = gram - gf[:, :, None] - gf[:, None, :] + gff[:, None, None]; cross_query = gff[:, None] - gf
    weights = np.broadcast_to(1 / (np.arange(K)[None, :] + 1), (n, K)).copy(); weights /= weights.sum(1, keepdims=True); root = np.sqrt(weights)
    system = hessian * root[:, :, None] * root[:, None, :]; trace = np.trace(system, axis1=1, axis2=2).clip(0)
    jitter = 1e-6 * np.maximum(np.trace(gram, axis1=1, axis2=2) / K, 1e-12); ridge = np.maximum(ridge_fraction * trace / max(K - 1, 1), jitter)
    system[:, np.arange(K), np.arange(K)] += ridge[:, None]
    relative = target - target[rows, first, None]
    coefficient = np.linalg.solve(system, root[:, :, None] * relative)
    direction = (coefficient * (root * cross_query)[:, :, None]).sum(1); scale2 = (weights * (relative * relative).sum(axis=2)).sum(1)
    return direction / np.sqrt(np.maximum(scale2, 1e-24) + (direction * direction).sum(axis=1))[:, None]


def direct_chart(anc_vecs: np.ndarray, q_vecs: np.ndarray, target: np.ndarray, ridge_fraction: float = 0.1) -> np.ndarray:
    """Numerically direct float64 local chart: computes ``(a_i - a_0) · (a_j - a_0)`` and
    ``(a_i - a_0) · (q - a_0)`` directly in float64 without intermediate FP32 Gram subtraction."""
    n, K = anc_vecs.shape[0], anc_vecs.shape[1]
    a0 = anc_vecs[:, 0:1, :].astype(np.float64)
    da = anc_vecs.astype(np.float64) - a0
    dq = q_vecs.astype(np.float64) - a0[:, 0, :]
    hessian = np.einsum('bid,bjd->bij', da, da, optimize=False)
    cross_query = np.einsum('bid,bd->bi', da, dq, optimize=False)
    weights = np.broadcast_to(1.0 / (np.arange(K, dtype=np.float64)[None, :] + 1.0), (n, K)).copy()
    weights /= pair_sum(weights).clip(1e-300)[:, None]
    root = np.sqrt(weights)
    system = hessian * root[:, :, None] * root[:, None, :]
    trace = np.trace(system, axis1=1, axis2=2).clip(0.0)
    # Scale jitter from direct anchor spread (matches original trace(gram)/K scale)
    dq2 = (dq * dq).sum(axis=1)
    anc_tr = (np.trace(hessian, axis1=1, axis2=2) + K * dq2) / max(K, 1)
    jitter = 1e-6 * np.maximum(anc_tr, 1e-12)
    ridge = np.maximum(ridge_fraction * trace / max(K - 1, 1), jitter)
    system[:, np.arange(K), np.arange(K)] += ridge[:, None]
    relative = target - target[:, 0:1, :]
    coefficient = np.linalg.solve(system, root[:, :, None] * relative)
    direction = pair_sum(coefficient * (root * cross_query)[:, :, None])
    scale2 = pair_sum(weights * (relative * relative).sum(axis=2))
    return direction / np.sqrt(np.maximum(scale2, 1e-30) + (direction * direction).sum(axis=1))[:, None]


def _apply_clump_radius(
    o: np.ndarray,
    c0: np.ndarray,
    nn1_gap: np.ndarray,
    tree,
    W_uniq: np.ndarray | None,
    rfrac: float,
    clump_mode: str,
    vor_k: int = 32,
) -> np.ndarray:
    """Convert unit-ball chart offsets ``o`` into map displacements under ``clump_mode``."""
    m = o.shape[1]
    if clump_mode == 'none':
        return (rfrac * nn1_gap)[:, None] * o
    norm_o = np.linalg.norm(o, axis=1)
    nz = norm_o > 1e-15
    u = np.zeros_like(o)
    u[nz] = o[nz] / norm_o[nz, None]
    r_pow = np.zeros_like(norm_o)
    r_pow[nz] = np.power(np.clip(norm_o[nz], 0.0, 1.0), 1.0 / float(m))
    if clump_mode == 'radial_power':
        return (rfrac * nn1_gap * r_pow)[:, None] * u
    if clump_mode == 'voronoi_power':
        assert W_uniq is not None, 'voronoi_power requires W_uniq'
        kq = min(int(vor_k) + 1, len(W_uniq))
        _, nbr_idx = tree.query(c0, k=kq)
        if kq == 1:
            return (rfrac * nn1_gap * r_pow)[:, None] * u
        # Drop self (first neighbor)
        nbrs = W_uniq[nbr_idx[:, 1:]]  # (B, kq-1, m)
        diff = nbrs - c0[:, None, :]   # y_j - y_0
        d2 = (diff * diff).sum(axis=2)  # ||y_j - y_0||^2
        proj = np.einsum('bm,bjm->bj', u, diff)  # u · (y_j - y_0)
        # Directional Voronoi bound: 0.42 * min_{proj>0} ||y_j - y_0||^2 / (u · (y_j - y_0))
        # (= 0.84 of the exact Voronoi half-bisector distance along ray u), capped at 2.5 * nn1_gap
        # for exterior rays pointing into open space.
        valid = proj > 1e-12 * np.maximum(nn1_gap[:, None], 1e-12)
        ratio = np.where(valid, d2 / np.where(valid, proj, 1.0), np.inf)
        r_vor = 0.42 * ratio.min(axis=1)
        cap = 2.5 * rfrac * nn1_gap
        r_eff = np.where(np.isfinite(r_vor), np.minimum(r_vor, cap), rfrac * nn1_gap)
        return (r_eff * r_pow)[:, None] * u
    raise ValueError(f'Unknown clump_mode={clump_mode!r}')


def place(I, x, W, D, tree, K=15, rfrac=.45, center=1, direct_f64: bool = True, clump_mode: str = 'none', W_uniq=None):
    """Place points among the map positions of their K nearest anchors.

    I: ``(n, >=K)`` int anchor ids, nearest first. x: ``(n, d)`` float32 point vectors. W: ``(m, dim)``
    float64 anchor positions. D: ``(m, d)`` float anchor vectors. tree: ``scipy.spatial.cKDTree`` over
    the unique rows of W. ``direct_f64=True`` computes ``(a_i-a_0)·(a_j-a_0)`` and ``(a_i-a_0)·(q-a_0)``
    directly in float64; ``clump_mode`` selects ``'none'``, ``'radial_power'`` (A1), or
    ``'voronoi_power'`` (A2).
    """
    K = min(int(K), I.shape[1])
    if K < 1:
        raise ValueError(f'place requires K >= 1, got K={K}')
    if len(I) != len(x):
        raise ValueError(f'place length mismatch: len(I)={len(I)} != len(x)={len(x)}')
    if clump_mode == 'voronoi_power' and W_uniq is None:
        W_uniq = np.asarray(tree.data, dtype=np.float64)
    out = np.empty((len(I), W.shape[1]))
    n_uniq = len(tree.data)
    for a in range(0, len(I), 2048):
        loc = np.asarray(I[a:a + 2048])[:, :K]; v = x[a:a + 2048]
        c0 = W[loc[:, 0]]
        if n_uniq >= 2:
            nn1_gap = tree.query(c0, k=2)[0][:, 1]
            nn1_gap = np.where(np.isfinite(nn1_gap), nn1_gap, 0.0)
        else:
            nn1_gap = np.zeros(len(loc), dtype=np.float64)
        if center == 1:
            cen = c0
        else:
            sim = np.einsum('bd,bkd->bk', v, D[loc[:, :center]]).clip(1e-6); cen = (sim[:, :, None] * W[loc[:, :center]]).sum(1) / sim.sum(1, keepdims=True)
        if direct_f64:
            o = direct_chart(D[loc], v, W[loc], ridge_fraction=0.1)
        else:
            z = D[loc].astype(np.float64) - v[:, None, :].astype(np.float64); gram = np.einsum('bid,bjd->bij', z, z, optimize=False)
            if K == 15:  # bitwise the G6 chart
                o = source_chart(gram[:, TRI[0], TRI[1]].astype(np.float32), W[loc], np.ones((len(loc), 15), bool), .1)
            else:
                o = chart(gram.astype(np.float32).astype(np.float64), W[loc], K)
        out[a:a + len(loc)] = cen + _apply_clump_radius(o, c0, nn1_gap, tree, W_uniq, rfrac, clump_mode)
    return out


_G = {}


def _blk(ab):
    from threadpoolctl import threadpool_limits
    a, b = ab
    with threadpool_limits(limits=1):
        x = _G['vec'](np.arange(a, b)); return a, place(_G['I'][a:b], x, _G['W'], _G['D'], _G['tree'], **_G['kw'])


def place_all(I, vec, W, D, kw, threads=10):
    """``place`` for every row, in 65,536-row blocks over ``threads`` forked worker processes.

    I: ``(n, >=K)`` anchor ids (may be a memmap). vec: function taking an array of consecutive row
    numbers and returning their ``(len, d)`` float32 vectors. W, D: anchor positions and vectors.
    kw: extra keyword arguments for ``place`` (``{}`` in the recipe). Returns float64 ``(n, dim)``.
    Uses the ``fork`` start method (Linux) when ``threads > 1``; each worker runs BLAS
    single-threaded. With ``threads <= 1`` runs in-process without forking.

    Moved from experiments/ruler_20261109/t3.py; placed all 103.6M rows of the MONET map in ruler Part N.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(np.unique(W, axis=0))
    n = len(I)
    out = np.empty((n, W.shape[1]))
    blocks = [(a, min(a + 65536, n)) for a in range(0, n, 65536)]
    if threads <= 1:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            for a, b in blocks:
                out[a:b] = place(I[a:b], vec(np.arange(a, b)), W, D, tree, **kw)
        return out
    _G.update(I=I, vec=vec, W=W, D=D, tree=tree, kw=kw)
    try:
        with get_context('fork').Pool(threads) as pool:
            for a, v in pool.imap_unordered(_blk, blocks):
                out[a:a + len(v)] = v
    finally:
        _G.clear()
    return out


def step_place(Vf, Vc, Wc, par, r, K, clump_mode: str = 'none'):
    """One chain step: finer centroids placed against their K nearest coarser centroids."""
    from scipy.spatial import cKDTree
    from threadpoolctl import threadpool_limits
    W_uniq = np.unique(Wc, axis=0)
    with threadpool_limits(limits=16):
        return place(np.ascontiguousarray(par[:, :K]), Vf, Wc, Vc, cKDTree(W_uniq), K=K, rfrac=r, clump_mode=clump_mode, W_uniq=W_uniq)


def chain_step(Vf: np.ndarray, Vc: np.ndarray, Wc: np.ndarray, par: np.ndarray, rfrac: float = 0.45, K: int = 15, clump_mode: str = 'none') -> np.ndarray:
    """``step_place`` with dtype coercion and K reduced to what exists (``min(K, len(Vc), par.shape[1])``)."""
    K_eff = min(K, len(Vc), par.shape[1])
    return step_place(np.asarray(Vf, np.float32), np.asarray(Vc, np.float32), np.asarray(Wc, np.float64), par[:, :K_eff], rfrac, K_eff, clump_mode=clump_mode)


def place_rows(I15: np.ndarray, get_vec_fn, W: np.ndarray, V: np.ndarray, threads: int = 12, clump_mode: str = 'none') -> np.ndarray:
    """Rows against their 15 nearest finest centroids (K=15, radius 0.45, nearest-anchor center)."""
    kw = {'clump_mode': clump_mode} if clump_mode != 'none' else {}
    res = place_all(I15, get_vec_fn, np.asarray(W, np.float64), np.asarray(V, np.float32), kw, threads=threads)
    return np.asarray(res, np.float32)
