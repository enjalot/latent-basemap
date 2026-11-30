"""Subprocess worker running inside env/umap06 (umap-learn >= 0.6.0 + openTSNE).

Enforces the critical Stage S2 guard:
  - Asserts umap.__version__ >= '0.6'
  - Explicitly passes compatibility_layout=False for all UMAP 0.6 arms
  - Logs all optimizer, init, n_neighbors, min_dist, and version metadata to JSON.
Also supports:
  - UMAP 0.6 warm-started from DREAMS-CNE or SOM (--init-npy) + optional post-tether
  - DREAMS-openTSNE-2D upstream parity check (openTSNE + PCA regularizer).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def _version_tuple(v: str) -> tuple[int, ...]:
    parts = []
    for tok in v.split('.'):
        num = ''.join(ch for ch in tok if ch.isdigit())
        if num:
            parts.append(int(num))
    return tuple(parts)


def _pca_top(V: np.ndarray, dim: int) -> np.ndarray:
    X = np.asarray(V, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    P = U[:, :dim] * S[:dim]
    for ax in range(dim):
        imax = int(np.argmax(np.abs(P[:, ax])))
        if P[imax, ax] < 0:
            P[:, ax] *= -1.0
    rms = float(np.sqrt(np.mean(P * P)))
    if rms > 1e-12:
        P /= rms
    return P


def run_umap06(args) -> dict:
    import umap

    ver = getattr(umap, '__version__', '0.0.0')
    assert _version_tuple(ver) >= (0, 6, 0), f'Expected umap-learn >= 0.6.0, got {ver}'

    V = np.load(args.vectors)
    V = np.asarray(V, dtype=np.float32)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    init_arg = args.init
    if args.init_npy:
        Y_init = np.load(args.init_npy).astype(np.float32)
        assert Y_init.shape == (len(V), args.dim), f'init shape {Y_init.shape} != {(len(V), args.dim)}'
        init_arg = Y_init

    kw = dict(
        n_components=int(args.dim),
        metric='cosine',
        n_neighbors=int(args.n_neighbors),
        min_dist=float(args.min_dist),
        compatibility_layout=False,
        init=init_arg,
        optimizer=str(args.optimizer),
        random_state=int(args.seed),
    )
    if args.n_epochs is not None:
        kw['n_epochs'] = int(args.n_epochs)

    t0 = time.monotonic()
    reducer = umap.UMAP(**kw)
    Y = reducer.fit_transform(V).astype(np.float64)
    Y -= Y.mean(axis=0, keepdims=True)

    # Optional light PCA post-tether (for U06-DREAMS hybrid)
    if args.post_tether_lam > 0.0:
        P = _pca_top(V, int(args.dim))
        # Orthogonal Procrustes align P to Y so post-tether pulls along Y's orientation
        H = P.T @ Y
        U, _, Vt = np.linalg.svd(H)
        R = U @ Vt
        P_al = P @ R
        alpha = float(np.linalg.norm(Y) / max(np.linalg.norm(P_al), 1e-12))
        lam = float(args.post_tether_lam)
        Y = (1.0 - lam) * Y + lam * (alpha * P_al)
        Y -= Y.mean(axis=0, keepdims=True)

    wall_s = time.monotonic() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, Y)
    meta = {
        'method': 'umap06',
        'umap_version': ver,
        'compatibility_layout': False,
        'dim': int(args.dim),
        'n': int(len(V)),
        'n_neighbors': int(args.n_neighbors),
        'min_dist': float(args.min_dist),
        'init': 'custom_npy' if args.init_npy else str(args.init),
        'init_npy': str(args.init_npy) if args.init_npy else None,
        'optimizer': str(args.optimizer),
        'n_epochs': args.n_epochs,
        'post_tether_lam': float(args.post_tether_lam),
        'seed': int(args.seed),
        'wall_s': round(wall_s, 2),
    }
    Path(args.out).with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def run_dreams_opentsne(args) -> dict:
    import openTSNE

    dim = int(args.dim)
    assert dim in (2, 3), f'DREAMS-openTSNE supports dim in (2, 3), got {dim}'
    neg_method = 'fft' if dim == 2 else 'bh'
    V = np.load(args.vectors)
    V = np.asarray(V, dtype=np.float32)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    P = _pca_top(V, dim)
    t0 = time.monotonic()
    aff = openTSNE.affinity.PerplexityBasedNN(
        V,
        perplexity=float(args.perplexity),
        metric='cosine',
        n_jobs=int(args.threads),
        random_state=int(args.seed),
    )
    # Match DREAMS-tSNE: PCA init scaled to std 1e-4, early exaggeration 250 iters, then 500 iters
    # with periodic detached-alpha PCA regularizer steps matching (1 - lam) L_tSNE + lam/N ||Y - alpha P||^2
    init_y = (P / max(float(np.std(P[:, 0])), 1e-12)) * 1e-4
    emb = openTSNE.TSNEEmbedding(
        init_y,
        aff,
        negative_gradient_method=neg_method,
        n_jobs=int(args.threads),
        random_state=int(args.seed),
    )
    lam = float(args.lam)
    P_norm = float(np.linalg.norm(P))

    def _apply_pca_reg(Y_cur: np.ndarray, step_weight: float) -> np.ndarray:
        if lam <= 0.0:
            return Y_cur
        alpha = float(np.linalg.norm(Y_cur)) / max(P_norm, 1e-12)
        return Y_cur - step_weight * lam * (Y_cur - alpha * P)

    # Early exaggeration (250 iters)
    emb = emb.optimize(n_iter=250, exaggeration=12, momentum=0.5)
    # Main phase: 500 iters in 25-iter blocks with detached-alpha PCA tether
    for _ in range(20):
        emb = emb.optimize(n_iter=25, exaggeration=1, momentum=0.8)
        if lam > 0.0:
            Y_reg = _apply_pca_reg(np.asarray(emb, dtype=np.float64), step_weight=0.5)
            emb = openTSNE.TSNEEmbedding(
                Y_reg, aff, negative_gradient_method=neg_method,
                n_jobs=int(args.threads), random_state=int(args.seed),
            )

    Y = np.asarray(emb, dtype=np.float64)
    Y -= Y.mean(axis=0, keepdims=True)
    wall_s = time.monotonic() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, Y)
    meta = {
        'method': f'dreams_opentsne_{dim}d',
        'negative_gradient_method': neg_method,
        'opentsne_version': getattr(openTSNE, '__version__', 'unknown'),
        'dim': dim,
        'n': int(len(V)),
        'perplexity': float(args.perplexity),
        'lam': lam,
        'seed': int(args.seed),
        'wall_s': round(wall_s, 2),
    }
    Path(args.out).with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('umap06')
    p1.add_argument('--vectors', required=True)
    p1.add_argument('--out', required=True)
    p1.add_argument('--dim', type=int, choices=(2, 3), required=True)
    p1.add_argument('--n-neighbors', type=int, default=15)
    p1.add_argument('--min-dist', type=float, default=0.1)
    p1.add_argument('--init', default='recursive')
    p1.add_argument('--init-npy', default=None)
    p1.add_argument('--optimizer', default='adam')
    p1.add_argument('--n-epochs', type=int, default=None)
    p1.add_argument('--post-tether-lam', type=float, default=0.0)
    p1.add_argument('--seed', type=int, default=0)

    p2 = sub.add_parser('dreams-opentsne')
    p2.add_argument('--vectors', required=True)
    p2.add_argument('--out', required=True)
    p2.add_argument('--dim', type=int, default=2)
    p2.add_argument('--perplexity', type=float, default=30.0)
    p2.add_argument('--lam', type=float, default=0.03)
    p2.add_argument('--seed', type=int, default=0)
    p2.add_argument('--threads', type=int, default=12)

    args = ap.parse_args()
    meta = run_umap06(args) if args.cmd == 'umap06' else run_dreams_opentsne(args)
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
