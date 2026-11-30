"""Subprocess workers for Stage S4 external baselines in their dedicated virtualenvs:
  - cuml_umap: /data/latent-basemap/cuml2608-cu12-env-v2/bin/python
  - hnne_run:  /data2/latent-basemap-research/recipe-v2-20261129/env/umap06/bin/python
  - umap06_full: /data2/latent-basemap-research/recipe-v2-20261129/env/umap06/bin/python
  - umap06_lion: /data2/latent-basemap-research/recipe-v2-20261129/env/umap06/bin/python
"""
from __future__ import annotations

import argparse
import json
import resource
import time
import traceback
from pathlib import Path

import numpy as np


def _peak_rss_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2), 3)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _load_vec(path: str, limit: int | None = None) -> np.ndarray:
    mm = np.load(path, mmap_mode='r')
    n = len(mm) if limit is None else min(int(limit), len(mm))
    out = np.empty((n, mm.shape[1]), dtype=np.float32)
    for a in range(0, n, 131072):
        b = min(n, a + 131072)
        out[a:b] = _unit(mm[a:b])
    return out


def cmd_cuml_umap(args):
    import cupy as cp
    from cuml.manifold import UMAP

    t0 = time.monotonic()
    meta: dict = {
        'method': 'cuml_umap',
        'init': args.init,
        'n_epochs': int(args.n_epochs),
        'build_algo': args.build_algo,
        'precomputed': bool(args.knn_idx),
        'dim': int(args.dim),
        'seed': int(args.seed),
        'status': 'ok',
    }
    try:
        X = _load_vec(args.vectors, limit=args.limit)
        Xq = _load_vec(args.queries) if args.queries else None
        meta['n'] = int(len(X))

        pre_knn = None
        if args.knn_idx and args.knn_dist:
            ki = np.load(args.knn_idx).astype(np.int64, copy=True)
            kd = np.load(args.knn_dist).astype(np.float32, copy=True)
            # cuML extract_knn_graph requires exact self-reference in column 0 (ki[i, 0] == i, kd[i, 0] == 0.0);
            # exact duplicate vectors can tie at cos=1.0 and swap col 0 with a duplicate neighbor.
            arange_n = np.arange(len(ki), dtype=np.int64)
            bad = np.flatnonzero(ki[:, 0] != arange_n)
            for r in bad:
                pos = np.flatnonzero(ki[r] == r)
                if len(pos):
                    p = int(pos[0])
                    ki[r, 0], ki[r, p] = ki[r, p], ki[r, 0]
                    kd[r, 0], kd[r, p] = 0.0, kd[r, 0]
                else:
                    ki[r, 1:] = ki[r, :-1]
                    kd[r, 1:] = kd[r, :-1]
                    ki[r, 0] = r
                    kd[r, 0] = 0.0
            kd[:, 0] = 0.0
            pre_knn = (ki, kd)

        kw = dict(
            n_neighbors=int(args.n_neighbors),
            n_components=int(args.dim),
            metric='cosine',
            init=args.init,
            n_epochs=int(args.n_epochs),
            min_dist=0.1,
            random_state=int(args.seed),
            precomputed_knn=pre_knn,
            verbose=False,
        )
        if pre_knn is None:
            kw['build_algo'] = args.build_algo
            if args.build_algo == 'nn_descent':
                kw['build_kwds'] = {'nnd_graph_degree': 64, 'nnd_intermediate_graph_degree': 128}
        um = UMAP(**kw)
        Y = np.asarray(um.fit_transform(X), dtype=np.float32)
        t_fit = time.monotonic() - t0
        meta['fit_wall_s'] = round(t_fit, 2)

        Yq = None
        t_tr0 = time.monotonic()
        if Xq is not None:
            Yq = np.asarray(um.transform(Xq), dtype=np.float32)
        meta['transform_wall_s'] = round(time.monotonic() - t_tr0, 2)
        meta['wall_s'] = round(time.monotonic() - t0, 2)
        meta['peak_rss_gb'] = _peak_rss_gb()
        try:
            mp = cp.get_default_memory_pool()
            meta['peak_vram_gb'] = round(mp.total_bytes() / (1024 ** 3), 3)
        except Exception:
            meta['peak_vram_gb'] = None

        Path(args.out_y).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_y, Y)
        if Yq is not None and args.out_yq:
            np.save(args.out_yq, Yq)
    except Exception as exc:
        meta['status'] = f'error:{type(exc).__name__}'
        meta['error'] = f'{exc}\n{traceback.format_exc()[-1000:]}'
        meta['wall_s'] = round(time.monotonic() - t0, 2)
        meta['peak_rss_gb'] = _peak_rss_gb()

    Path(args.out_meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


def cmd_hnne(args):
    from hnne import HNNE

    t0 = time.monotonic()
    meta: dict = {'method': 'hnne', 'dim': int(args.dim), 'seed': int(args.seed), 'status': 'ok'}
    try:
        X = _load_vec(args.vectors, limit=args.limit)
        Xq = _load_vec(args.queries) if args.queries else None
        meta['n'] = int(len(X))

        model = HNNE(n_components=int(args.dim), metric='cosine', random_state=int(args.seed))
        Y = np.asarray(model.fit_transform(X), dtype=np.float32)
        meta['fit_wall_s'] = round(time.monotonic() - t0, 2)

        Yq = None
        t_tr0 = time.monotonic()
        if Xq is not None:
            Yq = np.asarray(model.transform(Xq), dtype=np.float32)
        meta['transform_wall_s'] = round(time.monotonic() - t_tr0, 2)
        meta['wall_s'] = round(time.monotonic() - t0, 2)
        meta['peak_rss_gb'] = _peak_rss_gb()

        Path(args.out_y).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_y, Y)
        if Yq is not None and args.out_yq:
            np.save(args.out_yq, Yq)
    except Exception as exc:
        meta['status'] = f'error:{type(exc).__name__}'
        meta['error'] = f'{exc}\n{traceback.format_exc()[-1000:]}'
        meta['wall_s'] = round(time.monotonic() - t0, 2)
        meta['peak_rss_gb'] = _peak_rss_gb()

    Path(args.out_meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


def cmd_umap06_full(args):
    import umap

    ver = getattr(umap, '__version__', '0.0.0')
    assert tuple(int(p) for p in ver.split('.')[:2]) >= (0, 6), f'Expected umap>=0.6, got {ver}'
    t0 = time.monotonic()
    meta: dict = {
        'method': 'umap06_full',
        'umap_version': ver,
        'compatibility_layout': False,
        'dim': int(args.dim),
        'seed': int(args.seed),
        'status': 'ok',
    }
    try:
        X = _load_vec(args.vectors, limit=args.limit)
        Xq = _load_vec(args.queries) if args.queries else None
        meta['n'] = int(len(X))

        um = umap.UMAP(
            n_neighbors=15,
            n_components=int(args.dim),
            min_dist=0.1,
            metric='cosine',
            init='recursive',
            optimizer='adam',
            compatibility_layout=False,
            random_state=int(args.seed),
            n_jobs=16,
            verbose=False,
        )
        Y = np.asarray(um.fit_transform(X), dtype=np.float32)
        meta['fit_wall_s'] = round(time.monotonic() - t0, 2)

        Yq = None
        t_tr0 = time.monotonic()
        if Xq is not None:
            Yq = np.asarray(um.transform(Xq), dtype=np.float32)
        meta['transform_wall_s'] = round(time.monotonic() - t_tr0, 2)
        meta['wall_s'] = round(time.monotonic() - t0, 2)
        meta['peak_rss_gb'] = _peak_rss_gb()

        Path(args.out_y).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_y, Y)
        if Yq is not None and args.out_yq:
            np.save(args.out_yq, Yq)
    except Exception as exc:
        meta['status'] = f'error:{type(exc).__name__}'
        meta['error'] = f'{exc}\n{traceback.format_exc()[-1000:]}'
        meta['wall_s'] = round(time.monotonic() - t0, 2)
        meta['peak_rss_gb'] = _peak_rss_gb()

    Path(args.out_meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


def cmd_umap06_lion(args):
    """Arm 3 (S4.4): UMAP 0.6 fitted on base coarsest centroids + .transform() + LION outlier ring."""
    import umap

    ver = getattr(umap, '__version__', '0.0.0')
    assert tuple(int(p) for p in ver.split('.')[:2]) >= (0, 6)
    t0 = time.monotonic()
    C15 = _unit(np.load(args.c15))
    W15_target = np.load(args.w15).astype(np.float64)
    X_arr = _load_vec(args.arrival)
    cos1_arr = np.load(args.cos1_arr).astype(np.float32)
    cos1_thr = float(args.cos1_p01)
    dim = int(W15_target.shape[1])

    # Fit UMAP 0.6 on C15 initialized from W15_target (aligned by Procrustes after fit)
    um = umap.UMAP(
        n_neighbors=15,
        n_components=dim,
        min_dist=0.1,
        metric='cosine',
        init=W15_target.astype(np.float32),
        optimizer='adam',
        compatibility_layout=False,
        random_state=int(args.seed),
        n_jobs=16,
    )
    Y_c15 = np.asarray(um.fit_transform(C15), dtype=np.float64)
    # Similarity-transform (Procrustes + isotropic scale + shift) Y_c15 onto W15_target
    mu_y = Y_c15.mean(axis=0, keepdims=True)
    mu_w = W15_target.mean(axis=0, keepdims=True)
    Yc, Wc = Y_c15 - mu_y, W15_target - mu_w
    U, S, Vt = np.linalg.svd(Yc.T @ Wc)
    R = U @ Vt
    sc = float(S.sum() / max(float((Yc * Yc).sum()), 1e-12))

    # Transform arriving rows in chunks to keep RAM modest
    Y_raw = np.empty((len(X_arr), dim), dtype=np.float32)
    for a in range(0, len(X_arr), 65536):
        b = min(len(X_arr), a + 65536)
        yb = np.asarray(um.transform(X_arr[a:b]), dtype=np.float64)
        Y_raw[a:b] = (((yb - mu_y) @ R) * sc + mu_w).astype(np.float32)

    # LION-style outlier ring: rows below cos1_p01 are pushed onto an exterior shell at r_p95 * 1.35
    com = W15_target.mean(axis=0)
    r_shell = float(np.percentile(np.linalg.norm(W15_target - com, axis=1), 95))
    is_ood = cos1_arr < cos1_thr
    if is_ood.any():
        v = Y_raw[is_ood].astype(np.float64) - com[None, :]
        vn = np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
        # Radial excess proportional to (cos1_thr - cos1)
        r_push = r_shell * (1.25 + 0.5 * np.clip(cos1_thr - cos1_arr[is_ood], 0.0, 0.5))[:, None]
        Y_raw[is_ood] = (com[None, :] + (v / vn) * r_push).astype(np.float32)

    Path(args.out_y).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_y, Y_raw)
    meta = {
        'method': 'umap06_lion_ring',
        'umap_version': ver,
        'compatibility_layout': False,
        'n_arr': int(len(X_arr)),
        'ood_ring_share': round(float(is_ood.mean()), 4),
        'wall_s': round(time.monotonic() - t0, 2),
    }
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('cuml_umap')
    p1.add_argument('--vectors', required=True)
    p1.add_argument('--queries', default=None)
    p1.add_argument('--limit', type=int, default=None)
    p1.add_argument('--dim', type=int, required=True)
    p1.add_argument('--init', default='spectral')
    p1.add_argument('--n-epochs', type=int, default=500)
    p1.add_argument('--n-neighbors', type=int, default=15)
    p1.add_argument('--build-algo', default='nn_descent')
    p1.add_argument('--knn-idx', default=None)
    p1.add_argument('--knn-dist', default=None)
    p1.add_argument('--seed', type=int, default=0)
    p1.add_argument('--out-y', required=True)
    p1.add_argument('--out-yq', default=None)
    p1.add_argument('--out-meta', required=True)
    p1.set_defaults(fn=cmd_cuml_umap)

    p2 = sub.add_parser('hnne')
    p2.add_argument('--vectors', required=True)
    p2.add_argument('--queries', default=None)
    p2.add_argument('--limit', type=int, default=None)
    p2.add_argument('--dim', type=int, required=True)
    p2.add_argument('--seed', type=int, default=0)
    p2.add_argument('--out-y', required=True)
    p2.add_argument('--out-yq', default=None)
    p2.add_argument('--out-meta', required=True)
    p2.set_defaults(fn=cmd_hnne)

    p3 = sub.add_parser('umap06_full')
    p3.add_argument('--vectors', required=True)
    p3.add_argument('--queries', default=None)
    p3.add_argument('--limit', type=int, default=None)
    p3.add_argument('--dim', type=int, required=True)
    p3.add_argument('--seed', type=int, default=0)
    p3.add_argument('--out-y', required=True)
    p3.add_argument('--out-yq', default=None)
    p3.add_argument('--out-meta', required=True)
    p3.set_defaults(fn=cmd_umap06_full)

    p4 = sub.add_parser('umap06_lion')
    p4.add_argument('--c15', required=True)
    p4.add_argument('--w15', required=True)
    p4.add_argument('--arrival', required=True)
    p4.add_argument('--cos1-arr', required=True)
    p4.add_argument('--cos1-p01', type=float, required=True)
    p4.add_argument('--seed', type=int, default=0)
    p4.add_argument('--out-y', required=True)
    p4.add_argument('--out-meta', required=True)
    p4.set_defaults(fn=cmd_umap06_lion)

    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
