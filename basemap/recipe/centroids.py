"""Centroid levels: spherical e-means (faiss) and the small in-process spherical k-means."""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import numpy as np

STREAM_BLOCK = 65536
"""Rows per block of the streamed fit; block order is shuffled per epoch, rows within a block per read."""


def array_readers(arr, idx: np.ndarray | None = None) -> tuple[int, int, Callable, Callable]:
    """``(n, d, read_block, gather)`` over an array or memmap, optionally restricted to rows ``idx``.

    ``read_block(a, b)`` returns rows ``a..b`` as float32; ``gather(rows)`` returns arbitrary rows as
    float32, reading the store in sorted order. Moved from experiments/local_surgery_20261123/_emeans_worker.py
    (``load_spec_meta``, mode ``npy``).
    """
    n = len(idx) if idx is not None else len(arr)
    d = int(arr.shape[1])

    def read_block(a, b):
        if idx is None:
            return np.asarray(arr[a:b], np.float32)
        sel = idx[a:b]
        o = np.argsort(sel)
        out = np.empty((len(sel), d), np.float32)
        out[o] = np.asarray(arr[sel[o]], np.float32)
        return out

    def gather(rows):
        rows = np.asarray(rows, np.int64)
        sel = rows if idx is None else idx[rows]
        o = np.argsort(sel)
        out = np.empty((len(rows), d), np.float32)
        out[o] = np.asarray(arr[sel[o]], np.float32)
        return out

    return n, d, read_block, gather


def fit_spherical_emeans(read_block: Callable, gather: Callable, n: int, d: int, k: int, seed: int = 0,
                         epochs: int = 3, device: str = 'cuda', in_memory_max_bytes: int = 4 * (1024 ** 3),
                         normalize: bool = True, log: Callable | None = None) -> tuple[np.ndarray, dict]:
    """Fit ``k`` unit-length centroids to ``n`` rows with spherical e-means (``faiss.contrib.e_means.Emeans``,
    recipe ``canonical_v1``: exponential-moving-average k-means with unused-centroid splitting).

    read_block(a, b) -> float array ``(b - a, d)``; gather(rows) -> ``(len(rows), d)``. Rows are
    normalized to unit length when ``normalize`` (the stores hold unit vectors as float16, which are
    not exactly unit in float32).
    Two paths, chosen by size:
      - ``n * d * 4 <= in_memory_max_bytes``: all rows on the device, ``Emeans.train``.
      - otherwise streamed: start centroids are ``k`` rows drawn with ``default_rng(seed)`` (sorted);
        each epoch visits 65,536-row blocks in a fresh random order, rows shuffled within a block
        (``default_rng(seed + 7)``), fed in batches of the recipe's ``batch_size``.
    Returns ``(centroids float32 (k, d) with unit rows, record)`` where the record holds k, n, d, epochs,
    seed, wall seconds and (on CUDA) peak bytes.
    Needs a faiss build with ``faiss.contrib.e_means`` (not in faiss 1.13; present in 1.16).

    Moved from experiments/local_surgery_20261123/_emeans_worker.py (``main``), which every local-surgery
    centroid fit of 500K rows or more ran through. The 104M and 19.3M builds' levels were fitted by
    experiments/ruler_20261109/n1.py and m1.py ``fit``: the same streamed loop, always streamed, without
    the normalization (``in_memory_max_bytes=0, normalize=False``) and with their own seeds; those two
    scripts were not rewired to this function. Validated by latent-labs
    research/campaigns/basemap-ruler-20261109/n1-monet-104m-learning.md (build) and
    research/campaigns/centroid-trainers-20261121 (trainer comparison).
    """
    import torch
    from faiss.contrib.e_means import Emeans

    assert k <= n, f'k={k} > n={n}'
    on_cuda = device != 'cpu'
    unit = (lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)) if normalize else (lambda x: x)
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    em = Emeans(d, k, nepochs=epochs, seed=seed, spherical=True)
    # Small arrays (<= 4 GiB fp32): load in device memory directly
    if n * d * 4 <= in_memory_max_bytes:
        X = unit(read_block(0, n))
        Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)).to(device)
        del X
        C, _ = em.train(Xt)
        del Xt
    else:
        # Streamed H2 block order (65,536-row blocks, shuffled within blocks)
        init_idx = np.sort(rng.choice(n, k, replace=False))
        start_parts = [gather(init_idx[a:a + 65536]) for a in range(0, k, 65536)]
        start = unit(np.concatenate(start_parts, axis=0))
        em.begin(n, torch.from_numpy(np.ascontiguousarray(start, np.float32)).to(device))
        del start, start_parts

        BLOCK = STREAM_BLOCK
        nblk = (n + BLOCK - 1) // BLOCK
        B = int(em.recipe['batch_size'])
        P = 1 << 18

        def blocks(order, rs, depth=4):
            q = queue.Queue(depth)
            end = object()
            err_tag = object()
            stop_ev = threading.Event()

            def work():
                try:
                    for j in order:
                        if stop_ev.is_set():
                            break
                        a = int(j) * BLOCK
                        x = unit(read_block(a, min(n, a + BLOCK)))
                        q.put(x[rs.permutation(len(x))])
                except BaseException as exc:
                    q.put((err_tag, exc))
                finally:
                    q.put(end)

            th = threading.Thread(target=work, daemon=True)
            th.start()
            try:
                while True:
                    item = q.get()
                    if item is end:
                        break
                    if isinstance(item, tuple) and len(item) == 2 and item[0] is err_tag:
                        raise RuntimeError(f'emeans reader thread failed: {item[1]!r}') from item[1]
                    yield item
            finally:
                stop_ev.set()
                # Drain queue so reader thread can exit cleanly if blocked on q.put
                while th.is_alive():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        th.join(timeout=0.05)

        for e, nrows in enumerate(em.recipe['epoch_rows']):
            fed = 0
            inb = 0
            buf = []
            rs = np.random.default_rng(seed + 7 + e)
            for x in blocks(rng.permutation(nblk), rs):
                buf.append(x)
                while buf and fed < nrows:
                    cur = np.concatenate(buf) if len(buf) > 1 else buf[0]
                    buf = []
                    take = min(B - inb, nrows - fed, len(cur), P)
                    piece, rest = cur[:take], cur[take:]
                    r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece, np.float32)).to(device))
                    inb += take
                    fed += take
                    if inb == B or fed == nrows:
                        em.update(r)
                        inb = 0
                    if len(rest):
                        buf = [rest]
                if fed >= nrows:
                    break
            em.end_epoch()
            if log is not None:
                log(f'emeans epoch {e + 1}/{epochs} ({time.monotonic() - t0:.0f}s)')
        C = em.finalize()
    peak = 0
    if on_cuda:
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
    C_np = C.float().cpu().numpy()
    del C
    if on_cuda:
        torch.cuda.empty_cache()
    C_np /= np.maximum(np.linalg.norm(C_np, axis=1, keepdims=True), 1e-12)
    assert np.isfinite(C_np).all() and len(C_np) == k
    rec = {'k': int(k), 'n': int(n), 'd': int(d), 'epochs': int(epochs), 'seed': int(seed),
           'wall_s': round(time.monotonic() - t0, 2), 'peak_bytes': peak}
    return C_np.astype(np.float32), rec


def spherical_kmeans_minibatch(X_arr: np.ndarray, k: int, seed: int, epochs: int = 3, batch_size: int = 32768,
                               device: str = 'cuda') -> np.ndarray:
    """Bitwise-deterministic spherical k-means (full-pass Lloyd updates accumulated over shuffled batches).

    X_arr: ``(n, d)`` float array (rows are normalized per batch). Start centroids are ``k`` rows
    drawn with ``default_rng(seed)``; empty centroids are re-seeded from random rows each epoch.
    Returns float32 ``(min(k, n), d)`` unit centroids.
    Uses ``argsort(best_i, stable=True)`` + segmented ``float64`` prefix-sum reduction instead of
    non-deterministic CUDA ``index_add_`` so repeated CUDA runs with the same seed are 100.0%
    bitwise-identical.
    """
    import torch
    n, d = X_arr.shape
    k = max(1, min(int(k), int(n)))
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    C0 = np.asarray(X_arr[init_idx], dtype=np.float32)
    C0 /= np.maximum(np.linalg.norm(C0, axis=1, keepdims=True), 1e-12)

    device = torch.device(device)
    C = torch.from_numpy(C0).to(device=device, dtype=torch.float32)
    for ep in range(epochs):
        perm = rng.permutation(n)
        sums = torch.zeros((k, d), device=device, dtype=torch.float64)
        cnts = torch.zeros(k, device=device, dtype=torch.float64)
        Ct = C.t().contiguous()
        for a in range(0, n, batch_size):
            b = min(n, a + batch_size)
            xb = torch.from_numpy(np.asarray(X_arr[perm[a:b]], dtype=np.float32)).to(device, non_blocking=True)
            xb = torch.nn.functional.normalize(xb, dim=1)
            # Chunk columns if k is large to cap VRAM well under 4 GiB
            if k <= 16384:
                best_i = (xb @ Ct).argmax(dim=1)
            else:
                best_s = torch.full((b - a,), -1e9, device=device, dtype=torch.float32)
                best_i = torch.zeros(b - a, device=device, dtype=torch.long)
                for ca in range(0, k, 16384):
                    cb = min(k, ca + 16384)
                    sc = xb @ Ct[:, ca:cb]
                    ms, mi = sc.max(dim=1)
                    up = ms > best_s
                    best_s = torch.where(up, ms, best_s)
                    best_i = torch.where(up, mi + ca, best_i)
            # Deterministic segmented float64 reduction (replaces non-deterministic CUDA index_add_)
            order = torch.argsort(best_i, stable=True)
            bi_s = best_i[order]
            xb_s = xb[order].to(torch.float64)
            uniq, counts = torch.unique_consecutive(bi_s, return_counts=True)
            ends = torch.cumsum(counts, dim=0)
            csum = torch.cumsum(xb_s, dim=0)
            seg_sums = csum[ends - 1].clone()
            if ends.numel() > 1:
                seg_sums[1:] -= csum[ends[:-1] - 1]
            sums[uniq] += seg_sums
            cnts[uniq] += counts.to(torch.float64)
        alive = cnts > 0
        if alive.any():
            C[alive] = torch.nn.functional.normalize(sums[alive], dim=1).to(torch.float32)
        dead = (~alive).nonzero(as_tuple=False).squeeze(1)
        if dead.numel() > 0:
            re_idx = rng.choice(n, size=int(dead.numel()), replace=(dead.numel() > n))
            xr = torch.from_numpy(np.asarray(X_arr[re_idx], dtype=np.float32)).to(device)
            C[dead] = torch.nn.functional.normalize(xr, dim=1)
    out = C.cpu().numpy()
    del C, sums, cnts
    if device.type != 'cpu':
        torch.cuda.empty_cache()
    return out
