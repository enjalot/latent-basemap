"""DREAMS-CNE (2D & 3D GPU Contrastive DREAMS) and Batch Cosine SOM top-level layouts.

Implements Kury, Kobak & Damrich (2026), "DREAMS: Preserving both Local and Global Structure in
Dimensionality Reduction" (TMLR; arXiv:2508.13747v2; research/markdowns/0261-dreams-global-regularization.md)
using exact cosine 15-NN symmetric graph InfoNCE-CNE on GPU with a detached-scale PCA global
regularizer:

    L(Y) = (1 - lam) * L_CNE(Y; G_15) + (lam / N) * ||Y - alpha * P||_F^2,
    alpha = stopgrad(||Y||_F / ||P||_F)

where P in R^{N x dim} is the top-dim centered PCA of the coarsest centroids V.
Also provides GPU batch cosine SOM (32^3 / 38^3 in 3D, 181^2 / 215^2 in 2D) for Stage S2 comparison.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from .topk import exact_topk


def _pca_top(V: np.ndarray, dim: int) -> np.ndarray:
    """Deterministic top-``dim`` centered PCA of ``V`` with canonical sign convention."""
    X = np.asarray(V, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    P = U[:, :dim] * S[:dim]
    for ax in range(dim):
        imax = int(np.argmax(np.abs(P[:, ax])))
        if P[imax, ax] < 0:
            P[:, ax] *= -1.0
    # Normalize to unit RMS per coordinate for clean initial scale
    rms = float(np.sqrt(np.mean(P * P)))
    if rms > 1e-12:
        P /= rms
    return P.astype(np.float64)


def _symmetric_knn_edges(V: np.ndarray, k: int = 15, device: str = 'cuda') -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine ``k``-NN symmetric undirected edge list ``(src, dst)`` excluding self."""
    n = len(V)
    k_eff = min(k, n - 1)
    ids, _ = exact_topk(V, n, V, k=k_eff + 1, device=device)
    rows = np.arange(n, dtype=np.int32)
    self_first = ids[:, 0] == rows
    nbrs = np.where(self_first[:, None], ids[:, 1:k_eff + 1], ids[:, :k_eff])
    src = np.repeat(rows, k_eff)
    dst = nbrs.reshape(-1)
    # Symmetrize: include both (u, v) and (v, u), deduplicated
    u = np.concatenate([src, dst])
    v = np.concatenate([dst, src])
    keys = u.astype(np.int64) * n + v.astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    return u[uniq].astype(np.int64), v[uniq].astype(np.int64)


def _find_ab_params(spread: float = 1.0, min_dist: float = 0.1) -> tuple[float, float]:
    from scipy.optimize import curve_fit

    def curve(x, a, b):
        return 1.0 / (1.0 + a * x ** (2.0 * b))

    xv = np.linspace(0, spread * 3.0, 300)
    yv = np.zeros_like(xv)
    yv[xv < min_dist] = 1.0
    yv[xv >= min_dist] = np.exp(-(xv[xv >= min_dist] - min_dist) / spread)
    params, _ = curve_fit(curve, xv, yv)
    return float(params[0]), float(params[1])


def dreams_cne_positions(
    V: np.ndarray,
    dim: int = 3,
    lam: float = 0.03,
    k: int = 15,
    epochs: int = 750,
    n_neg: int = 500,
    kernel: str = 'cauchy',
    min_dist: float = 0.1,
    lr: float = 1.0,
    batch_edges: int = 8192,
    seed: int = 0,
    device: str = 'cuda',
    edges: tuple[np.ndarray, np.ndarray] | None = None,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Optimize ``Y in R^{N x dim}`` with Contrastive DREAMS (InfoNCE-CNE + PCA global tether).

    Args:
        V: ``(N, d)`` float32 unit centroid vectors.
        dim: output dimension (2 or 3).
        lam: PCA regularization weight in ``[0, 1)`` (e.g. 0.01, 0.03, 0.10, 0.25).
        k: exact cosine k-NN degree for symmetric graph ``G_k`` (default 15).
        epochs: number of passes over ``G_k`` (default 750; matches DREAMS paper).
        n_neg: uniform negative samples per positive edge (default 500; matches DREAMS paper).
        kernel: ``'cauchy'`` (``1 / (1 + d^2)``, InfoNC-t-SNE) or ``'umap'`` (``1 / (1 + a*d^(2b))``).
        min_dist: used only for ``kernel='umap'``.
        lr: initial Adam / cosine learning rate (default 1.0 for Adam on coordinates).
        batch_edges: edges per GPU step (default 8192).
        seed: deterministic seed for negative sampling and edge permutation.
        device: ``'cuda'`` or ``'cpu'``.
        edges: optional precomputed ``(src, dst)`` int64 arrays for ``G_k``.

    Returns:
        ``Y`` float64 ``(N, dim)`` (or ``(Y, meta)`` when ``return_meta=True``).
    """
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    N = len(V)
    assert dim in (2, 3), f'dim must be 2 or 3, got {dim}'
    assert kernel in ('cauchy', 'umap'), f'kernel must be cauchy or umap, got {kernel}'
    lam = float(lam)
    assert 0.0 <= lam < 1.0, f'lam must be in [0, 1), got {lam}'

    V_u = np.asarray(V, dtype=np.float32)
    V_u = V_u / np.maximum(np.linalg.norm(V_u, axis=1, keepdims=True), 1e-12)
    P_np = _pca_top(V_u, dim)

    if edges is None:
        src_np, dst_np = _symmetric_knn_edges(V_u, k=k, device=device)
    else:
        src_np, dst_np = np.asarray(edges[0], np.int64), np.asarray(edges[1], np.int64)
    n_edges = len(src_np)

    a_param, b_param = _find_ab_params(1.0, min_dist) if kernel == 'umap' else (1.0, 1.0)

    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) + 10007)

    P = torch.from_numpy(P_np.astype(np.float32)).to(dev)
    P_norm = torch.linalg.norm(P).clamp(min=1e-12)
    # Initialize Y from PCA (small scale ~ 1.0 per axis, matching DREAMS/openTSNE init)
    Y = torch.nn.Parameter(P.clone())

    src_t = torch.from_numpy(src_np).to(dev)
    dst_t = torch.from_numpy(dst_np).to(dev)

    # For fast GPU negative sampling: instead of (batch_edges, n_neg) independent random indices
    # per edge (which would be 8192*500*3*4B = 48 MB gather per step), we sample a shared pool of
    # `n_neg` uniform negative nodes per step (InfoNC-t-SNE shared-negatives estimator, exact
    # unbiased Monte Carlo partition denominator with O(batch_edges * n_neg) matrix ops!).
    # At batch_edges=16384, n_neg=500 on RTX 5090, 1 epoch (~40 steps) takes ~12 ms -> 750 epochs ~ 9 s!
    be = max(1024, min(int(batch_edges), n_edges))
    steps_per_epoch = max(1, (n_edges + be - 1) // be)
    total_steps = epochs * steps_per_epoch

    opt = torch.optim.Adam([Y], lr=float(lr) * 0.25)
    # Linear warmup (5%) + cosine decay to 1% of peak lr
    warmup = max(1, int(0.05 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(float(total_steps - warmup), 1.0)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    # Subsample epochs: if n_edges is huge, keep exact 750 epochs over all edges
    # Using shared negative pool of size n_neg per step (drawn uniformly from 0..N-1)
    step_idx = 0
    final_cne = 0.0
    final_pca = 0.0
    for ep in range(epochs):
        perm = torch.randperm(n_edges, generator=gen, device=dev)
        s_ep = src_t[perm]
        d_ep = dst_t[perm]
        for a in range(0, n_edges, be):
            b = min(n_edges, a + be)
            u = s_ep[a:b]
            v = d_ep[a:b]
            neg_idx = torch.randint(0, N, (n_neg,), generator=gen, device=dev)

            yu = Y[u]         # (B, dim)
            yv = Y[v]         # (B, dim)
            yn = Y[neg_idx]   # (n_neg, dim)

            # Positive squared distances (B, 1)
            d2_pos = ((yu - yv) ** 2).sum(dim=1, keepdim=True)
            # Negative squared distances (B, n_neg) via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
            yu_sq = (yu * yu).sum(dim=1, keepdim=True)
            yn_sq = (yn * yn).sum(dim=1).unsqueeze(0)
            d2_neg = (yu_sq + yn_sq - 2.0 * (yu @ yn.T)).clamp(min=0.0)

            if kernel == 'cauchy':
                log_pos = -torch.log1p(d2_pos)
                log_neg = -torch.log1p(d2_neg)
            else:
                # UMAP kernel 1 / (1 + a * (d^2)^b) with smooth eps for gradient stability at d=0
                log_pos = -torch.log1p(a_param * (d2_pos + 1e-6).pow(b_param))
                log_neg = -torch.log1p(a_param * (d2_neg + 1e-6).pow(b_param))

            logits = torch.cat([log_pos, log_neg], dim=1)  # (B, 1 + n_neg)
            # Positive is index 0: -log_softmax(logits)[:, 0]
            loss_cne = (-F.log_softmax(logits, dim=1)[:, 0]).mean()

            if lam > 0.0:
                with torch.no_grad():
                    alpha = torch.linalg.norm(Y) / P_norm
                # Normalize PCA loss on the active nodes in this batch (unbiased estimator of ||Y - alpha P||_F^2 / N)
                # Using full Y is also super fast at N=32768 (32768*3 = 98K floats!)
                diff_pca = Y - alpha * P
                loss_pca = (diff_pca * diff_pca).sum() / float(N)
                loss = (1.0 - lam) * loss_cne + lam * loss_pca
            else:
                loss_pca = torch.zeros((), device=dev)
                loss = loss_cne

            lr_now = float(lr) * 0.25 * _lr_mult(step_idx)
            opt.param_groups[0]['lr'] = lr_now
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step_idx += 1
        final_cne = float(loss_cne.detach().item())
        final_pca = float(loss_pca.detach().item())

    Y_out = Y.detach().cpu().numpy().astype(np.float64)
    Y_out -= Y_out.mean(axis=0, keepdims=True)
    wall_s = time.monotonic() - t0
    if dev.type != 'cpu':
        torch.cuda.empty_cache()

    if not return_meta:
        return Y_out
    meta = {
        'method': 'dreams_cne',
        'dim': int(dim),
        'n': int(N),
        'n_edges': int(n_edges),
        'k': int(k),
        'lam': lam,
        'kernel': kernel,
        'epochs': int(epochs),
        'n_neg': int(n_neg),
        'seed': int(seed),
        'final_cne': round(final_cne, 4),
        'final_pca': round(final_pca, 4),
        'wall_s': round(wall_s, 2),
    }
    return Y_out, meta


def som_cosine_positions(
    V: np.ndarray,
    dim: int = 3,
    grid_side: int | None = None,
    epochs: int = 25,
    sigma_start: float | None = None,
    sigma_end: float = 0.6,
    seed: int = 0,
    device: str = 'cuda',
    continuous_top_k: int = 5,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """GPU Batch Cosine Self-Organizing Map (SOM) on a 2D or 3D regular lattice.

    Defaults:
      - dim=3: ``grid_side=32`` (32^3 = 32,768 nodes; pass ``grid_side=38`` for 38^3 canyon-carved lattice)
      - dim=2: ``grid_side=181`` (181^2 = 32,761 nodes; pass ``grid_side=215`` for canyon-carved lattice)
    Initializes lattice weights linearly from top-``dim`` PCA of ``V``, runs batch cosine SOM
    with Gaussian lattice neighborhood kernel, and maps each input centroid to its continuous
    top-``continuous_top_k`` softmax-weighted lattice position (preventing exact lattice-cell collisions).
    """
    import torch

    t0 = time.monotonic()
    N, d = V.shape
    assert dim in (2, 3)
    if grid_side is None:
        grid_side = 32 if dim == 3 else 181
    S = int(grid_side)
    M = S ** dim
    if sigma_start is None:
        sigma_start = max(2.0, S / 4.0)

    V_u = np.asarray(V, dtype=np.float32)
    V_u = V_u / np.maximum(np.linalg.norm(V_u, axis=1, keepdims=True), 1e-12)

    # Regular lattice coordinates in [-1, 1]^dim
    lin = np.linspace(-1.0, 1.0, S, dtype=np.float32)
    if dim == 2:
        gx, gy = np.meshgrid(lin, lin, indexing='ij')
        G = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (M, 2)
    else:
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing='ij')
        G = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (M, 3)

    # Linear Kohonen initialization from top-dim PCA of V
    V64 = V_u.astype(np.float64)
    mu = V64.mean(axis=0, keepdims=True)
    Vc = V64 - mu
    _, svals, vt = np.linalg.svd(Vc, full_matrices=False)
    # Match std along each PC
    pcs = vt[:dim]  # (dim, d)
    pc_std = (svals[:dim] / math.sqrt(max(N, 1))).astype(np.float64)
    rng = np.random.default_rng(seed)
    W_init = mu + (G.astype(np.float64) * (1.8 * pc_std[None, :])) @ pcs + 1e-3 * rng.standard_normal((M, d))
    W_init /= np.maximum(np.linalg.norm(W_init, axis=1, keepdims=True), 1e-12)

    dev = torch.device(device)
    Vt = torch.from_numpy(V_u).to(dev)
    Wt = torch.from_numpy(W_init.astype(np.float32)).to(dev)

    # Separable 1D Gaussian blur kernel along each lattice axis -> exact O(S^dim * S) instead of O(M^2)!
    idx_1d = torch.arange(S, device=dev, dtype=torch.float32)
    dist2_1d = (idx_1d[:, None] - idx_1d[None, :]) ** 2  # (S, S)

    def _separable_blur(tensor_grid: torch.Tensor, sigma: float) -> torch.Tensor:
        """Apply separable Gaussian filter with std `sigma` (in grid cells) along axes 0..dim-1."""
        K1 = torch.exp(-dist2_1d / (2.0 * sigma * sigma))  # (S, S)
        if dim == 2:
            # tensor_grid: (S, S, C)
            out = torch.einsum('ia,abc->ibc', K1, tensor_grid)
            out = torch.einsum('jb,ibc->ijc', K1, out)
            return out
        else:
            # tensor_grid: (S, S, S, C)
            out = torch.einsum('ia,abcd->ibcd', K1, tensor_grid)
            out = torch.einsum('jb,ibcd->ijcd', K1, out)
            out = torch.einsum('kc,ijcd->ijkd', K1, out)
            return out

    bmu = torch.empty(N, device=dev, dtype=torch.long)
    for ep in range(epochs):
        frac = float(ep) / max(epochs - 1, 1)
        sigma = float(sigma_start * ((sigma_end / sigma_start) ** frac))
        # Exact cosine BMU for each of N centroids against M lattice nodes (chunked)
        for a in range(0, N, 4096):
            b = min(N, a + 4096)
            best_s = torch.full((b - a,), -1e9, device=dev, dtype=torch.float32)
            best_i = torch.zeros(b - a, device=dev, dtype=torch.long)
            for ma in range(0, M, 16384):
                mb = min(M, ma + 16384)
                sim = Vt[a:b] @ Wt[ma:mb].T
                ms, mi = sim.max(dim=1)
                up = ms > best_s
                best_s = torch.where(up, ms, best_s)
                best_i = torch.where(up, mi + ma, best_i)
            bmu[a:b] = best_i

        # Accumulate sums & counts per lattice cell
        sums = torch.zeros((M, d), device=dev, dtype=torch.float32)
        cnts = torch.zeros((M, 1), device=dev, dtype=torch.float32)
        sums.index_add_(0, bmu, Vt)
        cnts.index_add_(0, bmu, torch.ones((N, 1), device=dev, dtype=torch.float32))

        grid_shape = (S, S) if dim == 2 else (S, S, S)
        # Separable Gaussian neighborhood smoothing of numerator & denominator
        # Process d in slices of 128 to keep peak VRAM tiny
        num_out = torch.empty_like(sums)
        for c0 in range(0, d, 128):
            c1 = min(d, c0 + 128)
            blk = sums[:, c0:c1].view(*grid_shape, c1 - c0)
            num_out[:, c0:c1] = _separable_blur(blk, sigma).reshape(M, c1 - c0)
        den_out = _separable_blur(cnts.view(*grid_shape, 1), sigma).reshape(M, 1)
        alive = (den_out[:, 0] > 1e-6)
        new_w = num_out[alive] / den_out[alive]
        Wt[alive] = torch.nn.functional.normalize(new_w, dim=1)

    # Final continuous mapping of each centroid onto the lattice (top-k softmax over BMU similarities)
    Gt = torch.from_numpy(G * (S / 2.0)).to(dev)  # scale to grid units
    Y_t = torch.empty((N, dim), device=dev, dtype=torch.float32)
    kt = max(1, int(continuous_top_k))
    for a in range(0, N, 2048):
        b = min(N, a + 2048)
        top_v = torch.full((b - a, kt), -1e9, device=dev, dtype=torch.float32)
        top_i = torch.zeros((b - a, kt), device=dev, dtype=torch.long)
        for ma in range(0, M, 16384):
            mb = min(M, ma + 16384)
            sim = Vt[a:b] @ Wt[ma:mb].T
            v, i = torch.topk(sim, min(kt, mb - ma), dim=1)
            cat_v = torch.cat([top_v, v], dim=1)
            cat_i = torch.cat([top_i, i + ma], dim=1)
            nv, ni = torch.topk(cat_v, kt, dim=1)
            top_v = nv
            top_i = torch.gather(cat_i, 1, ni)
        if kt == 1:
            Y_t[a:b] = Gt[top_i[:, 0]]
        else:
            # Temperature-scaled softmax over top-k lattice matches
            w = torch.softmax((top_v - top_v[:, :1]) * 30.0, dim=1)
            Y_t[a:b] = (w.unsqueeze(-1) * Gt[top_i]).sum(dim=1)

    Y_out = Y_t.cpu().numpy().astype(np.float64)
    Y_out -= Y_out.mean(axis=0, keepdims=True)
    wall_s = time.monotonic() - t0
    occupied = int((cnts[:, 0] > 0).sum().item())
    del Vt, Wt, Gt, Y_t, sums, cnts, bmu
    if dev.type != 'cpu':
        torch.cuda.empty_cache()

    if not return_meta:
        return Y_out
    meta = {
        'method': 'som_cosine',
        'dim': int(dim),
        'grid_side': int(S),
        'n_nodes': int(M),
        'occupied_nodes': occupied,
        'epochs': int(epochs),
        'sigma_start': round(float(sigma_start), 2),
        'sigma_end': round(float(sigma_end), 2),
        'continuous_top_k': int(kt),
        'seed': int(seed),
        'wall_s': round(wall_s, 2),
    }
    return Y_out, meta
