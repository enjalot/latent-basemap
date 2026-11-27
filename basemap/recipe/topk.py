"""Exact cosine top-k of rows against a centroid table."""
from __future__ import annotations

import numpy as np


def exact_topk(X_or_fn, n: int, C: np.ndarray, k: int = 15, tag: str = 'topk', chunk: int = 262144,
               block_q: int = 1024, device: str = 'cuda'):
    """Exact float32 inner-product top-k of ``n`` rows against ``C`` (cosine when both are unit length).

    X_or_fn: array ``(n, d)`` of any float dtype (memmaps are read in ``chunk``-row slices), or a
        function ``(a, b) -> (b - a, d)`` array.
    C: ``(m, d)`` float; converted to float32.
    Returns ``(ids int32 (n, k), sims float32 (n, k))``, most similar first. ``k`` must be ``<= m``.
    On ``device='cuda'`` TF32 is switched off (as in the campaigns) and the cache is emptied at the end.
    The intermediate ``block x m`` matrix is capped at 256M elements.

    Moved from experiments/local_surgery_20261123/common.py (``exact_topk_gpu``); used by every
    local-surgery run (latent-labs research/campaigns/local-surgery-20261123/report.md, r4-report.md).
    """
    import torch
    m_c = len(C)
    if k < 1 or k > m_c:
        raise ValueError(f'exact_topk requires 1 <= k <= len(C), got k={k}, len(C)={m_c}')
    if device != 'cpu':
        torch.backends.cuda.matmul.allow_tf32 = False
    C_f32 = np.ascontiguousarray(C, np.float32)
    if not C_f32.flags.writeable:
        C_f32 = C_f32.copy()
    Ct = torch.from_numpy(C_f32).to(device)
    # Cap intermediate matrix (block_q x m_c x 4 B) <= 1.0 GiB (256M elements) to stay well within GPU & CUB limits
    bq = max(64, min(block_q, (256 * 1024 * 1024) // max(m_c, 1)))
    ids = np.empty((n, k), np.int32)
    sims = np.empty((n, k), np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        X_blk = X_or_fn(a, b) if callable(X_or_fn) else np.asarray(X_or_fn[a:b], np.float32)
        X_f32 = np.ascontiguousarray(X_blk, np.float32)
        if not X_f32.flags.writeable:
            X_f32 = X_f32.copy()
        Xt = torch.from_numpy(X_f32).to(device)
        I_parts, S_parts = [], []
        for c in range(0, len(Xt), bq):
            sc = Xt[c:c + bq] @ Ct.T
            v, i = torch.topk(sc, k, dim=1)
            I_parts.append(i.int().cpu().numpy())
            S_parts.append(v.cpu().numpy())
            del sc, v, i
        ids[a:b] = np.concatenate(I_parts, axis=0)
        sims[a:b] = np.concatenate(S_parts, axis=0)
        del Xt
    del Ct
    if device != 'cpu':
        torch.cuda.empty_cache()
    return ids, sims


def centroid_radii(C: np.ndarray, k: int = 15, device: str = 'cuda') -> np.ndarray:
    """Mean chord distance ``sqrt(2 - 2 cos)`` from each centroid to its ``k`` nearest other centroids.

    C: ``(m, d)`` unit vectors. Returns float32 ``(m,)``. Used as the local scale of the gated
    novelty test (rounds 1 to 3) and carried along the centroid table by the update step.
    Moved from experiments/local_surgery_20261123/surgery_core.py (``compute_centroid_radii_gpu``).
    """
    if len(C) <= k:
        raise ValueError(f'centroid_radii requires len(C) > k, got len(C)={len(C)}, k={k}')
    ids, sims = exact_topk(C, len(C), C, k=k + 1, device=device)
    n = len(C)
    self_mask = ids[:, 0] == np.arange(n, dtype=np.int32)
    s_other = np.where(self_mask[:, None], sims[:, 1:k + 1], sims[:, :k])
    dists = np.sqrt(np.maximum(2.0 - 2.0 * s_other.astype(np.float64), 0.0))
    return dists.mean(axis=1).astype(np.float32)
