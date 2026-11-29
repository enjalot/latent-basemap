"""Building a map: frozen PCA, the top network's positions, the chain, row placement."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .place import place_all, step_place
from .topk import exact_topk


def apply_frozen_pca(X: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project vectors with a frozen PCA and renormalize to unit length.

    X ``(n, D)`` float unit rows (in the campaigns: DINOv2 ViT-g/14, D = 1536). mean ``(D,)``, comps ``(D, d)``
    with orthonormal columns (in the campaigns d = 768, fitted once on a 6M-row random sample and never refitted;
    an ``.npz`` with arrays ``mean`` and ``components`` given to the ``pca`` step).
    Returns ``(Y float32 (n, d)`` unit rows = ``(X - mean) @ comps`` normalized, ``retention float32 (n,)``
    = share of each raw vector's squared length inside the PCA subspace).
    Text spaces in the campaigns (MiniLM 384-d, Jina 768-d) were used without this step.

    Moved from experiments/local_surgery_20261123/common.py. Retention on outside data is in latent-labs
    research/campaigns/local-surgery-20261123/s0-audit-and-pca-learning.md (81% on engravings, 58 to 60%
    on microscopy, against 85% on held-out rows of the base collection).
    """
    X = np.asarray(X, np.float32)
    centered = X - mean
    proj = centered @ comps
    proj_sq = np.sum(proj * proj, axis=1)
    raw_sq = np.maximum(np.sum(X * X, axis=1), 1e-12)
    # Subspace projection energy of unit vector x onto span(comps): ||x @ comps||^2 / ||x||^2
    # (since comps has orthonormal columns)
    unit_subspace_ret = np.sum((X @ comps) ** 2, axis=1) / raw_sq
    norm = np.sqrt(np.maximum(proj_sq, 1e-24))[:, None]
    Y = proj / norm
    return Y.astype(np.float32), unit_subspace_ret.astype(np.float32)


def project_net(model_path: Path | str, V: np.ndarray, threads: int = 8) -> np.ndarray:
    """Positions of vectors under a trained top network, on CPU.

    model_path: a checkpoint readable by ``basemap.recipe.models.global_checkpoint`` (a residual
    bottleneck MLP or a plain MLP; the MONET network "N6" is 768 -> 2048 wide, depth 3, bottleneck
    1536, 3 outputs, 12.6M parameters, trained on a 6M-row sample for 650,874 updates).
    V ``(m, d)`` float. Returns float64 ``(m, dim)``. In the recipe V is the coarsest centroid level.
    Training the network is not part of this package (``research/campaigns/2026-11_recipe/ruler_20261109/t2.py`` ``fit``).

    Moved from experiments/local_surgery_20261123/common.py; the same call as ``net_cpu`` in
    experiments/ruler_20261109/n1.py and h2.py (research/lab-notes/campaigns/basemap-ruler-20261109/n1-monet-104m-learning.md).
    """
    import torch
    from .models import forward_global, global_checkpoint
    torch.set_num_threads(threads)
    net = global_checkpoint(str(model_path), 'cpu')[0]
    V = np.asarray(V, np.float32)
    out = [forward_global(net, V[a:a + 65536]) for a in range(0, len(V), 65536)]
    return np.concatenate(out).astype(np.float64)


def pca_positions(V: np.ndarray, dim: int = 3) -> np.ndarray:
    """Stand-in top positions: the first ``dim`` principal components of the vectors, float64 ``(m, dim)``.

    Not part of the validated recipe and never scored in a campaign. It exists so the pipeline and
    the smoke test can run where no trained top network is available.
    """
    V = np.asarray(V, np.float64)
    Vc = V - V.mean(0)
    _, _, vt = np.linalg.svd(Vc, full_matrices=False)
    return Vc @ vt[:dim].T


def pca3_positions(V: np.ndarray) -> np.ndarray:
    """``pca_positions(V, 3)`` (kept for callers of the earlier name)."""
    return pca_positions(V, 3)


def umap_positions(V: np.ndarray, dim: int = 2, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 0) -> np.ndarray:
    """Top positions from UMAP of the coarsest centroids: cosine metric, spectral init, fixed seed (umap-learn
    runs single-threaded when given a seed, so a run is repeatable with the same umap-learn, pynndescent and
    numba versions). Returns float64 ``(m, dim)``.

    The 2D top layout of the 2D maps (research/campaigns/2026-11_recipe/map2d_20261128/base2d.py: 15 neighbours,
    min_dist 0.1, seed 0 on the 2^15 centroids of the 19.3M and 103.6M MONET builds; the 3D top of those builds is a
    trained network). Needs the ``umap`` extra (umap-learn).
    """
    import umap
    W = umap.UMAP(n_components=int(dim), metric='cosine', random_state=int(seed), init='spectral', n_neighbors=int(n_neighbors),
                  min_dist=float(min_dist)).fit_transform(np.asarray(V, np.float32))
    return np.asarray(W, np.float64)


def parents(C_fine: np.ndarray, C_coarse: np.ndarray, k: int = 15, device: str = 'cuda') -> np.ndarray:
    """Each finer centroid's ``k`` most similar coarser centroids, nearest first: int32 ``(nf, k)``.
    ``k`` is reduced to the number of coarser centroids when fewer exist."""
    ids, _ = exact_topk(C_fine, len(C_fine), C_coarse, k=min(k, len(C_coarse)), device=device)
    return ids


def build_chain(levels: list[np.ndarray], W_top: np.ndarray, parent_ids: list[np.ndarray] | None = None,
                rfrac: float = 0.45, K: int = 15, device: str = 'cuda') -> list[np.ndarray]:
    """Positions for every centroid level of a chain.

    levels: centroid arrays ordered coarse to fine, each ``(k_i, d)`` float32 unit rows (for
    ``c20-18-15``: 2^15, then 2^18, then 2^20). W_top: float64 ``(k_0, dim)`` positions of the coarsest
    level (the top network's output). parent_ids: optional list, one per finer level, of ``(k_i, >=K)``
    ids of its nearest centroids in the level above; computed exactly when omitted.
    Each finer level is placed by ``place.step_place`` against the level above (K = 15 nearest,
    radius 0.45). Returns the positions of every level, coarse to fine, float64.

    The loop of ``world`` in experiments/ruler_20261109/n1.py and j1.py, written for any number of
    levels. Chains were chosen over a single level in ruler Part J and built at 103.6M rows in Part N
    (latent-labs research/campaigns/basemap-ruler-20261109/n1-monet-104m-learning.md).
    """
    W = [np.asarray(W_top, np.float64)]
    assert len(W[0]) == len(levels[0])
    for i in range(1, len(levels)):
        par = parent_ids[i - 1] if parent_ids is not None else parents(levels[i], levels[i - 1], K, device=device)
        K_eff = min(K, len(levels[i - 1]), par.shape[1])
        W.append(step_place(np.asarray(levels[i], np.float32), np.asarray(levels[i - 1], np.float32), W[-1], par[:, :K_eff], rfrac, K_eff))
        assert np.isfinite(W[-1]).all()
    return W


def place_rows_from_store(I15: np.ndarray, X, W_fine: np.ndarray, C_fine: np.ndarray, threads: int = 10) -> np.ndarray:
    """Every row placed among its 15 nearest finest centroids.

    I15 ``(n, 15)`` int (array or memmap): exact nearest finest centroids of each row. X: ``(n, d)``
    array or memmap of the rows' unit vectors, read in consecutive 65,536-row slices. W_fine ``(k, dim)``
    float64, C_fine ``(k, d)``. Returns float64 ``(n, dim)``.
    The call made by ``place`` in experiments/ruler_20261109/n1.py for 103.6M rows.
    """
    return place_all(I15, lambda s: np.asarray(X[int(s[0]):int(s[-1]) + 1], np.float32), np.asarray(W_fine, np.float64), np.asarray(C_fine, np.float32), {}, threads=threads)
