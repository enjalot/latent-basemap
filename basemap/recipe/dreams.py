"""DREAMS-openTSNE top-level layout for ``basemap.recipe`` (Recipe v2 default).

Implements Kury, Kobak & Damrich (TMLR 2026) DREAMS global PCA regularization on top of
``openTSNE`` (2D FFT interpolation / 3D Barnes-Hut octree) with detached scale factor
``alpha = ||Y||_F / ||P||_F``:

    L(Y) = (1 - lam) * L_tSNE(Y) + (lam / n) * ||Y - alpha * P||_F^2

Runs in-process when ``openTSNE`` is importable in the active Python environment, or
transparently delegates to a helper Python executable (``python_exe``) when ``openTSNE``
is installed in a sidecar virtualenv.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_HELPER_PYTHONS = (
    '/data2/latent-basemap-research/recipe-v2-20261129/env/umap06/bin/python',
)


def _pca_unit(C: np.ndarray, dim: int) -> np.ndarray:
    """Top-``dim`` PCA coordinates scaled to unit RMS norm."""
    from sklearn.decomposition import PCA

    X = np.asarray(C, dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    P = PCA(n_components=dim, svd_solver='randomized', random_state=0).fit_transform(X).astype(np.float64)
    P -= P.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(P * P, axis=1))))
    return P / max(rms, 1e-12)


def _dreams_opentsne_inproc(
    C: np.ndarray,
    dim: int = 3,
    perplexity: float = 30.0,
    lam: float = 0.03,
    seed: int = 0,
    threads: int = 12,
    early_exag_iter: int = 250,
    n_iter: int = 750,
) -> tuple[np.ndarray, dict[str, Any]]:
    from openTSNE import TSNEEmbedding, affinity, initialization

    t0 = time.monotonic()
    X = np.asarray(C, dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n = len(X)
    P = _pca_unit(X, dim=dim)

    eff_perp = min(float(perplexity), max(2.0, (n - 1) / 3.0))
    aff = affinity.PerplexityBasedNN(
        X,
        perplexity=eff_perp,
        metric='cosine',
        n_jobs=int(threads),
        random_state=int(seed),
        verbose=False,
    )
    init = initialization.pca(X, n_components=dim, random_state=int(seed))
    neg_method = 'fft' if dim == 2 else 'bh'

    emb = TSNEEmbedding(
        init,
        aff,
        negative_gradient_method=neg_method,
        n_jobs=int(threads),
        random_state=int(seed),
        verbose=False,
    )
    # Phase 1: Early exaggeration (standard openTSNE schedule)
    emb = emb.optimize(n_iter=int(early_exag_iter), exaggeration=12.0, momentum=0.5)

    # Phase 2: Main optimization with detached-alpha DREAMS PCA tether applied in chunks
    chunk = 25
    remaining = int(n_iter)
    step_lr = 0.15 * float(lam)
    while remaining > 0:
        it = min(chunk, remaining)
        emb = emb.optimize(n_iter=it, exaggeration=1.0, momentum=0.8)
        if lam > 0.0:
            Y = np.asarray(emb, dtype=np.float64)
            Y_c = Y - Y.mean(axis=0, keepdims=True)
            alpha = float(np.linalg.norm(Y_c) / max(float(np.linalg.norm(P)), 1e-12))
            Y_new = Y_c - step_lr * (Y_c - alpha * P)
            emb[:] = Y_new
        remaining -= it

    W = np.asarray(emb, dtype=np.float64)
    W -= W.mean(axis=0, keepdims=True)
    wall = time.monotonic() - t0
    meta = {
        'method': 'dreams_opentsne',
        'dim': int(dim),
        'n': int(n),
        'perplexity': float(eff_perp),
        'lam': float(lam),
        'seed': int(seed),
        'negative_gradient_method': neg_method,
        'wall_s': round(wall, 2),
    }
    return W, meta


def _find_opentsne_python(python_exe: str | None) -> str | None:
    if python_exe:
        return python_exe
    env_py = os.environ.get('BASEMAP_DREAMS_PYTHON')
    if env_py and Path(env_py).exists():
        return env_py
    for cand in DEFAULT_HELPER_PYTHONS:
        if Path(cand).exists():
            return cand
    return None


def dreams_opentsne_positions(
    C: np.ndarray,
    dim: int = 3,
    perplexity: float = 30.0,
    lam: float = 0.03,
    seed: int = 0,
    threads: int = 12,
    early_exag_iter: int = 250,
    n_iter: int = 750,
    python_exe: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute DREAMS-openTSNE top-level centroid coordinates in 2D or 3D.

    Returns ``(W float64 (len(C), dim), meta dict)``.
    """
    if dim not in (2, 3):
        raise ValueError(f'dreams_opentsne_positions supports dim in (2, 3), got {dim}')
    if python_exe is None:
        try:
            import openTSNE  # noqa: F401
            return _dreams_opentsne_inproc(
                C, dim=dim, perplexity=perplexity, lam=lam, seed=seed,
                threads=threads, early_exag_iter=early_exag_iter, n_iter=n_iter,
            )
        except ImportError:
            pass

    helper = _find_opentsne_python(python_exe)
    if not helper:
        raise RuntimeError(
            'openTSNE is not installed in the current environment and no --dreams-python helper '
            'was found. Install openTSNE (`pip install openTSNE`) or pass --dreams-python.'
        )

    pkg_root = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory(prefix='basemap_dreams_') as td:
        c_p = Path(td) / 'c.npy'
        w_p = Path(td) / 'w.npy'
        m_p = Path(td) / 'meta.json'
        np.save(c_p, np.asarray(C, dtype=np.float32))
        code = (
            f'import json, sys, numpy as np\n'
            f'sys.path.insert(0, {pkg_root!r})\n'
            f'from basemap.recipe.dreams import _dreams_opentsne_inproc\n'
            f'C = np.load({str(c_p)!r})\n'
            f'W, meta = _dreams_opentsne_inproc('
            f'C, dim={int(dim)}, perplexity={float(perplexity)}, lam={float(lam)}, '
            f'seed={int(seed)}, threads={int(threads)}, '
            f'early_exag_iter={int(early_exag_iter)}, n_iter={int(n_iter)})\n'
            f'np.save({str(w_p)!r}, W)\n'
            f'open({str(m_p)!r}, "w").write(json.dumps(meta))\n'
        )
        subprocess.run([helper, '-c', code], check=True)
        W = np.load(w_p).astype(np.float64)
        meta = json.loads(m_p.read_text(encoding='utf-8'))
        return W, meta
