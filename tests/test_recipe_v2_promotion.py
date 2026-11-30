"""Unit tests for Stage S6 promoted basemap.recipe modules:
  - dreams_opentsne_positions (2D FFT & 3D Barnes-Hut)
  - client / query CLI & PQ64-d50 OOS placement
  - train_top_mlp standalone centroid MLP trainer
  - FROZEN_RECIPE_V2_SHA256 immutability lock
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from basemap.recipe.client import build_client_index, query_client_positions
from basemap.recipe.config import FROZEN_RECIPE_V2, FROZEN_RECIPE_V2_SHA256, load_update_settings
from basemap.recipe.dreams import dreams_opentsne_positions
from basemap.recipe.train_top import train_top_mlp


def _synth_unit(n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)).astype(np.float32)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def test_frozen_recipe_v2_sha256_locked():
    assert FROZEN_RECIPE_V2_SHA256 == '860da7b0e35c9e4a793e925cb1add95ac52b8a43182dfabffd0ef30328282831'
    cfg, sha = load_update_settings(None)
    assert sha == FROZEN_RECIPE_V2_SHA256
    assert cfg == FROZEN_RECIPE_V2


@pytest.mark.parametrize('dim', [2, 3])
def test_dreams_opentsne_positions_2d_and_3d(dim: int):
    C = _synth_unit(128, 32, seed=dim)
    W, meta = dreams_opentsne_positions(C, dim=dim, perplexity=15.0, lam=0.03, seed=0, threads=4, early_exag_iter=50, n_iter=75)
    assert W.shape == (128, dim)
    assert W.dtype == np.float64
    assert np.isfinite(W).all()
    assert meta['method'] == 'dreams_opentsne'
    assert meta['dim'] == dim


def test_client_and_query_cli_roundtrip(tmp_path: Path):
    mdir = tmp_path / 'map'
    (mdir / 'levels' / '64').mkdir(parents=True)
    C = _synth_unit(64, 64, seed=1)
    W = _synth_unit(64, 3, seed=2).astype(np.float64) * 5.0
    np.save(mdir / 'levels' / '64' / 'centroids.npy', C)
    np.savez(mdir / 'world.npz', W=W, l64=W)
    (mdir / 'recipe.json').write_text(json.dumps({
        'sizes_coarse_to_fine': [64],
        'dim': 64,
        'map_dim': 3,
    }), encoding='utf-8')

    meta = build_client_index(mdir, m=16, nbits=4, seed=0, threads=4)
    assert meta['n_centroids'] == 64
    assert (mdir / 'client' / 'pq.faiss').exists()

    Xq = _synth_unit(32, 64, seed=3)
    xq_p = tmp_path / 'queries.npy'
    np.save(xq_p, Xq)
    out_p = tmp_path / 'q_coords.npy'

    coords_pq, ids_pq, qm = query_client_positions(mdir, Xq, shortlist=32, k=15, threads=4, exact=False)
    coords_ex, ids_ex, _ = query_client_positions(mdir, Xq, shortlist=32, k=15, threads=4, exact=True)
    assert coords_pq.shape == (32, 3)
    assert ids_pq.shape == (32, 15)
    assert np.isfinite(coords_pq).all()
    assert np.isfinite(coords_ex).all()
    assert qm['n_queries'] == 32

    # CLI query subcommand smoke test
    res = subprocess.run(
        [sys.executable, '-m', 'basemap.recipe', 'query', '--map', str(mdir), '--vectors', str(xq_p), '--out', str(out_p), '--shortlist', '32'],
        check=True, capture_output=True, text=True,
    )
    assert out_p.exists()
    assert np.load(out_p).shape == (32, 3)


def test_train_top_mlp_smoke():
    C = _synth_unit(96, 32, seed=7)
    W, meta = train_top_mlp(C, dim=3, k_nn=10, steps=15, batch_size=32, n_neg=4, seed=0, device='cpu')
    assert W.shape == (96, 3)
    assert np.isfinite(W).all()
    assert meta['method'] == 'top_mlp'
