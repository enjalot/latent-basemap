"""Unit tests for Recipe v2 Stage S1 metrology: score.py upgrades and diagnostics.py."""
from __future__ import annotations

import json
import numpy as np
import pytest
from sklearn.manifold import trustworthiness as sk_trustworthiness

from basemap.recipe import KS
from basemap.recipe.__main__ import main as cli
from basemap.recipe.diagnostics import (
    coranking_metrics,
    false_neighbor_excess,
    gap_index,
    global_shepard_spearman,
    paired_bootstrap_ci,
    spatial_clumping_panel,
)
from basemap.recipe.score import compute_truth, score_map, summarize


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def test_bk_and_frozen_t0_zero_drift():
    """B@k matches brute-force Q_NX(k); adding an unrelated far island causes 0.00 drift on wide_t0."""
    rng = np.random.default_rng(42)
    n0, n_isl, d = 12_000, 3_000, 32
    X0 = _unit(rng.standard_normal((n0, d)))
    # Build low-D map correlated with first 3 dims
    Y0 = (X0[:, :3] * 5.0 + 0.05 * rng.standard_normal((n0, 3))).astype(np.float32)

    q_pos = np.sort(rng.choice(n0, 32, replace=False)).astype(np.int64)
    truth0, _ = compute_truth(lambda a, b: X0[a:b], n0, q_pos, X0[q_pos], device='cpu', ntop=10_000)
    sc0 = score_map(Y0, q_pos, truth0, device='cpu', truth_n=n0)
    s0 = summarize(sc0)

    # Brute-force check of B@15, B@100, B@400, B@2000, B@10000
    for j in (0, 5, 17):
        sims = X0 @ X0[q_pos[j]]
        sims[q_pos[j]] = -9.0
        t_ord = np.argsort(-sims, kind='stable')
        d2 = ((Y0 - Y0[q_pos[j]]) ** 2).sum(1)
        d2[q_pos[j]] = np.inf
        m_ord = np.argsort(d2, kind='stable')
        for ki, k in enumerate(KS):
            bf = np.isin(m_ord[:k], t_ord[:k]).mean()
            assert abs(bf - sc0['b_at_k'][j, ki]) <= 2 / k
    assert np.allclose(sc0['b_at_k'][:, 0], sc0['b15'])
    assert 'B100' in s0 and 'B400' in s0 and 'B2000' in s0 and 'B10000' in s0
    assert s0['wide15'] == s0['wide_t0_15'] and s0['R01'] == s0['R01_t0']

    # Now append an orthogonal far island in both source space and map space
    X_big = np.zeros((n0 + n_isl, d + 4), np.float32)
    X_big[:n0, :d] = X0
    X_big[n0:, d:] = _unit(rng.standard_normal((n_isl, 4)))
    Y_big = np.concatenate([Y0, (rng.standard_normal((n_isl, 3)) + 500.0).astype(np.float32)], axis=0)

    truth1, _ = compute_truth(lambda a, b: X_big[a:b], len(X_big), q_pos, X_big[q_pos], device='cpu', ntop=10_000)
    sc1 = score_map(Y_big, q_pos, truth1, device='cpu', truth_n=n0)
    s1 = summarize(sc1)

    # With frozen truth_n=n0, wide_t0 and R01_t0 have 0.00 artificial window drift!
    # And for k <= 2000 (where all true neighbors have cos > 0), B@k also has 0.00 drift.
    for k in KS:
        assert s1[f'wide_t0_{k}'] == s0[f'wide_t0_{k}']
    for k in (15, 100, 400, 2000):
        assert s1[f'B{k}'] == s0[f'B{k}']
    assert s1['R01_t0'] == s0['R01_t0']


def test_inductive_oos_mode_no_self_aliasing():
    """Inductive OOS queries (q_pos=None) find exact match at rank 1 without dropping row 0..nq-1."""
    rng = np.random.default_rng(7)
    n, nq, d = 11_000, 16, 16
    X = _unit(rng.standard_normal((n, d)))
    Y = (X[:, :2] * 3.0).astype(np.float32)
    # Use tiny perturbations of rows 0..nq-1 as OOS queries; their nearest neighbor MUST be 0..nq-1
    Xq = _unit(X[:nq] + 1e-4 * rng.standard_normal((nq, d)))
    Yq = (Y[:nq] + 1e-4 * rng.standard_normal((nq, 2))).astype(np.float32)

    truth, _ = compute_truth(lambda a, b: X[a:b], n, None, Xq, device='cpu', ntop=100, exclude_self=False)
    assert np.array_equal(truth[:, 0], np.arange(nq, dtype=np.int32))
    sc = score_map(Y, None, truth, device='cpu', q_coords=Yq)
    assert np.array_equal(sc['top15'][:, 0], np.arange(nq, dtype=np.int32))


def test_coranking_matches_sklearn_trustworthiness():
    """coranking_metrics T(k) matches sklearn.manifold.trustworthiness to float precision."""
    rng = np.random.default_rng(123)
    n, d = 300, 12
    X = _unit(rng.standard_normal((n, d)))
    Y = (X[:, :2] + 0.1 * rng.standard_normal((n, 2))).astype(np.float32)
    cr = coranking_metrics(X, Y, X, Y, q_ref_idx=np.arange(n), ks=(15, 50), device='cpu', block_q=64)
    # sklearn uses Euclidean distance on unit vectors = chord distance, identical ordering to cosine!
    sk15 = sk_trustworthiness(X, Y, n_neighbors=15, metric='euclidean')
    sk50 = sk_trustworthiness(X, Y, n_neighbors=50, metric='euclidean')
    assert abs(cr['T15'] - sk15) < 5e-4, (cr['T15'], sk15)
    assert abs(cr['T50'] - sk50) < 5e-4, (cr['T50'], sk50)
    assert 0.0 <= cr['C15'] <= 1.0 and -0.1 <= cr['Rnx15'] <= 1.0


def test_excess_shepard_clumping_gap_and_bootstrap():
    """Smoke & property tests for excess15, shepard, clumping, gap_index (2D & 3D), and bootstrap."""
    rng = np.random.default_rng(99)
    n, d = 1000, 16
    X = _unit(rng.standard_normal((n, d)))
    Y2 = (X[:, :2] * 4.0).astype(np.float32)
    Y3 = (X[:, :3] * 4.0).astype(np.float32)

    # Exact identity neighbors -> zero excess
    S = X[:32] @ X.T
    S[np.arange(32), np.arange(32)] = -9.0
    t15 = np.argsort(-S, axis=1)[:, :15].astype(np.int32)
    ex_perf = false_neighbor_excess(X[:32], t15, t15, lambda idx: X[idx], k=15)
    assert ex_perf['excess15_mean'] == 0.0 and ex_perf['dist_ratio15'] == 1.0

    # Random neighbors -> strictly positive excess
    r15 = rng.integers(0, n, size=(32, 15), dtype=np.int32)
    ex_rand = false_neighbor_excess(X[:32], r15, t15, lambda idx: X[idx], k=15)
    assert ex_rand['excess15_mean'] > 0.05 and ex_rand['dist_ratio15'] > 1.05

    sh = global_shepard_spearman(X[:128], Y3[:128])
    assert sh['n_pairs'] == 128 * 127 // 2 and sh['spearman_global'] > 0.2

    # Gap Index in 2D and 3D: isometric copy of 2D/3D points has GI == 0
    X_plane = np.zeros((200, 3), np.float32)
    pts2 = rng.standard_normal((200, 2)).astype(np.float32) * 0.05
    X_plane[:, :2] = pts2; X_plane[:, 2] = 1.0; X_plane = _unit(X_plane)
    gi2 = gap_index(X_plane, X_plane[:, :2])
    assert 0.0 <= gi2['gap_index'] < 0.05
    gi3 = gap_index(X[:200], Y3[:200])
    assert 0.0 <= gi3['gap_index'] <= 1.0 and gi3['n_simplices'] > 0

    cl = spatial_clumping_panel(Y2, W_fine=Y2[:50], c0=rng.integers(0, 50, n), X_gap=X[:200], Y_gap=Y2[:200])
    assert 'depth8' in cl and 'depth13' in cl and 'radial_ratio_median' in cl and 'gap' in cl

    # Paired bootstrap
    a = np.full(100, 0.80, np.float32) + 0.01 * rng.standard_normal(100).astype(np.float32)
    b = np.full(100, 0.75, np.float32) + 0.01 * rng.standard_normal(100).astype(np.float32)
    boot = paired_bootstrap_ci(a, b, n_boot=500, seed=0)
    assert boot['mean_delta'] > 4.0 and boot['ci99'][0] > 0.0


def test_cli_score_inductive_and_diagnostics(tmp_path):
    """CLI score supports --truth-n, --full-bk, --diagnostics, and inductive --query-vectors/--query-coords."""
    rng = np.random.default_rng(11)
    n, d = 12_000, 16
    X = _unit(rng.standard_normal((n, d)))
    Y = (X[:, :2] * 3.0).astype(np.float32)
    mapdir = tmp_path / 'm'
    mapdir.mkdir()
    np.save(tmp_path / 'X.npy', X)
    np.save(mapdir / 'layer.f32.npy', Y)
    (mapdir / 'recipe.json').write_text(json.dumps({'map_dim': 2, 'dim': d, 'rows': n}))

    cli([
        'score', '--map', str(mapdir), '--vectors', str(tmp_path / 'X.npy'),
        '--queries', '32', '--device', 'cpu', '--truth-n', '10000', '--full-bk', '--diagnostics',
    ])
    out = json.loads((mapdir / 'scores.json').read_text())
    assert 'B10000' in out and 'wide_t0_15' in out and 'diagnostics' in out
    assert 'coranking' in out['diagnostics'] and 'clumping' in out['diagnostics']

    # Inductive OOS CLI
    Xq = _unit(X[:16] + 1e-4 * rng.standard_normal((16, d)))
    Yq = (Y[:16] + 1e-4 * rng.standard_normal((16, 2))).astype(np.float32)
    np.save(tmp_path / 'Xq.npy', Xq)
    np.save(tmp_path / 'Yq.npy', Yq)
    cli([
        'score', '--map', str(mapdir), '--vectors', str(tmp_path / 'X.npy'),
        '--query-vectors', str(tmp_path / 'Xq.npy'), '--query-coords', str(tmp_path / 'Yq.npy'),
        '--device', 'cpu', '--out-prefix', 'oos-',
    ])
    oos = json.loads((mapdir / 'oos-scores.json').read_text())
    oos_npz = np.load(mapdir / 'oos-scores.npz')
    assert oos['inductive'] is True and oos['n_queries'] == 16 and oos['wide15'] > out['wide15']
    assert np.array_equal(oos_npz['top15'][:, 0], np.arange(16, dtype=np.int32))
