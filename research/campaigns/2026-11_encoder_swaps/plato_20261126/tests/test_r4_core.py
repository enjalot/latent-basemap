"""Round 4 checks: placement is similarity-equivariant (keep-rooms scales after placing), the
t3.place_all chain path equals round 1's chain_step, and the round-4 write guard refuses earlier rounds."""
import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/enjalot/code/latent-basemap")


def _data(seed=0, n_c=300, n_x=500, d=32):
    rng = np.random.default_rng(seed)
    D = rng.normal(size=(n_c, d)).astype(np.float32); D /= np.linalg.norm(D, axis=1, keepdims=True)
    W = rng.normal(size=(n_c, 3))
    x = rng.normal(size=(n_x, d)).astype(np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True)
    I = np.argsort(-(x @ D.T), 1)[:, :15].astype(np.int32)
    return D, W, x, I


def test_placement_similarity_equivariant():
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import t3
    D, W, x, I = _data()
    p1 = t3.place(I, x, W, D, cKDTree(np.unique(W, axis=0)))
    s, t = 3.7, np.array([5.0, -2.0, 1.0])
    W2 = W * s + t
    p2 = t3.place(I, x, W2, D, cKDTree(np.unique(W2, axis=0)))
    assert np.abs(p2 - (p1 * s + t)).max() < 1e-9


def test_chain_path_equals_chain_step():
    from experiments.local_surgery_20261123.surgery_core import chain_step, place_rows_ms10
    D, W, x, I = _data(1)
    a = chain_step(x, D, W, I, rfrac=0.45, K=15)
    b = place_rows_ms10(I, lambda s: x[np.asarray(s)], W, D, threads=2)
    assert np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max() < 1e-5


def test_r4_guard_refuses_earlier_rounds():
    from experiments.plato_20261126 import r4_common as R
    for p in ("/data2/latent-basemap-research/plato-20261126-r3/x.json", "/data2/latent-basemap-research/plato-20261126/x",
              "/data2/monet/x", "/tmp/x"):
        with pytest.raises(RuntimeError):
            R.assert_writable(p)
    R.assert_writable(R.R4_ROOT / "l1" / "x.json")


def test_vote_rank_matches_bruteforce():
    from experiments.plato_20261126.r4_q2 import vote_rank
    rng = np.random.default_rng(3)
    lab = rng.integers(0, 12, size=(400, 50)); w = rng.random((400, 50))
    got = vote_rank(lab, w, 5)
    for i in range(len(lab)):
        tot = {}
        for l, x in zip(lab[i], w[i]):
            tot[l] = tot.get(l, 0.0) + x
        exp = sorted(tot, key=lambda r: -tot[r])[:5]
        assert list(got[i][:len(exp)]) == exp
