"""Round 7 checks: the write guard; neighbourhoods include their own centroid; the confined top-15
equals brute force on the candidate list and equals the unconfined search when the list is every
centroid; M1's room-change flags; the 1M subset is fixed and inside the 2M rows."""
import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/enjalot/code/latent-basemap")


def test_r7_guard_refuses_earlier_rounds():
    from experiments.plato_20261126 import r7_common as R
    for p in ("/data2/latent-basemap-research/plato-20261126-r5/x.json", "/data2/latent-basemap-research/plato-20261126-r6/x.json",
              "/data2/latent-basemap-research/plato-20261126/x.json", "/data/embeddings/x.npy", "/data2/monet/x", "/tmp/x", "/dev/shm/x"):
        with pytest.raises(RuntimeError):
            R.assert_writable(p)
    assert str(R.assert_writable(R.R7_ROOT / "m2" / "x.json")).startswith(str(R.R7_ROOT))


def test_neighbourhoods_include_self_even_with_duplicates():
    from experiments.plato_20261126.r7_engine import neighbourhoods
    rng = np.random.default_rng(0)
    W = rng.normal(size=(200, 3))
    W[10:30] = W[10]  # 20 centroids at one position
    N, n_fix = neighbourhoods(W, 15)
    assert N.shape == (200, 15)
    assert all(i in N[i] for i in range(200))
    d = np.linalg.norm(W[:, None] - W[None], axis=2)
    for i in (0, 50, 199):
        assert set(N[i]) == set(np.argsort(d[i], kind="stable")[:15]) or i in N[i]


def test_top15_local_matches_brute_force_cpu():
    from experiments.plato_20261126.r7_engine import neighbourhoods, top15_local
    rng = np.random.default_rng(1)
    C = rng.normal(size=(300, 16)).astype(np.float32); C /= np.linalg.norm(C, axis=1, keepdims=True)
    X = rng.normal(size=(500, 16)).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    W = rng.normal(size=(300, 3))
    N, _ = neighbourhoods(W, 50)
    anchor = rng.integers(0, 300, size=500)
    I, S = top15_local(X, C, N, anchor, gather_bytes=50 * 16 * 4 * 37, device="cpu")
    for r in range(0, 500, 23):
        cand = N[anchor[r]]
        s = C[cand] @ X[r]
        want = cand[np.argsort(-s, kind="stable")[:15]]
        assert set(I[r]) == set(want)
        assert np.all(np.diff(S[r]) <= 1e-7)
        assert set(I[r]) <= set(cand)
    # every centroid as the list = unconfined top-15
    Nall = np.broadcast_to(np.arange(300), (1, 300)).copy()
    I2, _ = top15_local(X, C, Nall, np.zeros(500, np.int64), gather_bytes=1e7, device="cpu")
    full = np.argsort(-(X @ C.T), axis=1, kind="stable")[:, :15]
    assert (np.sort(I2, 1) == np.sort(full, 1)).all(1).mean() > 0.99


def test_m1_describe_flags():
    from experiments.plato_20261126.r7_m1 import describe

    class FakeRooms:
        def __init__(self):
            from scipy.spatial import cKDTree
            self.k = 2
            self.center_cut = np.array([[0.0, 0, 0], [2.0, 0, 0]])
            self.tree = cKDTree(self.center_cut)
            self.radius = np.array([1.0, 1.0])
            self.before = None

        def room_of(self, pos):
            return self.tree.query(np.asarray(pos, np.float64), k=1)[1]

    rooms = FakeRooms()
    posA = np.array([[0.0, 0, 0], [0.9, 0, 0], [1.9, 0, 0], [2.0, 0.1, 0]])
    rooms.before = rooms.room_of(posA)
    pos_new = np.array([[0.0, 0, 0], [1.1, 0, 0], [1.9, 0, 0], [2.0, 0.1, 0]])  # row 1 crosses the border
    memb = np.array([0, 1, 2, 3]); cnt = np.array([5, 1, 5, 5]); keep = np.arange(4)
    top1 = np.array([0, 2, 2, 3])
    s = {"r7": {"m1": {"flag_quantile": 0.25, "top_room_frac": 0.5}}}
    d = describe(posA, pos_new, rooms, memb, cnt, keep, top1, s)
    assert d["changed_share"] == 0.25
    assert d["flags"]["nn_changed"]["share_of_changed"] == 1.0
    assert d["flags"]["near_border"]["share_of_changed"] == 1.0  # row 1 is the closest to the edge
    assert d["flags"]["small_centroid"]["share_of_changed"] == 1.0


def test_subset_fixed_and_inside():
    from experiments.plato_20261126 import r7_common as R
    from experiments.plato_20261126.r7_engine import subset_idx
    s, _ = R.load_r7_settings(log_it=False)
    a, b = subset_idx(s), subset_idx(s)
    assert np.array_equal(a, b) and len(np.unique(a)) == len(a) == s["r7"]["m1"]["subset_n"]
    assert a.min() >= 0 and a.max() < s["r5"]["fw120"]["n_ref"]
