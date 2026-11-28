"""E0 self-tests (CPU). Run: .venv/bin/python -m pytest experiments/embedding_push_20261126/tests -q

The smoke fixture (10K rows, two correlated 'encoders') uses a CPU stand-in for the map (k-means fine
centroids, 3D positions by PCA of the centroids, a row placed at the similarity-weighted mean of its
three nearest centroids' positions) so the controls can be built exactly as the experiments build them
(shuffled membership; shuffled fusion; random text place; random arrival centroids) and scored by the
same pure rule functions the experiments use.
"""
from __future__ import annotations

import sys

import numpy as np
import pytest

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_core as K  # noqa: E402

RULE_U3 = {"min_ratio": 0.90, "min_room_kept_150": 0.75, "continuity_room_kept_150": 0.80, "max_median_move_radii": 1.0}
RULE_E1 = {"min_b100_ratio": 0.85, "min_six150_orig_pct": 70.0}
RULE_E4B = {"arrival_min_ratio": 0.90, "existing_max_loss_pts": 0.5, "same_dist_max_on_new": 0.05}


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_fusion_unit_norm_and_identity():
    rng = np.random.default_rng(0)
    xd, xs = unit(rng.normal(size=(500, 24))).astype(np.float32), unit(rng.normal(size=(500, 40))).astype(np.float32)
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        f = K.fuse(xd, xs, w)
        assert np.abs(np.linalg.norm(f, axis=1) - 1.0).max() < 1e-6
    f1, f0 = K.fuse(xd, xs, 1.0), K.fuse(xd, xs, 0.0)
    assert np.array_equal(f1[:, :24], xd) and not f1[:, 24:].any()
    assert np.array_equal(f0[:, 24:], xs) and not f0[:, :24].any()
    # cosine geometry (hence exact kNN truth and e-means assignments) identical to the single encoder
    assert np.allclose(f1 @ f1.T, xd @ xd.T, atol=1e-6) and np.allclose(f0 @ f0.T, xs @ xs.T, atol=1e-6)


def test_centroid_slice_scoring_equals_full_at_w0():
    rng = np.random.default_rng(1)
    xd, xs = unit(rng.normal(size=(300, 16))), unit(rng.normal(size=(300, 20)))
    Cf = unit(K.fuse(xd, xs, 0.0)[:64] + 0.0)  # centroids of a w = 0 map have zero DINO half
    t = unit(rng.normal(size=(50, 20))).astype(np.float32)
    sl = unit(Cf[:, 16:])
    full_q = np.concatenate([np.zeros((50, 16), np.float32), t], 1)
    a = np.argsort(-(t @ sl.T), 1)[:, :15]
    b = np.argsort(-(full_q @ Cf.T), 1)[:, :15]
    assert np.array_equal(a, b)


def test_center_unit():
    rng = np.random.default_rng(2)
    x = unit(rng.normal(size=(100, 8)) + 3.0).astype(np.float32)
    mu = x.mean(0)
    y = K.center_unit(x, mu)
    assert np.abs(np.linalg.norm(y, axis=1) - 1).max() < 1e-6
    assert np.linalg.norm(y.mean(0)) < np.linalg.norm(x.mean(0))


# ------------------------------------------------------------------ smoke fixture (CPU stand-in map)
def toy_map(X, k, seed):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=1, random_state=seed, max_iter=50).fit(X)
    Cf = unit(km.cluster_centers_)
    Z = Cf - Cf.mean(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    W = Z @ Vt[:3].T
    W = W / W.std()
    return Cf, W


def toy_place(X, Cf, W, I=None):
    s = X @ Cf.T
    if I is None:
        I = np.argsort(-s, 1)[:, :3]
    sw = np.take_along_axis(s, I, 1).clip(1e-3)
    return (sw[:, :, None] * W[I]).sum(1) / sw.sum(1, keepdims=True)


def knn3(q, r, k):
    d = ((q[:, None] - r[None]) ** 2).sum(-1)
    return np.argsort(d, 1)[:, :k]


def score(qpos, rpos, truth, k):
    ids = knn3(qpos, rpos, k)
    return float(np.mean([len(set(ids[i]) & set(truth[i, :k])) / k for i in range(len(ids))]))


def rooms_of(pos, centers):
    return np.argmin(((pos[:, None] - centers[None]) ** 2).sum(-1), 1)


@pytest.fixture(scope="module")
def fixture():
    rng = np.random.default_rng(15)
    n, d = 10000, 32
    Z = rng.normal(size=(n, 12))
    XA = unit(Z @ rng.normal(size=(12, d)) + 0.3 * rng.normal(size=(n, d)))
    XB = unit(Z @ rng.normal(size=(12, d)) + 0.3 * rng.normal(size=(n, d)))
    q = np.arange(9800, 10000); r = np.arange(9800)
    return XA, XB, q, r


def test_shuffled_controls_fail_rules(fixture):
    XA, XB, q, r = fixture
    k = 256
    CfA, WA = toy_map(XA[r], k, 0)
    posA = toy_place(XA[r], CfA, WA)
    CfB, WB = toy_map(XB[r], k, 1)
    tB = np.argsort(-(XB[q] @ XB[r].T), 1)
    nat15 = score(toy_place(XB[q], CfB, WB), toy_place(XB[r], CfB, WB), tB, 15)
    nat100 = score(toy_place(XB[q], CfB, WB), toy_place(XB[r], CfB, WB), tB, 100)
    memb = np.argmax(XA[r] @ CfA.T, 1)
    from sklearn.cluster import KMeans
    centers = KMeans(n_clusters=20, n_init=1, random_state=0).fit(WA).cluster_centers_
    radius = np.median(np.linalg.norm(posA - centers[rooms_of(posA, centers)], axis=1))

    def keep_fine(m):
        Cb = np.zeros((k, XB.shape[1]))
        np.add.at(Cb, m, XB[r])
        keep = np.flatnonzero(np.bincount(m, minlength=k) > 0)
        Cb = unit(Cb[keep]); Wk = WA[keep]
        pr, pq = toy_place(XB[r], Cb, Wk), toy_place(XB[q], Cb, Wk)
        r15, r100 = score(pq, pr, tB, 15) / nat15, score(pq, pr, tB, 100) / nat100
        kept = float((rooms_of(pr, centers) == rooms_of(posA, centers)).mean())
        mv = float(np.median(np.linalg.norm(pr - posA, axis=1)) / radius)
        return K.u3_line(r15, r100, kept, mv, RULE_U3)

    real = keep_fine(memb)
    ctrl = keep_fine(memb[np.random.default_rng(8128).permutation(len(memb))])
    assert not ctrl["meets"] and not ctrl["quality"], ctrl          # E2 / E4 control: shuffled membership fails
    assert real["ratio15"] > ctrl["ratio15"] and real["ratio100"] > ctrl["ratio100"]
    # native-aligned control (independent B map): fails stability on the toy fixture
    prB = toy_place(XB[r], CfB, WB)
    kept_nb = float((rooms_of(prB, centers) == rooms_of(posA, centers)).mean())
    assert kept_nb < RULE_U3["min_room_kept_150"]

    # E1 controls: shuffled fusion and random text place
    xs_sh = XB[r][np.random.default_rng(8128).permutation(len(r))]
    fused_sh = K.fuse(XA[r].astype(np.float32), xs_sh.astype(np.float32), 0.5)
    Cs, Ws = toy_map(fused_sh, k, 2)
    pr_s = toy_place(fused_sh, Cs, Ws)
    pq_s = toy_place(K.fuse(XA[q].astype(np.float32), XB[q].astype(np.float32), 0.5), Cs, Ws)
    tA = np.argsort(-(XA[q] @ XA[r].T), 1)
    natA = score(toy_place(XA[q], CfA, WA), posA, tA, 100)
    c1 = K.e1_clause(score(pq_s, pr_s, tA, 100) / natA, score(pq_s, pr_s, tB, 100) / nat100, 0.0, RULE_E1)
    assert not c1["meets"] and not c1["fidelity"]
    img_pos = toy_place(XA[q], CfA, WA)
    rnd = img_pos[np.random.default_rng(8129).permutation(len(q))]
    six = float(np.mean(rooms_of(rnd, centers) == rooms_of(img_pos, centers))) * 100
    assert not K.e1_clause(1.0, 1.0, six, RULE_E1)["text"]

    # E4b control: arrivals placed on random centroids fail the arrivals clause
    I_rand = np.random.default_rng(8130).integers(0, k, size=(len(q), 3))
    p_rand = toy_place(XB[q], CfB, WB, I=I_rand)
    nat_q = toy_place(XB[q], CfB, WB)
    rr15 = score(p_rand, prB, tB, 15) / max(score(nat_q, prB, tB, 15), 1e-9)
    rr100 = score(p_rand, prB, tB, 100) / max(score(nat_q, prB, tB, 100), 1e-9)
    assert not K.e4b_clause(rr15, rr100, 0.0, 0.0, 0.0, RULE_E4B)["arrivals"]


def test_rule_functions_can_pass():
    assert K.u3_line(0.95, 0.95, 0.85, 0.1, RULE_U3)["meets"]
    r = K.u3_line(0.95, 0.95, 0.77, 0.1, RULE_U3)
    assert r["meets"] and not r["meets_at_080"]
    assert K.e1_clause(0.9, 0.9, 71.0, RULE_E1)["meets"]
    assert K.e4b_clause(0.95, 0.95, -0.2, -0.1, 0.01, RULE_E4B)["meets"]
    assert not K.e4b_clause(0.95, 0.95, -0.6, -0.1, 0.01, RULE_E4B)["meets"]
