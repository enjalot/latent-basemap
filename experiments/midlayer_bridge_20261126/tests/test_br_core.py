"""B0.3 unit tests (CPU): Procrustes recovery, Doshi fit-split-only, rank-256 projection, and the
controls failing rules B1, B2, B3a, B3b on a 2K smoke fixture. Run:
  .venv/bin/python -m pytest -q experiments/midlayer_bridge_20261126/tests/test_br_core.py
"""
from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_core as K  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_rules as R  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
CPU = torch.device("cpu")
TH_B1 = {"min_gain_vs_final_pts": 5.0, "max_rank256_loss_pts": 2.0, "guard_ratio_min": 0.70}
TH_B2 = {"min_gain_pts": 10.0, "guard_ratio_min": 0.75}


def t(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=CPU)


def rand_orth(d, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q * np.sign(np.diag(r))[None, :]


# ------------------------------------------------------------------ 1. Procrustes recovery
def test_procrustes_recovers_rotation_d1024():
    d, n = 1024, 3000
    X = np.random.default_rng(0).normal(size=(n, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = rand_orth(d, 1)
    Y = X @ Q
    m = K.fit_procrustes(torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(Y, dtype=torch.float64))
    err = float((m["W"] - torch.as_tensor(Q)).abs().max())
    assert err < 1e-4, err
    D = K.apply_map(t(X), m)
    sc = K.dock_scores(D, K.l2n(t(Y)), [15])
    assert sc[15].mean() == 1.0


# ------------------------------------------------------------------ 2. Doshi residual: fit split only
def test_doshi_fit_split_only_and_unchanged_on_test():
    rng = np.random.default_rng(3)
    n, d = 1500, 64
    Hp = rng.normal(size=(n, d))
    W = rng.normal(size=(d, d)) * 0.3
    H = Hp @ W + rng.normal(size=(n, d)) * 0.5
    fit, val, test = np.arange(0, 900), np.arange(900, 1200), np.arange(1200, 1500)
    g = K.FitGuard(fit)
    g.check_disjoint(val, "val")
    g.check_disjoint(test, "test")
    with pytest.raises(AssertionError):
        g.check_disjoint(np.array([5, 1300]), "test")
    alphas = [0.01, 1.0, 100.0]
    m = K.fit_doshi(t(Hp[fit]), t(H[fit]), t(Hp[val]), t(H[val]), alphas)
    # perturbing test rows must not change the fitted map (it never saw them)
    H2 = H.copy()
    H2[test] += 100.0
    m2 = K.fit_doshi(t(Hp[fit]), t(H2[fit]), t(Hp[val]), t(H2[val]), alphas)
    assert torch.allclose(m["W"], m2["W"]) and m["alpha"] == m2["alpha"]
    # applied unchanged: test residual equals the closed form with the fit-split W and means
    r = K.apply_doshi(t(Hp[test]), t(H[test]), m).numpy()
    manual = H[test] - ((Hp[test] - m["mx"].numpy()) @ m["W"].numpy() + m["my"].numpy())
    assert np.allclose(r, manual, atol=1e-4)
    # and the residual removes most of the predictable part
    assert np.linalg.norm(r) < 0.8 * np.linalg.norm(H[test] - H[fit].mean(0))


def test_center_uses_fit_mean_only():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(100, 8)) + 3.0
    mu = K.fit_center(t(X[:60]))
    assert np.allclose(mu.numpy(), X[:60].mean(0), atol=1e-5)
    assert not np.allclose(mu.numpy(), X.mean(0), atol=1e-3)


# ------------------------------------------------------------------ 3. rank-256 projection
def test_rank256_exact_rank_and_matches_full_on_rank256_signal():
    rng = np.random.default_rng(5)
    n, r, dx, dy = 3000, 256, 512, 384
    Z = rng.normal(size=(n, r))
    A = np.linalg.qr(rng.normal(size=(dx, r)))[0].T  # (r, dx) orthonormal rows
    B = np.linalg.qr(rng.normal(size=(dy, r)))[0].T
    X, Y = Z @ A, Z @ B
    mr = K.fit_rank_procrustes(torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(Y, dtype=torch.float64), 256)
    assert int(torch.linalg.matrix_rank(mr["W"])) <= 256
    mf = K.fit_procrustes(torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(Y, dtype=torch.float64))
    Dr, Df = K.apply_map(t(X), mr), K.apply_map(t(X), mf)
    assert torch.allclose(Dr, Df, atol=1e-4)
    # matches SVD truncation: the effective map lies in the target's top-256 right-singular subspace
    Yc = Y - Y.mean(0)
    V = np.linalg.svd(Yc, full_matrices=False)[2][:256].T
    W = mr["W"].numpy()
    assert np.allclose(W @ V @ V.T, W, atol=1e-6)
    # on a higher-rank target the rank-256 map has rank exactly 256
    Y2 = Y + rng.normal(size=Y.shape) * 0.3
    mr2 = K.fit_rank_procrustes(torch.as_tensor(X, dtype=torch.float64), torch.as_tensor(Y2, dtype=torch.float64), 256)
    assert int(torch.linalg.matrix_rank(mr2["W"])) == 256


# ------------------------------------------------------------------ 4. smoke fixture: controls fail the rules
def fixture(n_docs=1000, d=48, seed=7):
    rng = np.random.default_rng(seed)
    topics = rng.normal(size=(n_docs, d))
    doc = np.repeat(np.arange(n_docs), 2)
    S = topics[doc] + 0.35 * rng.normal(size=(2 * n_docs, d))  # 2K chunks, two per document
    PA, PB, PJ = (rng.normal(size=(d, 96)) for _ in range(3))
    A = S @ PA + 0.2 * rng.normal(size=(2 * n_docs, 96))
    B = S @ PB + 0.2 * rng.normal(size=(2 * n_docs, 96))
    Bfinal = S @ PB + 12.0 * rng.normal(size=(2 * n_docs, 96))  # a weaker "final layer"
    J = S @ PJ
    perm = rng.permutation(n_docs)
    fit_docs, val_docs, test_docs = perm[:600], perm[600:800], perm[800:]
    rows = lambda ds: np.sort(np.concatenate([2 * ds, 2 * ds + 1]))  # noqa: E731
    sib = {i: [i ^ 1] for i in range(2 * n_docs)}
    lens = rng.integers(20, 400, size=(2 * n_docs, 3)).astype(float)
    return {"A": A, "B": B, "Bfinal": Bfinal, "J": J, "fit": rows(fit_docs), "val": rows(val_docs), "test": rows(test_docs), "sib": sib, "lens": lens}


def prep(X, F):
    mu = K.fit_center(t(X[F["fit"]]))
    return {s: K.center_l2(t(X[F[s]]), mu) for s in ("fit", "val", "test")}


def guard_value(U_test, F, k=15):
    test = F["test"]
    pos = {int(r): j for j, r in enumerate(test.tolist())}
    g = np.array([pos[r] for r in test.tolist()])
    sibs = [[pos[s] for s in F["sib"][r] if s in pos] for r in test.tolist()]
    return float(K.same_doc_recall(U_test, g, sibs, k).mean())


def dock_both(Xa, Xb, shuffle=False, seed=0):
    """Procrustes both directions + rank-r; returns {"dirs": {...}} of per-query A@400 (k=100 here)."""
    out = {}
    for name, (S, Tg) in {"ab": (Xa, Xb), "ba": (Xb, Xa)}.items():
        m = K.fit_procrustes(S["fit"], Tg["fit"])
        mr = K.fit_rank_procrustes(S["fit"], Tg["fit"], 32)
        St = S["test"]
        if shuffle:
            St = St[torch.as_tensor(np.random.default_rng(seed).permutation(St.shape[0]))]
        a = K.dock_scores(K.apply_map(St, m), Tg["test"], [100])[100]
        ar = K.dock_scores(K.apply_map(St, mr), Tg["test"], [100])[100]
        out[name] = {"A400": a, "A400_r256": ar}
    return {"dirs": out}


@pytest.fixture(scope="module")
def smoke():
    F = fixture()
    U = {k: prep(F[k], F) for k in ("A", "B", "Bfinal", "J")}
    gJ = guard_value(U["J"]["test"], F)
    noise = np.random.default_rng(11)
    LA = K.length_features(F["lens"][:, 0], F["lens"][:, 1], F["lens"][:, 2], F["fit"], 0.01, 11)
    LB = K.length_features(F["lens"][:, 0], F["lens"][:, 1], F["lens"][:, 2], F["fit"], 0.01, 12)
    U["LA"], U["LB"] = prep(LA, F), prep(LB, F)
    return F, U, gJ


def test_b1_positive_candidate_can_pass_and_controls_fail(smoke):
    F, U, gJ = smoke
    final = dock_both(U["A"], U["Bfinal"])
    base = [final["dirs"]["ab"]["A400"], final["dirs"]["ba"]["A400"]]
    gr = lambda *ms: {m: guard_value(U[m]["test"], F) / gJ for m in ms}  # noqa: E731
    cand = {**dock_both(U["A"], U["B"]), "guard_ratio": gr("A", "B")}
    good = R.b1_layer_clauses(cand, final, base, TH_B1, 200, 0)
    assert good["alignment"]["ok"] and good["guard"]["ok"], good  # the rule CAN pass
    # shuffled pairing fails the alignment clause
    shuf = {**dock_both(U["A"], U["B"], shuffle=True), "guard_ratio": gr("A", "B")}
    rs = R.b1_layer_clauses(shuf, final, base, TH_B1, 200, 0)
    assert not rs["alignment"]["ok"] and not rs["ok"]
    # length-only pair aligns with itself but fails the semantic guard
    ln = {**dock_both(U["LA"], U["LB"]), "guard_ratio": gr("LA", "LB")}
    rl = R.b1_layer_clauses(ln, final, base, TH_B1, 200, 0)
    assert not rl["guard"]["ok"] and not rl["ok"]
    # the baseline (final layer) as candidate cannot beat itself: fails
    fb = {**final, "guard_ratio": gr("A", "Bfinal")}
    assert not R.b1_layer_clauses(fb, final, base, TH_B1, 200, 0)["ok"]
    # pair/rule aggregation: worst seed decides
    pair = R.b1_pair({"good": {"42": good, "43": rs}})
    assert not pair["ok"]
    assert R.b1_rule({"p1": {"ok": True}, "p2": {"ok": False}, "p3": {"ok": False}}, 2)["met"] is False


def mknn_cal(Ua, Ub, k=20):
    return K.mknn(Ua, Ub, k)["calibrated"]


def test_b2_controls_fail(smoke):
    F, U, _ = smoke
    final = dock_both(U["A"], U["Bfinal"])
    ref_val = mknn_cal(U["Bfinal"]["test"], U["J"]["test"])
    shuf = dock_both(U["A"], U["B"], shuffle=True)
    r = R.b2_seed(shuf, final, {"ref": (mknn_cal(U["B"]["test"], U["J"]["test"]), ref_val)}, TH_B2, 200, 0)
    assert not r["alignment"]["ok"] and not r["ok"]
    ln = dock_both(U["LA"], U["LB"])
    rl = R.b2_seed(ln, final, {"ref": (mknn_cal(U["LB"]["test"], U["J"]["test"]), ref_val)}, TH_B2, 200, 0)
    assert not rl["guard"]["ok"] and not rl["ok"]
    # the final pair as candidate fails (zero gain)
    assert not R.b2_seed(final, final, {"ref": (ref_val, ref_val)}, TH_B2, 200, 0)["ok"]


def test_b3_controls_fail(smoke):
    F, U, _ = smoke
    I = U["A"]
    Tt = U["B"]
    base = K.ambient_and_recall(I["test"], K.apply_map(Tt["test"], K.fit_ridge(Tt["fit"], I["fit"], Tt["val"], I["val"], [1.0, 10.0])))
    bs = {"opp": base["opp"], "r10": K.symmetric_recall(base, 10)}
    # shuffled pairs: per-modality centring mixes, but true-pair recall is at chance
    perm = torch.as_tensor(np.random.default_rng(1).permutation(I["test"].shape[0]))
    sh = K.ambient_and_recall(I["test"], K.apply_map(Tt["test"][perm], K.fit_procrustes(Tt["fit"], I["fit"])))
    ss = {"opp": sh["opp"], "r10": K.symmetric_recall(sh, 10)}
    assert ss["r10"].mean() < 0.05
    for ratio in (2.0, 1.0):  # B3a and B3b
        assert not R.b3_seed(ss, bs, 5.0, ratio, 200, 0)["ok"]
    # length-only text side
    ln = K.ambient_and_recall(I["test"][:, :16] * 0 + U["LA"]["test"], U["LA"]["test"])  # degenerate: same vectors
    lz = K.ambient_and_recall(I["test"], K.apply_map(U["LB"]["test"], K.fit_ridge(U["LB"]["fit"], I["fit"], U["LB"]["val"], I["val"], [1.0])))
    ls = {"opp": lz["opp"], "r10": K.symmetric_recall(lz, 10)}
    for ratio in (2.0, 1.0):
        assert not R.b3_seed(ls, bs, 5.0, ratio, 200, 0)["ok"]
    assert ln["opp"].shape[0] == 2 * I["test"].shape[0]
    # the baseline against itself fails (zero gain)
    assert not R.b3_seed(bs, bs, 5.0, 1.0, 200, 0)["ok"]


def test_ambient_metrics_on_identical_spaces():
    rng = np.random.default_rng(9)
    X = K.l2n(t(rng.normal(size=(500, 32))))
    r = K.ambient_and_recall(X, X)
    assert K.symmetric_recall(r, 1).mean() == 1.0
    assert r["opp"].mean() > 0.0


def test_mknn_analytic_null_on_independent_spaces():
    rng = np.random.default_rng(10)
    a, b = K.l2n(t(rng.normal(size=(2000, 32)))), K.l2n(t(rng.normal(size=(2000, 32))))
    m = K.mknn(a, b, 20)
    assert abs(m["calibrated"]) < 0.01
    m2 = K.mknn(a, a, 20)
    assert m2["calibrated"] > 0.99


def test_cached_fits_equal_direct_fits():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(800, 40))
    Y = X @ rng.normal(size=(40, 30)) + 0.5 * rng.normal(size=(800, 30))
    Xv, Yv = rng.normal(size=(100, 40)), rng.normal(size=(100, 30))
    X64, Y64 = torch.as_tensor(X), torch.as_tensor(Y)
    A, B = K.Fitted(X64), K.Fitted(Y64)
    pairs = [(K.fit_procrustes(X64, Y64), K.c_procrustes(A, B)),
             (K.fit_rank_procrustes(X64, Y64, 16), K.c_rank_procrustes(A, B, 16)),
             (K.fit_single_pca(Y64, 16), K.c_single_pca(B, 16)),
             (K.fit_ridge(X64, Y64, t(Xv), t(Yv), [0.1, 10.0]), K.c_ridge(A, B, t(Xv), t(Yv), [0.1, 10.0])),
             (K.fit_whitened(X64, Y64), K.c_whitened(A, B))]
    for d, c in pairs:
        assert torch.allclose(d["W"], c["W"], atol=1e-6), d["kind"]
        assert torch.allclose(d["mx"], c["mx"]) and torch.allclose(d["my"], c["my"])
