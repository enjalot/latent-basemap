"""Round-2 smoke tests on synthetic data (GPU). Run: python -m pytest tests/test_r2_core.py -q"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126.plato_metrics import apply_ridge_rescaled, l2_normalize  # noqa: E402


def _data(n=6000, ds=48, dt=32, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, 16))
    X = l2_normalize(Z @ rng.standard_normal((16, ds)) + 0.2 * rng.standard_normal((n, ds))).astype(np.float32)
    Y = l2_normalize(np.tanh(Z @ rng.standard_normal((16, dt))) + 0.2 * rng.standard_normal((n, dt))).astype(np.float32)
    return X, Y


def test_closed_forms_and_step0():
    X, Y = _data()
    st = T.self_test_closed_forms(X[:4000], Y[:4000], X[4000:], Y[4000:], [0.01, 0.1, 1.0], 1e-3)
    assert st["ridge_max_abs_diff"] < 1e-4
    M = T.moments(X[:4000], Y[:4000])
    r = T.ridge_from_moments(M, X[4000:], Y[4000:], [0.01, 0.1, 1.0])
    m = T.Translator(48, 32, 64, 2, r).cuda()
    d = np.abs(T.dock_np(m, X[4000:]) - apply_ridge_rescaled(X[4000:], r)).max()
    assert d < 1e-4


def test_train_loop_all_losses():
    X, Y = _data()
    M = T.moments(X[:4000], Y[:4000])
    r = T.ridge_from_moments(M, X[4000:], Y[4000:], [0.01, 0.1, 1.0])
    probe = T.ValProbe(Y[4000:], 15)
    cfg = {"width": 64, "n_blocks": 2, "lr": 2e-4, "weight_decay": 0.0, "batch_size": 256, "max_steps": 60,
           "max_epochs": {"x": 5}, "eval_every": 20, "patience_evals": 2, "nce_tau": 0.05, "cos_nce_weights": [1.0, 1.0]}
    cent = torch.from_numpy(l2_normalize(Y[:128])).cuda().to(torch.bfloat16)
    for loss in ("cos", "nce", "cos+nce", "centroid"):
        model, meta = T.train_translator(X[:4000], Y[:4000], X[4000:], probe, r, loss, 42, cfg, "x",
                                         cent=cent if loss == "centroid" else None, tau_c=0.05 if loss == "centroid" else None)
        assert meta["val_best"] >= meta["val0"]
        assert 0.0 <= meta["val0"] <= 1.0
