"""CPU-only unit tests for Experiment P5-pre (`p5_pre_linear_ceiling.py`) and PRH-proof groundwork.

If `plato_settings` or `plato_metrics` are not yet present on disk (concurrent prep), installs
exact in-memory CPU reference stubs in `sys.modules` so P5-pre logic can be tested independently
without touching any files outside P5-pre ownership.
"""
from __future__ import annotations

import contextlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PLATO_DIR = Path(__file__).resolve().parents[1]
if str(PLATO_DIR) not in sys.path:
    sys.path.insert(0, str(PLATO_DIR))


def _ensure_shared_modules_for_test() -> None:
    """Provide strictly in-memory CPU stubs ONLY if Prep Core has not written them yet."""
    if "plato_settings" not in sys.modules:
        try:
            import plato_settings  # noqa: F401
        except ImportError:
            mod = types.ModuleType("plato_settings")
            mod.OUT_ROOT = Path("/data2/latent-basemap-research/plato-20261126")
            mod.load_frozen_settings = lambda: ({"version": "stub"}, "0" * 64)
            mod.write_json_result = lambda p, d, sha=None: Path(p).write_text(json.dumps(d, indent=2))
            mod.append_ledger = lambda *a, **kw: None

            @contextlib.contextmanager
            def _noop_lease(tag: str = "test"):
                yield None

            mod.gpu_lease = _noop_lease
            sys.modules["plato_settings"] = mod

    if "plato_metrics" not in sys.modules:
        try:
            import plato_metrics  # noqa: F401
        except ImportError:
            mod = types.ModuleType("plato_metrics")

            def _l2_norm(x: np.ndarray) -> np.ndarray:
                x = np.asarray(x, dtype=np.float32)
                return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

            def _fit_proc(X: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
                X = np.asarray(X, dtype=np.float64)
                Y = np.asarray(Y, dtype=np.float64)
                mx, my = X.mean(0), Y.mean(0)
                Xc, Yc = X - mx, Y - my
                u, _, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
                R = u @ vt
                scale = float(np.linalg.norm(Yc) / max(np.linalg.norm(Xc @ R), 1e-12))
                return {"R": R.astype(np.float32), "mx": mx.astype(np.float32), "my": my.astype(np.float32), "scale": scale}

            def _apply_proc(X: np.ndarray, m: dict[str, np.ndarray]) -> np.ndarray:
                X = np.asarray(X, dtype=np.float32)
                return _l2_norm(((X - m["mx"]) @ m["R"]) * m["scale"] + m["my"])

            def _fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float = 1.0) -> dict[str, np.ndarray]:
                X = np.asarray(X, dtype=np.float64)
                Y = np.asarray(Y, dtype=np.float64)
                mx, my = X.mean(0), Y.mean(0)
                Xc, Yc = X - mx, Y - my
                d = Xc.shape[1]
                W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ Yc)
                return {"W": W.astype(np.float32), "mx": mx.astype(np.float32), "my": my.astype(np.float32), "alpha": alpha}

            def _apply_ridge(X: np.ndarray, m: dict[str, np.ndarray]) -> np.ndarray:
                X = np.asarray(X, dtype=np.float32)
                return _l2_norm((X - m["mx"]) @ m["W"] + m["my"])

            def _exact_topk(Q: np.ndarray, R: np.ndarray, k: int, use_gpu: bool = False):
                S = np.asarray(Q, np.float32) @ np.asarray(R, np.float32).T
                idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
                rows = np.arange(len(Q))[:, None]
                order = np.argsort(-S[rows, idx], axis=1)
                idx = idx[rows, order]
                sims = S[rows, idx]
                return idx.astype(np.int64), sims.astype(np.float32)

            def _mknn_cal(nb_a: np.ndarray, nb_b: np.ndarray, n_perm: int = 50, seed: int = 42) -> dict[str, float]:
                k = nb_a.shape[1]
                raw = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(nb_a, nb_b)]))
                rng = np.random.default_rng(seed)
                nulls = []
                for _ in range(min(n_perm, 20)):
                    p = rng.permutation(len(nb_b))
                    nulls.append(float(np.mean([len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(nb_a, nb_b[p])])))
                null_m = float(np.mean(nulls))
                return {"raw": raw, "null_mean": null_m, "calibrated": (raw - null_m) / max(1.0 - null_m, 1e-9)}

            def _boot_ci(vals: np.ndarray, n_resamples: int = 200, seed: int = 42) -> dict[str, float]:
                arr = np.asarray(vals, dtype=np.float64)
                rng = np.random.default_rng(seed)
                idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
                means = arr[idx].mean(axis=1)
                lo, hi = np.quantile(means, [0.025, 0.975])
                return {"mean": float(arr.mean()), "ci_low": float(lo), "ci_high": float(hi)}

            mod.l2_normalize = _l2_norm
            mod.fit_procrustes = _fit_proc
            mod.apply_procrustes = _apply_proc
            mod.fit_ridge_rescaled = _fit_ridge
            mod.apply_ridge_rescaled = _apply_ridge
            mod.faiss_exact_topk = _exact_topk
            mod.mknn_calibrated = _mknn_cal
            mod.bootstrap_mean_ci = _boot_ci
            sys.modules["plato_metrics"] = mod


_ensure_shared_modules_for_test()
import p5_pre_linear_ceiling as p5  # noqa: E402


def test_disjoint_split_contract():
    split = p5.build_or_load_split(250_000, n_train=100_000, n_val=16_000, n_test=100_000, n_test_small=10_000)
    assert len(split["train_idx"]) == 100_000
    assert len(split["val_idx"]) == 16_000
    assert len(split["test_idx"]) == 100_000
    assert len(split["test_10k_idx"]) == 10_000
    assert np.array_equal(split["test_10k_idx"], split["test_idx"][:10_000])
    assert len(set(split["train_idx"]) & set(split["val_idx"])) == 0
    assert len(set(split["train_idx"]) & set(split["test_idx"])) == 0
    assert len(set(split["val_idx"]) & set(split["test_idx"])) == 0


def test_interleaved_vs_islanded_ambient_and_3d_metrics():
    rng = np.random.default_rng(7)
    n, d = 120, 16
    base = p5.l2_normalize(rng.standard_normal((n, d)).astype(np.float32))

    # Case A: strongly interleaved (captions = images + small isotropic noise).
    I_int = base
    T_int = p5.l2_normalize(base + 0.08 * rng.standard_normal((n, d)).astype(np.float32))
    res_int = p5.evaluate_ambient_space(I_int, T_int, max_queries_per_mod=n, n_boot=100, use_gpu=False, seed=42)
    assert res_int["opp_mod_share_k15"]["overall"]["mean"] > 0.35
    assert res_int["matched_caption_rank_joint"]["median"] == 0.0
    assert res_int["matched_caption_rank_i2t"]["recall_at_1"] > 0.95
    assert res_int["mknn_k10_cross_space"]["calibrated"] > 0.50
    assert abs(res_int["mknn_k10_cross_space"]["null_analytic"] - 10.0 / (n - 1)) < 1e-5
    assert res_int["mknn_k10_cross_space"]["perm_p_value"] <= 0.05
    assert res_int["mknn_prop_1pct_cross_space"]["calibrated"] > 0.50

    # Case B: cleanly islanded (orthogonal modality offset -> 0% opposite-modality neighbors).
    I_isl = p5.l2_normalize(np.hstack([base[:, :8], np.full((n, 8), 2.0, np.float32)]))
    T_isl = p5.l2_normalize(np.hstack([base[:, :8], np.full((n, 8), -2.0, np.float32)]))
    res_isl = p5.evaluate_ambient_space(I_isl, T_isl, max_queries_per_mod=n, n_boot=100, use_gpu=False, seed=42)
    assert res_isl["opp_mod_share_k15"]["overall"]["mean"] < 0.01
    assert res_isl["matched_caption_rank_joint"]["median"] >= n - 5

    # 3D map metrics: interleaved 3D coords vs islanded 3D coords.
    img_q = np.arange(n, dtype=np.int64)
    raw_nb, _ = p5._call_faiss_topk(I_int, I_int, k=16, use_gpu=False)
    true_top15 = p5._drop_self_from_topk(raw_nb, img_q, k=15)

    c_img = rng.standard_normal((n, 3)).astype(np.float32)
    c_int = np.vstack([c_img, c_img + 0.02 * rng.standard_normal((n, 3)).astype(np.float32)])
    c_isl = np.vstack([c_img, c_img + np.array([[20.0, 0.0, 0.0]], dtype=np.float32)])

    m_int = p5.evaluate_3d_joint_map_seed(c_int, n, true_top15, img_q, dino_only_b15_mean=0.5, n_boot=100, seed=42, workers=2)
    m_isl = p5.evaluate_3d_joint_map_seed(c_isl, n, true_top15, img_q, dino_only_b15_mean=0.5, n_boot=100, seed=42, workers=2)

    assert m_int["opp_mod_share_k15"]["overall"]["mean"] > 0.35
    assert m_int["modality_linear_sep_auc"]["mean_auc"] < 0.65
    assert m_int["matched_caption_rank_joint"]["median"] == 0.0

    assert m_isl["opp_mod_share_k15"]["overall"]["mean"] == 0.0
    assert m_isl["modality_linear_sep_auc"]["mean_auc"] > 0.99
    assert m_isl["matched_caption_rank_joint"]["median"] >= n - 2


def test_procrustes_and_ridge_recovery_and_gate_logic():
    rng = np.random.default_rng(11)
    n_tr, n_va, n_te, d_x, d_y = 400, 100, 100, 24, 16
    # Construct exact orthogonal map from d_x -> d_y subspace.
    Q_orth, _ = np.linalg.qr(rng.standard_normal((d_x, d_y)))
    Q_orth = Q_orth.astype(np.float32)
    X = p5.l2_normalize(rng.standard_normal((n_tr + n_va + n_te, d_x)).astype(np.float32))
    Y = p5.l2_normalize((X @ Q_orth).astype(np.float32))

    X_tr, X_va, X_te = X[:n_tr], X[n_tr : n_tr + n_va], X[n_tr + n_va :]
    Y_tr, Y_va, Y_te = Y[:n_tr], Y[n_tr : n_tr + n_va], Y[n_tr + n_va :]

    Y_proc = p5._call_fit_apply_procrustes(X_tr, Y_tr, X_te)
    Y_ridge, ridge_info = p5._call_fit_apply_ridge_tuned(X_tr, Y_tr, X_va, Y_va, X_te)
    assert float((Y_proc * Y_te).sum(1).mean()) > 0.95
    assert float((Y_ridge * Y_te).sum(1).mean()) > 0.98
    assert ridge_info["val_matched_cosine"] > 0.98

    # Gate logic (takeover rewrite): the only gate is the >5% map trigger on the four separate-encoder
    # linear arms; the shuffled control must fail it; dual encoders never trigger on their own.
    gw = {"summary": {"n_runs": 345}}
    arm_pass = {"dino + qwen3-ridge": {"opp_mod_share_k15": {"overall": {"mean": 0.15}}},
                "ctrl-shuffled-dino-qwen3-procrustes": {"opp_mod_share_k15": {"overall": {"mean": 0.0002}}}}
    arm_fail = {"dino + qwen3-ridge": {"opp_mod_share_k15": {"overall": {"mean": 0.03}}},
                "siglip2-centered": {"opp_mod_share_k15": {"overall": {"mean": 0.30}}},
                "ctrl-shuffled-dino-qwen3-procrustes": {"opp_mod_share_k15": {"overall": {"mean": 0.0002}}}}
    g1 = p5.evaluate_p5_pre_gate(arm_pass, gw)
    assert g1["maps_triggered"] is True and g1["best_linear_arm"] == "dino + qwen3-ridge"
    assert g1["control_fails_trigger"] is True
    g2 = p5.evaluate_p5_pre_gate(arm_fail, gw)
    assert g2["maps_triggered"] is False and g2["maps_triggered_arms"] == []


def test_conditional_3d_map_trigger_and_florence2_stripping():
    # #1: If no non-control arm exceeds 5.0% at k=15, N=100K ambient, skip all 36 joint 3D maps!
    low_arms = {
        "ctrl-shuffled-dino-qwen3-procrustes": {"opp_mod_share_k15": {"overall": {"mean": 0.0001}}, "meta": {"is_control": True}},
        "siglip2-centered": {"opp_mod_share_k15": {"overall": {"mean": 0.049}}},
        "dino + qwen3-ridge": {"opp_mod_share_k15": {"overall": {"mean": 0.012}}},
    }
    trig, reason = p5.select_3d_map_arms(low_arms)
    assert trig == []
    assert reason == "no_separate_encoder_linear_arm_above_5pct_ambient_100k"

    # If an arm clears >5.0%, run ONLY clearing arm(s) + siglip2-centered control.
    high_arms = {
        **low_arms,
        "dino + qwen3-ridge": {"opp_mod_share_k15": {"overall": {"mean": 0.085}}},
    }
    trig2, reason2 = p5.select_3d_map_arms(high_arms)
    assert trig2 == ["dino + qwen3-ridge", "siglip2-centered"]
    assert reason2 is None

    # #8: Florence-2 prefix stripping regex.
    s1, flag1 = p5.strip_florence2_prefix("The image shows a red fox in snow.")
    assert flag1 is True and s1 == "a red fox in snow."
    s2, flag2 = p5.strip_florence2_prefix("In this image we can see two boats.")
    assert flag2 is True and s2 == "two boats."
    s3, flag3 = p5.strip_florence2_prefix("A group of people walking on a beach.")
    assert flag3 is False and s3 == "A group of people walking on a beach."


def test_prh_proof_groundwork_and_monet_join_on_disk():
    gw_path = Path("/data2/latent-basemap-research/plato-20261126/p5_pre/prh_proof_groundwork.json")
    assert gw_path.exists(), f"Missing {gw_path}"
    gw = json.loads(gw_path.read_text(encoding="utf-8"))
    assert gw["checkpoint_audit"]["checkpoint_released"] is False
    assert gw["p5_pre_gate_inputs"]["condition_2_scaling_law_exceeds_cached_encoders"] is False
    assert gw["s6_theoretical_scope_notes"]["theorem_1_covers_dinov2"] is False
    assert gw["s6_theoretical_scope_notes"]["largest_eval_pool_pairs"] == 5000
    assert gw["runs_csv_curve"]["registry_summary"]["total_runs"] == 345
    assert len(gw["runs_csv_curve"]["alignment_vs_samples_curve"]) >= 10
    assert "v2" in gw["scaling_law"]["fits"]

    # Verify Florence-2 caption stripping & synthetic-z-image share on real MONET 250K parquet.
    caps, audit = p5.load_stripped_captions_and_audit()
    assert len(caps) == 250_000
    assert audit["florence2_stripped_pct"] > 90.0
    assert 5.0 < audit["source_synthetic_z_image_pct"] < 8.0

    # Verify real MONET 250K pair-ID join on disk (CPU-only, ~3s).
    pool_idx, _, stats = p5.join_monet_pairs_to_pool20m()
    assert len(pool_idx) == 250_000
    assert stats["matched"] == 250_000
    assert stats["duplicate_hits"] == 0
    assert stats["neomme_ids_json_exact_order_match"] is True

    # Verify frozen PCA-768 projection on first 32 matched rows.
    pca = np.load(p5.MONET_PCA768_PATH)
    pool_dino = np.load(p5.MONET_POOL20M_DIR / "dino1536.f16.npy", mmap_mode="r")
    y32 = p5.apply_frozen_dino_pca768(pool_dino[pool_idx[:32]], pca["mean"].astype(np.float32), pca["components"].astype(np.float32))
    assert y32.shape == (32, 768)
    norms = np.linalg.norm(y32, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_write_json_result_settings_contract(tmp_path):
    """Verify P5-pre's result serialization passes plato_settings.verify_result_settings."""
    from plato_settings import build_default_settings, verify_result_settings, write_json_result

    settings = build_default_settings()
    sha = "a" * 64
    out_p = tmp_path / "p5_pre_results.json"
    write_json_result(out_p, {"experiment": "P5-pre", "gate": {"verdict": "STOP"}}, settings, sha)
    loaded = json.loads(out_p.read_text(encoding="utf-8"))
    verify_result_settings(loaded, settings, sha, context="test_p5_pre")
