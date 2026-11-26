"""CPU-only unit tests for Plato Campaign core infrastructure, metrics, self-tests,
tables verification, and P0/P1 dry-run pipelines (`tests/test_plato_core.py`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import p0_audit, p0_selftest, p1_docking, plato_metrics, plato_settings, plato_tables


# ------------------------------------------------------------------ plato_settings tests
def test_settings_freeze_verify_and_tamper(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s_path = tmp_path / "frozen-settings.json"
    d1 = plato_settings.build_default_settings()
    d2 = plato_settings.build_default_settings()
    assert d1 == d2

    doc, sha = plato_settings.write_frozen_settings(d1, path=s_path)
    assert s_path.exists()
    assert (tmp_path / "frozen-settings.json.sha256").exists()

    loaded, sha2 = plato_settings.load_frozen_settings(path=s_path)
    assert loaded == doc
    assert sha2 == sha

    # Changing a nested key prints diff and updates SHA
    d_mod = plato_settings.build_default_settings()
    d_mod["p1"]["primary_anchor_n"] = 10000
    _, sha_mod = plato_settings.write_frozen_settings(d_mod, path=s_path)
    out = capsys.readouterr().out
    assert "p1.primary_anchor_n" in out
    assert sha_mod != sha

    # Tampering the JSON file without updating sidecar MUST raise SettingsMismatchError
    s_path.write_text(s_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(plato_settings.SettingsMismatchError):
        plato_settings.load_frozen_settings(path=s_path)


def test_write_json_result_and_ledger(tmp_path: Path) -> None:
    s_path = tmp_path / "frozen-settings.json"
    settings, sha = plato_settings.write_frozen_settings(path=s_path)

    res_path = tmp_path / "sub" / "res.json"
    plato_settings.write_json_result(
        res_path,
        {"val": np.float32(0.5), "arr": np.array([1, 2], dtype=np.int64)},
        settings,
        sha,
    )
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    assert doc["settings_sha256"] == sha
    assert doc["settings_used"] == settings
    assert "timestamp_utc" in doc
    plato_settings.verify_result_settings(doc, settings, sha, context="ok")

    # Tampered settings_used must fail verification
    doc_bad = dict(doc)
    doc_bad["settings_used"] = {**settings, "seed": 999}
    with pytest.raises(plato_settings.SettingsMismatchError):
        plato_settings.verify_result_settings(doc_bad, settings, sha, context="bad")

    ledger = tmp_path / "ledger.jsonl"
    plato_settings.append_ledger("test_step", 0.1, 0.2, 4.5, 0.05, notes="unit", ledger_path=ledger)
    rows = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(rows) == 1
    assert rows[0]["step"] == "test_step"
    assert rows[0]["peak_vram_gb"] == 4.5


def test_gpu_lease_cpu_mocked_lifecycle_and_conflict(tmp_path: Path) -> None:
    coord = tmp_path / "gpu-plato-20261126.json"
    # Clean acquire and release (skip_gpu_check=True so ZERO GPU calls)
    with plato_settings.gpu_lease(
        "test-job", "unit test lease", vram_gb=24, coord_path=coord, skip_gpu_check=True
    ) as info:
        assert info["job_id"] == "test-job"
        active = json.loads(coord.read_text(encoding="utf-8"))
        assert len(active["current"]) == 1
        assert active["current"][0]["job_id"] == "test-job"
    released = json.loads(coord.read_text(encoding="utf-8"))
    assert released["current"] == []

    # Active non-stale peer saturating lease must block and time out
    peer = tmp_path / "gpu-other.json"
    peer.write_text(
        json.dumps({
            "agent": "other",
            "updated": "2099-01-01T00:00:00Z",
            "current": [{"job_id": "busy", "gpu_profile": "saturating", "vram_gb": 24, "pid": 1}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="GPU lease timeout"):
        with plato_settings.gpu_lease(
            "blocked-job", "should block", vram_gb=24, coord_path=coord, timeout_s=0.1, poll_s=0.02, skip_gpu_check=True
        ):
            pass


# ------------------------------------------------------------------ plato_metrics tests
def test_l2_normalize_and_operators() -> None:
    X0 = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=np.float32)
    Xn = plato_metrics.l2_normalize(X0)
    assert np.allclose(Xn[0], 0.0)
    assert np.allclose(Xn[1], [0.6, 0.8, 0.0], atol=1e-6)

    rng = np.random.default_rng(7)
    X = rng.standard_normal((256, 48)).astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((48, 48)))
    Y = ((X - X.mean(0)) @ Q.astype(np.float32)) * 1.5 + 0.25

    m_proc = plato_metrics.fit_procrustes(X, Y)
    assert m_proc["regime"] == "equal"
    assert np.allclose(plato_metrics.apply_procrustes(X, m_proc, renorm=False), Y, atol=1e-4)

    m_pca = plato_metrics.fit_pca_procrustes(X, Y, rank=24)
    Yp = plato_metrics.apply_pca_procrustes(X, m_pca, renorm=True)
    assert Yp.shape == Y.shape
    assert np.allclose(np.linalg.norm(Yp, axis=1), 1.0, atol=1e-5)

    m_tr = plato_metrics.fit_single_pca_trunc(X, rank=48)
    assert np.allclose(plato_metrics.apply_single_pca_trunc(X, m_tr, renorm=False), X, atol=1e-4)

    m_ridge = plato_metrics.fit_ridge_rescaled(X[:192], Y[:192], X[192:], Y[192:])
    Yr = plato_metrics.apply_ridge_rescaled(X[192:], m_ridge, renorm=True)
    assert float(np.mean(np.sum(Yr * plato_metrics.l2_normalize(Y[192:]), axis=1))) > 0.999

    m_white = plato_metrics.fit_whitened_procrustes(X[:192], Y[:192], eps=1e-4)
    Yw = plato_metrics.apply_whitened_procrustes(X[192:], m_white, renorm=True)
    assert float(np.mean(np.sum(Yw * plato_metrics.l2_normalize(Y[192:]), axis=1))) > 0.99


def test_faiss_exact_topk_cpu_exactness() -> None:
    rng = np.random.default_rng(13)
    Q = plato_metrics.l2_normalize(rng.standard_normal((32, 40)).astype(np.float32))
    R = plato_metrics.l2_normalize(rng.standard_normal((300, 40)).astype(np.float32))
    scores, ids = plato_metrics.faiss_exact_topk(Q, R, k=15, use_gpu=False, batch_size=10)
    assert scores.shape == (32, 15) and ids.shape == (32, 15)

    sim_ref = Q @ R.T
    ref_ids = np.argsort(-sim_ref, axis=1)[:, :15]
    assert np.array_equal(ids, ref_ids)
    assert np.allclose(scores, np.take_along_axis(sim_ref, ref_ids, axis=1), atol=1e-5)


def test_mknn_cka_h0_laplacian_bootstrap() -> None:
    rng = np.random.default_rng(99)
    nn_a = np.tile(np.arange(20, dtype=np.int32), (64, 1))
    nn_b = nn_a.copy()
    assert np.allclose(plato_metrics.mknn_per_query(nn_a, nn_b, k=10), 1.0)

    # Shifted unique neighborhoods so permutation null is low while match is 1.0
    base = np.arange(64 * 10, dtype=np.int32).reshape(64, 10)
    cal_m = plato_metrics.mknn_calibrated(base, base, k=10, n_perm=50, seed=42)
    assert cal_m["raw"] == pytest.approx(1.0)
    assert cal_m["calibrated"] > 0.99
    assert cal_m["significant"]

    # CKA identical vs independent
    X = rng.standard_normal((80, 32))
    Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
    cka_same = plato_metrics.cka_linear_calibrated(X, X @ Q, n_perm=50, seed=42)
    assert cka_same["raw"] == pytest.approx(1.0, abs=1e-6)
    assert cka_same["significant"]

    # Bootstrap & paired bootstrap
    a = np.linspace(0.5, 0.7, 200)
    b = a - 0.1
    bci = plato_metrics.bootstrap_mean_ci(a, n_boot=300, seed=42)
    assert bci["ci_low"] < bci["mean"] < bci["ci_high"]
    pci = plato_metrics.paired_bootstrap_diff_ci(a, b, n_boot=300, seed=42)
    assert pci["diff_mean"] == pytest.approx(0.1, abs=1e-9)
    assert pci["ci_excludes_zero"]


# ------------------------------------------------------------------ p0_selftest
def test_p0_selftest_full_suite() -> None:
    summary = p0_selftest.run_all_selftests(fast=False, seed=42)
    assert summary["all_passed"], json.dumps(summary, indent=2)


# ------------------------------------------------------------------ plato_tables strict verification
def test_plato_tables_partial_and_hard_stop(tmp_path: Path) -> None:
    settings, sha = plato_settings.write_frozen_settings(path=tmp_path / "frozen-settings.json")

    # Partial rendering before any results exist should not crash
    md_empty = plato_tables.gen_report(tmp_path)
    assert "P0 pending" in md_empty
    assert "P1 pending" in md_empty

    # Write minimal valid P0 JSON
    st = p0_selftest.run_all_selftests(fast=True, seed=42)
    p0_payload = {
        "all_gates_passed": True,
        "selftest": st,
        "fineweb_alignment": {
            "passed": True,
            "shard0_head_cka": {"raw": 0.78, "calibrated": 0.77, "p_value": 0.001},
            "shard0_tail_cka": {"raw": 0.79, "calibrated": 0.78, "p_value": 0.001},
            "reembed_128_check": {"qwen3_cos_min": 0.9999, "jina_cos_min": 0.9998, "threshold": 0.999, "passed": True},
        },
        "qwen3_truncation": {
            "sample_n": 50000, "truncated_count": 2500, "truncated_fraction": 0.05,
            "token_len_mean": 460.0, "token_len_p50": 470, "token_len_p90": 508,
            "token_len_p95": 515, "token_len_p99": 530, "token_len_max": 580,
            "query_truncated_fraction": 0.048,
        },
        "monet_alignment": {
            "random_2m": {"checks": {"dino_vs_clip": {"raw": 0.41, "calibrated": 0.40, "p_value": 0.001}}, "passed": True},
            "pool_20m_and_m1": {"m1_out_of_bounds_count": 0, "dino_vs_clip_cka": {"raw": 0.35, "p_value": 0.001}, "passed": True},
            "neomme_250k": {"n_missing_in_pool20m": 0, "neomme_img_vs_pool20m_dino_cka": {"raw": 0.42, "p_value": 0.001}, "passed": True},
        },
    }
    p0_path = tmp_path / "p0" / "p0_audit.json"
    plato_settings.write_json_result(p0_path, p0_payload, settings, sha)
    md_p0 = plato_tables.gen_p0(tmp_path)
    assert "FineWeb 128-chunk re-embed" in md_p0
    assert "0.99990" in md_p0

    # Tamper settings_sha256 -> HARD STOP
    bad = json.loads(p0_path.read_text(encoding="utf-8"))
    bad["settings_sha256"] = "0" * 64
    p0_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(plato_settings.SettingsMismatchError):
        plato_tables.gen_p0(tmp_path)


# ------------------------------------------------------------------ P0 & P1 dry-run CPU smoke
def test_p0_disjoint_splits_and_p1_dry_run_all_stages(tmp_path: Path) -> None:
    splits = p0_audit.build_disjoint_splits(
        n_total=5000, anchor_budgets=[100, 200, 500], n_val=200, n_ref=2000, n_query=128, seed=42
    )
    counts = p0_audit.verify_disjoint_splits(splits, 5000)
    assert counts["ref"] == 2000 and counts["query"] == 128

    s1 = p1_docking.run_stage1(out_root=tmp_path, dry_run=True)
    assert len(s1["pairs"]) == 8
    assert len(s1["chains"]) == 3
    assert len(s1["top3_arms"]) == 3
    assert "single_encoder_truncation_A" in s1["pairs"]["qwen3_to_jina"]

    s2 = p1_docking.run_stage2(out_root=tmp_path, dry_run=True)
    assert s2["stage2_winner"] in s1["top3_arms"]
    assert "native-B-procrustes3d" in s2["pairs"]["qwen3_to_jina"]["methods"]
    assert any(k.startswith("direct-to-pos-") for k in s2["pairs"]["qwen3_to_jina"]["methods"])

    s3 = p1_docking.run_stage3(out_root=tmp_path, dry_run=True)
    assert "monet2m_siglip2_to_dino" in s3["pairs"]
    assert "dock_plus_surgery_m033" in s3["pairs"]["monet2m_siglip2_to_dino"]["modes"]


def test_mknn_calibrated_sparse_fastpath_matches_exact() -> None:
    """Verify sparse-CSR fast path (k>=256, n>=256) matches frozenset intersection exactly."""
    rng = np.random.default_rng(77)
    n, k, n_pool = 300, 260, 2000
    nn_a = np.array([rng.choice(n_pool, size=k, replace=False) for _ in range(n)], dtype=np.int32)
    nn_b = nn_a.copy()
    # Perturb half the entries in nn_b
    for i in range(n):
        nn_b[i, k // 2:] = rng.choice(n_pool, size=k - k // 2, replace=False)
    res_fast = plato_metrics.mknn_calibrated(nn_a, nn_b, k=k, n_perm=25, seed=42)
    # Direct exact reference
    sets_a = [frozenset(r.tolist()) for r in nn_a]
    sets_b = [frozenset(r.tolist()) for r in nn_b]
    ref_raw = float(np.mean([len(sa & sb) / k for sa, sb in zip(sets_a, sets_b)]))
    rng2 = np.random.default_rng(42)
    nulls = []
    for _ in range(25):
        perm = rng2.permutation(n)
        nulls.append(float(np.mean([len(sets_a[i] & sets_b[int(perm[i])]) / k for i in range(n)])))
    ref_cal = plato_metrics.permutation_null_calibrate(ref_raw, np.array(nulls))
    assert res_fast["raw"] == pytest.approx(ref_cal["raw"], abs=1e-12)
    assert res_fast["calibrated"] == pytest.approx(ref_cal["calibrated"], abs=1e-12)
    assert res_fast["p_value"] == pytest.approx(ref_cal["p_value"], abs=1e-12)


def test_plato_tables_matches_p2_p3_p5_real_schemas(tmp_path: Path) -> None:
    """Verify plato_tables renders exact schemas written by p2, p3, and p5_pre scripts."""
    settings, sha = plato_settings.write_frozen_settings(path=tmp_path / "frozen-settings.json")

    # P2 real schemas
    plato_settings.write_json_result(
        tmp_path / "p2" / "p2_neighbors.json",
        {
            "pairs": {
                "monet19m_dino_clip": {
                    "category": "vision_cross_objective",
                    "single_model_comparator": False,
                    "curve": [{
                        "N": 1000, "k_proportional_01pct": 10, "k_proportional_1pct": 10,
                        "headline_proportional_01pct_mknn": {"raw": 0.25, "calibrated": 0.24, "raw_ci": [0.24, 0.26]},
                        "headline_proportional_1pct_mknn": {"raw": 0.25, "calibrated": 0.24, "raw_ci": [0.24, 0.26]},
                        "fixed_k_mknn": {"15": {"raw": 0.22, "calibrated": 0.21, "p_value": 0.005}, "100": {"raw": 0.30, "calibrated": 0.22, "p_value": 0.005}},
                        "cka_linear": {"raw": 0.45, "calibrated": 0.44, "p_value": 0.005},
                    }],
                }
            }
        },
        settings, sha,
    )
    plato_settings.write_json_result(
        tmp_path / "p2" / "p2_rooms.json",
        {
            "pairs": {
                "monet19m_dino_clip": {
                    "rooms": [{
                        "K": 64, "N": 19344847, "ari_cross": 0.30, "ari_same_mean": 0.60, "ari_ratio": 0.50,
                        "ami_cross": 0.40, "ami_same_mean": 0.70, "ami_ratio": 0.571,
                        "containment_6_B_in_A": {"cross_contain_6": 0.60, "native_A_contain_6": 0.90, "mass_share_6": 0.10, "excess_contain_6": 0.625},
                        "passes_macro_atlas": False,
                    }],
                    "decision_macro_atlas": {"K_star": None, "passes_ge_150": False},
                }
            }
        },
        settings, sha,
    )
    plato_settings.write_json_result(
        tmp_path / "p2" / "p2_topology.json",
        {
            "pairs": {
                "monet19m_dino_clip": {
                    "h0_merge_and_mst": {
                        "cophenetic_spearman": {"raw": 0.31, "calibrated": 0.31, "p_value": 0.005},
                        "mst_edge_overlap": {"raw": 0.02, "calibrated": 0.02, "p_value": 0.005},
                    },
                    "laplacian_functional_map": {
                        "spectral_distance": 0.1234,
                        "bands": {"1..8": {"diag_dominance": 0.4}, "9..16": {"diag_dominance": 0.2}, "17..32": {"diag_dominance": 0.1}, "33..64": {"diag_dominance": 0.05}},
                    },
                }
            }
        },
        settings, sha,
    )
    md_p2 = plato_tables.gen_p2(tmp_path)
    assert "monet19m_dino_clip" in md_p2 and "0.1234" in md_p2 and "K_star" not in md_p2

    # P3 real schemas
    plato_settings.write_json_result(
        tmp_path / "p3" / "p3b_room_overlay_summary.json",
        {"pairs": {"fineweb1m_jina_vs_qwen3": {"by_K": {"512": {"n_scored_rooms": 500, "correlations": {"mknn15_vs_log_mass": {"rho": 0.25, "ci_low": 0.15, "ci_high": 0.35, "p_value": 0.001}}}}}}},
        settings, sha,
    )
    plato_settings.write_json_result(
        tmp_path / "p3" / "p3a_sae_alignment.json",
        {
            "k_proportional_01pct": 84,
            "arms": {"matched_16k_topk32": {
                "sae_test_fvu": {"minilm": 0.12, "jina": 0.15},
                "eval_full_84k": {
                    "representations": {"x_cent": {"mknn": {"15": {"raw": 0.35, "calibrated": 0.35}, "100": {"raw": 0.40, "calibrated": 0.40}, "84": {"raw": 0.39, "calibrated": 0.39}}}},
                    "paired_bootstrap_diffs_vs_x_cent": {},
                },
                "decision_84k": {"passes_p3a_decision_rule": False, "controls": {}},
                "sae_info": {},
            }},
        },
        settings, sha,
    )
    plato_settings.write_json_result(
        tmp_path / "p3" / "p3c_multilingual.json",
        {
            "causal_parallel_flores200": {
                "aggregate_20_langs_dev_and_devtest": {"raw": {"dev": {"mean_recall_at_1_sym": 0.81, "mean_recall_at_10_sym": 0.93, "mean_mknn_at_15_cal": 0.55}, "devtest": {"mean_recall_at_1_sym": 0.80, "mean_recall_at_10_sym": 0.92, "mean_mknn_at_15_cal": 0.54}, "mean_overfit_gap_r1": 0.01}},
                "pooled_21_langs_same_lang_15nn": {"raw": {"same_lang_15nn_share_parallel_21langs": 0.65}},
            },
            "descriptive_fineweb2_chunk_map": {"conditions": {"raw": {"overall_same_lang_15nn_share": 0.91, "overall_ci": [0.90, 0.92]}}},
        },
        settings, sha,
    )
    md_p3 = plato_tables.gen_p3(tmp_path)
    assert "fineweb1m_jina_vs_qwen3" in md_p3 and "x_cent" in md_p3 and "80.00" in md_p3 and "91.00" in md_p3

    # P5-pre real schema
    plato_settings.write_json_result(
        tmp_path / "p5_pre" / "p5_pre_results.json",
        {
            "scales": {
                "N100K": {
                    "n_pairs": 100000,
                    "dino_only_3d_baseline": {"mean_b15": 0.42},
                    "ambient": {
                        "dino + qwen3-ridge": {
                            "opp_mod_share_k15": {"overall": {"mean": 0.031}},
                            "opp_mod_share_k100": {"overall": {"mean": 0.052}},
                            "matched_caption_rank_joint": {"median": 420.0},
                            "matched_caption_rank_i2t": {"median": 120.0},
                        }
                    },
                    "map_3d": {
                        "dino + qwen3-ridge": {
                            "opp_mod_share_k15_overall": {"mean": 0.012},
                            "median_matched_caption_rank_joint": {"mean": 1500.0},
                            "median_matched_caption_rank_i2t": {"mean": 600.0},
                            "modality_linear_sep_auc": {"mean": 0.9812},
                            "within_image_b15": {"mean": 0.39},
                        }
                    },
                }
            },
            "gate": {
                "threshold": 0.05, "trigger_arms_eligible": ["dino + qwen3-ridge"], "maps_triggered": False,
                "maps_triggered_arms": [], "maps_skipped_reason": "no_separate_encoder_linear_arm_above_5pct_ambient_100k",
                "best_linear_arm": "dino + qwen3-ridge", "best_linear_opp_mod_share_k15": 0.031,
                "control_shuffled_opp_mod_share_k15": 0.0001, "control_fails_trigger": True,
            },
        },
        settings, sha,
    )
    md_p5 = plato_tables.gen_p5_pre(tmp_path)
    assert "dino + qwen3-ridge" in md_p5 and "3.10%" in md_p5 and "no_separate_encoder_linear_arm_above_5pct_ambient_100k" in md_p5
