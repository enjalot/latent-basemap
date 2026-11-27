"""CPU-only unit tests for Plato Campaign P2 (v2) and P3 (v2).

Runs cleanly in `/data/venvs/latent-basemap/bin/python` WITHOUT acquiring any GPU lease
or touching CUDA, against the real `plato_settings` and `plato_metrics` modules.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

PLATO_DIR = Path(__file__).resolve().parent.parent
if str(PLATO_DIR) not in sys.path:
    sys.path.insert(0, str(PLATO_DIR))

import plato_metrics  # noqa: E402
import plato_settings  # noqa: E402
import p2_scale_horizon as p2  # noqa: E402
import p3_sae_and_multiling as p3  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Verified Cached SAE CPU Loading + Matched TopK SAE CPU Training Tests
# ---------------------------------------------------------------------------


def test_cached_saes_load_and_forward_on_cpu():
    """Verify both real cached SAEs load on CPU with exact shapes 384->49,152 and 768->98,304."""
    expected = [
        (p3.SAE_MINILM_REPO, 384, 49152, 64),
        (p3.SAE_JINA_REPO, 768, 98304, 64),
    ]
    torch.manual_seed(0)
    for repo, d_in, n_lat, k in expected:
        sae = p3.load_cached_sae(repo, device="cpu")
        assert sae.d_in == d_in
        assert sae.num_latents == n_lat
        assert sae.k == k
        assert sae.sae_type == "MATRYOSHKA"

        x = torch.randn(8, d_in)
        x = x / x.norm(dim=-1, keepdim=True)
        acts, idx = sae.encode(x)
        recon = sae.decode(acts, idx)
        resid = x - recon

        assert acts.shape == (8, k)
        assert idx.shape == (8, k)
        assert recon.shape == (8, d_in)
        assert torch.isfinite(acts).all() and torch.isfinite(recon).all()
        assert (acts >= 0).all()
        assert idx.min().item() >= 0 and idx.max().item() < n_lat
        assert torch.allclose(recon + resid, x, atol=1e-6)


def test_p3a_matched_topk_sae_trains_and_reduces_fvu_on_cpu():
    """Verify matched pure-PyTorch TopK SAE (S5 + #2) trains cleanly and reduces reconstruction FVU on CPU."""
    rng = np.random.default_rng(11)
    # Low-rank structured synthetic data on sphere
    basis = rng.normal(size=(8, 24)).astype(np.float32)
    x_fit = p2.l2_normalize(rng.normal(size=(256, 8)).astype(np.float32) @ basis)
    x_val = p2.l2_normalize(rng.normal(size=(64, 8)).astype(np.float32) @ basis)
    x_fit = p2.l2_normalize(x_fit - x_fit.mean(axis=0, keepdims=True))
    x_val = p2.l2_normalize(x_val - x_fit.mean(axis=0, keepdims=True))

    sae, info = p3.train_matched_topk_sae(
        x_fit, x_val, num_latents=128, k=8, epochs=15, batch_size=64, lr=5e-3, device="cpu", seed=42
    )
    assert info["d_in"] == 24 and info["num_latents"] == 128 and info["k"] == 8
    assert info["val_fvu"] < 0.35
    # Verify unit decoder norms maintained
    dec_norms = sae.W_dec.detach().norm(dim=1)
    assert torch.allclose(dec_norms, torch.ones_like(dec_norms), atol=1e-5)

    acts, idx, xhat = p3.run_sae_batched(sae, x_val, batch_size=32, device="cpu")
    assert acts.shape == (64, 8) and idx.shape == (64, 8) and xhat.shape == (64, 24)
    assert np.isfinite(xhat).all()


# ---------------------------------------------------------------------------
# 2. FLORES-200 Staging & Manifest Verification
# ---------------------------------------------------------------------------


def test_flores200_staged_and_manifest_verified():
    """Verify FLORES-200 dev+devtest covers all 20 FineWeb2 languages + eng_Latn under 20 MB."""
    manifest = p3.load_flores_manifest()
    assert manifest["anchor_lang"] == "eng_Latn"
    assert manifest["n_dev"] == 997
    assert manifest["n_devtest"] == 1012
    assert manifest["total_bytes"] < 20 * 1024 * 1024
    assert len(manifest["fineweb2_to_flores"]) == 20

    fw2_on_disk = sorted(
        Path(d).parent.name.replace("fineweb2-", "").replace("-chunked-500-jina-v5-nano", "")
        for d in sorted(Path("/data/embeddings").glob("fineweb2-*-chunked-500-jina-v5-nano/train"))
    )
    assert fw2_on_disk == sorted(manifest["fineweb2_to_flores"].keys())

    for rel, meta in manifest["files"].items():
        fp = p3.FLORES_DIR / rel
        assert fp.exists(), f"Missing staged FLORES file: {fp}"
        raw = fp.read_bytes()
        assert len(raw) == meta["bytes"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
        assert len(raw.decode("utf-8").splitlines()) == meta["n_lines"]


# ---------------------------------------------------------------------------
# 3. P2 v2 Unit Tests (1% & 0.1% k, analytic null, AMI-only K*, Florence prefix strip, 2M->19M plan)
# ---------------------------------------------------------------------------


def test_p2_proportional_k_1pct_01pct_and_analytic_null():
    # 1% co-headline (Plato's Cave Fig. 4)
    assert p2.proportional_k_1pct(1_000) == 10
    assert p2.proportional_k_1pct(10_000) == 100
    assert p2.proportional_k_1pct(100_000) == 1_000
    assert p2.proportional_k_1pct(1_000_000) == 10_000
    assert p2.proportional_k_1pct(4_000_000) == 40_000

    # 0.1% co-headline
    assert p2.proportional_k_01pct(1_000) == 10
    assert p2.proportional_k_01pct(10_000) == 10
    assert p2.proportional_k_01pct(100_000) == 100
    assert p2.proportional_k_01pct(19_344_847) == 19_344

    # Exact analytic null k / (N - 1), clipped at 0
    cal_hi = p2.analytic_mknn_calibrate(0.505, k=10, n_pool=1000)
    assert abs(cal_hi["null_analytic"] - 10.0 / 999.0) < 1e-12
    assert abs(cal_hi["calibrated"] - (0.505 - 10.0 / 999.0) / (1.0 - 10.0 / 999.0)) < 1e-12
    cal_lo = p2.analytic_mknn_calibrate(0.001, k=10, n_pool=1000)
    assert cal_lo["calibrated"] == 0.0


def test_p2_florence_prefix_stripping():
    c1, hit1 = p2.strip_florence_prefix("The image shows a red fox in snow.")
    assert hit1 is True and c1 == "a red fox in snow."
    c2, hit2 = p2.strip_florence_prefix("This image depicts two ships at sea.")
    assert hit2 is True and c2 == "two ships at sea."
    c3, hit3 = p2.strip_florence_prefix("In this image, we see a mountain peak.")
    assert hit3 is True and c3 == "a mountain peak."
    c4, hit4 = p2.strip_florence_prefix("A group of musicians playing jazz.")
    assert hit4 is False and c4 == "A group of musicians playing jazz."


def test_p2_ari_ami_exact_and_no_raw_nmi():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 64, size=4000, dtype=np.int32)
    b = a.copy()
    flip = rng.random(4000) < 0.25
    b[flip] = rng.integers(0, 64, size=int(flip.sum()), dtype=np.int32)

    res_exact = p2.compute_ari_ami(a, b, exact_pair_limit=10_000)
    assert "nmi" not in {k.lower() for k in res_exact.keys()}
    assert abs(res_exact["ari"] - adjusted_rand_score(a, b)) < 1e-12
    assert abs(res_exact["ami"] - adjusted_mutual_info_score(a, b, average_method="arithmetic")) < 1e-12

    res_mc = p2.compute_ari_ami(a, b, exact_pair_limit=100, n_perm_emi=32, seed=42)
    assert abs(res_mc["ari"] - res_exact["ari"]) < 1e-12
    assert abs(res_mc["ami"] - res_exact["ami"]) < 5e-3


def test_p2_six_room_containment_and_ami_only_k_star_rule():
    """Verify 6-room containment math and v2 AMI-only K* rule (no 'or ARI' second chance!)."""
    rng = np.random.default_rng(12)
    k_rooms, d, n_per = 12, 16, 40
    centers = p2.l2_normalize(rng.normal(size=(k_rooms, d)).astype(np.float32))
    xs, labels = [], []
    for r in range(k_rooms):
        xs.append(p2.l2_normalize(centers[r] + 0.08 * rng.normal(size=(n_per, d)).astype(np.float32)))
        labels.append(np.full(n_per, r, dtype=np.int32))
    x = np.concatenate(xs, axis=0)
    lab = np.concatenate(labels)
    n = len(x)

    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    nn_a15 = np.argsort(-sim, axis=1)[:, :15].astype(np.int32)
    q_idx = np.arange(0, n, 4, dtype=np.int64)

    res_id = p2.compute_six_room_containment(centers, lab, q_idx, nn_a15[q_idx], nn_a15[q_idx], n_boot=100, seed=42)
    assert res_id["native_A_contain_6"] > 0.99
    assert abs(res_id["mass_share_6"] - 6.0 / k_rooms) < 1e-6
    assert abs(res_id["excess_contain_6"] - 1.0) < 1e-6

    nn_rand = rng.integers(0, n, size=(len(q_idx), 15), dtype=np.int32)
    res_rand = p2.compute_six_room_containment(centers, lab, q_idx, nn_a15[q_idx], nn_rand, n_boot=100, seed=42)
    assert abs(res_rand["cross_contain_6"] - res_rand["mass_share_6"]) < 0.06
    assert res_rand["excess_contain_6"] < 0.15

    # AMI-only rule (#5): K=512 has high ARI (0.80) but AMI=0.65 < 0.70 -> MUST FAIL!
    rows = [
        {"K": 64, "ari_ratio": 0.85, "ami_ratio": 0.88, "containment_6_B_in_A": {"excess_contain_6": 0.90}},
        {"K": 150, "ari_ratio": 0.65, "ami_ratio": 0.72, "containment_6_B_in_A": {"excess_contain_6": 0.78}},
        {"K": 512, "ari_ratio": 0.80, "ami_ratio": 0.65, "containment_6_B_in_A": {"excess_contain_6": 0.82}},
    ]
    dec = p2.evaluate_macro_atlas_k_star(rows)
    assert dec["rule_version"] == "v2_ami_only"
    assert dec["K_star"] == 150
    assert dec["per_K_pass"]["512"] is False
    assert dec["passes_ge_150"] is True


def test_p2_2m_suite_and_19m_single_confirm_spec():
    specs = {s.pair_id: s for s in p2.build_pair_specs(Path(plato_settings.OUT_ROOT))}
    # All 3 vision pairs get full 5K sweep at 2M
    for pid in ("monet2m_dino_clip", "monet2m_clip_siglip2", "monet2m_dino_siglip2"):
        assert specs[pid].rooms_mode == "full_5k"
    # 19.3M DINO<->CLIP gets single-K confirm from 2M
    assert specs["monet19m_dino_clip"].rooms_mode == "single_k_confirm_from_2m"
    assert specs["monet19m_dino_clip"].confirm_source_pair == "monet2m_dino_clip"


def test_p2_dry_run_cli():
    assert p2.main(["--dry-run"]) == 0


# ---------------------------------------------------------------------------
# 4. P3 v2 Unit Tests (sparse search, 0318 subsamples, overlays, P3c PCA-64/128 dev+devtest)
# ---------------------------------------------------------------------------


def test_p3a_sparse_cosine_and_jaccard_exact_match_dense():
    rng = np.random.default_rng(19)
    n, n_lat, k_act, k_nn = 80, 128, 8, 10
    top_idx = np.array([rng.choice(n_lat, size=k_act, replace=False) for _ in range(n)], dtype=np.int32)
    top_acts = rng.uniform(0.1, 2.0, size=(n, k_act)).astype(np.float32)

    dense = np.zeros((n, n_lat), dtype=np.float32)
    for i in range(n):
        dense[i, top_idx[i]] = top_acts[i]
    dense_unit = dense / np.linalg.norm(dense, axis=1, keepdims=True)
    sim_cos = dense_unit @ dense_unit.T
    np.fill_diagonal(sim_cos, -np.inf)
    gt_cos = np.argsort(-sim_cos, axis=1)[:, :k_nn].astype(np.int32)

    bin_d = (dense > 0).astype(np.float32)
    inter = bin_d @ bin_d.T
    union = bin_d.sum(axis=1)[:, None] + bin_d.sum(axis=1)[None, :] - inter
    sim_jac = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    np.fill_diagonal(sim_jac, -np.inf)
    gt_jac = np.argsort(-sim_jac, axis=1)[:, :k_nn].astype(np.int32)

    q_idx = np.arange(20, dtype=np.int64)
    csr_cos = p3.build_sparse_csr(top_acts, top_idx, n_lat, binary=False, l2_norm_rows=True)
    csr_bin = p3.build_sparse_csr(top_acts, top_idx, n_lat, binary=True, l2_norm_rows=False)
    got_cos = p3.sparse_exact_topk(csr_cos[q_idx], csr_cos, k=k_nn, metric="cosine", query_self_idx=q_idx)
    got_jac = p3.sparse_exact_topk(csr_bin[q_idx], csr_bin, k=k_nn, metric="jaccard", query_self_idx=q_idx)

    for i in range(len(q_idx)):
        np.testing.assert_allclose(sim_cos[i, got_cos[i]], sim_cos[i, gt_cos[i]], atol=1e-5)
        np.testing.assert_allclose(sim_jac[i, got_jac[i]], sim_jac[i, gt_jac[i]], atol=1e-5)


def test_p3a_0318_subsamples_evaluator():
    """Verify 0318-faithful N=1,000 (scaled to 120 here) x 5 reps mKNN@10 subsample evaluator."""
    rng = np.random.default_rng(29)
    n, d = 160, 16
    x = p2.l2_normalize(rng.normal(size=(n, d)).astype(np.float32))
    q_rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
    x_rot = p2.l2_normalize(x @ q_rot.astype(np.float32))
    x_noisy = p2.l2_normalize(x + 0.8 * rng.normal(size=(n, d)).astype(np.float32))

    # Build sparse copy from identical top-4 indices -> mKNN == 1.0
    idx = np.array([rng.choice(32, size=4, replace=False) for _ in range(n)], dtype=np.int32)
    acts = rng.uniform(0.5, 1.5, size=(n, 4)).astype(np.float32)
    csr = p3.build_sparse_csr(acts, idx, 32, binary=False, l2_norm_rows=True)

    res = p3.evaluate_0318_subsamples_mknn10(
        dense_pairs={"x_cent": (x, x_noisy), "x_raw": (x, x_rot)},
        sparse_pairs={"a_sae_cos": (csr, csr, "cosine")},
        n_sub=80,
        n_reps=5,
        k=10,
        seed=42,
    )
    assert res["protocol"] == "0318_faithful_subsamples"
    assert res["representations"]["x_raw"]["calibrated_mean"] > 0.99
    assert res["representations"]["a_sae_cos"]["calibrated_mean"] > 0.99
    assert res["representations"]["x_cent"]["calibrated_mean"] < 0.7
    assert res["paired_diff_vs_x_cent_across_reps"]["a_sae_cos_minus_x_cent"]["diff_mean"] > 0.25


def test_p3a_feature_correlation_and_subspace_overlap():
    rng = np.random.default_rng(23)
    n = 300
    u_true, _ = np.linalg.qr(rng.normal(size=(n, 16)))
    a_dense = np.maximum(0.0, u_true @ rng.normal(size=(16, 40)))
    b_dense = np.maximum(0.0, u_true @ rng.normal(size=(16, 48)))
    csr_a = sp.csr_matrix(a_dense.astype(np.float32))
    csr_b = sp.csr_matrix(b_dense.astype(np.float32))

    fc = p3.cross_model_sae_feature_correlation(csr_a, csr_b, max_active_features=40, seed=42)
    assert fc["a_to_b_max_r_median"] > fc["null_a_to_b_max_r_median"] + 0.1

    sub = p3.top_r_singular_subspace_overlap(csr_a, csr_b, ranks=(8, 16), seed=42)
    assert 0.0 <= sub["overlap_by_r"]["8"] <= 1.001
    assert sub["overlap_by_r"]["16"] > 0.35

    q_rot, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    x = rng.normal(size=(n, 32))
    sub_rot = p3.top_r_singular_subspace_overlap(x, x @ q_rot, ranks=(8, 16), seed=42)
    assert abs(sub_rot["overlap_by_r"]["8"] - 1.0) < 1e-6
    assert abs(sub_rot["overlap_by_r"]["16"] - 1.0) < 1e-6


def test_p3b_twonn_hubness_and_spearman_ci():
    rng = np.random.default_rng(31)
    theta = rng.uniform(0, 2 * np.pi, size=400)
    x_low = np.zeros((400, 32), dtype=np.float32)
    x_low[:, 0] = np.cos(theta)
    x_low[:, 1] = np.sin(theta)
    x_low[:, 2] = 0.2 * np.cos(2 * theta)
    x_high = np.zeros((400, 32), dtype=np.float32)
    x_high[:, :9] = rng.normal(size=(400, 9))

    assert p3.estimate_twonn_id(x_low, seed=42) < 2.2
    assert p3.estimate_twonn_id(x_high, seed=42) > 5.0

    nn_hub = np.zeros((100, 15), dtype=np.int32)
    nn_hub[:, 0] = 0
    nn_hub[:, 1:] = rng.integers(1, 100, size=(100, 14))
    assert p3.compute_hubness_skewness(nn_hub, 100) > 2.0

    xv = np.linspace(0, 10, 50)
    yv = 2.0 * xv + 0.1 * rng.normal(size=50)
    sp_ci = p3.spearman_bootstrap_ci(xv, yv, n_boot=200, seed=42)
    assert sp_ci["rho"] > 0.98 and sp_ci["ci_low"] > 0.95


def test_p3c_pca64_pca128_full_and_dev_vs_devtest_overfit_visibility():
    """Verify P3c v2 reports dev beside devtest across raw, centered, pca64, pca128, full."""
    rng = np.random.default_rng(41)
    n_dev, n_test, d = 180, 120, 96
    # Low-rank signal (dim 32) + isotropic noise -> full-96d overfits slightly more than pca64 while both recover signal
    u_sig = rng.normal(size=(32, d)).astype(np.float32)
    base_dev = p2.l2_normalize(rng.normal(size=(n_dev, 32)).astype(np.float32) @ u_sig)
    base_test = p2.l2_normalize(rng.normal(size=(n_test, 32)).astype(np.float32) @ u_sig)

    q_rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
    q_rot = q_rot.astype(np.float32)
    shift = np.zeros(d, dtype=np.float32)
    shift[0] = 1.5
    lang_dev = p2.l2_normalize(base_dev @ q_rot + shift + 0.05 * rng.normal(size=(n_dev, d)).astype(np.float32))
    lang_test = p2.l2_normalize(base_test @ q_rot + shift + 0.05 * rng.normal(size=(n_test, d)).astype(np.float32))

    res = p3.evaluate_flores_conditions_for_lang(
        lang_dev, base_dev, lang_test, base_test, pca_ranks=(64, 128), seed=42
    )
    for arm in ("raw", "centered", "procrustes_pca64", "procrustes_pca128", "procrustes_full"):
        assert "dev" in res[arm] and "devtest" in res[arm]
        assert "overfit_gap_recall_at_1_sym" in res[arm]
    assert res["raw"]["devtest"]["recall_at_1_sym"] < 0.25
    assert res["procrustes_pca64"]["devtest"]["recall_at_1_sym"] > 0.90
    assert res["procrustes_full"]["devtest"]["recall_at_1_sym"] > 0.90


def test_p3_dry_run_cli():
    assert p3.main(["--dry-run"]) == 0
