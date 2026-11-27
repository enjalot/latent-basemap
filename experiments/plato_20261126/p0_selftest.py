"""P0 Operator Self-Tests (`p0_selftest.py`) — Standalone CPU verification suite.

Verifies before any GPU experiment runs:
  1. Exact Procrustes recovery across equal (`d_src == d_tgt`), narrower-to-wider, and
     wider-to-narrower dimensional regimes, plus PCA-Procrustes & single-encoder PCA truncation.
  2. Permutation null-calibration Type-I error <= 0.05 across d/n in {0.5, 2, 8}.
  3. H0 single-linkage merge-hierarchy & MST invariance under orthogonal rotations + shifts,
     and non-significance under random permutation.
  4. Shared-node graph Laplacian functional map diagonal dominance (> 0.95 isometric, < 0.05 permuted).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126.plato_metrics import (
    apply_pca_procrustes,
    apply_procrustes,
    apply_ridge_rescaled,
    apply_single_pca_trunc,
    apply_whitened_procrustes,
    cka_linear_calibrated,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_rescaled,
    fit_single_pca_trunc,
    fit_whitened_procrustes,
    h0_merge_and_mst_overlap,
    l2_normalize,
    laplacian_functional_map_bands,
)
from experiments.plato_20261126.plato_settings import (
    OUT_ROOT,
    SETTINGS_PATH,
    load_frozen_settings,
    write_json_result,
)


def _random_orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Return matrix Q of shape (rows, cols) with orthonormal columns (if rows >= cols)
    or orthonormal rows (if rows < cols).
    """
    if rows >= cols:
        A = rng.standard_normal((rows, cols))
        Q, _ = np.linalg.qr(A)
        return Q[:, :cols]
    A = rng.standard_normal((cols, rows))
    Q, _ = np.linalg.qr(A)
    return Q[:, :rows].T


def test_procrustes_recovery(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = 512
    checks: dict[str, Any] = {}

    # 1. Equal width (64 -> 64): exact orthogonal rotation + scale + shift
    d = 64
    X = rng.standard_normal((n, d)) + rng.uniform(-1.0, 1.0, size=(1, d))
    Q = _random_orthonormal(rng, d, d)
    shift = rng.uniform(-0.5, 0.5, size=(1, d))
    scale_true = 1.75
    Y = scale_true * ((X - X.mean(0)) @ Q) + shift

    m_eq = fit_procrustes(X, Y, center=True, frob_scale=True)
    Y_hat = apply_procrustes(X, m_eq, renorm=False)
    rmse_eq = float(np.sqrt(np.mean((Y_hat - Y) ** 2)))
    cos_eq = float(np.mean(np.sum(l2_normalize(Y_hat) * l2_normalize(Y), axis=1)))
    checks["equal"] = {
        "regime": m_eq["regime"],
        "rmse": rmse_eq,
        "mean_cos": cos_eq,
        "passed": bool(m_eq["regime"] == "equal" and rmse_eq < 1e-4 and cos_eq > 0.99999),
    }

    # 2. Narrower -> Wider (32 -> 64): exact recovery inside 32-d rotated subspace
    d_s, d_t = 32, 64
    Xs = rng.standard_normal((n, d_s))
    Q_nw = _random_orthonormal(rng, d_s, d_t)  # Q_nw @ Q_nw.T = I_32
    shift_t = rng.uniform(-0.3, 0.3, size=(1, d_t))
    Yt = 1.4 * ((Xs - Xs.mean(0)) @ Q_nw) + shift_t

    m_nw = fit_procrustes(Xs, Yt, center=True, frob_scale=True)
    Yt_hat = apply_procrustes(Xs, m_nw, renorm=False)
    rmse_nw = float(np.sqrt(np.mean((Yt_hat - Yt) ** 2)))
    cos_nw = float(np.mean(np.sum(l2_normalize(Yt_hat) * l2_normalize(Yt), axis=1)))
    checks["narrower_to_wider"] = {
        "regime": m_nw["regime"],
        "rmse": rmse_nw,
        "mean_cos": cos_nw,
        "passed": bool(m_nw["regime"] == "narrower_to_wider" and rmse_nw < 1e-4 and cos_nw > 0.99999),
    }

    # 3. Wider -> Narrower (64 -> 32): exact recovery on isotropic design (X^T X = n I_64)
    # Note: on non-isotropic finite samples, thin SVD maximizes tr(R^T X^T Y) subject to R^T R = I
    # rather than OLS, so we verify exact recovery on isotropic X AND semi-orthogonality R^T R = I.
    d_s, d_t = 64, 32
    Xw_raw = rng.standard_normal((n, d_s))
    Xw_c = Xw_raw - Xw_raw.mean(0, keepdims=True)
    # Whiten Xw_c so Xw^T Xw = n * I_64 (exact isotropic finite-sample covariance)
    Ux, _, Vtx = np.linalg.svd(Xw_c, full_matrices=False)
    Xw = (Ux @ Vtx) * np.sqrt(n) + rng.uniform(-0.2, 0.2, size=(1, d_s))
    Q_wn = _random_orthonormal(rng, d_s, d_t)  # Q_wn.T @ Q_wn = I_32
    shift_n = rng.uniform(-0.3, 0.3, size=(1, d_t))
    Yn = 0.8 * ((Xw - Xw.mean(0)) @ Q_wn) + shift_n

    m_wn = fit_procrustes(Xw, Yn, center=True, frob_scale=True)
    Yn_hat = apply_procrustes(Xw, m_wn, renorm=False)
    rmse_wn = float(np.sqrt(np.mean((Yn_hat - Yn) ** 2)))
    cos_wn = float(np.mean(np.sum(l2_normalize(Yn_hat) * l2_normalize(Yn), axis=1)))
    ortho_err_wn = float(np.linalg.norm(m_wn["R"].T @ m_wn["R"] - np.eye(d_t, dtype=np.float32)))
    checks["wider_to_narrower"] = {
        "regime": m_wn["regime"],
        "rmse": rmse_wn,
        "mean_cos": cos_wn,
        "semi_ortho_err": ortho_err_wn,
        "passed": bool(
            m_wn["regime"] == "wider_to_narrower"
            and rmse_wn < 1e-4
            and cos_wn > 0.99999
            and ortho_err_wn < 1e-4
        ),
    }

    # 4. Low-rank PCA-Procrustes & single-encoder PCA truncation exactness
    rank = 16
    Z = rng.standard_normal((n, rank))
    B1 = _random_orthonormal(rng, 48, rank)
    B2 = _random_orthonormal(rng, 64, rank)
    R_lat = _random_orthonormal(rng, rank, rank)
    X_lr = Z @ B1.T + 0.1
    Y_lr = (Z @ R_lat) @ B2.T - 0.2
    m_pca = fit_pca_procrustes(X_lr, Y_lr, rank=rank)
    Y_lr_hat = apply_pca_procrustes(X_lr, m_pca, renorm=False)
    rmse_pca = float(np.sqrt(np.mean((Y_lr_hat - Y_lr) ** 2)))

    m_tr = fit_single_pca_trunc(X_lr, rank=rank)
    X_lr_rec = apply_single_pca_trunc(X_lr, m_tr, renorm=False)
    rmse_tr = float(np.sqrt(np.mean((X_lr_rec - X_lr) ** 2)))
    checks["pca_and_single_trunc"] = {
        "rmse_pca_procrustes": rmse_pca,
        "rmse_single_trunc": rmse_tr,
        "explained_var_ratio": m_tr["explained_variance_ratio"],
        "passed": bool(rmse_pca < 1e-4 and rmse_tr < 1e-4 and m_tr["explained_variance_ratio"] > 0.9999),
    }

    # 5. Ridge-rescaled and whitened-Procrustes recovery on equal-width rotated data
    m_ridge = fit_ridge_rescaled(X[:384], Y[:384], X[384:], Y[384:], alphas=(1e-4, 1e-2, 1.0))
    cos_ridge = float(np.mean(np.sum(apply_ridge_rescaled(X[384:], m_ridge, renorm=True) * l2_normalize(Y[384:]), axis=1)))
    m_white = fit_whitened_procrustes(X[:384], Y[:384], eps=1e-5)
    cos_white = float(np.mean(np.sum(apply_whitened_procrustes(X[384:], m_white, renorm=True) * l2_normalize(Y[384:]), axis=1)))
    checks["ridge_and_whitened"] = {
        "cos_ridge": cos_ridge,
        "cos_whitened": cos_white,
        "passed": bool(cos_ridge > 0.999 and cos_white > 0.995),
    }

    all_passed = all(c["passed"] for c in checks.values())
    return {"passed": all_passed, "checks": checks}


def test_null_calibration_type1_error(
    ratios: tuple[float, ...] = (0.5, 2.0, 8.0),
    n: int = 64,
    n_trials: int = 200,
    n_perm: int = 100,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Verify permutation null calibration controls Type-I error across d/n in {0.5, 2, 8}.

    Each individual ratio is checked against the exact one-sided 99% binomial upper bound
    for H0: FPR <= alpha, AND the pooled Type-I error across all ratios is asserted <= alpha.
    """
    from scipy.stats import binom

    rng = np.random.default_rng(seed)
    by_ratio: dict[str, Any] = {}
    all_sig: list[np.ndarray] = []
    per_ratio_bound = float(binom.ppf(0.99, n_trials, alpha) / n_trials)
    all_passed = True
    for ratio in ratios:
        d = int(round(n * ratio))
        raw_vals = np.empty(n_trials, dtype=np.float64)
        cal_vals = np.empty(n_trials, dtype=np.float64)
        sig_flags = np.empty(n_trials, dtype=bool)
        for t in range(n_trials):
            X = rng.standard_normal((n, d))
            Y = rng.standard_normal((n, d))
            res = cka_linear_calibrated(
                X, Y, n_perm=n_perm, seed=int(rng.integers(0, 1 << 31)), alpha=alpha, max_n=n
            )
            raw_vals[t] = res["raw"]
            cal_vals[t] = res["calibrated"]
            sig_flags[t] = res["significant"]
        all_sig.append(sig_flags)
        fpr = float(sig_flags.mean())
        passed = bool(fpr <= per_ratio_bound and abs(float(cal_vals.mean())) < 0.03)
        if not passed:
            all_passed = False
        by_ratio[f"d_over_n={ratio:g}"] = {
            "n": int(n),
            "d": int(d),
            "n_trials": int(n_trials),
            "n_perm": int(n_perm),
            "raw_cka_mean": round(float(raw_vals.mean()), 4),
            "calibrated_cka_mean": round(float(cal_vals.mean()), 4),
            "type1_error_rate": round(fpr, 4),
            "binom99_upper_bound": round(per_ratio_bound, 4),
            "passed": passed,
        }
    total_trials = n_trials * len(ratios)
    pooled_fpr = float(np.concatenate(all_sig).mean())
    pooled_bound = float(alpha) if total_trials >= 600 else float(binom.ppf(0.99, total_trials, alpha) / total_trials)
    pooled_ok = bool(pooled_fpr <= pooled_bound)
    return {
        "passed": bool(all_passed and pooled_ok),
        "pooled_type1_error_rate": round(pooled_fpr, 4),
        "pooled_upper_bound": round(pooled_bound, 4),
        "alpha": float(alpha),
        "by_ratio": by_ratio,
    }


def test_h0_invariance(seed: int = 42) -> dict[str, Any]:
    """Verify H0 merge-hierarchy & MST invariance under orthogonal transforms + shifts."""
    rng = np.random.default_rng(seed)
    # 8 distinct clusters so dendrogram & MST have well-separated scales
    centers = rng.standard_normal((8, 32)) * 3.0
    labels = np.repeat(np.arange(8), 16)
    X = centers[labels] + rng.standard_normal((128, 32)) * 0.4
    Q = _random_orthonormal(rng, 32, 32)
    Y_iso = (X @ Q) * 2.5 + rng.uniform(-2.0, 2.0, size=(1, 32))

    res_iso = h0_merge_and_mst_overlap(X, Y_iso, n_perm=100, seed=seed)
    perm = rng.permutation(len(X))
    res_perm = h0_merge_and_mst_overlap(X, X[perm], n_perm=100, seed=seed + 1)

    iso_ok = (
        res_iso["cophenetic_spearman"]["raw"] > 0.9999
        and res_iso["mst_edge_overlap"]["raw"] > 0.9999
        and res_iso["cophenetic_spearman"]["significant"]
    )
    perm_ok = (
        abs(res_perm["cophenetic_spearman"]["calibrated"]) < 0.15
        and res_perm["mst_edge_overlap"]["raw"] < 0.10
    )
    return {
        "passed": bool(iso_ok and perm_ok),
        "isometric": {
            "cophenetic_raw": res_iso["cophenetic_spearman"]["raw"],
            "cophenetic_cal": res_iso["cophenetic_spearman"]["calibrated"],
            "mst_raw": res_iso["mst_edge_overlap"]["raw"],
            "p_value": res_iso["cophenetic_spearman"]["p_value"],
            "passed": bool(iso_ok),
        },
        "permuted": {
            "cophenetic_raw": res_perm["cophenetic_spearman"]["raw"],
            "cophenetic_cal": res_perm["cophenetic_spearman"]["calibrated"],
            "mst_raw": res_perm["mst_edge_overlap"]["raw"],
            "p_value": res_perm["cophenetic_spearman"]["p_value"],
            "passed": bool(perm_ok),
        },
    }


def test_laplacian_functional_map(seed: int = 42) -> dict[str, Any]:
    """Verify shared-node Laplacian functional map diagonal dominance (>0.95 iso, <0.05 permuted)."""
    rng = np.random.default_rng(seed)
    # Structured 2D-in-32D manifold + cluster structure for distinct low-frequency eigenmodes
    n = 320
    t = np.linspace(0, 4 * np.pi, n)
    u = rng.uniform(-1.0, 1.0, size=n)
    base = np.stack([np.cos(t), np.sin(t), 0.3 * t, u], axis=1)
    emb = _random_orthonormal(rng, 32, 4)
    X = base @ emb.T + rng.standard_normal((n, 32)) * 0.05
    Q = _random_orthonormal(rng, 32, 32)
    Y_iso = (X @ Q) * 1.3 + 0.5
    Y_perm = X[rng.permutation(n)]

    iso = laplacian_functional_map_bands(X, Y_iso, k_nn=15, n_eigs=32)
    prm = laplacian_functional_map_bands(X, Y_perm, k_nn=15, n_eigs=32)

    iso_ok = iso["overall_diag_dominance"] > 0.95 and iso["spectral_distance"] < 1e-5
    prm_ok = prm["overall_diag_dominance"] < 0.05
    return {
        "passed": bool(iso_ok and prm_ok),
        "isometric": {
            "overall_diag_dominance": round(iso["overall_diag_dominance"], 6),
            "spectral_distance": round(iso["spectral_distance"], 8),
            "bands": iso["bands"],
            "passed": bool(iso_ok),
        },
        "permuted": {
            "overall_diag_dominance": round(prm["overall_diag_dominance"], 6),
            "spectral_distance": round(prm["spectral_distance"], 8),
            "bands": prm["bands"],
            "passed": bool(prm_ok),
        },
    }


def run_all_selftests(fast: bool = False, seed: int = 42) -> dict[str, Any]:
    t0 = time.monotonic()
    n_trials = 60 if fast else 200
    n_perm = 60 if fast else 100
    results = {
        "procrustes_recovery": test_procrustes_recovery(seed=seed),
        "null_calibration_type1": test_null_calibration_type1_error(
            n_trials=n_trials, n_perm=n_perm, seed=seed
        ),
        "h0_invariance": test_h0_invariance(seed=seed),
        "laplacian_functional_map": test_laplacian_functional_map(seed=seed),
    }
    all_passed = all(v["passed"] for v in results.values())
    return {
        "all_passed": bool(all_passed),
        "wall_s": round(time.monotonic() - t0, 3),
        "fast_mode": bool(fast),
        "tests": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Plato P0 CPU operator self-tests")
    ap.add_argument("--fast", action="store_true", help="Use fewer Type-I error trials for quick CI")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    ap.add_argument("--settings", type=Path, default=SETTINGS_PATH, help="Frozen settings path")
    args = ap.parse_args()

    summary = run_all_selftests(fast=args.fast)
    for name, res in summary["tests"].items():
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[p0_selftest] {name:28s}: {status}", flush=True)
    print(f"[p0_selftest] ALL PASSED = {summary['all_passed']} ({summary['wall_s']:.2f}s)", flush=True)

    if args.out is not None:
        if args.settings.exists():
            settings, sha = load_frozen_settings(args.settings)
            write_json_result(args.out, summary, settings, sha)
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
