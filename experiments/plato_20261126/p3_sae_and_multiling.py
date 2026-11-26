#!/usr/bin/env python3
"""Experiment P3: Per-Room Agreement Overlays (P3b), Length-Matched SAE Alignment (P3a),
and Parallel-Sentence Multilingual Alignment (P3c) (Plato Campaign 2026-11-26).

Parts:
  - P3b (`--part p3b`, Measurement):
      Per-room cross-encoder agreement overlay on FineWeb-Edu 1M (Jina vs Qwen3) and
      MONET 2M (DINO PCA-768 vs SigLIP 2 vs CLIP). Correlates room mKNN@15 and mean
      docked Procrustes residual norm against log room mass, TwoNN intrinsic dimension,
      and 15-NN hubness skewness (Spearman rho + 95% bootstrap CIs over rooms), and writes
      Latent-Scope-compatible room-overlay JSONs.
  - P3a (`--part p3a`, Decision Test):
      200K chunks from fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet
      (100K fit, 16K val, 84K test, 4,096 queries) embedded with BOTH all-MiniLM-L6-v2 and
      jina-v5-nano (zero truncation confound!), encoded through cached Matryoshka TopK SAEs
      (sae-all-MiniLM-L6-v2-stagej-49K: 384->49,152, k=64; sae-jina-v5-nano-multilingual-98K:
      768->98,304, k=64). Compares x_raw, x_cent, a_sae (L2 sparse cosine primary + binary
      Jaccard secondary), x_hat_sae, and x_resid on null-calibrated mKNN@15/100/0.1%, paired
      query bootstrap diff CIs (a_sae - x_cent, x_hat_sae - x_cent), Stage-1 exact-search
      Procrustes docking, and cross-model SAE feature correlation + top-r singular subspace overlap.
  - P3c (`--part p3c`, Measurement):
      Causal parallel-sentence evaluation using staged FLORES-200 dev (fit per-language
      centering & orthogonal Procrustes to English) -> devtest (score Recall@1, Recall@10,
      mKNN@15 for raw vs per-language centered vs Procrustes-aligned) across all 20 FineWeb2
      languages + English; PLUS descriptive 20-language FineWeb2 chunk-map same-language
      15-NN share before/after per-language centering (explicitly tagged descriptive_non_causal=True).

Usage:
  /data/venvs/latent-basemap/bin/python experiments/plato_20261126/p3_sae_and_multiling.py --dry-run
  /data/venvs/latent-basemap/bin/python experiments/plato_20261126/p3_sae_and_multiling.py --part all
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import skew, spearmanr
import torch
from torch import nn
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plato_settings import (  # noqa: E402
    OUT_ROOT,
    append_ledger,
    build_default_settings,
    gpu_lease,
    load_frozen_settings,
    write_json_result,
)
from plato_metrics import (  # noqa: E402
    apply_procrustes,
    bootstrap_mean_ci,
    cka_linear_calibrated,
    faiss_exact_topk,
    fit_procrustes,
    h0_merge_and_mst_overlap,
    l2_normalize,
    laplacian_functional_map_bands,
    mknn_calibrated,
    mknn_per_query,
    paired_bootstrap_diff_ci,
    permutation_null_calibrate,
)

# ---------------------------------------------------------------------------
# Verified on-disk paths & constants
# ---------------------------------------------------------------------------

os.environ.setdefault("HF_HOME", "/data/hf")

HF_HUB = Path("/data/hf/hub")
SAE_MINILM_REPO = HF_HUB / "models--enjalot--sae-all-MiniLM-L6-v2-stagej-49K"
SAE_JINA_REPO = HF_HUB / "models--enjalot--sae-jina-v5-nano-multilingual-98K"
MINILM_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
JINA_MODEL_ID = "jinaai/jina-embeddings-v5-text-nano-retrieval"

FW120_PARQUET = Path("/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet")
FW500_JINA_DIR = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/train")
FW500_QWEN3_DIR = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/train")
MONET_RANDOM2M_DIR = Path("/data2/monet/random-2m")
MONET_SIGLIP2M_PATH = Path("/data2/monet/siglip-random-2m/substrate.f32.npy")
PCA768_PATH = Path("/data2/monet/random-dino-6m/pca768-model.npz")
FINEWEB2_GLOB = "/data/embeddings/fineweb2-*-chunked-500-jina-v5-nano/train"
FLORES_DIR = Path("/data2/latent-basemap-research/plato-20261126/cache/flores200")

PERM_K = 200
PERM_ALPHA = 0.05
P3A_TOTAL = 200_000
P3A_FIT = 100_000
P3A_VAL = 16_000
P3A_TEST = 84_000
P3A_QUERIES = 4_096
P3A_PASS_DELTA = 0.01  # +1.0 percentage point on [0, 1] scale


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[P3]", *args, flush=True)


def _record_ledger(step: str, wall_s: float, *, is_gpu: bool = True, notes: str = "") -> None:
    """Record step accounting via plato_settings.append_ledger exact signature."""
    gpu_h = (wall_s / 3600.0) if is_gpu else 0.0
    cpu_h = wall_s / 3600.0
    peak_gb = 0.0
    if is_gpu and torch.cuda.is_available():
        try:
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        except Exception:
            pass
    append_ledger(step=step, gpu_h=gpu_h, cpu_core_h=cpu_h, peak_vram_gb=peak_gb, disk_gib=0.0, notes=notes)


def _call_compat(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **accepted)


def _unpack_ci(res: Any) -> dict[str, float]:
    if isinstance(res, dict):
        mean = float(res.get("diff_mean", res.get("mean", res.get("diff", res.get("point", np.nan)))))
        lo = float(res.get("ci_low", res.get("lo", res.get("low", res.get("ci_lo", np.nan)))))
        hi = float(res.get("ci_high", res.get("hi", res.get("high", res.get("ci_hi", np.nan)))))
        return {"mean": mean, "ci_low": lo, "ci_high": hi}
    if isinstance(res, (tuple, list)) and len(res) >= 3:
        return {"mean": float(res[0]), "ci_low": float(res[1]), "ci_high": float(res[2])}
    raise TypeError(f"Unsupported CI return type: {type(res)}")


def _unpack_mknn_cal(res: Any, raw_fallback: float) -> dict[str, Any]:
    if isinstance(res, dict):
        out = dict(res)
        out.setdefault("raw", float(raw_fallback))
        return out
    if isinstance(res, (tuple, list)) and len(res) >= 4:
        return {
            "raw": float(res[0]),
            "calibrated": float(res[1]),
            "null_mean": float(res[2]),
            "p_value": float(res[3]),
        }
    if isinstance(res, (tuple, list)) and len(res) == 3:
        return {
            "raw": float(raw_fallback),
            "calibrated": float(res[0]),
            "null_mean": float(res[1]),
            "p_value": float(res[2]),
        }
    return {"raw": float(raw_fallback), "calibrated": float(res)}


def _pick_jina_doc_prompt(model: Any) -> tuple[str, str]:
    prompts = getattr(model, "prompts", None) or {}
    for key in ("passage", "document", "retrieval.passage", "doc"):
        if key in prompts:
            return key, prompts[key]
    return "__manual__", "Document: "


# ---------------------------------------------------------------------------
# Exact verified cached SAE loader (matches latentsae.sae.Sae bit-for-bit!)
# ---------------------------------------------------------------------------


def resolve_cached_sae_dir(repo_dir: Path, subdir: str = "64_128") -> Path:
    """Resolve HF hub cache snapshot path via refs/main + subdir (e.g. 64_128)."""
    ref_main = repo_dir / "refs" / "main"
    if ref_main.exists():
        rev = ref_main.read_text().strip()
        cand = repo_dir / "snapshots" / rev / subdir
        if (cand / "cfg.json").exists() and (cand / "sae.safetensors").exists():
            return cand
    snaps = sorted((repo_dir / "snapshots").glob(f"*/{subdir}"))
    for cand in snaps:
        if (cand / "cfg.json").exists() and (cand / "sae.safetensors").exists():
            return cand
    raise FileNotFoundError(f"Could not find {subdir}/{{cfg.json,sae.safetensors}} under {repo_dir}")


class CachedTopKSae(nn.Module):
    """Exact inference-only loader for cached latentsae Matryoshka / TopK checkpoints.

    Matches `latentsae.sae.Sae` (`encode` / `decode`) to 0.0 on top_acts and < 4e-8 on
    reconstructions without requiring training-only dependencies (`einops`, `simple_parsing`)
    that are absent from `/data/venvs/latent-basemap`.
    """

    def __init__(
        self,
        d_in: int,
        num_latents: int,
        k: int,
        sae_type: str,
        W_enc: torch.Tensor,
        b_enc: torch.Tensor,
        W_dec: torch.Tensor,
        b_dec: torch.Tensor,
        input_mean: torch.Tensor | None = None,
        cfg: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.num_latents = int(num_latents)
        self.k = int(k)
        self.sae_type = str(sae_type)
        self.cfg = dict(cfg or {})
        self.register_buffer("W_enc", W_enc)
        self.register_buffer("b_enc", b_enc)
        self.register_buffer("W_dec", W_dec)
        self.register_buffer("b_dec", b_dec)
        if input_mean is not None:
            self.register_buffer("input_mean", input_mean)
        else:
            self.input_mean = None

    @classmethod
    def load_from_disk(cls, path: Path | str, device: str | torch.device = "cpu") -> "CachedTopKSae":
        p = Path(path)
        cfg = json.loads((p / "cfg.json").read_text())
        sae_type = str(cfg.get("sae_type", "TOPK")).upper()
        if sae_type not in ("MATRYOSHKA", "TOPK"):
            raise ValueError(f"Unsupported SAE type for CachedTopKSae: {sae_type}")
        if bool(cfg.get("use_skip", False)):
            raise ValueError("Skip-connection SAE not expected in cached checkpoints")
        if bool(cfg.get("matryoshka_use_batchtopk", False)):
            raise ValueError("BatchTopK Matryoshka SAE not expected in cached checkpoints")

        d_in = int(cfg["d_in"])
        num_latents = int(cfg.get("num_latents") or (d_in * int(cfg["expansion_factor"])))
        if sae_type == "MATRYOSHKA":
            ks = [int(s) for s in str(cfg["matryoshka_ks"]).split(",") if s.strip()]
            k = ks[-1]
        else:
            k = int(cfg["k"])

        dev_str = str(device)
        with safe_open(str(p / "sae.safetensors"), framework="pt", device=dev_str) as f:
            keys = set(f.keys())
            W_enc = f.get_tensor("encoder.weight")
            b_enc = f.get_tensor("encoder.bias")
            W_dec = f.get_tensor("W_dec")
            b_dec = f.get_tensor("b_dec")
            input_mean = f.get_tensor("input_mean") if "input_mean" in keys else None

        assert W_enc.shape == (num_latents, d_in), f"W_enc shape {W_enc.shape} != {(num_latents, d_in)}"
        assert b_enc.shape == (num_latents,), f"b_enc shape {b_enc.shape}"
        assert W_dec.shape == (num_latents, d_in), f"W_dec shape {W_dec.shape} != {(num_latents, d_in)}"
        assert b_dec.shape == (d_in,), f"b_dec shape {b_dec.shape}"
        return cls(
            d_in=d_in,
            num_latents=num_latents,
            k=k,
            sae_type=sae_type,
            W_enc=W_enc,
            b_enc=b_enc,
            W_dec=W_dec,
            b_dec=b_dec,
            input_mean=input_mean,
            cfg=cfg,
        )

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (top_acts [B, k], top_indices [B, k]) matching latentsae.Sae.encode()."""
        xc = x.to(self.W_enc.dtype)
        if self.input_mean is not None:
            xc = xc - self.input_mean
        pre = torch.relu(torch.nn.functional.linear(xc - self.b_dec, self.W_enc, self.b_enc))
        top_acts, top_indices = pre.topk(self.k, sorted=False)
        return top_acts, top_indices

    @torch.no_grad()
    def decode(self, top_acts: torch.Tensor, top_indices: torch.Tensor) -> torch.Tensor:
        """Exact sparse gather-sum decode matching latentsae.Sae.decode() without dense scatter."""
        # W_dec[top_indices]: (B, k, d_in), top_acts: (B, k)
        y = (self.W_dec[top_indices] * top_acts.to(self.W_dec.dtype).unsqueeze(-1)).sum(dim=1) + self.b_dec
        if self.input_mean is not None:
            y = y + self.input_mean
        return y


def load_cached_sae(repo_dir: Path, device: str = "cpu", subdir: str = "64_128") -> CachedTopKSae:
    """Load one of the lab's cached SAEs by HF hub directory."""
    ckpt_dir = resolve_cached_sae_dir(repo_dir, subdir=subdir)
    return CachedTopKSae.load_from_disk(ckpt_dir, device=device)


@torch.no_grad()
def run_sae_batched(
    sae: CachedTopKSae,
    x_np: np.ndarray,
    *,
    batch_size: int = 2048,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode & decode x_np through sae in batches.

    Returns (top_acts [N, k] float32, top_indices [N, k] int32, x_hat [N, d_in] float32).
    """
    n = len(x_np)
    acts_out = np.empty((n, sae.k), dtype=np.float32)
    idx_out = np.empty((n, sae.k), dtype=np.int32)
    recon_out = np.empty((n, sae.d_in), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        xb = torch.from_numpy(np.ascontiguousarray(x_np[s:e], dtype=np.float32)).to(device)
        ta, ti = sae.encode(xb)
        xh = sae.decode(ta, ti)
        acts_out[s:e] = ta.float().cpu().numpy()
        idx_out[s:e] = ti.int().cpu().numpy()
        recon_out[s:e] = xh.float().cpu().numpy()
        del xb, ta, ti, xh
    return acts_out, idx_out, recon_out


# ---------------------------------------------------------------------------
# Sparse CSR exact top-k search (L2 cosine primary + binary Jaccard secondary)
# ---------------------------------------------------------------------------


def build_sparse_csr(
    top_acts: np.ndarray,
    top_indices: np.ndarray,
    num_latents: int,
    *,
    binary: bool = False,
    l2_norm_rows: bool = True,
) -> sp.csr_matrix:
    """Build (N, num_latents) CSR matrix from (N, k) top-k SAE activations (ignoring zeros)."""
    n, k = top_acts.shape
    mask = top_acts > 0.0
    rows = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], (n, k))[mask]
    cols = top_indices.astype(np.int32)[mask]
    if binary:
        vals = np.ones(len(rows), dtype=np.float32)
    else:
        vals = top_acts.astype(np.float32)[mask]
    mat = sp.csr_matrix((vals, (rows, cols)), shape=(n, num_latents), dtype=np.float32)
    mat.sum_duplicates()
    if l2_norm_rows and not binary:
        row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
        inv = np.where(row_norms > 1e-12, 1.0 / np.maximum(row_norms, 1e-12), 0.0).astype(np.float32)
        mat = sp.diags(inv) @ mat
        mat = mat.tocsr()
    return mat


def sparse_exact_topk(
    q_csr: sp.csr_matrix,
    db_csr: sp.csr_matrix,
    k: int,
    *,
    metric: str = "cosine",
    query_self_idx: np.ndarray | None = None,
    q_batch: int = 512,
) -> np.ndarray:
    """Exact top-k neighbor search for sparse SAE codes (L2 cosine or binary Jaccard).

    Returns int32 indices of shape (Q, k).
    """
    n_q = q_csr.shape[0]
    n_db = db_csr.shape[0]
    assert k < n_db or query_self_idx is None, f"k={k} too large for n_db={n_db}"
    db_t = db_csr.T.tocsc()

    if metric == "jaccard":
        q_nnz = np.asarray(q_csr.sum(axis=1)).ravel().astype(np.float32)
        db_nnz = np.asarray(db_csr.sum(axis=1)).ravel().astype(np.float32)
    elif metric != "cosine":
        raise ValueError(f"Unknown sparse metric: {metric}")

    out = np.empty((n_q, k), dtype=np.int32)
    for s in range(0, n_q, q_batch):
        e = min(n_q, s + q_batch)
        dots = (q_csr[s:e] @ db_t).toarray().astype(np.float32, copy=False)
        if metric == "jaccard":
            union = q_nnz[s:e, None] + db_nnz[None, :] - dots
            scores = np.where(union > 0.0, dots / np.maximum(union, 1e-12), 0.0)
        else:
            scores = dots
        if query_self_idx is not None:
            for loc_i, g_i in enumerate(query_self_idx[s:e]):
                if 0 <= g_i < n_db:
                    scores[loc_i, g_i] = -np.inf
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        r_ar = np.arange(e - s)[:, None]
        ord_i = np.argsort(-scores[r_ar, part], axis=1)
        out[s:e] = part[r_ar, ord_i].astype(np.int32)
    return out


# ---------------------------------------------------------------------------
# P3b geometry helpers: TwoNN ID, 15-NN hubness skewness, Spearman bootstrap
# ---------------------------------------------------------------------------


def estimate_twonn_id(x: np.ndarray, *, max_points: int = 2048, trim_frac: float = 0.10, seed: int = 42) -> float:
    """TwoNN intrinsic dimension estimator (Facco et al. 2017, note 0285) on L2-normalized points.

    Uses exact Euclidean chord distances on unit sphere (2 * (1 - cos)) -> r1, r2 -> mu = r2 / r1,
    trimming the top `trim_frac` of ratios to guard against boundary outliers.
    """
    n = len(x)
    if n < 10:
        return float("nan")
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_points, replace=False)
        pts = l2_normalize(np.asarray(x[idx], dtype=np.float32))
    else:
        pts = l2_normalize(np.asarray(x, dtype=np.float32))

    # Pairwise squared Euclidean distance on unit sphere: 2 - 2 * cos
    sim = np.clip(pts @ pts.T, -1.0, 1.0)
    d2 = np.maximum(0.0, 2.0 - 2.0 * sim)
    np.fill_diagonal(d2, np.inf)
    # 2 smallest distances per point
    part = np.partition(d2, 1, axis=1)[:, :2]
    r1 = np.sqrt(np.maximum(part[:, 0], 0.0))
    r2 = np.sqrt(np.maximum(part[:, 1], 0.0))
    valid = (r1 > 1e-7) & (r2 > r1)
    if int(valid.sum()) < 5:
        return float("nan")
    mu = np.sort(r2[valid] / r1[valid])
    n_eff = len(mu)
    n_keep = max(5, int(math.floor((1.0 - trim_frac) * n_eff)))
    mu_keep = mu[:n_keep]
    # Empirical CDF F_i = i / n_eff (Facco et al. eq. 3, OLS through origin on (-log(1-F), log(mu)))
    f_emp = np.arange(1, n_keep + 1, dtype=np.float64) / float(n_eff + 1)
    x_reg = np.log(mu_keep.astype(np.float64))
    y_reg = -np.log(np.maximum(1.0 - f_emp, 1e-12))
    denom = float(np.dot(x_reg, x_reg))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(x_reg, y_reg) / denom)


def compute_hubness_skewness(nn_indices: np.ndarray, n_nodes: int) -> float:
    """Skewness of k-NN in-degree (reverse-neighbor occurrence count N_k, note 0284)."""
    if n_nodes < 5 or nn_indices.size == 0:
        return float("nan")
    flat = np.asarray(nn_indices, dtype=np.int64).ravel()
    valid = flat[(flat >= 0) & (flat < n_nodes)]
    counts = np.bincount(valid, minlength=n_nodes).astype(np.float64)
    if np.std(counts) <= 1e-12:
        return 0.0
    return float(skew(counts, bias=False))


def spearman_bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Spearman rho + p-value + 95% bootstrap CI over rooms."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[mask], yv[mask]
    n = len(xv)
    if n < 5:
        return {"rho": float("nan"), "p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": int(n)}
    res = spearmanr(xv, yv)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bx, by = xv[idx], yv[idx]
        if np.std(bx) <= 1e-12 or np.std(by) <= 1e-12:
            boots[b] = np.nan
        else:
            boots[b] = float(spearmanr(bx, by).statistic)
    valid_b = boots[np.isfinite(boots)]
    lo = float(np.percentile(valid_b, 2.5)) if len(valid_b) >= 10 else float("nan")
    hi = float(np.percentile(valid_b, 97.5)) if len(valid_b) >= 10 else float("nan")
    return {"rho": rho, "p_value": pval, "ci_low": lo, "ci_high": hi, "n": int(n)}


# ---------------------------------------------------------------------------
# P3a cross-model SAE feature correlation & top-r singular subspace overlap
# ---------------------------------------------------------------------------


def cross_model_sae_feature_correlation(
    csr_a: sp.csr_matrix,
    csr_b: sp.csr_matrix,
    *,
    max_active_features: int = 2048,
    seed: int = 42,
) -> dict[str, Any]:
    """Cross-model Pearson correlation between top active SAE features + permutation null.

    Selects the top `max_active_features` most frequently firing latents in each SAE on
    the 84K test split, standardizes columns, and computes the exact cross-correlation
    matrix (max_active_features x max_active_features) to report per-feature max |r|
    and fraction exceeding 0.5 / 0.7 (alongside a row-permuted null control).
    """
    n = csr_a.shape[0]
    assert n == csr_b.shape[0]
    freq_a = np.asarray((csr_a > 0).sum(axis=0)).ravel()
    freq_b = np.asarray((csr_b > 0).sum(axis=0)).ravel()
    nz_a = np.where(freq_a >= 5)[0]
    nz_b = np.where(freq_b >= 5)[0]
    if len(nz_a) == 0 or len(nz_b) == 0:
        return {"n_features_a": 0, "n_features_b": 0, "error": "no_active_features"}

    top_a = nz_a[np.argsort(-freq_a[nz_a])[: min(max_active_features, len(nz_a))]]
    top_b = nz_b[np.argsort(-freq_b[nz_b])[: min(max_active_features, len(nz_b))]]

    def _standardize_sub(m: sp.csr_matrix, cols: np.ndarray) -> np.ndarray:
        sub = m[:, cols].toarray().astype(np.float32)
        sub -= sub.mean(axis=0, keepdims=True)
        std = np.sqrt(np.mean(sub * sub, axis=0, keepdims=True))
        sub /= np.maximum(std, 1e-8)
        return sub

    za = _standardize_sub(csr_a, top_a)
    zb = _standardize_sub(csr_b, top_b)
    corr = (za.T @ zb) / float(n)  # (Fa, Fb)
    max_a_to_b = np.max(corr, axis=1)
    max_b_to_a = np.max(corr, axis=0)

    # Single permutation null control
    rng = np.random.default_rng(seed)
    zb_perm = zb[rng.permutation(n)]
    corr_null = (za.T @ zb_perm) / float(n)
    null_max_a = np.max(corr_null, axis=1)

    return {
        "n_samples": int(n),
        "n_features_a": int(len(top_a)),
        "n_features_b": int(len(top_b)),
        "a_to_b_max_r_median": float(np.median(max_a_to_b)),
        "a_to_b_max_r_p90": float(np.percentile(max_a_to_b, 90)),
        "a_to_b_max_r_p99": float(np.percentile(max_a_to_b, 99)),
        "a_to_b_frac_gt_05": float(np.mean(max_a_to_b > 0.5)),
        "a_to_b_frac_gt_07": float(np.mean(max_a_to_b > 0.7)),
        "b_to_a_max_r_median": float(np.median(max_b_to_a)),
        "b_to_a_max_r_p90": float(np.percentile(max_b_to_a, 90)),
        "b_to_a_frac_gt_05": float(np.mean(max_b_to_a > 0.5)),
        "null_a_to_b_max_r_median": float(np.median(null_max_a)),
        "null_a_to_b_max_r_p99": float(np.percentile(null_max_a, 99)),
    }


def top_r_singular_subspace_overlap(
    mat_a: np.ndarray | sp.spmatrix,
    mat_b: np.ndarray | sp.spmatrix,
    ranks: list[int] | tuple[int, ...] = (16, 32, 64, 128, 256),
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute top-r left singular subspace overlap ||U_A[:, :r]^T U_B[:, :r]||_F^2 / r.

    Works on BOTH dense matrices (x_cent) and sparse CSR SAE activation matrices (a_sae)
    with identical sample-space semantics!
    """
    n = mat_a.shape[0]
    assert n == mat_b.shape[0]
    valid_ranks = [int(r) for r in ranks if r < min(mat_a.shape[0], mat_a.shape[1], mat_b.shape[1])]
    if not valid_ranks:
        return {"ranks": {}, "max_rank": 0}
    r_max = max(valid_ranks)

    def _left_singular_basis(m: np.ndarray | sp.spmatrix, k: int) -> np.ndarray:
        if sp.issparse(m):
            # Centering implicitly via LinearOperator or truncated svds on sparse matrix
            u, s, _ = svds(m.astype(np.float64), k=k, random_state=seed)
            order = np.argsort(-s)
            return np.ascontiguousarray(u[:, order], dtype=np.float64)
        arr = np.asarray(m, dtype=np.float64)
        arr = arr - arr.mean(axis=0, keepdims=True)
        # Fast Gram-SVD when N >> d
        if arr.shape[0] > arr.shape[1] * 2:
            gram = arr.T @ arr
            evals, evecs = np.linalg.eigh(gram)
            order = np.argsort(-evals)[:k]
            v = evecs[:, order]
            s = np.sqrt(np.maximum(evals[order], 1e-18))
            u = (arr @ v) / s[None, :]
            # Re-orthonormalize for numerical precision
            u, _ = np.linalg.qr(u)
            return u[:, :k]
        u, _, _ = np.linalg.svd(arr, full_matrices=False)
        return u[:, :k]

    ua = _left_singular_basis(mat_a, r_max)
    ub = _left_singular_basis(mat_b, r_max)
    gram_u = ua.T @ ub  # (r_max, r_max)

    overlaps = {}
    for r in valid_ranks:
        sub = gram_u[:r, :r]
        overlaps[str(r)] = float(np.sum(sub * sub) / float(r))
    return {"max_rank": r_max, "overlap_by_r": overlaps}


# ---------------------------------------------------------------------------
# P3c parallel retrieval helpers (CPU-testable!)
# ---------------------------------------------------------------------------


def score_parallel_pair_retrieval(
    x_lang: np.ndarray,
    x_eng: np.ndarray,
    *,
    n_perm: int = PERM_K,
    alpha: float = PERM_ALPHA,
    seed: int = 42,
) -> dict[str, Any]:
    """Score cross-lingual Recall@1, Recall@10, and mKNN@15 on aligned parallel sentences."""
    xl = l2_normalize(np.asarray(x_lang, dtype=np.float32))
    xe = l2_normalize(np.asarray(x_eng, dtype=np.float32))
    n = len(xl)
    assert len(xe) == n

    # Exact (N, N) cross-lingual cosine matrix (N=1012 -> 4 MB!)
    sim = xl @ xe.T  # (N, N)
    diag = np.diag(sim)

    # L -> Eng ranks (number of targets strictly beating true translation)
    ranks_l2e = np.sum(sim > diag[:, None], axis=1)
    r1_l2e = (ranks_l2e < 1).astype(np.float64)
    r10_l2e = (ranks_l2e < 10).astype(np.float64)

    # Eng -> L ranks
    ranks_e2l = np.sum(sim.T > diag[:, None], axis=1)
    r1_e2l = (ranks_e2l < 1).astype(np.float64)
    r10_e2l = (ranks_e2l < 10).astype(np.float64)

    r1_sym = 0.5 * (r1_l2e + r1_e2l)
    r10_sym = 0.5 * (r10_l2e + r10_e2l)

    # Within-language top-15 neighbors (excluding self) -> mKNN@15
    k15 = min(15, n - 1)
    sim_ll = xl @ xl.T
    np.fill_diagonal(sim_ll, -np.inf)
    nn_l = np.argsort(-sim_ll, axis=1)[:, :k15].astype(np.int32)

    sim_ee = xe @ xe.T
    np.fill_diagonal(sim_ee, -np.inf)
    nn_e = np.argsort(-sim_ee, axis=1)[:, :k15].astype(np.int32)

    pq_mknn = mknn_per_query(nn_l, nn_e, k15)
    raw_mknn = float(np.mean(pq_mknn))
    cal_mknn = _unpack_mknn_cal(
        mknn_calibrated(nn_l, nn_e, k=k15, n_perm=n_perm, alpha=alpha, seed=seed),
        raw_fallback=raw_mknn,
    )

    r1_ci = _unpack_ci(bootstrap_mean_ci(r1_sym, n_boot=1000, seed=seed))
    r10_ci = _unpack_ci(bootstrap_mean_ci(r10_sym, n_boot=1000, seed=seed))
    mknn_ci = _unpack_ci(bootstrap_mean_ci(pq_mknn, n_boot=1000, seed=seed))

    return {
        "n_sentences": int(n),
        "recall_at_1_l2e": float(r1_l2e.mean()),
        "recall_at_1_e2l": float(r1_e2l.mean()),
        "recall_at_1_sym": float(r1_sym.mean()),
        "recall_at_1_sym_ci": [r1_ci["ci_low"], r1_ci["ci_high"]],
        "recall_at_10_l2e": float(r10_l2e.mean()),
        "recall_at_10_e2l": float(r10_e2l.mean()),
        "recall_at_10_sym": float(r10_sym.mean()),
        "recall_at_10_sym_ci": [r10_ci["ci_low"], r10_ci["ci_high"]],
        "mknn_at_15": {**cal_mknn, "raw_ci": [mknn_ci["ci_low"], mknn_ci["ci_high"]]},
    }


def evaluate_flores_conditions_for_lang(
    dev_lang: np.ndarray,
    dev_eng: np.ndarray,
    test_lang: np.ndarray,
    test_eng: np.ndarray,
    *,
    n_perm: int = PERM_K,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit centering & Procrustes on FLORES dev, score heldout devtest under all 3 conditions."""
    dl = l2_normalize(np.asarray(dev_lang, dtype=np.float32))
    de = l2_normalize(np.asarray(dev_eng, dtype=np.float32))
    tl = l2_normalize(np.asarray(test_lang, dtype=np.float32))
    te = l2_normalize(np.asarray(test_eng, dtype=np.float32))

    # Condition 1: raw
    res_raw = score_parallel_pair_retrieval(tl, te, n_perm=n_perm, seed=seed)

    # Condition 2: per-language mean-centered (fitted strictly on dev!)
    mu_l = dl.mean(axis=0, keepdims=True)
    mu_e = de.mean(axis=0, keepdims=True)
    tl_cent = l2_normalize(tl - mu_l)
    te_cent = l2_normalize(te - mu_e)
    res_cent = score_parallel_pair_retrieval(tl_cent, te_cent, n_perm=n_perm, seed=seed)

    # Condition 3: per-language orthogonal Procrustes to English (fitted strictly on dev!)
    proc_model = _call_compat(fit_procrustes, dl, de)
    tl_proc = l2_normalize(_call_compat(apply_procrustes, tl, proc_model))
    res_proc = score_parallel_pair_retrieval(tl_proc, te, n_perm=n_perm, seed=seed)

    # Diagnostic: Procrustes in centered space (both sides centered on dev)
    proc_cent_model = _call_compat(fit_procrustes, l2_normalize(dl - mu_l), l2_normalize(de - mu_e))
    tl_proc_cent = l2_normalize(_call_compat(apply_procrustes, tl_cent, proc_cent_model))
    res_proc_cent = score_parallel_pair_retrieval(tl_proc_cent, te_cent, n_perm=n_perm, seed=seed)

    return {
        "raw": res_raw,
        "per_lang_centered": res_cent,
        "per_lang_procrustes": res_proc,
        "per_lang_centered_procrustes": res_proc_cent,
    }


# ---------------------------------------------------------------------------
# Part 1: P3b — Per-Room Cross-Encoder Agreement Overlay
# ---------------------------------------------------------------------------


def _load_pca768(x1536: np.ndarray) -> np.ndarray:
    npz = np.load(PCA768_PATH)
    mean = np.ascontiguousarray(npz["mean"], dtype=np.float32)
    comps = np.ascontiguousarray(npz["components"], dtype=np.float32)
    return l2_normalize((np.asarray(x1536, dtype=np.float32) - mean) @ comps).astype(np.float32)


def _load_fw1m_pair() -> tuple[np.ndarray, np.ndarray]:
    """Load 1,000,000 aligned FineWeb-Edu 500-tok Jina & Qwen3 vectors."""
    q_shards = sorted(glob.glob(str(FW500_QWEN3_DIR / "data-*.npy")))
    j_by_name = {Path(p).name: Path(p) for p in sorted(glob.glob(str(FW500_JINA_DIR / "data-*.npy")))}
    target = 1_000_000
    ja_parts, qa_parts = [], []
    got = 0
    for qp in q_shards:
        if got >= target:
            break
        qa = np.load(qp, mmap_mode="r")
        ja = np.load(j_by_name[Path(qp).name], mmap_mode="r")
        take = min(target - got, int(qa.shape[0]), int(ja.shape[0]))
        ja_parts.append(np.asarray(ja[:take], dtype=np.float32))
        qa_parts.append(np.asarray(qa[:take], dtype=np.float32))
        got += take
    return l2_normalize(np.concatenate(ja_parts, axis=0)), l2_normalize(np.concatenate(qa_parts, axis=0))


def _load_or_fit_room_centroids_gpu(
    x_a: np.ndarray,
    k: int,
    cache_candidates: list[Path],
    fallback_out: Path,
    seed: int = 42,
) -> np.ndarray:
    """Reuse P2 room centroids if present; otherwise fit fast GPU spherical k-means."""
    for p in cache_candidates:
        if p.exists():
            c = np.load(p).astype(np.float32)
            if c.shape == (k, x_a.shape[1]):
                log(f"Reusing cached centroids {p}")
                return l2_normalize(c)
    if fallback_out.exists():
        c = np.load(fallback_out).astype(np.float32)
        if c.shape == (k, x_a.shape[1]):
            return l2_normalize(c)

    # Fast GPU spherical k-means (20 iterations) under GPU lease
    log(f"Fitting fallback GPU spherical k-means N={len(x_a):,} K={k} ...")
    rng = np.random.default_rng(seed)
    c = x_a[rng.choice(len(x_a), size=k, replace=False)].copy()
    with gpu_lease(f"p3b-kmeans-k{k}", f"P3b fallback GPU spherical k-means K={k}"):
        x_t = torch.from_numpy(np.ascontiguousarray(x_a, dtype=np.float32)).cuda()
        c_t = torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)).cuda()
        for _ in range(20):
            labels = torch.empty(len(x_t), dtype=torch.int64, device="cuda")
            for s in range(0, len(x_t), 32768):
                labels[s : s + 32768] = torch.argmax(x_t[s : s + 32768] @ c_t.T, dim=1)
            new_c = torch.zeros_like(c_t)
            new_c.index_add_(0, labels, x_t)
            counts = torch.bincount(labels, minlength=k)
            empty = counts == 0
            if empty.any():
                re_idx = torch.randint(0, len(x_t), (int(empty.sum()),), device="cuda")
                new_c[empty] = x_t[re_idx]
            c_t = torch.nn.functional.normalize(new_c, dim=1)
        c = c_t.float().cpu().numpy()
        del x_t, c_t
        torch.cuda.empty_cache()
    fallback_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(fallback_out, c.astype(np.float32))
    return c.astype(np.float32)


def run_p3b_overlay_for_pair(
    pair_id: str,
    enc_a_name: str,
    enc_b_name: str,
    x_a: np.ndarray,
    x_b: np.ndarray,
    k_list: list[int],
    p2_rooms_dir: Path,
    p3_dir: Path,
    settings: dict[str, Any],
    settings_sha: str,
    *,
    p2_centroid_prefix: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-room mKNN@15, Procrustes residual, log mass, TwoNN ID, hubness skewness."""
    n = len(x_a)
    rng = np.random.default_rng(seed)

    # Fit centered orthogonal Procrustes B -> A on 25,000 fit rows
    fit_idx = rng.choice(n, size=min(25_000, n // 4), replace=False)
    proc_model = fit_procrustes(x_b[fit_idx], x_a[fit_idx])

    # Sample up to 65,536 evaluation rows disjoint from fit_idx for exact 15-NN mKNN & Procrustes residual
    mask_eval = np.ones(n, dtype=bool)
    mask_eval[fit_idx] = False
    eval_pool = np.nonzero(mask_eval)[0]
    n_eval = min(65_536, len(eval_pool))
    eval_idx = np.sort(rng.choice(eval_pool, size=n_eval, replace=False)).astype(np.int64)

    log(f"[P3b {pair_id}] exact 15-NN on {n_eval:,} eval rows across N={n:,} pool ...")
    with gpu_lease(f"p3b-nn15-{pair_id}", f"P3b exact 15-NN {pair_id}"):
        _, nn_a_raw = faiss_exact_topk(x_a[eval_idx], x_a, k=16, use_gpu=True)
        _, nn_b_raw = faiss_exact_topk(x_b[eval_idx], x_b, k=16, use_gpu=True)
    nn_a_raw = np.asarray(nn_a_raw, dtype=np.int32)
    nn_b_raw = np.asarray(nn_b_raw, dtype=np.int32)

    nn_a15 = np.empty((n_eval, 15), dtype=np.int32)
    nn_b15 = np.empty((n_eval, 15), dtype=np.int32)
    for i, gid in enumerate(eval_idx):
        fa = nn_a_raw[i][nn_a_raw[i] != gid]
        fb = nn_b_raw[i][nn_b_raw[i] != gid]
        nn_a15[i] = fa[:15]
        nn_b15[i] = fb[:15]

    eval_mknn15 = mknn_per_query(nn_a15, nn_b15, 15).astype(np.float64)
    docked_eval = l2_normalize(apply_procrustes(x_b[eval_idx], proc_model))
    eval_resid = np.linalg.norm(docked_eval - x_a[eval_idx], axis=1).astype(np.float64)

    per_k_out: dict[str, Any] = {}
    for k in k_list:
        c_a = _load_or_fit_room_centroids_gpu(
            x_a,
            k,
            cache_candidates=[p2_rooms_dir / f"{p2_centroid_prefix}_k{k}_s42.npy"],
            fallback_out=p3_dir / "centroids" / f"{pair_id}_k{k}_s42.npy",
            seed=seed,
        )
        # Assign all rows to rooms on GPU
        with gpu_lease(f"p3b-assign-{pair_id}-k{k}", f"P3b room assign {pair_id} K={k}"):
            c_t = torch.from_numpy(np.ascontiguousarray(c_a, dtype=np.float32)).cuda()
            labels_all = np.empty(n, dtype=np.int32)
            for s in range(0, n, 65536):
                xb = torch.from_numpy(np.ascontiguousarray(x_a[s : s + 65536], dtype=np.float32)).cuda()
                labels_all[s : s + 65536] = torch.argmax(xb @ c_t.T, dim=1).int().cpu().numpy()
                del xb
            del c_t
            torch.cuda.empty_cache()

        room_counts = np.bincount(labels_all, minlength=k)
        eval_rooms = labels_all[eval_idx]

        # Build index lists per room for TwoNN ID & room-local 15-NN hubness skewness
        order_all = np.argsort(labels_all, kind="mergesort")
        splits_all = np.searchsorted(labels_all[order_all], np.arange(k + 1))

        order_eval = np.argsort(eval_rooms, kind="mergesort")
        splits_eval = np.searchsorted(eval_rooms[order_eval], np.arange(k + 1))

        rooms_records: list[dict[str, Any]] = []
        for r in range(k):
            mass = int(room_counts[r])
            ev_loc = order_eval[splits_eval[r] : splits_eval[r + 1]]
            n_ev_r = int(len(ev_loc))
            if mass < 20 or n_ev_r < 5:
                continue
            r_rows = order_all[splits_all[r] : splits_all[r + 1]]
            # Cap room sample for TwoNN & local 15-NN hubness skewness at 1,500 points (fast & accurate)
            if len(r_rows) > 1500:
                sub_rows = rng.choice(r_rows, size=1500, replace=False)
            else:
                sub_rows = r_rows
            x_room = x_a[sub_rows]
            twonn = estimate_twonn_id(x_room, max_points=1500, seed=seed + r)

            # Local 15-NN hubness skewness inside room
            k_loc = min(15, len(x_room) - 1)
            sim_r = x_room @ x_room.T
            np.fill_diagonal(sim_r, -np.inf)
            nn_loc = np.argpartition(-sim_r, k_loc - 1, axis=1)[:, :k_loc]
            hub_skew = compute_hubness_skewness(nn_loc, len(x_room))

            rooms_records.append(
                {
                    "room_id": int(r),
                    "centroid_idx": int(r),
                    "mass": mass,
                    "log_mass": float(math.log10(mass)),
                    "n_eval": n_ev_r,
                    "mknn15": float(eval_mknn15[ev_loc].mean()),
                    "procrustes_resid": float(eval_resid[ev_loc].mean()),
                    "twonn_id": float(twonn),
                    "hubness_skewness_15nn": float(hub_skew),
                }
            )

        arr_log_mass = np.array([rr["log_mass"] for rr in rooms_records], dtype=np.float64)
        arr_twonn = np.array([rr["twonn_id"] for rr in rooms_records], dtype=np.float64)
        arr_hub = np.array([rr["hubness_skewness_15nn"] for rr in rooms_records], dtype=np.float64)
        arr_mknn = np.array([rr["mknn15"] for rr in rooms_records], dtype=np.float64)
        arr_resid = np.array([rr["procrustes_resid"] for rr in rooms_records], dtype=np.float64)

        corrs = {
            "mknn15_vs_log_mass": spearman_bootstrap_ci(arr_mknn, arr_log_mass, seed=seed),
            "mknn15_vs_twonn_id": spearman_bootstrap_ci(arr_mknn, arr_twonn, seed=seed + 1),
            "mknn15_vs_hubness_skewness": spearman_bootstrap_ci(arr_mknn, arr_hub, seed=seed + 2),
            "procrustes_resid_vs_log_mass": spearman_bootstrap_ci(arr_resid, arr_log_mass, seed=seed + 3),
            "procrustes_resid_vs_twonn_id": spearman_bootstrap_ci(arr_resid, arr_twonn, seed=seed + 4),
            "procrustes_resid_vs_hubness_skewness": spearman_bootstrap_ci(arr_resid, arr_hub, seed=seed + 5),
        }

        # Write Latent-Scope-compatible room-overlay JSON
        overlay_path = p3_dir / f"overlay_{pair_id}_k{k}.json"
        overlay_payload = {
            "schema_version": "latent-scope-room-overlay-v1",
            "pair_id": pair_id,
            "enc_a": enc_a_name,
            "enc_b": enc_b_name,
            "N": int(n),
            "K": int(k),
            "n_scored_rooms": int(len(rooms_records)),
            "metrics": ["mknn15", "procrustes_resid", "log_mass", "twonn_id", "hubness_skewness_15nn"],
            "correlations": corrs,
            "rooms": rooms_records,
        }
        write_json_result(overlay_path, overlay_payload, settings, settings_sha)
        per_k_out[str(k)] = {
            "K": int(k),
            "n_scored_rooms": int(len(rooms_records)),
            "mean_room_mknn15": float(np.nanmean(arr_mknn)),
            "mean_room_procrustes_resid": float(np.nanmean(arr_resid)),
            "correlations": corrs,
            "overlay_json": str(overlay_path),
        }

    return {
        "pair_id": pair_id,
        "enc_a": enc_a_name,
        "enc_b": enc_b_name,
        "N": int(n),
        "n_eval": int(n_eval),
        "by_K": per_k_out,
    }


def run_p3b(out_root: Path, settings: dict[str, Any], settings_sha: str, seed: int = 42) -> dict[str, Any]:
    """Execute P3b across FineWeb 1M (Jina vs Qwen3) and MONET 2M (DINO vs SigLIP2 vs CLIP)."""
    t0 = time.monotonic()
    p2_rooms_dir = out_root / "p2" / "rooms"
    p3_dir = out_root / "p3"
    p3_dir.mkdir(parents=True, exist_ok=True)
    k_list = [512, 1800]
    pairs_out: dict[str, Any] = {}

    # 1. FineWeb-Edu 1M: Jina vs Qwen3
    fw_jina, fw_qwen = _load_fw1m_pair()
    pairs_out["fineweb1m_jina_vs_qwen3"] = run_p3b_overlay_for_pair(
        "fineweb1m_jina_vs_qwen3",
        "Jina_v5_nano_768",
        "Qwen3_0.6B_1024",
        fw_jina,
        fw_qwen,
        k_list,
        p2_rooms_dir,
        p3_dir,
        settings,
        settings_sha,
        p2_centroid_prefix="fw15m_jina",
        seed=seed,
    )
    del fw_jina, fw_qwen

    # 2. MONET 2M: DINO PCA-768 vs SigLIP 2 vs CLIP
    m_dino = _load_pca768(np.load(MONET_RANDOM2M_DIR / "dino-substrate.f32.npy", mmap_mode="r"))
    m_siglip = l2_normalize(np.asarray(np.load(MONET_SIGLIP2M_PATH, mmap_mode="r"), dtype=np.float32))
    m_clip = l2_normalize(
        np.asarray(np.load(MONET_RANDOM2M_DIR / "clip-substrate.f32.npy", mmap_mode="r"), dtype=np.float32)
    )

    pairs_out["monet2m_dino_vs_siglip2"] = run_p3b_overlay_for_pair(
        "monet2m_dino_vs_siglip2",
        "DINOv2_PCA768",
        "SigLIP2_1152",
        m_dino,
        m_siglip,
        k_list,
        p2_rooms_dir,
        p3_dir,
        settings,
        settings_sha,
        p2_centroid_prefix="monet2m_dino768",
        seed=seed,
    )
    pairs_out["monet2m_dino_vs_clip"] = run_p3b_overlay_for_pair(
        "monet2m_dino_vs_clip",
        "DINOv2_PCA768",
        "CLIP_512",
        m_dino,
        m_clip,
        k_list,
        p2_rooms_dir,
        p3_dir,
        settings,
        settings_sha,
        p2_centroid_prefix="monet2m_dino768",
        seed=seed,
    )
    pairs_out["monet2m_clip_vs_siglip2"] = run_p3b_overlay_for_pair(
        "monet2m_clip_vs_siglip2",
        "CLIP_512",
        "SigLIP2_1152",
        m_clip,
        m_siglip,
        k_list,
        p2_rooms_dir,
        p3_dir,
        settings,
        settings_sha,
        p2_centroid_prefix="monet2m_clip512",
        seed=seed,
    )
    del m_dino, m_siglip, m_clip

    wall = time.monotonic() - t0
    _record_ledger("p3b_room_overlay", wall, is_gpu=True, notes=f"n_pairs={len(pairs_out)}")
    out = {
        "experiment": "P3b_room_agreement_overlay",
        "type": "Measurement",
        "K_list": k_list,
        "pairs": pairs_out,
        "wall_s": round(wall, 2),
    }
    write_json_result(p3_dir / "p3b_room_overlay_summary.json", out, settings, settings_sha)
    return out


# ---------------------------------------------------------------------------
# Part 2: P3a — Length-Matched 120-Token SAE vs. Centered Dense Alignment
# ---------------------------------------------------------------------------


def _ensure_p3a_embeddings(out_root: Path, seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample 200K 120-token chunks & embed with BOTH all-MiniLM-L6-v2 and jina-v5-nano."""
    cache_dir = out_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p_minilm = cache_dir / "p3a_fw120_200k_minilm.f16.npy"
    p_jina = cache_dir / "p3a_fw120_200k_jina.f16.npy"
    p_meta = cache_dir / "p3a_fw120_200k_meta.json"

    if p_minilm.exists() and p_jina.exists() and p_meta.exists():
        return (
            l2_normalize(np.load(p_minilm).astype(np.float32)),
            l2_normalize(np.load(p_jina).astype(np.float32)),
            json.loads(p_meta.read_text()),
        )

    import pyarrow.parquet as pq
    from sentence_transformers import SentenceTransformer

    log(f"[P3a] Sampling {P3A_TOTAL:,} chunks from {FW120_PARQUET} ...")
    tbl = pq.read_table(FW120_PARQUET, columns=["chunk_text"])
    n_avail = tbl.num_rows
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(n_avail, size=P3A_TOTAL, replace=False))
    # Shuffle selected rows deterministically before splitting into fit/val/test
    sel = sel[rng.permutation(P3A_TOTAL)]
    all_texts = tbl.column("chunk_text").to_pylist()
    texts = [all_texts[int(i)] or " " for i in sel]
    del all_texts, tbl

    trunc_rate = 0.0
    if not p_minilm.exists():
        t0 = time.monotonic()
        log("[P3a] Embedding 200K 120-token chunks with all-MiniLM-L6-v2 ...")
        with gpu_lease("p3a-embed-minilm", "P3a embed 200K 120-tok chunks with MiniLM"):
            model = SentenceTransformer(MINILM_MODEL_ID, device="cuda", local_files_only=True)
            # Audit exact MiniLM max_seq_length=256 truncation rate on a 20K sample
            tok = model.tokenizer
            sample_lens = [len(tok.encode(t, add_special_tokens=True, truncation=False)) for t in texts[:20_000]]
            trunc_rate = float(np.mean(np.array(sample_lens) > int(model.max_seq_length)))
            vecs = model.encode(
                texts,
                batch_size=512,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            del model
            torch.cuda.empty_cache()
        vecs = l2_normalize(vecs).astype(np.float16)
        tmp = p_minilm.with_suffix(".tmp.npy")
        np.save(tmp, vecs)
        tmp.rename(p_minilm)
        _record_ledger("p3a_embed_minilm", time.monotonic() - t0, is_gpu=True, notes=f"n={P3A_TOTAL}, trunc={trunc_rate:.5f}")

    if not p_jina.exists():
        t0 = time.monotonic()
        log("[P3a] Embedding 200K 120-token chunks with jina-v5-nano (matching embed_jina_local.py / Jina-98K SAE contract: no prompt, max_seq=512) ...")
        with gpu_lease("p3a-embed-jina", "P3a embed 200K 120-tok chunks with Jina v5 nano"):
            model = SentenceTransformer(
                JINA_MODEL_ID,
                device="cuda",
                trust_remote_code=True,
                model_kwargs={"torch_dtype": torch.bfloat16},
                local_files_only=True,
            )
            model.max_seq_length = 512
            # Match May 2026 transformers 4.57 EuroBERT rope_theta=250k used to train Jina-98K SAE
            _hd = int(getattr(model[0].auto_model.config, "head_dim", 64))
            model[0].auto_model.rotary_emb.inv_freq = (1.0 / (250000.0 ** (torch.arange(0, _hd, 2, dtype=torch.float32) / _hd))).cuda()
            out = np.empty((P3A_TOTAL, 768), dtype=np.float16)
            for s in range(0, P3A_TOTAL, 4096):
                batch = texts[s : s + 4096]
                v = model.encode(
                    batch,
                    batch_size=128,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                out[s : s + len(batch)] = l2_normalize(v).astype(np.float16)
            del model
            torch.cuda.empty_cache()
        tmp = p_jina.with_suffix(".tmp.npy")
        np.save(tmp, out)
        tmp.rename(p_jina)
        _record_ledger("p3a_embed_jina", time.monotonic() - t0, is_gpu=True, notes=f"n={P3A_TOTAL}")

    meta = {
        "source_parquet": str(FW120_PARQUET),
        "n_total": P3A_TOTAL,
        "splits": {"fit": P3A_FIT, "val": P3A_VAL, "test": P3A_TEST, "queries": P3A_QUERIES},
        "minilm_truncation_rate_20k_audit": trunc_rate,
        "seed": seed,
    }
    p_meta.write_text(json.dumps(meta, indent=2) + "\n")
    return (
        l2_normalize(np.load(p_minilm).astype(np.float32)),
        l2_normalize(np.load(p_jina).astype(np.float32)),
        meta,
    )


def run_p3a(out_root: Path, settings: dict[str, Any], settings_sha: str, seed: int = 42) -> dict[str, Any]:
    """Execute P3a: Sparse SAE vs Centered Dense Alignment on 120-token chunks."""
    t0 = time.monotonic()
    p3_dir = out_root / "p3"
    p3_dir.mkdir(parents=True, exist_ok=True)

    x_m, x_j, embed_meta = _ensure_p3a_embeddings(out_root, seed=seed)
    assert len(x_m) == P3A_TOTAL and len(x_j) == P3A_TOTAL

    # Disjoint splits: [0..100K) fit, [100K..116K) val, [116K..200K) test
    sl_fit = slice(0, P3A_FIT)
    sl_test = slice(P3A_FIT + P3A_VAL, P3A_TOTAL)
    q_local = np.arange(P3A_QUERIES, dtype=np.int64)
    k_prop = max(10, int(math.floor(0.001 * P3A_TEST)))  # 84
    ks_eval = sorted(set([15, 100, k_prop]))
    k_max = max(ks_eval)

    # Run cached SAEs on GPU
    log("[P3a] Running cached MiniLM-49K and Jina-98K SAEs on 200K 120-token embeddings ...")
    with gpu_lease("p3a-sae-forward", "P3a forward pass MiniLM-49K & Jina-98K SAEs"):
        sae_m = load_cached_sae(SAE_MINILM_REPO, device="cuda")
        sae_j = load_cached_sae(SAE_JINA_REPO, device="cuda")
        assert sae_m.d_in == 384 and sae_m.num_latents == 49152
        assert sae_j.d_in == 768 and sae_j.num_latents == 98304

        acts_m, idx_m, xhat_m = run_sae_batched(sae_m, x_m, device="cuda")
        acts_j, idx_j, xhat_j = run_sae_batched(sae_j, x_j, device="cuda")
        sae_info = {
            "minilm_sae": {"d_in": sae_m.d_in, "num_latents": sae_m.num_latents, "k": sae_m.k, "type": sae_m.sae_type},
            "jina_sae": {"d_in": sae_j.d_in, "num_latents": sae_j.num_latents, "k": sae_j.k, "type": sae_j.sae_type},
        }
        del sae_m, sae_j
        torch.cuda.empty_cache()

    # Build the 5 representations on fit (for centering/Procrustes) and test (for scoring)
    mu_m_raw = x_m[sl_fit].mean(axis=0, keepdims=True)
    mu_j_raw = x_j[sl_fit].mean(axis=0, keepdims=True)
    mu_m_hat = xhat_m[sl_fit].mean(axis=0, keepdims=True)
    mu_j_hat = xhat_j[sl_fit].mean(axis=0, keepdims=True)

    resid_m_all = x_m - xhat_m
    resid_j_all = x_j - xhat_j

    dense_reps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        "x_raw": (
            x_m[sl_fit],
            x_j[sl_fit],
            x_m[sl_test],
            x_j[sl_test],
        ),
        "x_cent": (
            l2_normalize(x_m[sl_fit] - mu_m_raw),
            l2_normalize(x_j[sl_fit] - mu_j_raw),
            l2_normalize(x_m[sl_test] - mu_m_raw),
            l2_normalize(x_j[sl_test] - mu_j_raw),
        ),
        "x_hat_sae": (
            l2_normalize(xhat_m[sl_fit] - mu_m_hat),
            l2_normalize(xhat_j[sl_fit] - mu_j_hat),
            l2_normalize(xhat_m[sl_test] - mu_m_hat),
            l2_normalize(xhat_j[sl_test] - mu_j_hat),
        ),
        "x_resid": (
            l2_normalize(resid_m_all[sl_fit]),
            l2_normalize(resid_j_all[sl_fit]),
            l2_normalize(resid_m_all[sl_test]),
            l2_normalize(resid_j_all[sl_test]),
        ),
    }

    # Evaluate exact neighbor overlap + Stage-1 exact-search Procrustes docking for dense reps
    rep_results: dict[str, Any] = {}
    per_query_mknn: dict[str, dict[int, np.ndarray]] = {}
    null_means: dict[str, dict[int, float]] = {}

    for rname, (mf, jf, mt, jt) in dense_reps.items():
        log(f"[P3a] Scoring dense representation: {rname}")
        with gpu_lease(f"p3a-nn-{rname}", f"P3a exact top-{k_max} search {rname}"):
            _, ra_idx = faiss_exact_topk(mt[q_local], mt, k=k_max + 1, use_gpu=True)
            _, rb_idx = faiss_exact_topk(jt[q_local], jt, k=k_max + 1, use_gpu=True)
            # Stage-1 exact-search Procrustes docking: MiniLM -> Jina (fit on 100K fit)
            pm = fit_procrustes(mf, jf)
            mt_dock = l2_normalize(apply_procrustes(mt[q_local], pm))
            _, rd_idx = faiss_exact_topk(mt_dock, jt, k=k_max + 1, use_gpu=True)

        nn_m = _strip_self(ra_idx, q_local, k_max)
        nn_j = _strip_self(rb_idx, q_local, k_max)
        nn_dock = _strip_self(rd_idx, q_local, k_max)

        rep_entry: dict[str, Any] = {"mknn": {}, "docking_minilm_to_jina": {}}
        per_query_mknn[rname] = {}
        null_means[rname] = {}
        for k in ks_eval:
            pq = mknn_per_query(nn_m, nn_j, k)
            per_query_mknn[rname][k] = pq
            cal = _unpack_mknn_cal(
                mknn_calibrated(nn_m, nn_j, k=k, n_perm=PERM_K, alpha=PERM_ALPHA, seed=seed),
                raw_fallback=float(pq.mean()),
            )
            ci = _unpack_ci(bootstrap_mean_ci(pq, n_boot=1000, seed=seed))
            null_means[rname][k] = float(cal.get("null_mean", cal["raw"] - cal.get("calibrated", cal["raw"])))
            rep_entry["mknn"][str(k)] = {**cal, "raw_ci": [ci["ci_low"], ci["ci_high"]]}

            # Stage-1 docking: docked MiniLM query in Jina test pool vs Jina truth & MiniLM truth
            dock_j = mknn_per_query(nn_dock, nn_j, k)
            dock_m = mknn_per_query(nn_dock, nn_m, k)
            rep_entry["docking_minilm_to_jina"][str(k)] = {
                "vs_jina_truth": float(dock_j.mean()),
                "vs_minilm_truth": float(dock_m.mean()),
            }
        rep_results[rname] = rep_entry

    # Evaluate sparse SAE activations: a_sae_cos (L2 sparse cosine primary) + a_sae_jaccard (binary Jaccard secondary)
    log("[P3a] Building sparse CSR matrices for a_sae (L2 cosine primary + binary Jaccard secondary) ...")
    csr_m_cos = build_sparse_csr(acts_m[sl_test], idx_m[sl_test], 49152, binary=False, l2_norm_rows=True)
    csr_j_cos = build_sparse_csr(acts_j[sl_test], idx_j[sl_test], 98304, binary=False, l2_norm_rows=True)
    csr_m_bin = build_sparse_csr(acts_m[sl_test], idx_m[sl_test], 49152, binary=True, l2_norm_rows=False)
    csr_j_bin = build_sparse_csr(acts_j[sl_test], idx_j[sl_test], 98304, binary=True, l2_norm_rows=False)

    for sname, cm, cj, smetric in [
        ("a_sae_cos", csr_m_cos, csr_j_cos, "cosine"),
        ("a_sae_jaccard", csr_m_bin, csr_j_bin, "jaccard"),
    ]:
        log(f"[P3a] Exact sparse top-{k_max} search for {sname} ({smetric}) ...")
        nn_m = sparse_exact_topk(cm[q_local], cm, k=k_max, metric=smetric, query_self_idx=q_local)
        nn_j = sparse_exact_topk(cj[q_local], cj, k=k_max, metric=smetric, query_self_idx=q_local)
        rep_entry = {"metric": smetric, "mknn": {}}
        per_query_mknn[sname] = {}
        null_means[sname] = {}
        for k in ks_eval:
            pq = mknn_per_query(nn_m, nn_j, k)
            per_query_mknn[sname][k] = pq
            cal = _unpack_mknn_cal(
                mknn_calibrated(nn_m, nn_j, k=k, n_perm=PERM_K, alpha=PERM_ALPHA, seed=seed),
                raw_fallback=float(pq.mean()),
            )
            ci = _unpack_ci(bootstrap_mean_ci(pq, n_boot=1000, seed=seed))
            null_means[sname][k] = float(cal.get("null_mean", cal["raw"] - cal.get("calibrated", cal["raw"])))
            rep_entry["mknn"][str(k)] = {**cal, "raw_ci": [ci["ci_low"], ci["ci_high"]]}
        rep_results[sname] = rep_entry

    # Paired query bootstrap diff CIs vs x_cent (calibrated per-query scores = (pq - null) / (1 - null))
    paired_diffs: dict[str, Any] = {}
    for arm in ("a_sae_cos", "a_sae_jaccard", "x_hat_sae", "x_resid", "x_raw"):
        paired_diffs[f"{arm}_minus_x_cent"] = {}
        for k in ks_eval:
            cal_arm_pq = (per_query_mknn[arm][k] - null_means[arm][k]) / max(1.0 - null_means[arm][k], 1e-12)
            cal_base_pq = (per_query_mknn["x_cent"][k] - null_means["x_cent"][k]) / max(1.0 - null_means["x_cent"][k], 1e-12)
            diff_ci = _unpack_ci(paired_bootstrap_diff_ci(cal_arm_pq, cal_base_pq, n_boot=1000, seed=seed))
            paired_diffs[f"{arm}_minus_x_cent"][str(k)] = diff_ci

    # Cross-model SAE feature correlation + top-r singular subspace overlap on 84K test split
    log("[P3a] Computing cross-model SAE feature correlation & top-r singular subspace overlap ...")
    feat_corr = cross_model_sae_feature_correlation(csr_m_cos, csr_j_cos, max_active_features=2048, seed=seed)
    subspace_sae = top_r_singular_subspace_overlap(csr_m_cos, csr_j_cos, ranks=(16, 32, 64, 128, 256), seed=seed)
    subspace_dense = top_r_singular_subspace_overlap(
        dense_reps["x_cent"][2], dense_reps["x_cent"][3], ranks=(16, 32, 64, 128, 256), seed=seed
    )

    # Pre-registered P3a Decision Rule (Plan Section 7)
    d_cos_15 = paired_diffs["a_sae_cos_minus_x_cent"]["15"]
    d_hat_15 = paired_diffs["x_hat_sae_minus_x_cent"]["15"]
    d_jac_15 = paired_diffs["a_sae_jaccard_minus_x_cent"]["15"]
    pass_cos = bool(d_cos_15["mean"] >= P3A_PASS_DELTA and d_cos_15["ci_low"] > 0.0)
    pass_hat = bool(d_hat_15["mean"] >= P3A_PASS_DELTA and d_hat_15["ci_low"] > 0.0)
    pass_jac = bool(d_jac_15["mean"] >= P3A_PASS_DELTA and d_jac_15["ci_low"] > 0.0)

    decision = {
        "passes_p3a_decision_rule": bool(pass_cos or pass_hat),
        "a_sae_cos_beats_x_cent_by_1pt_above_ci": pass_cos,
        "x_hat_sae_beats_x_cent_by_1pt_above_ci": pass_hat,
        "a_sae_jaccard_beats_x_cent_by_1pt_above_ci": pass_jac,
        "threshold_delta_mknn15": P3A_PASS_DELTA,
        "a_sae_cos_minus_x_cent_k15": d_cos_15,
        "x_hat_sae_minus_x_cent_k15": d_hat_15,
    }

    # SAE reconstruction FVU summary on test split
    fvu_m = float(np.sum(resid_m_all[sl_test] ** 2) / np.sum((x_m[sl_test] - x_m[sl_test].mean(0)) ** 2))
    fvu_j = float(np.sum(resid_j_all[sl_test] ** 2) / np.sum((x_j[sl_test] - x_j[sl_test].mean(0)) ** 2))

    wall = time.monotonic() - t0
    _record_ledger("p3a_sae_alignment", wall, is_gpu=True, notes=f"passes={decision['passes_p3a_decision_rule']}")
    out = {
        "experiment": "P3a_sae_vs_dense_120tok",
        "type": "DecisionTest",
        "embed_meta": embed_meta,
        "sae_info": sae_info,
        "sae_test_fvu": {"minilm_49k": fvu_m, "jina_98k": fvu_j},
        "k_proportional_01pct": k_prop,
        "representations": rep_results,
        "paired_bootstrap_diffs_vs_x_cent": paired_diffs,
        "cross_model_feature_correlation": feat_corr,
        "singular_subspace_overlap": {
            "a_sae_cos": subspace_sae,
            "x_cent_dense": subspace_dense,
        },
        "decision": decision,
        "wall_s": round(wall, 2),
    }
    write_json_result(p3_dir / "p3a_sae_alignment.json", out, settings, settings_sha)
    return out


def _strip_self(nn_raw: np.ndarray, q_local: np.ndarray, k: int) -> np.ndarray:
    arr = np.asarray(nn_raw, dtype=np.int32)
    out = np.empty((len(q_local), k), dtype=np.int32)
    for i, qid in enumerate(q_local):
        row = arr[i][arr[i] != qid]
        out[i] = row[:k]
    return out


# ---------------------------------------------------------------------------
# Part 3: P3c — Parallel-Sentence FLORES-200 + Descriptive FineWeb2 Chunk Map
# ---------------------------------------------------------------------------


def load_flores_manifest(flores_dir: Path = FLORES_DIR) -> dict[str, Any]:
    mpath = flores_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"FLORES-200 manifest missing at {mpath}")
    return json.loads(mpath.read_text())


def _ensure_flores_embeddings(out_root: Path, manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    """Embed all 20 FineWeb2 languages + eng_Latn FLORES dev & devtest with jina-v5-nano."""
    cache_path = out_root / "cache" / "p3c_flores200_jina.npz"
    if cache_path.exists():
        npz = np.load(cache_path)
        return {k: npz[k].astype(np.float32) for k in npz.files}

    from sentence_transformers import SentenceTransformer

    fw2_to_flores: dict[str, str] = manifest["fineweb2_to_flores"]
    anchor = manifest["anchor_lang"]
    flores_codes = sorted(set(fw2_to_flores.values()) | {anchor})

    arrays: dict[str, np.ndarray] = {}
    t0 = time.monotonic()
    log(f"[P3c] Embedding FLORES-200 dev+devtest for {len(flores_codes)} languages with jina-v5-nano ...")
    with gpu_lease("p3c-embed-flores200", "P3c embed FLORES-200 dev+devtest with Jina v5 nano"):
        model = SentenceTransformer(
            JINA_MODEL_ID,
            device="cuda",
            trust_remote_code=True,
            model_kwargs={"torch_dtype": torch.bfloat16},
            local_files_only=True,
        )
        model.max_seq_length = 512
        # Match May 2026 transformers 4.57 EuroBERT rope_theta=250k used for saved FineWeb2 embeddings
        _hd = int(getattr(model[0].auto_model.config, "head_dim", 64))
        model[0].auto_model.rotary_emb.inv_freq = (1.0 / (250000.0 ** (torch.arange(0, _hd, 2, dtype=torch.float32) / _hd))).cuda()
        for split in ("dev", "devtest"):
            for code in flores_codes:
                lines = (FLORES_DIR / split / f"{code}.{split}").read_text(encoding="utf-8").splitlines()
                v = model.encode(
                    lines,
                    batch_size=128,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                arrays[f"{split}_{code}"] = l2_normalize(v).astype(np.float16)
        del model
        torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **arrays)
    _record_ledger("p3c_embed_flores200", time.monotonic() - t0, is_gpu=True, notes=f"n_langs={len(flores_codes)}")
    return {k: v.astype(np.float32) for k, v in arrays.items()}


def _run_descriptive_fineweb2_check(
    fw2_to_flores: dict[str, str],
    flores_embs: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, Any]:
    """Descriptive 20-language FineWeb2 chunk-map same-language 15-NN share (EXPLICITLY NON-CAUSAL)."""
    langs = sorted(fw2_to_flores.keys())
    n_per_lang_pool = 50_000
    n_per_lang_mean = 50_000
    rng = np.random.default_rng(seed)

    pool_raw_parts, pool_cent_fw2_parts, pool_cent_fl_parts = [], [], []
    lang_ids_parts = []
    q_indices = []
    q_per_lang = max(1, 4096 // len(langs))

    offset = 0
    for lid, lang in enumerate(langs):
        sh = Path(f"/data/embeddings/fineweb2-{lang}-chunked-500-jina-v5-nano/train/000_00000.npy")
        arr = np.load(sh, mmap_mode="r")
        n_avail = int(arr.shape[0])
        take_idx = rng.choice(n_avail, size=n_per_lang_pool + n_per_lang_mean, replace=False)
        pool_sel = np.sort(take_idx[:n_per_lang_pool])
        mean_sel = np.sort(take_idx[n_per_lang_pool:])

        x_pool = l2_normalize(np.asarray(arr[pool_sel], dtype=np.float32))
        x_mean_ref = l2_normalize(np.asarray(arr[mean_sel], dtype=np.float32))
        mu_fw2 = x_mean_ref.mean(axis=0, keepdims=True)
        mu_fl = flores_embs[f"dev_{fw2_to_flores[lang]}"].mean(axis=0, keepdims=True)

        pool_raw_parts.append(x_pool.astype(np.float16))
        pool_cent_fw2_parts.append(l2_normalize(x_pool - mu_fw2).astype(np.float16))
        pool_cent_fl_parts.append(l2_normalize(x_pool - mu_fl).astype(np.float16))
        lang_ids_parts.append(np.full(n_per_lang_pool, lid, dtype=np.int16))
        q_indices.append(offset + np.arange(q_per_lang, dtype=np.int64))
        offset += n_per_lang_pool

    lang_ids = np.concatenate(lang_ids_parts)
    q_idx = np.concatenate(q_indices)

    cond_results: dict[str, Any] = {}
    for cname, parts in [
        ("raw", pool_raw_parts),
        ("per_lang_centered_fw2_mean", pool_cent_fw2_parts),
        ("per_lang_centered_flores_dev_mean", pool_cent_fl_parts),
    ]:
        pool = np.concatenate(parts, axis=0).astype(np.float32)
        with gpu_lease(f"p3c-fw2-{cname}", f"P3c FineWeb2 descriptive 15-NN {cname}"):
            _, res_idx = faiss_exact_topk(pool[q_idx], pool, k=16, use_gpu=True)
        nn15 = _strip_self(res_idx, q_idx, 15)
        q_langs = lang_ids[q_idx]
        same_lang_pq = (lang_ids[nn15] == q_langs[:, None]).mean(axis=1).astype(np.float64)
        ci = _unpack_ci(bootstrap_mean_ci(same_lang_pq, n_boot=1000, seed=seed))
        per_lang = {
            lang: float(same_lang_pq[q_langs == lid].mean()) for lid, lang in enumerate(langs)
        }
        cond_results[cname] = {
            "overall_same_lang_15nn_share": float(same_lang_pq.mean()),
            "overall_ci": [ci["ci_low"], ci["ci_high"]],
            "per_lang_same_lang_15nn_share": per_lang,
        }
        del pool

    return {
        "descriptive_non_causal": True,
        "caveat": (
            "FineWeb2 languages are non-parallel web corpora with distinct topic mixes and "
            "500-token chunks (vs. FLORES single sentences). Same-language 15-NN share mixes "
            "language separation with topic mix and is a descriptive map diagnostic, NOT a causal test."
        ),
        "n_languages": len(langs),
        "n_per_language": n_per_lang_pool,
        "n_total_pool": int(offset),
        "n_queries": int(len(q_idx)),
        "conditions": cond_results,
    }


def run_p3c(out_root: Path, settings: dict[str, Any], settings_sha: str, seed: int = 42) -> dict[str, Any]:
    """Execute P3c: Causal FLORES-200 parallel-sentence eval + descriptive FineWeb2 chunk-map check."""
    t0 = time.monotonic()
    p3_dir = out_root / "p3"
    p3_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_flores_manifest()
    fw2_to_flores: dict[str, str] = manifest["fineweb2_to_flores"]
    anchor = manifest["anchor_lang"]
    embs = _ensure_flores_embeddings(out_root, manifest)

    dev_en = embs[f"dev_{anchor}"]
    test_en = embs[f"devtest_{anchor}"]

    per_lang: dict[str, Any] = {}
    for fw2_lang, fl_code in sorted(fw2_to_flores.items()):
        log(f"[P3c] Evaluating FLORES-200 causal alignment: {fw2_lang} ({fl_code}) <-> {anchor}")
        per_lang[fw2_lang] = {
            "flores_code": fl_code,
            **evaluate_flores_conditions_for_lang(
                embs[f"dev_{fl_code}"],
                dev_en,
                embs[f"devtest_{fl_code}"],
                test_en,
                n_perm=PERM_K,
                seed=seed,
            ),
        }

    # Aggregate means across all 20 FineWeb2 languages
    agg: dict[str, Any] = {}
    for cond in ("raw", "per_lang_centered", "per_lang_procrustes", "per_lang_centered_procrustes"):
        agg[cond] = {
            "mean_recall_at_1_sym": float(np.mean([v[cond]["recall_at_1_sym"] for v in per_lang.values()])),
            "mean_recall_at_10_sym": float(np.mean([v[cond]["recall_at_10_sym"] for v in per_lang.values()])),
            "mean_mknn_at_15_raw": float(np.mean([v[cond]["mknn_at_15"]["raw"] for v in per_lang.values()])),
            "mean_mknn_at_15_cal": float(
                np.mean([v[cond]["mknn_at_15"].get("calibrated", v[cond]["mknn_at_15"]["raw"]) for v in per_lang.values()])
            ),
        }

    # Pooled 21-language FLORES devtest retrieval diagnostic (same-language 15-NN share on parallel sentences!)
    fl_codes_all = [anchor] + [fw2_to_flores[l] for l in sorted(fw2_to_flores.keys())]
    n_test = len(test_en)
    pooled_raw, pooled_cent, pooled_proc, pooled_lids = [], [], [], []
    for lid, flc in enumerate(fl_codes_all):
        dl, tl = embs[f"dev_{flc}"], embs[f"devtest_{flc}"]
        pooled_raw.append(tl)
        pooled_cent.append(l2_normalize(tl - dl.mean(axis=0, keepdims=True)))
        if flc == anchor:
            pooled_proc.append(tl)
        else:
            pm = fit_procrustes(dl, dev_en)
            pooled_proc.append(l2_normalize(apply_procrustes(tl, pm)))
        pooled_lids.append(np.full(n_test, lid, dtype=np.int16))
    lids_21 = np.concatenate(pooled_lids)
    pooled_summary: dict[str, Any] = {}
    for cname, parts in [("raw", pooled_raw), ("per_lang_centered", pooled_cent), ("per_lang_procrustes", pooled_proc)]:
        mat = np.concatenate(parts, axis=0)
        sim = mat @ mat.T
        np.fill_diagonal(sim, -np.inf)
        nn15 = np.argpartition(-sim, 14, axis=1)[:, :15]
        same_share = float((lids_21[nn15] == lids_21[:, None]).mean())
        pooled_summary[cname] = {"same_lang_15nn_share_parallel_21langs": same_share}

    # Descriptive FineWeb2 20-language chunk-map check (tagged descriptive_non_causal=True)
    log("[P3c] Running descriptive 20-language FineWeb2 chunk-map diagnostic (non-causal) ...")
    fw2_desc = _run_descriptive_fineweb2_check(fw2_to_flores, embs, seed=seed)

    wall = time.monotonic() - t0
    _record_ledger("p3c_multilingual", wall, is_gpu=True, notes=f"n_langs={len(fw2_to_flores)}")
    out = {
        "experiment": "P3c_multilingual_alignment",
        "type": "Measurement",
        "flores_manifest": {
            "path": str(FLORES_DIR / "manifest.json"),
            "anchor_lang": anchor,
            "n_dev": int(manifest["n_dev"]),
            "n_devtest": int(manifest["n_devtest"]),
            "n_fineweb2_langs": len(fw2_to_flores),
        },
        "causal_parallel_flores200": {
            "descriptive_non_causal": False,
            "aggregate_20_langs": agg,
            "pooled_21_langs_same_lang_15nn": pooled_summary,
            "per_language": per_lang,
        },
        "descriptive_fineweb2_chunk_map": fw2_desc,
        "wall_s": round(wall, 2),
    }
    write_json_result(p3_dir / "p3c_multilingual.json", out, settings, settings_sha)
    return out


# ---------------------------------------------------------------------------
# Dry-run & CLI
# ---------------------------------------------------------------------------


def run_dry_run(settings: dict[str, Any], settings_sha: str) -> dict[str, Any]:
    """Validate all P3 paths, CPU-load both cached SAEs, and check FLORES-200 staging."""
    sae_m = load_cached_sae(SAE_MINILM_REPO, device="cpu")
    sae_j = load_cached_sae(SAE_JINA_REPO, device="cpu")
    manifest = load_flores_manifest()
    fw2_dirs = sorted(glob.glob(FINEWEB2_GLOB))

    checks = {
        "sae_minilm": {"d_in": sae_m.d_in, "num_latents": sae_m.num_latents, "k": sae_m.k, "type": sae_m.sae_type},
        "sae_jina": {"d_in": sae_j.d_in, "num_latents": sae_j.num_latents, "k": sae_j.k, "type": sae_j.sae_type},
        "fw120_parquet_exists": FW120_PARQUET.exists(),
        "flores200_manifest_ok": (
            manifest["n_dev"] == 997
            and manifest["n_devtest"] == 1012
            and len(manifest["fineweb2_to_flores"]) == 20
        ),
        "fineweb2_lang_dirs": len(fw2_dirs),
        "monet_2m_exists": (MONET_RANDOM2M_DIR / "dino-substrate.f32.npy").exists() and MONET_SIGLIP2M_PATH.exists(),
    }
    assert sae_m.d_in == 384 and sae_m.num_latents == 49152
    assert sae_j.d_in == 768 and sae_j.num_latents == 98304
    assert checks["fw120_parquet_exists"] and checks["flores200_manifest_ok"]
    assert checks["fineweb2_lang_dirs"] == 20

    summary = {
        "mode": "dry_run",
        "settings_sha256": settings_sha,
        "checks": checks,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plato Campaign P3: Overlays, SAE Alignment, Multilingual")
    ap.add_argument(
        "--part",
        choices=["all", "p3b", "p3a", "p3c"],
        default="all",
        help="Which P3 part(s) to execute.",
    )
    ap.add_argument("--dry-run", action="store_true", help="CPU-only asset & SAE load check; no GPU lease.")
    args = ap.parse_args(argv)

    out_root = Path(OUT_ROOT)
    if args.dry_run:
        try:
            settings, settings_sha = load_frozen_settings()
        except FileNotFoundError:
            settings, settings_sha = build_default_settings(), "<unfrozen-dry-run>"
        run_dry_run(settings, settings_sha)
        return 0

    settings, settings_sha = load_frozen_settings()
    seed = int(settings.get("seed", 42))
    parts = ["p3b", "p3a", "p3c"] if args.part == "all" else [args.part]
    summary: dict[str, Any] = {"experiment": "P3_sae_and_multiling", "parts_run": parts}

    if "p3b" in parts:
        summary["p3b"] = run_p3b(out_root, settings, settings_sha, seed=seed)
    if "p3a" in parts:
        summary["p3a"] = run_p3a(out_root, settings, settings_sha, seed=seed)
    if "p3c" in parts:
        summary["p3c"] = run_p3c(out_root, settings, settings_sha, seed=seed)

    write_json_result(out_root / "p3" / "p3_summary.json", summary, settings, settings_sha)
    log("P3 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
