#!/usr/bin/env python3
"""Experiment P3 (v2): Per-Room Agreement Overlays (P3b), Length-Matched SAE Alignment
with Matched 16K/TopK-32 Arm (P3a), and Regularized Parallel-Sentence Multilingual Alignment (P3c)
(Plato Campaign 2026-11-26).

Revised per primary-source review addendum (S5, S8, #2, #3):
  - P3b (`--part p3b`, Measurement):
      Per-room cross-encoder agreement overlay on FineWeb-Edu 1M (Jina vs Qwen3) and
      MONET 2M (DINO PCA-768 vs SigLIP 2 vs CLIP). Correlates room mKNN@15 and mean
      docked Procrustes residual norm against log room mass, TwoNN intrinsic dimension,
      and 15-NN hubness skewness (Spearman rho + 95% bootstrap CIs over rooms), and writes
      Latent-Scope-compatible room-overlay JSONs.
  - P3a (`--part p3a`, Decision Test; S5 + #2):
      200K chunks from fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet
      (100K fit, 16K val, 84K test, 4,096 queries) embedded with BOTH all-MiniLM-L6-v2 and
      jina-v5-nano (`rope_theta=250_000` pinned to match P0!).
      Evaluates TWO SAE arms side-by-side:
        (1) Production SAEs: cached MiniLM-49K (k=64) vs Jina-98K (k=64)
        (2) Matched 16K/TopK-32 SAEs (faithful to 0318): identical pure-PyTorch F=16,384, k=32
            TopK SAEs trained identically on the 100K fit split of centered 120-token embeddings
            for BOTH MiniLM and Jina!
      Evaluates BOTH arms on:
        (a) 20 random subsamples of N=1,000 (`mKNN@10`, faithful to 0318), AND
        (b) full 84K test pool (`mKNN@15/100/0.1%`, exact analytic null `k/(N-1)` clipped at 0 +
            paired query bootstrap diff CIs vs `x_cent`), plus Stage-1 Procrustes docking and
            cross-model SAE feature correlation + top-r singular subspace overlap.
  - P3c (`--part p3c`, Measurement; #3 + S8):
      Causal parallel-sentence evaluation using staged FLORES-200 dev (997 sents) -> devtest (1,012 sents)
      embedded with jina-v5-nano (`rope_theta=250_000` pinned!). Fits per-language centering and
      Procrustes to English in reduced PCA subspaces (`rank=64`, `rank=128`) AND full `768-d`,
      reporting BOTH `dev` AND `devtest` scores side-by-side (`Recall@1`, `Recall@10`, `mKNN@15`)
      so any overfitting gap is immediately visible! Plus descriptive 20-language FineWeb2 chunk-map
      same-language 15-NN share explicitly tagged `descriptive_non_causal: true`.

Usage:
  /data/venvs/latent-basemap/bin/python experiments/plato_20261126/p3_sae_and_multiling.py --dry-run
  /data/venvs/latent-basemap/bin/python experiments/plato_20261126/p3_sae_and_multiling.py --part all
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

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
    apply_pca_procrustes,
    apply_procrustes,
    bootstrap_mean_ci,
    cka_linear_calibrated,
    faiss_exact_topk,
    fit_pca_procrustes,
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
JINA_ROPE_THETA = 250_000.0

FW120_PARQUET = Path("/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet")
FW500_JINA_DIR = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/train")
FW500_QWEN3_DIR = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/train")
MONET_RANDOM2M_DIR = Path("/data2/monet/random-2m")
MONET_SIGLIP2M_PATH = Path("/data2/monet/siglip-random-2m/substrate.f32.npy")
PCA768_PATH = Path("/data2/monet/random-dino-6m/pca768-model.npz")
FINEWEB2_GLOB = "/data/embeddings/fineweb2-*-chunked-500-jina-v5-nano/train"
FLORES_DIR = Path("/data2/latent-basemap-research/plato-20261126/cache/flores200")

P3A_TOTAL = 200_000
P3A_FIT = 100_000
P3A_VAL = 16_000
P3A_TEST = 84_000
P3A_QUERIES = 4_096
P3A_PASS_DELTA = 0.01  # +1.0 percentage point on [0, 1] scale
P3A_MATCHED_FEATURES = 16_384
P3A_MATCHED_TOPK = 32
P3A_MATCHED_EPOCHS = 40  # takeover: ~7.8K steps on 200K (12 epochs on 100K was ~1.2K steps)
P3A_MATCHED_BATCH = 1024
P3A_MATCHED_LR = 3e-4
P3A_SUBSAMPLE_N = 1_000
P3A_SUBSAMPLE_REPS = 20
P3A_SUBSAMPLE_K = 10
P3C_PCA_RANKS = (64, 128)


sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126.p0_audit import jina_contract_check, load_jina_pinned  # noqa: E402


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[P3]", *args, flush=True)


def _record_ledger(step: str, wall_s: float, *, is_gpu: bool = True, notes: str = "") -> None:
    gpu_h = (wall_s / 3600.0) if is_gpu else 0.0
    cpu_h = wall_s / 3600.0
    peak_gb = 0.0
    if is_gpu and torch.cuda.is_available():
        try:
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        except Exception:
            pass
    append_ledger(step=step, gpu_h=gpu_h, cpu_core_h=cpu_h, peak_vram_gb=peak_gb, disk_gib=0.0, notes=notes)


def pin_jina_rope_theta(model: Any, rope_theta: float = JINA_ROPE_THETA) -> None:
    """Pin EuroBERT rotary_emb.inv_freq to rope_theta=250_000.0 (matching P0 & May 2026 embeddings)."""
    auto_model = model[0].auto_model
    head_dim = int(getattr(auto_model.config, "head_dim", 64))
    dev = next(auto_model.parameters()).device
    inv = 1.0 / (float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=dev) / head_dim))
    auto_model.rotary_emb.inv_freq = inv


def analytic_mknn_calibrate(obs: float, k: int, n_pool: int) -> dict[str, Any]:
    """Exact analytic chance-null calibration for mKNN@k in pool size N: null = k / (N - 1)."""
    null_analytic = float(k) / float(max(n_pool - 1, 1))
    denom = max(1.0 - null_analytic, 1e-12)
    cal = max(0.0, (float(obs) - null_analytic) / denom)
    return {
        "raw": float(obs),
        "calibrated": float(cal),
        "null_analytic": float(null_analytic),
        "null_method": "analytic_k_over_n_minus_1",
        "k": int(k),
        "n_pool": int(n_pool),
    }


# ---------------------------------------------------------------------------
# Exact verified cached SAE loader + Matched 16K/TopK-32 SAE (S5 + #2)
# ---------------------------------------------------------------------------


def resolve_cached_sae_dir(repo_dir: Path, subdir: str = "64_128") -> Path:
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
    reconstructions without requiring training-only dependencies (`einops`, `simple_parsing`).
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

        assert W_enc.shape == (num_latents, d_in)
        assert b_enc.shape == (num_latents,)
        assert W_dec.shape == (num_latents, d_in)
        assert b_dec.shape == (d_in,)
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
        xc = x.to(self.W_enc.dtype)
        if self.input_mean is not None:
            xc = xc - self.input_mean
        pre = torch.relu(torch.nn.functional.linear(xc - self.b_dec, self.W_enc, self.b_enc))
        top_acts, top_indices = pre.topk(self.k, sorted=False)
        return top_acts, top_indices

    @torch.no_grad()
    def decode(self, top_acts: torch.Tensor, top_indices: torch.Tensor) -> torch.Tensor:
        y = (self.W_dec[top_indices] * top_acts.to(self.W_dec.dtype).unsqueeze(-1)).sum(dim=1) + self.b_dec
        if self.input_mean is not None:
            y = y + self.input_mean
        return y


def load_cached_sae(repo_dir: Path, device: str = "cpu", subdir: str = "64_128") -> CachedTopKSae:
    ckpt_dir = resolve_cached_sae_dir(repo_dir, subdir=subdir)
    return CachedTopKSae.load_from_disk(ckpt_dir, device=device)


class MatchedTopKSae(nn.Module):
    """Identical pure-PyTorch TopK SAE (F=16,384, k=32) for the matched P3a arm (S5 + #2)."""

    def __init__(self, d_in: int, num_latents: int = P3A_MATCHED_FEATURES, k: int = P3A_MATCHED_TOPK) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.num_latents = int(num_latents)
        self.k = int(k)
        self.sae_type = "TOPK_MATCHED"
        self.encoder = nn.Linear(self.d_in, self.num_latents, bias=True)
        nn.init.kaiming_uniform_(self.encoder.weight, a=math.sqrt(5))
        nn.init.zeros_(self.encoder.bias)
        self.W_dec = nn.Parameter(self.encoder.weight.detach().clone())
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))
        self.normalize_decoder_()

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        norms = self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)
        self.W_dec.data.div_(norms)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = torch.relu(self.encoder(x - self.b_dec))
        top_acts, top_indices = pre.topk(self.k, sorted=False)
        return top_acts, top_indices

    def decode(self, top_acts: torch.Tensor, top_indices: torch.Tensor) -> torch.Tensor:
        # Sparse gather-sum decode avoids allocating (B, 16384) scatter tensor during training & inference
        return (self.W_dec[top_indices] * top_acts.unsqueeze(-1)).sum(dim=1) + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        top_acts, top_indices = self.encode(x)
        x_hat = self.decode(top_acts, top_indices)
        return x_hat, top_acts, top_indices


def train_matched_topk_sae(
    x_fit: np.ndarray,
    x_val: np.ndarray,
    *,
    num_latents: int = P3A_MATCHED_FEATURES,
    k: int = P3A_MATCHED_TOPK,
    epochs: int = P3A_MATCHED_EPOCHS,
    batch_size: int = P3A_MATCHED_BATCH,
    lr: float = P3A_MATCHED_LR,
    device: str = "cuda",
    seed: int = 42,
) -> tuple[MatchedTopKSae, dict[str, Any]]:
    """Train identical F=16,384, k=32 TopK SAE via AdamW on centered 120-token embeddings."""
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    n_fit, d_in = x_fit.shape
    sae = MatchedTopKSae(d_in=d_in, num_latents=num_latents, k=k).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=0.0)

    x_fit_t = torch.from_numpy(np.ascontiguousarray(x_fit, dtype=np.float32)).to(device)
    x_val_t = torch.from_numpy(np.ascontiguousarray(x_val, dtype=np.float32)).to(device)
    val_var = float(((x_val_t - x_val_t.mean(dim=0, keepdim=True)) ** 2).sum().item())

    t0 = time.monotonic()
    last_train_mse = 0.0
    for ep in range(epochs):
        sae.train()
        perm = torch.from_numpy(np_rng.permutation(n_fit)).to(device=device, dtype=torch.long)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, n_fit, batch_size):
            xb = x_fit_t[perm[s : s + batch_size]]
            opt.zero_grad(set_to_none=True)
            x_hat, _, _ = sae(xb)
            loss = torch.nn.functional.mse_loss(x_hat, xb)
            loss.backward()
            opt.step()
            sae.normalize_decoder_()
            ep_loss += float(loss.item())
            n_batches += 1
        last_train_mse = ep_loss / max(n_batches, 1)

    sae.eval()
    with torch.no_grad():
        val_err_sq = 0.0
        fired = torch.zeros(num_latents, dtype=torch.bool, device=device)
        for s in range(0, len(x_val_t), batch_size):
            xb = x_val_t[s : s + batch_size]
            xh, ta, ti = sae(xb)
            val_err_sq += float(((xh - xb) ** 2).sum().item())
            fired[ti[ta > 0]] = True
        val_fvu = val_err_sq / max(val_var, 1e-12)
        dead_frac = float(1.0 - fired.float().mean().item())

    wall = time.monotonic() - t0
    del x_fit_t, x_val_t
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    info = {
        "d_in": int(d_in),
        "num_latents": int(num_latents),
        "k": int(k),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "final_train_mse": float(last_train_mse),
        "val_fvu": float(val_fvu),
        "val_dead_feature_frac": float(dead_frac),
        "train_wall_s": round(wall, 2),
    }
    return sae, info


@torch.no_grad()
def run_sae_batched(
    sae: nn.Module,
    x_np: np.ndarray,
    *,
    batch_size: int = 2048,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    n, k = top_acts.shape
    mask = top_acts > 0.0
    rows = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], (n, k))[mask]
    cols = top_indices.astype(np.int32)[mask]
    vals = np.ones(len(rows), dtype=np.float32) if binary else top_acts.astype(np.float32)[mask]
    mat = sp.csr_matrix((vals, (rows, cols)), shape=(n, num_latents), dtype=np.float32)
    mat.sum_duplicates()
    if l2_norm_rows and not binary:
        row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
        inv = np.where(row_norms > 1e-12, 1.0 / np.maximum(row_norms, 1e-12), 0.0).astype(np.float32)
        mat = (sp.diags(inv) @ mat).tocsr()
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
# P3a 0318-faithful N=1,000 x 20 subsamples evaluator (CPU-fast & exact!)
# ---------------------------------------------------------------------------


def evaluate_0318_subsamples_mknn10(
    dense_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    sparse_pairs: dict[str, tuple[sp.csr_matrix, sp.csr_matrix, str]],
    *,
    n_sub: int = P3A_SUBSAMPLE_N,
    n_reps: int = P3A_SUBSAMPLE_REPS,
    k: int = P3A_SUBSAMPLE_K,
    seed: int = 42,
) -> dict[str, Any]:
    """Score mKNN@10 on `n_reps` random subsamples of `n_sub` rows (faithful to 0318, S5)."""
    first_arr = next(iter(dense_pairs.values()))[0]
    n_total = len(first_arr)
    n_eff = min(int(n_sub), n_total)
    k_eff = min(int(k), n_eff - 1)
    rng = np.random.default_rng(seed)

    all_names = list(dense_pairs.keys()) + list(sparse_pairs.keys())
    rep_raw: dict[str, np.ndarray] = {nm: np.empty(n_reps, dtype=np.float64) for nm in all_names}
    rep_cal: dict[str, np.ndarray] = {nm: np.empty(n_reps, dtype=np.float64) for nm in all_names}
    self_idx = np.arange(n_eff, dtype=np.int64)

    for rep in range(n_reps):
        sub = np.sort(rng.choice(n_total, size=n_eff, replace=False))
        for nm, (xa, xb) in dense_pairs.items():
            sa = l2_normalize(xa[sub])
            sb = l2_normalize(xb[sub])
            sim_a = sa @ sa.T
            np.fill_diagonal(sim_a, -np.inf)
            nn_a = np.argpartition(-sim_a, k_eff - 1, axis=1)[:, :k_eff].astype(np.int32)
            sim_b = sb @ sb.T
            np.fill_diagonal(sim_b, -np.inf)
            nn_b = np.argpartition(-sim_b, k_eff - 1, axis=1)[:, :k_eff].astype(np.int32)
            raw = float(mknn_per_query(nn_a, nn_b, k_eff).mean())
            cal = analytic_mknn_calibrate(raw, k=k_eff, n_pool=n_eff)["calibrated"]
            rep_raw[nm][rep] = raw
            rep_cal[nm][rep] = cal

        for nm, (ca, cb, smetric) in sparse_pairs.items():
            sub_a = ca[sub]
            sub_b = cb[sub]
            nn_a = sparse_exact_topk(sub_a, sub_a, k=k_eff, metric=smetric, query_self_idx=self_idx, q_batch=n_eff)
            nn_b = sparse_exact_topk(sub_b, sub_b, k=k_eff, metric=smetric, query_self_idx=self_idx, q_batch=n_eff)
            raw = float(mknn_per_query(nn_a, nn_b, k_eff).mean())
            cal = analytic_mknn_calibrate(raw, k=k_eff, n_pool=n_eff)["calibrated"]
            rep_raw[nm][rep] = raw
            rep_cal[nm][rep] = cal

    summary_reps: dict[str, Any] = {}
    for nm in all_names:
        ci_r = bootstrap_mean_ci(rep_raw[nm], n_boot=1000, seed=seed)
        ci_c = bootstrap_mean_ci(rep_cal[nm], n_boot=1000, seed=seed)
        summary_reps[nm] = {
            "raw_mean": float(rep_raw[nm].mean()),
            "raw_std": float(rep_raw[nm].std(ddof=1)) if n_reps > 1 else 0.0,
            "raw_ci": [float(ci_r["ci_low"]), float(ci_r["ci_high"])],
            "calibrated_mean": float(rep_cal[nm].mean()),
            "calibrated_std": float(rep_cal[nm].std(ddof=1)) if n_reps > 1 else 0.0,
            "calibrated_ci": [float(ci_c["ci_low"]), float(ci_c["ci_high"])],
        }

    paired_vs_x_cent: dict[str, Any] = {}
    if "x_cent" in rep_cal:
        for nm in all_names:
            if nm == "x_cent":
                continue
            dci = paired_bootstrap_diff_ci(rep_cal[nm], rep_cal["x_cent"], n_boot=1000, seed=seed)
            paired_vs_x_cent[f"{nm}_minus_x_cent"] = {
                "diff_mean": float(dci["diff_mean"]),
                "ci_low": float(dci["ci_low"]),
                "ci_high": float(dci["ci_high"]),
                "ci_excludes_zero": bool(dci["ci_excludes_zero"]),
            }

    return {
        "protocol": "0318_faithful_subsamples",
        "n_subsample": int(n_eff),
        "n_reps": int(n_reps),
        "k": int(k_eff),
        "null_analytic": float(k_eff) / float(max(n_eff - 1, 1)),
        "representations": summary_reps,
        "paired_diff_vs_x_cent_across_reps": paired_vs_x_cent,
    }


# ---------------------------------------------------------------------------
# P3b geometry helpers: TwoNN ID, 15-NN hubness skewness, Spearman bootstrap
# ---------------------------------------------------------------------------


def estimate_twonn_id(x: np.ndarray, *, max_points: int = 2048, trim_frac: float = 0.10, seed: int = 42) -> float:
    n = len(x)
    if n < 10:
        return float("nan")
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_points, replace=False)
        pts = l2_normalize(np.asarray(x[idx], dtype=np.float32))
    else:
        pts = l2_normalize(np.asarray(x, dtype=np.float32))

    sim = np.clip(pts @ pts.T, -1.0, 1.0)
    d2 = np.maximum(0.0, 2.0 - 2.0 * sim)
    np.fill_diagonal(d2, np.inf)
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
    f_emp = np.arange(1, n_keep + 1, dtype=np.float64) / float(n_eff + 1)
    x_reg = np.log(mu_keep.astype(np.float64))
    y_reg = -np.log(np.maximum(1.0 - f_emp, 1e-12))
    denom = float(np.dot(x_reg, x_reg))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(x_reg, y_reg) / denom)


def compute_hubness_skewness(nn_indices: np.ndarray, n_nodes: int) -> float:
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
    corr = (za.T @ zb) / float(n)
    max_a_to_b = np.max(corr, axis=1)
    max_b_to_a = np.max(corr, axis=0)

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
    n = mat_a.shape[0]
    assert n == mat_b.shape[0]
    valid_ranks = [int(r) for r in ranks if r < min(mat_a.shape[0], mat_a.shape[1], mat_b.shape[1])]
    if not valid_ranks:
        return {"ranks": {}, "max_rank": 0}
    r_max = max(valid_ranks)

    def _left_singular_basis(m: np.ndarray | sp.spmatrix, k: int) -> np.ndarray:
        if sp.issparse(m):
            u, s, _ = svds(m.astype(np.float64), k=k, random_state=seed)
            order = np.argsort(-s)
            return np.ascontiguousarray(u[:, order], dtype=np.float64)
        arr = np.asarray(m, dtype=np.float64)
        arr = arr - arr.mean(axis=0, keepdims=True)
        if arr.shape[0] > arr.shape[1] * 2:
            gram = arr.T @ arr
            evals, evecs = np.linalg.eigh(gram)
            order = np.argsort(-evals)[:k]
            v = evecs[:, order]
            s = np.sqrt(np.maximum(evals[order], 1e-18))
            u = (arr @ v) / s[None, :]
            u, _ = np.linalg.qr(u)
            return u[:, :k]
        u, _, _ = np.linalg.svd(arr, full_matrices=False)
        return u[:, :k]

    ua = _left_singular_basis(mat_a, r_max)
    ub = _left_singular_basis(mat_b, r_max)
    gram_u = ua.T @ ub

    overlaps = {}
    for r in valid_ranks:
        sub = gram_u[:r, :r]
        overlaps[str(r)] = float(np.sum(sub * sub) / float(r))
    return {"max_rank": r_max, "overlap_by_r": overlaps}


# ---------------------------------------------------------------------------
# P3c parallel retrieval helpers (PCA-64, PCA-128, full-768; BOTH dev & devtest!)
# ---------------------------------------------------------------------------


def score_parallel_pair_retrieval(
    x_lang: np.ndarray,
    x_eng: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Score cross-lingual Recall@1, Recall@10, and mKNN@15 (exact analytic null) on parallel sentences."""
    xl = l2_normalize(np.asarray(x_lang, dtype=np.float32))
    xe = l2_normalize(np.asarray(x_eng, dtype=np.float32))
    n = len(xl)
    assert len(xe) == n

    sim = xl @ xe.T
    diag = np.diag(sim)

    ranks_l2e = np.sum(sim > diag[:, None], axis=1)
    r1_l2e = (ranks_l2e < 1).astype(np.float64)
    r10_l2e = (ranks_l2e < 10).astype(np.float64)

    ranks_e2l = np.sum(sim.T > diag[:, None], axis=1)
    r1_e2l = (ranks_e2l < 1).astype(np.float64)
    r10_e2l = (ranks_e2l < 10).astype(np.float64)

    r1_sym = 0.5 * (r1_l2e + r1_e2l)
    r10_sym = 0.5 * (r10_l2e + r10_e2l)

    k15 = min(15, n - 1)
    sim_ll = xl @ xl.T
    np.fill_diagonal(sim_ll, -np.inf)
    nn_l = np.argsort(-sim_ll, axis=1)[:, :k15].astype(np.int32)

    sim_ee = xe @ xe.T
    np.fill_diagonal(sim_ee, -np.inf)
    nn_e = np.argsort(-sim_ee, axis=1)[:, :k15].astype(np.int32)

    pq_mknn = mknn_per_query(nn_l, nn_e, k15)
    raw_mknn = float(np.mean(pq_mknn))
    cal_mknn = analytic_mknn_calibrate(raw_mknn, k=k15, n_pool=n)

    r1_ci = bootstrap_mean_ci(r1_sym, n_boot=1000, seed=seed)
    r10_ci = bootstrap_mean_ci(r10_sym, n_boot=1000, seed=seed)
    mknn_ci = bootstrap_mean_ci(pq_mknn, n_boot=1000, seed=seed)

    return {
        "n_sentences": int(n),
        "recall_at_1_l2e": float(r1_l2e.mean()),
        "recall_at_1_e2l": float(r1_e2l.mean()),
        "recall_at_1_sym": float(r1_sym.mean()),
        "recall_at_1_sym_ci": [float(r1_ci["ci_low"]), float(r1_ci["ci_high"])],
        "recall_at_10_l2e": float(r10_l2e.mean()),
        "recall_at_10_e2l": float(r10_e2l.mean()),
        "recall_at_10_sym": float(r10_sym.mean()),
        "recall_at_10_sym_ci": [float(r10_ci["ci_low"]), float(r10_ci["ci_high"])],
        "mknn_at_15": {**cal_mknn, "raw_ci": [float(mknn_ci["ci_low"]), float(mknn_ci["ci_high"])]},
    }


def evaluate_flores_conditions_for_lang(
    dev_lang: np.ndarray,
    dev_eng: np.ndarray,
    test_lang: np.ndarray,
    test_eng: np.ndarray,
    *,
    pca_ranks: tuple[int, ...] = P3C_PCA_RANKS,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit centering, PCA-{64,128} Procrustes, and full-d Procrustes on FLORES dev;
    score BOTH `dev` (fit) AND `devtest` (heldout) side-by-side to expose overfitting (#3)!
    """
    dl = l2_normalize(np.asarray(dev_lang, dtype=np.float32))
    de = l2_normalize(np.asarray(dev_eng, dtype=np.float32))
    tl = l2_normalize(np.asarray(test_lang, dtype=np.float32))
    te = l2_normalize(np.asarray(test_eng, dtype=np.float32))

    mu_l = dl.mean(axis=0, keepdims=True)
    mu_e = de.mean(axis=0, keepdims=True)
    dl_cent = l2_normalize(dl - mu_l)
    de_cent = l2_normalize(de - mu_e)
    tl_cent = l2_normalize(tl - mu_l)
    te_cent = l2_normalize(te - mu_e)

    arms: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        "raw": (dl, de, tl, te),
        "centered": (dl_cent, de_cent, tl_cent, te_cent),
    }

    # Regularized PCA-subspace Procrustes arms (rank in {64, 128} clamped to min(d, n))
    d_in = dl.shape[1]
    for r in pca_ranks:
        r_eff = min(int(r), d_in, len(dl))
        pm_r = fit_pca_procrustes(dl, de, rank=r_eff)
        arms[f"procrustes_pca{int(r)}"] = (
            l2_normalize(apply_pca_procrustes(dl, pm_r)),
            de,
            l2_normalize(apply_pca_procrustes(tl, pm_r)),
            te,
        )

    # Full-dimensional Procrustes arm (768-d on 997 pairs -> dev vs devtest reveals overfit!)
    pm_full = fit_procrustes(dl, de)
    arms["procrustes_full"] = (
        l2_normalize(apply_procrustes(dl, pm_full)),
        de,
        l2_normalize(apply_procrustes(tl, pm_full)),
        te,
    )

    out: dict[str, Any] = {}
    for arm_name, (a_dev_l, a_dev_e, a_test_l, a_test_e) in arms.items():
        dev_res = score_parallel_pair_retrieval(a_dev_l, a_dev_e, seed=seed)
        test_res = score_parallel_pair_retrieval(a_test_l, a_test_e, seed=seed)
        out[arm_name] = {
            "dev": dev_res,
            "devtest": test_res,
            "overfit_gap_recall_at_1_sym": float(dev_res["recall_at_1_sym"] - test_res["recall_at_1_sym"]),
            "overfit_gap_mknn_at_15_raw": float(dev_res["mknn_at_15"]["raw"] - test_res["mknn_at_15"]["raw"]),
        }
    return out


# ---------------------------------------------------------------------------
# Part 1: P3b — Per-Room Cross-Encoder Agreement Overlay
# ---------------------------------------------------------------------------


def _load_pca768(x1536: np.ndarray) -> np.ndarray:
    npz = np.load(PCA768_PATH)
    mean = np.ascontiguousarray(npz["mean"], dtype=np.float32)
    comps = np.ascontiguousarray(npz["components"], dtype=np.float32)
    out = np.empty((x1536.shape[0], comps.shape[1]), dtype=np.float32)
    for a in range(0, x1536.shape[0], 262144):  # takeover: blockwise (no 12 GB full f32 copy)
        b = min(x1536.shape[0], a + 262144)
        out[a:b] = l2_normalize((np.asarray(x1536[a:b], dtype=np.float32) - mean) @ comps)
    return out


def _load_fw1m_pair() -> tuple[np.ndarray, np.ndarray]:
    """takeover: P0's random 1M `ref` split of the 1.54M aligned rows (the pool behind P0's
    fw1m ceiling), not the first 1M rows of the shard prefixes."""
    from experiments.plato_20261126.p0_audit import gather_fw500_vectors, list_fw500_aligned_shards
    settings_, _ = load_frozen_settings()
    shards = list_fw500_aligned_shards(settings_)
    ref = np.load(OUT_ROOT / "p0" / "splits_fw500.npz")["ref"]
    return gather_fw500_vectors(shards, ref, "jina"), gather_fw500_vectors(shards, ref, "qwen3")


def _load_fw1m_pair_prefix_unused() -> tuple[np.ndarray, np.ndarray]:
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
    for p in cache_candidates:
        if p.exists():
            c = np.load(p).astype(np.float32)
            if c.shape == (k, x_a.shape[1]):
                log(f"Reusing cached centroids {p}")
                return l2_normalize(c)
    # takeover: no silent self-fit. P3b overlays must use P2's frozen room centroids.
    raise FileNotFoundError(f"P3b needs P2 room centroids (K={k}); none of {cache_candidates} exist with shape {(k, x_a.shape[1])}")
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
    n = len(x_a)
    rng = np.random.default_rng(seed)

    fit_idx = rng.choice(n, size=min(25_000, n // 4), replace=False)
    proc_model = fit_procrustes(x_b[fit_idx], x_a[fit_idx])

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
            sub_rows = rng.choice(r_rows, size=1500, replace=False) if len(r_rows) > 1500 else r_rows
            x_room = x_a[sub_rows]
            twonn = estimate_twonn_id(x_room, max_points=1500, seed=seed + r)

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

        overlay_path = p3_dir / f"overlay_{pair_id}_k{k}.json"
        cpath = p2_rooms_dir / f"{p2_centroid_prefix}_k{k}_s42.npy"
        import hashlib as _hl
        overlay_payload = {
            "centroids_path": str(cpath),
            "centroids_sha256": _hl.sha256(cpath.read_bytes()).hexdigest(),
            "hubness_definition": "skewness of 15-NN k-occurrence within a <=1,500-row subsample of the room",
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
    t0 = time.monotonic()
    p2_rooms_dir = out_root / "p2" / "rooms"
    p3_dir = out_root / "p3"
    p3_dir.mkdir(parents=True, exist_ok=True)
    k_list = [512, 1800]
    pairs_out: dict[str, Any] = {}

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

    m_dino = _load_pca768(np.load(MONET_RANDOM2M_DIR / "dino-substrate.f32.npy", mmap_mode="r"))
    m_siglip = l2_normalize(np.asarray(np.load(MONET_SIGLIP2M_PATH, mmap_mode="r"), dtype=np.float32))
    m_clip = l2_normalize(
        np.asarray(np.load(MONET_RANDOM2M_DIR / "clip-substrate.f32.npy", mmap_mode="r"), dtype=np.float32)
    )

    for pid, ea, eb, xa, xb, pref in [
        ("monet2m_dino_vs_siglip2", "DINOv2_PCA768", "SigLIP2_1152", m_dino, m_siglip, "monet2m_dino768"),
        ("monet2m_dino_vs_clip", "DINOv2_PCA768", "CLIP_512", m_dino, m_clip, "monet2m_dino768"),
        ("monet2m_clip_vs_siglip2", "CLIP_512", "SigLIP2_1152", m_clip, m_siglip, "monet2m_clip512"),
    ]:
        pairs_out[pid] = run_p3b_overlay_for_pair(
            pid, ea, eb, xa, xb, k_list, p2_rooms_dir, p3_dir, settings, settings_sha, p2_centroid_prefix=pref, seed=seed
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
# Part 2: P3a — Production (49K/98K) + Matched (16K/TopK-32) SAE Alignment
# ---------------------------------------------------------------------------


def _ensure_p3a_embeddings(out_root: Path, seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample 200K 120-token chunks & embed with MiniLM + Jina (rope_theta=250k pinned)."""
    cache_dir = out_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p_minilm = cache_dir / "p3a_fw120_200k_minilm.f16.npy"
    p_jina = cache_dir / "p3a_fw120_200k_jina_r250k.f16.npy"
    p_meta = cache_dir / "p3a_fw120_200k_meta.json"

    p_sel = cache_dir / "p3a_fw120_200k_selection.npz"
    if p_minilm.exists() and p_jina.exists() and p_meta.exists():
        meta_prev = json.loads(p_meta.read_text())
        assert p_sel.exists() and int(meta_prev.get("seed", -1)) == int(seed), "P3a cache lacks a matching selection manifest"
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
    sel = sel[rng.permutation(P3A_TOTAL)]
    all_texts = tbl.column("chunk_text").to_pylist()
    texts = [all_texts[int(i)] if (all_texts[int(i)] and all_texts[int(i)].strip()) else " " for i in sel]
    del all_texts, tbl
    # Index manifest: row ids into the parquet, in embedding order; splits are contiguous slices
    # fit [0,100K) val [100K,116K) test [116K,200K); queries = first 4,096 test rows.
    np.savez(p_sel, sel=sel.astype(np.int64), seed=np.int64(seed))

    trunc_rate = 0.0
    if not p_minilm.exists():
        t0 = time.monotonic()
        log("[P3a] Embedding 200K 120-token chunks with all-MiniLM-L6-v2 ...")
        with gpu_lease("p3a-embed-minilm", "P3a embed 200K 120-tok chunks with MiniLM"):
            model = SentenceTransformer(MINILM_MODEL_ID, device="cuda", local_files_only=True)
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
        log("[P3a] Embedding 200K 120-token chunks with jina-v5-nano (rope_theta=250k, raw text matching P0/SAE) ...")
        with gpu_lease("p3a-embed-jina-r250k", "P3a embed 200K 120-tok chunks with Jina v5 nano (rope_theta=250k)"):
            model = load_jina_pinned("cuda")  # fp32 + rope_theta=250k: P0's verified contract
            jina_check = jina_contract_check(model, load_frozen_settings()[0])
            log(f"[P3a] Jina contract check: {jina_check}")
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
        _record_ledger("p3a_embed_jina_r250k", time.monotonic() - t0, is_gpu=True, notes=f"n={P3A_TOTAL}, rope_theta=250k")

    meta = {
        "source_parquet": str(FW120_PARQUET),
        "n_total": P3A_TOTAL,
        "splits": {"fit": P3A_FIT, "val": P3A_VAL, "test": P3A_TEST, "queries": P3A_QUERIES},
        "minilm_truncation_rate_20k_audit": trunc_rate,
        "jina_rope_theta": JINA_ROPE_THETA,
        "jina_dtype": "float32",
        "jina_contract_check": locals().get("jina_check"),
        "selection_manifest": str(p_sel),
        "seed": seed,
    }
    p_meta.write_text(json.dumps(meta, indent=2) + "\n")
    return (
        l2_normalize(np.load(p_minilm).astype(np.float32)),
        l2_normalize(np.load(p_jina).astype(np.float32)),
        meta,
    )


def _evaluate_p3a_sae_arm(
    arm_tag: str,
    x_m_in: np.ndarray,
    x_j_in: np.ndarray,
    acts_m: np.ndarray,
    idx_m: np.ndarray,
    xhat_m: np.ndarray,
    n_lat_m: int,
    acts_j: np.ndarray,
    idx_j: np.ndarray,
    xhat_j: np.ndarray,
    n_lat_j: int,
    base_dense_cache: dict[str, Any],
    *,
    sl_fit: slice,
    sl_test: slice,
    q_local: np.ndarray,
    ks_eval: list[int],
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one SAE arm (`production_49k_98k` or `matched_16k_topk32`) on BOTH
    (a) 20 x N=1,000 subsamples (mKNN@10, 0318 faithful) and (b) full 84K test pool (analytic null).
    """
    k_max = max(ks_eval)
    n_test = P3A_TEST

    mu_m_hat = xhat_m[sl_fit].mean(axis=0, keepdims=True)
    mu_j_hat = xhat_j[sl_fit].mean(axis=0, keepdims=True)
    resid_m_all = x_m_in - xhat_m
    resid_j_all = x_j_in - xhat_j

    arm_dense_reps = {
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

    rep_results: dict[str, Any] = dict(base_dense_cache["rep_results"])
    per_query_mknn: dict[str, dict[int, np.ndarray]] = {
        k: dict(v) for k, v in base_dense_cache["per_query_mknn"].items()
    }

    for rname, (mf, jf, mt, jt) in arm_dense_reps.items():
        log(f"[P3a {arm_tag}] Scoring dense representation on 84K: {rname}")
        with gpu_lease(f"p3a-{arm_tag}-nn-{rname}", f"P3a {arm_tag} exact top-{k_max} {rname}"):
            _, ra_idx = faiss_exact_topk(mt[q_local], mt, k=k_max + 1, use_gpu=True)
            _, rb_idx = faiss_exact_topk(jt[q_local], jt, k=k_max + 1, use_gpu=True)
            pm = fit_procrustes(mf, jf)
            mt_dock = l2_normalize(apply_procrustes(mt[q_local], pm))
            _, rd_idx = faiss_exact_topk(mt_dock, jt, k=k_max + 1, use_gpu=True)

        nn_m = _strip_self(ra_idx, q_local, k_max)
        nn_j = _strip_self(rb_idx, q_local, k_max)
        nn_dock = _strip_self(rd_idx, q_local, k_max)

        rep_entry: dict[str, Any] = {"mknn": {}, "docking_minilm_to_jina": {}}
        per_query_mknn[rname] = {}
        for k in ks_eval:
            pq = mknn_per_query(nn_m, nn_j, k)
            per_query_mknn[rname][k] = pq
            cal = analytic_mknn_calibrate(float(pq.mean()), k=k, n_pool=n_test)
            ci = bootstrap_mean_ci(pq, n_boot=1000, seed=seed)
            rep_entry["mknn"][str(k)] = {**cal, "raw_ci": [float(ci["ci_low"]), float(ci["ci_high"])]}
            rep_entry["docking_minilm_to_jina"][str(k)] = {
                "vs_jina_truth": float(mknn_per_query(nn_dock, nn_j, k).mean()),
                "vs_minilm_truth": float(mknn_per_query(nn_dock, nn_m, k).mean()),
            }
        rep_results[rname] = rep_entry

    # Sparse CSR representations: L2 cosine primary + binary Jaccard secondary
    csr_m_cos = build_sparse_csr(acts_m[sl_test], idx_m[sl_test], n_lat_m, binary=False, l2_norm_rows=True)
    csr_j_cos = build_sparse_csr(acts_j[sl_test], idx_j[sl_test], n_lat_j, binary=False, l2_norm_rows=True)
    csr_m_bin = build_sparse_csr(acts_m[sl_test], idx_m[sl_test], n_lat_m, binary=True, l2_norm_rows=False)
    csr_j_bin = build_sparse_csr(acts_j[sl_test], idx_j[sl_test], n_lat_j, binary=True, l2_norm_rows=False)

    for sname, cm, cj, smetric in [
        ("a_sae_cos", csr_m_cos, csr_j_cos, "cosine"),
        ("a_sae_jaccard", csr_m_bin, csr_j_bin, "jaccard"),
    ]:
        log(f"[P3a {arm_tag}] Exact sparse top-{k_max} search on 84K for {sname} ({smetric}) ...")
        nn_m = sparse_exact_topk(cm[q_local], cm, k=k_max, metric=smetric, query_self_idx=q_local)
        nn_j = sparse_exact_topk(cj[q_local], cj, k=k_max, metric=smetric, query_self_idx=q_local)
        if sname == "a_sae_cos":
            sae_cos_nn = (nn_m, nn_j)
        rep_entry = {"metric": smetric, "mknn": {}}
        per_query_mknn[sname] = {}
        for k in ks_eval:
            pq = mknn_per_query(nn_m, nn_j, k)
            per_query_mknn[sname][k] = pq
            cal = analytic_mknn_calibrate(float(pq.mean()), k=k, n_pool=n_test)
            ci = bootstrap_mean_ci(pq, n_boot=1000, seed=seed)
            rep_entry["mknn"][str(k)] = {**cal, "raw_ci": [float(ci["ci_low"]), float(ci["ci_high"])]}
        rep_results[sname] = rep_entry

    # Paired query bootstrap diff CIs vs x_cent on full 84K pool (exact analytic null)
    paired_diffs: dict[str, Any] = {}
    for arm in ("a_sae_cos", "a_sae_jaccard", "x_hat_sae", "x_resid", "x_raw"):
        paired_diffs[f"{arm}_minus_x_cent"] = {}
        for k in ks_eval:
            null_k = float(k) / float(n_test - 1)
            denom = max(1.0 - null_k, 1e-12)
            cal_arm_pq = (per_query_mknn[arm][k] - null_k) / denom
            cal_base_pq = (per_query_mknn["x_cent"][k] - null_k) / denom
            dci = paired_bootstrap_diff_ci(cal_arm_pq, cal_base_pq, n_boot=1000, seed=seed)
            paired_diffs[f"{arm}_minus_x_cent"][str(k)] = {
                "diff_mean": float(dci["diff_mean"]),
                "ci_low": float(dci["ci_low"]),
                "ci_high": float(dci["ci_high"]),
                "ci_excludes_zero": bool(dci["ci_excludes_zero"]),
            }

    # (a) 0318-faithful 20 x N=1,000 subsamples evaluation (mKNN@10)
    log(f"[P3a {arm_tag}] Running 0318-faithful {P3A_SUBSAMPLE_REPS}x N={P3A_SUBSAMPLE_N} mKNN@{P3A_SUBSAMPLE_K} subsamples ...")
    sub1k_res = evaluate_0318_subsamples_mknn10(
        dense_pairs={
            "x_raw": base_dense_cache["test_dense"]["x_raw"],
            "x_cent": base_dense_cache["test_dense"]["x_cent"],
            "x_hat_sae": (arm_dense_reps["x_hat_sae"][2], arm_dense_reps["x_hat_sae"][3]),
            "x_resid": (arm_dense_reps["x_resid"][2], arm_dense_reps["x_resid"][3]),
        },
        sparse_pairs={
            "a_sae_cos": (csr_m_cos, csr_j_cos, "cosine"),
            "a_sae_jaccard": (csr_m_bin, csr_j_bin, "jaccard"),
        },
        n_sub=P3A_SUBSAMPLE_N,
        n_reps=P3A_SUBSAMPLE_REPS,
        k=P3A_SUBSAMPLE_K,
        seed=seed,
    )

    # Cross-model SAE feature correlation + top-r singular subspace overlap on 84K test split
    log(f"[P3a {arm_tag}] Computing cross-model SAE feature correlation & top-r singular subspace overlap ...")
    feat_corr = cross_model_sae_feature_correlation(csr_m_cos, csr_j_cos, max_active_features=2048, seed=seed)
    subspace_sae = top_r_singular_subspace_overlap(csr_m_cos, csr_j_cos, ranks=(16, 32, 64, 128, 256), seed=seed)

    # Decision rule on full 84K pool
    d_cos_15 = paired_diffs["a_sae_cos_minus_x_cent"]["15"]
    d_hat_15 = paired_diffs["x_hat_sae_minus_x_cent"]["15"]
    d_jac_15 = paired_diffs["a_sae_jaccard_minus_x_cent"]["15"]
    pass_cos = bool(d_cos_15["diff_mean"] >= P3A_PASS_DELTA and d_cos_15["ci_low"] > 0.0)
    pass_hat = bool(d_hat_15["diff_mean"] >= P3A_PASS_DELTA and d_hat_15["ci_low"] > 0.0)
    pass_jac = bool(d_jac_15["diff_mean"] >= P3A_PASS_DELTA and d_jac_15["ci_low"] > 0.0)

    # Control (takeover addition, plan rule 3): shuffled MiniLM<->Jina row pairing. Jina row pi(i)
    # is paired with MiniLM row i (pi permutes queries among queries and the rest among the rest),
    # Jina neighbor lists are relabelled through pi^-1, and the identical decision statistic is
    # recomputed. The rule must fail here.
    rng_c = np.random.default_rng(seed + 4242)
    n_q = len(q_local)
    pi = np.concatenate([rng_c.permutation(n_q), n_q + rng_c.permutation(n_test - n_q)]).astype(np.int64)
    pinv = np.empty_like(pi)
    pinv[pi] = np.arange(len(pi))
    def _ctrl_pq(nn_pair: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        nm, nj = nn_pair
        nj_shuf = pinv[np.asarray(nj, np.int64)[pi[:n_q]]]
        return mknn_per_query(nm, nj_shuf, 15)
    null15 = 15.0 / float(n_test - 1)
    c_cos = (_ctrl_pq(sae_cos_nn) - null15) / (1.0 - null15)
    c_cent = (_ctrl_pq(base_dense_cache["nn_lists"]["x_cent"]) - null15) / (1.0 - null15)
    dci_c = paired_bootstrap_diff_ci(c_cos, c_cent, n_boot=1000, seed=seed)
    ctrl_pass = bool(dci_c["diff_mean"] >= P3A_PASS_DELTA and dci_c["ci_low"] > 0.0)
    ctrl_block = {
        "ctrl_shuffled_pair_a_sae_cos_minus_x_cent_k15": {k_: float(dci_c[k_]) for k_ in ("diff_mean", "ci_low", "ci_high")},
        "ctrl_shuffled_pair_raw_mknn15": {"a_sae_cos": float((c_cos * (1 - null15) + null15).mean()), "x_cent": float((c_cent * (1 - null15) + null15).mean())},
        "ctrl_shuffled_pair_passes_rule": ctrl_pass,
    }

    fvu_m = float(np.sum(resid_m_all[sl_test] ** 2) / np.sum((x_m_in[sl_test] - x_m_in[sl_test].mean(0)) ** 2))
    fvu_j = float(np.sum(resid_j_all[sl_test] ** 2) / np.sum((x_j_in[sl_test] - x_j_in[sl_test].mean(0)) ** 2))

    return {
        "arm_tag": arm_tag,
        "sae_test_fvu": {"minilm": fvu_m, "jina": fvu_j},
        "eval_0318_subsamples_1k": sub1k_res,
        "eval_full_84k": {
            "representations": rep_results,
            "paired_bootstrap_diffs_vs_x_cent": paired_diffs,
        },
        "cross_model_feature_correlation": feat_corr,
        "singular_subspace_overlap_a_sae_cos": subspace_sae,
        "decision_84k": {
            # takeover: plan rule is on a_sae_cos ONLY; x_hat / jaccard are diagnostics (no 2nd chance)
            "passes_p3a_decision_rule": bool(pass_cos),
            "a_sae_cos_beats_x_cent_by_1pt_above_ci": pass_cos,
            "x_hat_sae_beats_x_cent_by_1pt_above_ci": pass_hat,
            "a_sae_jaccard_beats_x_cent_by_1pt_above_ci": pass_jac,
            "threshold_delta_mknn15": P3A_PASS_DELTA,
            "a_sae_cos_minus_x_cent_k15": d_cos_15,
            "x_hat_sae_minus_x_cent_k15": d_hat_15,
            "controls": ctrl_block,
        },
    }


def run_p3a(out_root: Path, settings: dict[str, Any], settings_sha: str, seed: int = 42) -> dict[str, Any]:
    """Execute P3a v2: Production (49K/98K) AND Matched (16K/TopK-32) SAEs on 120-token chunks."""
    t0 = time.monotonic()
    p3_dir = out_root / "p3"
    p3_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    x_m, x_j, embed_meta = _ensure_p3a_embeddings(out_root, seed=seed)
    assert len(x_m) == P3A_TOTAL and len(x_j) == P3A_TOTAL

    sl_fit = slice(0, P3A_FIT)
    sl_val = slice(P3A_FIT, P3A_FIT + P3A_VAL)
    sl_test = slice(P3A_FIT + P3A_VAL, P3A_TOTAL)
    q_local = np.arange(P3A_QUERIES, dtype=np.int64)
    k_prop = max(10, int(math.floor(0.001 * P3A_TEST)))  # 84
    ks_eval = sorted(set([15, 100, k_prop]))
    k_max = max(ks_eval)

    # Shared dense baselines (x_raw, x_cent) evaluated once on 84K test pool
    mu_m_raw = x_m[sl_fit].mean(axis=0, keepdims=True)
    mu_j_raw = x_j[sl_fit].mean(axis=0, keepdims=True)
    xm_cent_all = l2_normalize(x_m - mu_m_raw)
    xj_cent_all = l2_normalize(x_j - mu_j_raw)

    base_dense_reps = {
        "x_raw": (x_m[sl_fit], x_j[sl_fit], x_m[sl_test], x_j[sl_test]),
        "x_cent": (xm_cent_all[sl_fit], xj_cent_all[sl_fit], xm_cent_all[sl_test], xj_cent_all[sl_test]),
    }
    base_rep_results: dict[str, Any] = {}
    base_pq_mknn: dict[str, dict[int, np.ndarray]] = {}
    base_nn_lists: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rname, (mf, jf, mt, jt) in base_dense_reps.items():
        log(f"[P3a] Scoring shared dense baseline on 84K: {rname}")
        with gpu_lease(f"p3a-base-nn-{rname}", f"P3a dense baseline top-{k_max} {rname}"):
            _, ra_idx = faiss_exact_topk(mt[q_local], mt, k=k_max + 1, use_gpu=True)
            _, rb_idx = faiss_exact_topk(jt[q_local], jt, k=k_max + 1, use_gpu=True)
            pm = fit_procrustes(mf, jf)
            mt_dock = l2_normalize(apply_procrustes(mt[q_local], pm))
            _, rd_idx = faiss_exact_topk(mt_dock, jt, k=k_max + 1, use_gpu=True)

        nn_m = _strip_self(ra_idx, q_local, k_max)
        nn_j = _strip_self(rb_idx, q_local, k_max)
        nn_dock = _strip_self(rd_idx, q_local, k_max)
        base_nn_lists[rname] = (nn_m, nn_j)
        rep_entry: dict[str, Any] = {"mknn": {}, "docking_minilm_to_jina": {}}
        base_pq_mknn[rname] = {}
        for k in ks_eval:
            pq = mknn_per_query(nn_m, nn_j, k)
            base_pq_mknn[rname][k] = pq
            cal = analytic_mknn_calibrate(float(pq.mean()), k=k, n_pool=P3A_TEST)
            ci = bootstrap_mean_ci(pq, n_boot=1000, seed=seed)
            rep_entry["mknn"][str(k)] = {**cal, "raw_ci": [float(ci["ci_low"]), float(ci["ci_high"])]}
            rep_entry["docking_minilm_to_jina"][str(k)] = {
                "vs_jina_truth": float(mknn_per_query(nn_dock, nn_j, k).mean()),
                "vs_minilm_truth": float(mknn_per_query(nn_dock, nn_m, k).mean()),
            }
        base_rep_results[rname] = rep_entry

    base_cache = {
        "nn_lists": base_nn_lists,
        "rep_results": base_rep_results,
        "per_query_mknn": base_pq_mknn,
        "test_dense": {
            "x_raw": (x_m[sl_test], x_j[sl_test]),
            "x_cent": (xm_cent_all[sl_test], xj_cent_all[sl_test]),
        },
    }
    subspace_dense = top_r_singular_subspace_overlap(
        xm_cent_all[sl_test], xj_cent_all[sl_test], ranks=(16, 32, 64, 128, 256), seed=seed
    )

    # --- ARM 1: Production cached SAEs (MiniLM-49K k=64 vs Jina-98K k=64) ---
    log("[P3a] Arm 1 (production_49k_98k): running cached MiniLM-49K & Jina-98K SAEs ...")
    with gpu_lease("p3a-prod-sae-forward", "P3a production SAEs forward pass"):
        sae_m_prod = load_cached_sae(SAE_MINILM_REPO, device="cuda")
        sae_j_prod = load_cached_sae(SAE_JINA_REPO, device="cuda")
        acts_m_p, idx_m_p, xhat_m_p = run_sae_batched(sae_m_prod, x_m, device="cuda")
        acts_j_p, idx_j_p, xhat_j_p = run_sae_batched(sae_j_prod, x_j, device="cuda")
        prod_sae_info = {
            "minilm_sae": {"d_in": sae_m_prod.d_in, "num_latents": sae_m_prod.num_latents, "k": sae_m_prod.k, "type": sae_m_prod.sae_type},
            "jina_sae": {"d_in": sae_j_prod.d_in, "num_latents": sae_j_prod.num_latents, "k": sae_j_prod.k, "type": sae_j_prod.sae_type},
        }
        del sae_m_prod, sae_j_prod
        torch.cuda.empty_cache()

    arm_prod = _evaluate_p3a_sae_arm(
        "production_49k_98k",
        x_m,
        x_j,
        acts_m_p,
        idx_m_p,
        xhat_m_p,
        49152,
        acts_j_p,
        idx_j_p,
        xhat_j_p,
        98304,
        base_cache,
        sl_fit=sl_fit,
        sl_test=sl_test,
        q_local=q_local,
        ks_eval=ks_eval,
        seed=seed,
    )
    arm_prod["sae_info"] = prod_sae_info
    del acts_m_p, idx_m_p, xhat_m_p, acts_j_p, idx_j_p, xhat_j_p

    # --- ARM 2: Matched 16,384-feature TopK (k=32) SAEs trained identically on centered 120-tok fit split ---
    log("[P3a] Arm 2 (matched_16k_topk32): training/loading matched F=16384 k=32 TopK SAEs on centered 100K fit ...")
    ckpt_m_16k = cache_dir / "p3a_matched_sae16k_minilm.pt"
    ckpt_j_16k = cache_dir / "p3a_matched_sae16k_jina.pt"

    with gpu_lease("p3a-matched-sae16k-train-eval", "P3a train/run matched F=16384 k=32 TopK SAEs"):
        if ckpt_m_16k.exists():
            blob = torch.load(ckpt_m_16k, map_location="cuda", weights_only=False)
            sae_m_16k = MatchedTopKSae(384, P3A_MATCHED_FEATURES, P3A_MATCHED_TOPK).cuda()
            sae_m_16k.load_state_dict(blob["state_dict"])
            sae_m_16k.eval()
            info_m_16k = blob["train_info"]
        else:
            sae_m_16k, info_m_16k = train_matched_topk_sae(
                xm_cent_all, xm_cent_all[sl_val], device="cuda", seed=seed
            )  # plan v2: trained on the exact same 200K embeddings (0318 trains on the eval set)
            torch.save({"state_dict": sae_m_16k.cpu().state_dict(), "train_info": info_m_16k}, ckpt_m_16k)
            sae_m_16k.cuda().eval()

        if ckpt_j_16k.exists():
            blob = torch.load(ckpt_j_16k, map_location="cuda", weights_only=False)
            sae_j_16k = MatchedTopKSae(768, P3A_MATCHED_FEATURES, P3A_MATCHED_TOPK).cuda()
            sae_j_16k.load_state_dict(blob["state_dict"])
            sae_j_16k.eval()
            info_j_16k = blob["train_info"]
        else:
            sae_j_16k, info_j_16k = train_matched_topk_sae(
                xj_cent_all, xj_cent_all[sl_val], device="cuda", seed=seed
            )
            torch.save({"state_dict": sae_j_16k.cpu().state_dict(), "train_info": info_j_16k}, ckpt_j_16k)
            sae_j_16k.cuda().eval()

        acts_m_16, idx_m_16, xhat_m_16 = run_sae_batched(sae_m_16k, xm_cent_all, device="cuda")
        acts_j_16, idx_j_16, xhat_j_16 = run_sae_batched(sae_j_16k, xj_cent_all, device="cuda")
        del sae_m_16k, sae_j_16k
        torch.cuda.empty_cache()

    arm_matched = _evaluate_p3a_sae_arm(
        "matched_16k_topk32",
        xm_cent_all,
        xj_cent_all,
        acts_m_16,
        idx_m_16,
        xhat_m_16,
        P3A_MATCHED_FEATURES,
        acts_j_16,
        idx_j_16,
        xhat_j_16,
        P3A_MATCHED_FEATURES,
        base_cache,
        sl_fit=sl_fit,
        sl_test=sl_test,
        q_local=q_local,
        ks_eval=ks_eval,
        seed=seed,
    )
    arm_matched["sae_info"] = {"minilm_16k": info_m_16k, "jina_16k": info_j_16k}

    wall = time.monotonic() - t0
    _record_ledger(
        "p3a_sae_alignment_v2",
        wall,
        is_gpu=True,
        notes=(
            f"prod_pass={arm_prod['decision_84k']['passes_p3a_decision_rule']}, "
            f"matched_pass={arm_matched['decision_84k']['passes_p3a_decision_rule']}"
        ),
    )
    out = {
        "experiment": "P3a_sae_vs_dense_120tok",
        "plan_version": "v2_with_matched_16k_topk32_and_0318_subsamples",
        "type": "DecisionTest",
        "embed_meta": embed_meta,
        "k_proportional_01pct": k_prop,
        "singular_subspace_overlap_x_cent_dense": subspace_dense,
        "arms": {
            "production_49k_98k": arm_prod,
            "matched_16k_topk32": arm_matched,
        },
        # Top-level pointers for table generator convenience
        "decision_production_84k": arm_prod["decision_84k"],
        "decision_matched_16k_84k": arm_matched["decision_84k"],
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
# Part 3: P3c — Regularized FLORES-200 (dev + devtest) + Descriptive FineWeb2
# ---------------------------------------------------------------------------


def load_flores_manifest(flores_dir: Path = FLORES_DIR) -> dict[str, Any]:
    mpath = flores_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"FLORES-200 manifest missing at {mpath}")
    return json.loads(mpath.read_text())


def _ensure_flores_embeddings(out_root: Path, manifest: dict[str, Any]) -> dict[str, np.ndarray]:
    """Embed all 20 FineWeb2 languages + eng_Latn FLORES dev & devtest with jina-v5-nano (rope_theta=250k)."""
    cache_path = out_root / "cache" / "p3c_flores200_jina_r250k.npz"
    if cache_path.exists():
        npz = np.load(cache_path)
        return {k: npz[k].astype(np.float32) for k in npz.files}

    from sentence_transformers import SentenceTransformer

    fw2_to_flores: dict[str, str] = manifest["fineweb2_to_flores"]
    anchor = manifest["anchor_lang"]
    flores_codes = sorted(set(fw2_to_flores.values()) | {anchor})

    arrays: dict[str, np.ndarray] = {}
    t0 = time.monotonic()
    log(f"[P3c] Embedding FLORES-200 dev+devtest for {len(flores_codes)} languages with jina-v5-nano (rope_theta=250k) ...")
    with gpu_lease("p3c-embed-flores200-r250k", "P3c embed FLORES-200 dev+devtest with Jina v5 nano (rope_theta=250k)"):
        model = load_jina_pinned("cuda")  # fp32 + rope_theta=250k: P0's verified contract
        arrays_check = jina_contract_check(model, load_frozen_settings()[0])
        log(f"[P3c] Jina contract check: {arrays_check}")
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
    _record_ledger("p3c_embed_flores200_r250k", time.monotonic() - t0, is_gpu=True, notes=f"n_langs={len(flores_codes)}, rope_theta=250k")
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
        q_indices.append(offset + np.sort(rng.choice(n_per_lang_pool, size=q_per_lang, replace=False)).astype(np.int64))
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
        ci = bootstrap_mean_ci(same_lang_pq, n_boot=1000, seed=seed)
        per_lang = {lang: float(same_lang_pq[q_langs == lid].mean()) for lid, lang in enumerate(langs)}
        cond_results[cname] = {
            "overall_same_lang_15nn_share": float(same_lang_pq.mean()),
            "overall_ci": [float(ci["ci_low"]), float(ci["ci_high"])],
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
    """Execute P3c v2: FLORES-200 PCA-{64,128} & full Procrustes (dev beside devtest) + descriptive FineWeb2."""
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
        log(f"[P3c] Evaluating FLORES-200 (dev + devtest, PCA-64/128/full): {fw2_lang} ({fl_code}) <-> {anchor}")
        per_lang[fw2_lang] = {
            "flores_code": fl_code,
            **evaluate_flores_conditions_for_lang(
                embs[f"dev_{fl_code}"],
                dev_en,
                embs[f"devtest_{fl_code}"],
                test_en,
                pca_ranks=P3C_PCA_RANKS,
                seed=seed,
            ),
        }

    # Aggregate means across all 20 FineWeb2 languages for BOTH dev AND devtest!
    arm_names = ("raw", "centered", "procrustes_pca64", "procrustes_pca128", "procrustes_full")
    agg: dict[str, Any] = {}
    for arm in arm_names:
        agg[arm] = {}
        for split in ("dev", "devtest"):
            agg[arm][split] = {
                "mean_recall_at_1_sym": float(np.mean([v[arm][split]["recall_at_1_sym"] for v in per_lang.values()])),
                "mean_recall_at_10_sym": float(np.mean([v[arm][split]["recall_at_10_sym"] for v in per_lang.values()])),
                "mean_mknn_at_15_raw": float(np.mean([v[arm][split]["mknn_at_15"]["raw"] for v in per_lang.values()])),
                "mean_mknn_at_15_cal": float(np.mean([v[arm][split]["mknn_at_15"]["calibrated"] for v in per_lang.values()])),
            }
        agg[arm]["mean_overfit_gap_r1"] = float(
            agg[arm]["dev"]["mean_recall_at_1_sym"] - agg[arm]["devtest"]["mean_recall_at_1_sym"]
        )

    # Pooled 21-language FLORES devtest same-language 15-NN share across all 5 arms
    fl_codes_all = [anchor] + [fw2_to_flores[l] for l in sorted(fw2_to_flores.keys())]
    n_test = len(test_en)
    pooled_arms: dict[str, list[np.ndarray]] = {arm: [] for arm in arm_names}
    pooled_lids = []
    for lid, flc in enumerate(fl_codes_all):
        dl, tl = embs[f"dev_{flc}"], embs[f"devtest_{flc}"]
        pooled_arms["raw"].append(tl)
        pooled_arms["centered"].append(l2_normalize(tl - dl.mean(axis=0, keepdims=True)))
        if flc == anchor:
            for r in P3C_PCA_RANKS:
                pooled_arms[f"procrustes_pca{r}"].append(tl)
            pooled_arms["procrustes_full"].append(tl)
        else:
            for r in P3C_PCA_RANKS:
                pm_r = fit_pca_procrustes(dl, dev_en, rank=min(r, dl.shape[1], len(dl)))
                pooled_arms[f"procrustes_pca{r}"].append(l2_normalize(apply_pca_procrustes(tl, pm_r)))
            pm_f = fit_procrustes(dl, dev_en)
            pooled_arms["procrustes_full"].append(l2_normalize(apply_procrustes(tl, pm_f)))
        pooled_lids.append(np.full(n_test, lid, dtype=np.int16))
    lids_21 = np.concatenate(pooled_lids)
    pooled_summary: dict[str, Any] = {}
    for arm in arm_names:
        mat = np.concatenate(pooled_arms[arm], axis=0)
        sim = mat @ mat.T
        np.fill_diagonal(sim, -np.inf)
        nn15 = np.argpartition(-sim, 14, axis=1)[:, :15]
        pooled_summary[arm] = {"same_lang_15nn_share_parallel_21langs": float((lids_21[nn15] == lids_21[:, None]).mean())}

    log("[P3c] Running descriptive 20-language FineWeb2 chunk-map diagnostic (non-causal) ...")
    fw2_desc = _run_descriptive_fineweb2_check(fw2_to_flores, embs, seed=seed)

    wall = time.monotonic() - t0
    _record_ledger("p3c_multilingual_v2", wall, is_gpu=True, notes=f"n_langs={len(fw2_to_flores)}, rope_theta=250k")
    out = {
        "experiment": "P3c_multilingual_alignment",
        "plan_version": "v2_regularized_pca64_128_and_dev_vs_devtest",
        "type": "Measurement",
        "citation_framing": (
            "Inspired by 0319 (LLM hidden-state multilingual alignment); applied here as a "
            "hypothesis on a multilingual retrieval embedding model (jina-v5-nano, rope_theta=250k)."
        ),
        "jina_rope_theta": JINA_ROPE_THETA,
        "flores_manifest": {
            "path": str(FLORES_DIR / "manifest.json"),
            "anchor_lang": anchor,
            "n_dev": int(manifest["n_dev"]),
            "n_devtest": int(manifest["n_devtest"]),
            "n_fineweb2_langs": len(fw2_to_flores),
        },
        "causal_parallel_flores200": {
            "descriptive_non_causal": False,
            "arms": list(arm_names),
            "aggregate_20_langs_dev_and_devtest": agg,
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
    """Validate all P3 v2 paths, CPU-load both cached SAEs, instantiate matched 16K SAE, check FLORES-200."""
    sae_m = load_cached_sae(SAE_MINILM_REPO, device="cpu")
    sae_j = load_cached_sae(SAE_JINA_REPO, device="cpu")
    manifest = load_flores_manifest()
    fw2_dirs = sorted(glob.glob(FINEWEB2_GLOB))

    checks = {
        "sae_minilm": {"d_in": sae_m.d_in, "num_latents": sae_m.num_latents, "k": sae_m.k, "type": sae_m.sae_type},
        "sae_jina": {"d_in": sae_j.d_in, "num_latents": sae_j.num_latents, "k": sae_j.k, "type": sae_j.sae_type},
        "p3a_matched_sae_spec": {
            "num_latents": P3A_MATCHED_FEATURES,
            "k": P3A_MATCHED_TOPK,
            "epochs": P3A_MATCHED_EPOCHS,
            "subsamples_0318": {"n_sub": P3A_SUBSAMPLE_N, "n_reps": P3A_SUBSAMPLE_REPS, "k": P3A_SUBSAMPLE_K},
        },
        "p3c_arms": ["raw", "centered", "procrustes_pca64", "procrustes_pca128", "procrustes_full"],
        "p3c_reports_dev_and_devtest": True,
        "jina_rope_theta": JINA_ROPE_THETA,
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
        "plan_version": "v2_post_primary_source_review",
        "settings_sha256": settings_sha,
        "checks": checks,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plato Campaign P3 (v2): Overlays, SAE Alignment, Multilingual")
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
    from plato_settings import assert_settings_constants
    assert_settings_constants(settings, {
        "p3a.n_chunks_120tok": P3A_TOTAL, "p3a.n_fit": P3A_FIT, "p3a.n_val": P3A_VAL, "p3a.n_test": P3A_TEST,
        "p3a.n_queries": P3A_QUERIES, "p3a.rule_min_lift_pts": 100.0 * P3A_PASS_DELTA,
        "p3a.matched_features": P3A_MATCHED_FEATURES, "p3a.matched_topk": P3A_MATCHED_TOPK,
        "p3a.matched_epochs": P3A_MATCHED_EPOCHS, "p3a.matched_batch": P3A_MATCHED_BATCH, "p3a.matched_lr": P3A_MATCHED_LR,
        "p3a.subsample_n": P3A_SUBSAMPLE_N, "p3a.subsample_reps": P3A_SUBSAMPLE_REPS, "p3a.subsample_k": P3A_SUBSAMPLE_K,
        "p3a.jina_rope_theta": JINA_ROPE_THETA, "p3c.pca_ranks": list(P3C_PCA_RANKS),
        "p3b.room_ks": [512, 1800],
    }, context="P3")
    log(f"settings_sha256={settings_sha}")
    seed = int(settings.get("seed", 42))
    parts = ["p3b", "p3a", "p3c"] if args.part == "all" else [args.part]
    summary: dict[str, Any] = {"experiment": "P3_sae_and_multiling", "plan_version": "v2", "parts_run": parts}

    if "p3b" in parts:
        summary["p3b"] = run_p3b(out_root, settings, settings_sha, seed=seed)
    if "p3a" in parts:
        summary["p3a"] = run_p3a(out_root, settings, settings_sha, seed=seed)
    if "p3c" in parts:
        summary["p3c"] = run_p3c(out_root, settings, settings_sha, seed=seed)

    write_json_result(out_root / "p3" / "p3_summary.json", summary, settings, settings_sha)
    log("P3 v2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
