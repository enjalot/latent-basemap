"""Plato Campaign — Experiment P5-pre: Zero-Training Linear Ceiling & Gate for Good-View Text JEPA.

Tests whether *any* linear map (centered orthogonal Procrustes or tuned L2 ridge regression) from
cached pretrained text encoders (`Qwen3-Embedding-0.6B`, `jina-v5-nano`, or an optional released
`prh-proof` text-JEPA checkpoint) into frozen `DINOv2 PCA-768` can interleave images and captions
at consistent-domain MONET scale (`N = 10K` and `N = 100K` heldout pairs), alongside dual-encoder
multimodal baselines (`siglip2-raw`, `siglip2-centered`, `neomme-centered`) and a shuffled-pair
negative control (`ctrl-shuffled-dino-qwen3-procrustes`).

Usage:
    /data/venvs/latent-basemap/bin/python p5_pre_linear_ceiling.py --dry-run
    /data/venvs/latent-basemap/bin/python p5_pre_linear_ceiling.py --skip-maps
    /data/venvs/latent-basemap/bin/python p5_pre_linear_ceiling.py
"""
from __future__ import annotations

import argparse
import inspect
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Ensure sibling campaign modules are importable regardless of cwd.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from plato_settings import (  # noqa: E402
    OUT_ROOT,
    append_ledger,
    gpu_lease,
    load_frozen_settings,
    write_json_result,
)
from plato_metrics import (  # noqa: E402
    apply_procrustes,
    apply_ridge_rescaled,
    bootstrap_mean_ci,
    faiss_exact_topk,
    fit_procrustes,
    fit_ridge_rescaled,
    l2_normalize,
    mknn_calibrated,
)

# Verified on-disk MONET & model paths.
MONET_PAIRS_PARQUET = Path("/data2/monet/neomme-pairs-250k/pairs.parquet")
MONET_NEOMME_DIR = Path("/data2/monet/neomme-pairs-500k")
MONET_POOL20M_DIR = Path("/data2/monet/pool-20m")
MONET_PCA768_PATH = Path("/data2/monet/random-dino-6m/pca768-model.npz")
CUML_PY = Path("/data/latent-basemap/cuml_py")

MODEL_JINA = "jinaai/jina-embeddings-v5-text-nano-retrieval"
MODEL_QWEN3 = "Qwen/Qwen3-Embedding-0.6B"
MODEL_SIGLIP2 = "google/siglip2-so400m-patch16-256"

SPLIT_SEED = 20261126
N_TRAIN = 100_000
N_VAL = 16_000
N_TEST = 100_000
N_TEST_SMALL = 10_000
RIDGE_ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0)
MAP_3D_TRIGGER_THRESHOLD = 0.05    # #1: skip all 36 joint 3D maps unless an arm exceeds 5.0% at k=15, N=100K ambient
JINA_ROPE_THETA_PIN = 250_000.0    # Matches May 2026 transformers 4.57 EuroBERT rope_theta used across campaign

# #8: Florence-2 boilerplate opening-phrase regex (strips "The image shows ...", "This image depicts ...", etc.)
FLORENCE2_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"the\s+image\s+(?:shows|is|depicts|features|captures|presents|displays|contains)\b|"
    r"this\s+(?:image|photo|photograph|picture|illustration|drawing|painting)\s+"
    r"(?:shows|is|depicts|features|captures|presents|displays|contains)\b|"
    r"in\s+this\s+(?:image|photo|photograph|picture),?\s*(?:we\s+(?:can\s+)?see\b)?"
    r")\s*",
    re.IGNORECASE,
)

SEPARATE_ENCODER_LINEAR_ARMS = (
    "dino + qwen3-procrustes",
    "dino + qwen3-ridge",
    "dino + jina-procrustes",
    "dino + jina-ridge",
    "dino + prh-proof-jepa-procrustes",
)


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[p5-pre]", *args, flush=True)


# ---------------------------------------------------------------------------
# Helpers wrapping shared plato_settings / plato_metrics contracts
# ---------------------------------------------------------------------------
def _safe_load_frozen_settings() -> tuple[dict[str, Any], str]:
    """Load frozen settings and sha256 (or build defaults in --dry-run if not frozen yet)."""
    doc, sha = load_frozen_settings()  # takeover: no silent unfrozen fallback, ever
    return dict(doc), str(sha)


def _record_ledger(
    step: str,
    wall_s: float,
    gpu_used: bool = False,
    peak_vram_gb: float = 0.0,
    disk_gib: float = 0.0,
    notes: str = "",
) -> None:
    """Append an accounting record matching `plato_settings.append_ledger`."""
    gpu_h = (wall_s / 3600.0) if gpu_used else 0.0
    cpu_core_h = (wall_s / 3600.0) * 4.0
    append_ledger(
        step=step,
        gpu_h=gpu_h,
        cpu_core_h=cpu_core_h,
        peak_vram_gb=peak_vram_gb,
        disk_gib=disk_gib,
        notes=notes,
    )


def _safe_bootstrap_mean_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Call `plato_metrics.bootstrap_mean_ci` and return compact `{mean, ci_low, ci_high, n}`."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    res = bootstrap_mean_ci(arr, n_boot=n_resamples, seed=seed)
    return {
        "mean": float(res["mean"]),
        "ci_low": float(res["ci_low"]),
        "ci_high": float(res["ci_high"]),
        "n": int(len(arr)),
    }


def bootstrap_median_ci(
    values: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Query bootstrap 95% CI for the median (e.g. median matched-caption rank)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"median": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    meds = np.empty(n_resamples, dtype=np.float64)
    chunk = max(1, min(n_resamples, (8 * 1024 * 1024) // max(n, 1)))
    for a in range(0, n_resamples, chunk):
        b = min(n_resamples, a + chunk)
        idx = rng.integers(0, n, size=(b - a, n))
        meds[a:b] = np.median(arr[idx], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return {"median": float(np.median(arr)), "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def _call_faiss_topk(Q: np.ndarray, R: np.ndarray, k: int, use_gpu: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Call `plato_metrics.faiss_exact_topk` and return `(indices int64 [nq, k], sims float32 [nq, k])`."""
    Qf = np.ascontiguousarray(Q, dtype=np.float32)
    Rf = np.ascontiguousarray(R, dtype=np.float32)
    sims, idx = faiss_exact_topk(Qf, Rf, k, use_gpu=use_gpu)
    return np.asarray(idx, dtype=np.int64), np.asarray(sims, dtype=np.float32)


def _call_fit_apply_procrustes(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_eval: np.ndarray,
) -> np.ndarray:
    """Fit centered orthogonal Procrustes (B -> A) via `plato_metrics` and return L2-normalized predictions."""
    model = fit_procrustes(X_train, Y_train)
    return np.asarray(apply_procrustes(X_eval, model, renorm=True), dtype=np.float32)


def _call_fit_apply_ridge_tuned(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_eval: np.ndarray,
    alphas: tuple[float, ...] = RIDGE_ALPHAS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select L2 ridge alpha on validation split via `plato_metrics.fit_ridge_rescaled`, then map X_eval."""
    model = fit_ridge_rescaled(X_train, Y_train, X_val, Y_val, alphas=alphas)
    Y_eval_hat = np.asarray(apply_ridge_rescaled(X_eval, model, renorm=True), dtype=np.float32)
    info = {
        "best_alpha": float(model["best_alpha"]),
        "val_matched_cosine": round(float(model["best_val_cos"]), 6),
        "val_grid": {str(k): round(float(v), 6) for k, v in model.get("val_cos_by_alpha", {}).items()},
    }
    return Y_eval_hat, info


# ---------------------------------------------------------------------------
# MONET 250K pair-ID join & frozen DINOv2 PCA-768 projection (CPU-only!)
# ---------------------------------------------------------------------------
def join_monet_pairs_to_pool20m(
    pairs_parquet: Path = MONET_PAIRS_PARQUET,
    pool_id_path: Path = MONET_POOL20M_DIR / "id.npy",
    neomme_ids_json: Path | None = MONET_NEOMME_DIR / "ids.json",
    chunk_size: int = 2_000_000,
) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Join MONET `neomme-pairs-250k/pairs.parquet` rows to `pool-20m/id.npy` by exact string ID.

    Verified on disk (2026-11-26):
      - pairs.parquet has 250,000 unique `id: string` rows (exact 1:1 order with neomme-pairs-500k/ids.json)
      - pool-20m/id.npy has 19,344,847 unsorted `<U20` rows
      - Exact match rate = 250,000 / 250,000 (100.0000%), 0 duplicates (~3.2s on CPU).
    """
    t0 = time.monotonic()
    tbl = pq.read_table(pairs_parquet, columns=["id"])
    pair_ids = tbl["id"].to_pylist()
    n_pairs = len(pair_ids)
    target_map: dict[str, int] = {str(pid): i for i, pid in enumerate(pair_ids)}
    if len(target_map) != n_pairs:
        raise ValueError(f"Duplicate IDs in {pairs_parquet}: {len(target_map)} unique vs {n_pairs} rows")

    ids_json_exact_match: bool | None = None
    if neomme_ids_json is not None and neomme_ids_json.exists():
        meta_ids = json.loads(neomme_ids_json.read_text(encoding="utf-8"))["ids"]
        ids_json_exact_match = (meta_ids == pair_ids)
        if not ids_json_exact_match:
            raise AssertionError(
                f"Order mismatch between {pairs_parquet} and {neomme_ids_json}!"
            )

    pool_ids = np.load(pool_id_path, mmap_mode="r")
    n_pool = len(pool_ids)
    pool_idx = np.full(n_pairs, -1, dtype=np.int64)
    dup_hits = 0

    for start in range(0, n_pool, chunk_size):
        end = min(start + chunk_size, n_pool)
        sl = pool_ids[start:end]
        sl_list = [x.decode("utf-8") for x in sl] if sl.dtype.kind == "S" else sl.tolist()
        for off, pid in enumerate(sl_list):
            p_i = target_map.get(pid)
            if p_i is not None:
                if pool_idx[p_i] != -1:
                    dup_hits += 1
                else:
                    pool_idx[p_i] = start + off

    matched = int((pool_idx >= 0).sum())
    if matched != n_pairs or dup_hits != 0:
        raise AssertionError(
            f"MONET pair-ID join failed: matched={matched}/{n_pairs}, dup_hits={dup_hits}"
        )

    # Spot-check first/mid/last joined IDs directly against pool_ids.
    for check_i in (0, n_pairs // 2, n_pairs - 1):
        p_str = str(pool_ids[pool_idx[check_i]])
        if p_str != pair_ids[check_i]:
            raise AssertionError(f"Join verification failed at row {check_i}: {p_str} != {pair_ids[check_i]}")

    stats = {
        "n_pairs": n_pairs,
        "n_pool": n_pool,
        "matched": matched,
        "match_rate": round(matched / max(n_pairs, 1), 6),
        "duplicate_hits": dup_hits,
        "neomme_ids_json_exact_order_match": ids_json_exact_match,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    return pool_idx, pair_ids, stats


def apply_frozen_dino_pca768(
    X1536: np.ndarray,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
) -> np.ndarray:
    """Apply frozen MONET PCA-768: center by frozen mean, project onto (1536, 768), L2-normalize."""
    X = np.asarray(X1536, dtype=np.float32)
    proj = (X - pca_mean[None, :]) @ pca_components
    return np.asarray(l2_normalize(proj), dtype=np.float32)


def load_or_build_monet_dino_pca768(cache_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Join MONET 250K pairs to pool-20m DINOv2-1536 and project through frozen PCA-768."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_path = cache_dir / "monet250k_pool20m_idx.i64.npy"
    p2_idx_path = cache_dir / "monet250k_pool20m_row_idx.i64.npy"
    pca_out_path = cache_dir / "monet250k_dino_pca768.f16.npy"
    meta_path = cache_dir / "monet250k_join_meta.json"

    if pca_out_path.exists() and (idx_path.exists() or p2_idx_path.exists()):
        use_idx = idx_path if idx_path.exists() else p2_idx_path
        pool_idx = np.load(use_idx)
        dino_pca = np.asarray(np.load(pca_out_path), dtype=np.float32)
        dino_pca = np.asarray(l2_normalize(dino_pca), dtype=np.float32)
        assert dino_pca.shape == (250_000, 768), dino_pca.shape
        if meta_path.exists():
            join_stats = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            join_stats = {"n_pairs": int(len(pool_idx)), "matched": int(len(pool_idx)), "match_rate": 1.0, "reused_p2_cache": True}
        log(f"Loaded cached MONET 250K DINO PCA-768: shape={dino_pca.shape}")
        return dino_pca, pool_idx, join_stats

    pool_idx, _, join_stats = join_monet_pairs_to_pool20m()
    np.save(idx_path, pool_idx)

    pca_npz = np.load(MONET_PCA768_PATH)
    pca_mean = np.ascontiguousarray(pca_npz["mean"], dtype=np.float32)
    pca_components = np.ascontiguousarray(pca_npz["components"], dtype=np.float32)
    assert pca_mean.shape == (1536,) and pca_components.shape == (1536, 768)

    pool_dino = np.load(MONET_POOL20M_DIR / "dino1536.f16.npy", mmap_mode="r")
    n = len(pool_idx)
    dino_pca = np.empty((n, 768), dtype=np.float32)
    t0 = time.monotonic()
    chunk = 25_000
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        raw = np.asarray(pool_dino[pool_idx[a:b]], dtype=np.float32)
        dino_pca[a:b] = apply_frozen_dino_pca768(raw, pca_mean, pca_components)
    np.save(pca_out_path, dino_pca.astype(np.float16))
    join_stats["pca768_wall_s"] = round(time.monotonic() - t0, 2)
    meta_path.write_text(json.dumps(join_stats, indent=2) + "\n", encoding="utf-8")
    log(f"Built & cached MONET 250K DINO PCA-768 ({n:,} rows) in {join_stats['pca768_wall_s']}s")
    return dino_pca, pool_idx, join_stats


# ---------------------------------------------------------------------------
# Disjoint split (100K train / 16K val / 100K heldout test; 10K nested prefix)
# ---------------------------------------------------------------------------
def build_or_load_split(
    n_total: int,
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    n_test: int = N_TEST,
    n_test_small: int = N_TEST_SMALL,
    seed: int = SPLIT_SEED,
    save_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Create or load strictly disjoint train / val / test_100k (with nested test_10k) indices."""
    if n_train + n_val + n_test > n_total:
        raise ValueError(f"Requested {n_train}+{n_val}+{n_test} > n_total={n_total}")
    if n_test_small > n_test:
        raise ValueError(f"n_test_small={n_test_small} > n_test={n_test}")

    if save_path is not None and save_path.exists():
        z = np.load(save_path)
        split = {k: z[k].astype(np.int64) for k in ("train_idx", "val_idx", "test_idx", "test_10k_idx")}
    else:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total).astype(np.int64)
        train_idx = np.sort(perm[:n_train])
        val_idx = np.sort(perm[n_train : n_train + n_val])
        # Keep test_idx in deterministic permuted order so test_idx[:n_test_small] is a random 10K subset!
        test_idx = perm[n_train + n_val : n_train + n_val + n_test]
        test_10k_idx = test_idx[:n_test_small]
        split = {
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "test_10k_idx": test_10k_idx,
        }
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(save_path, **split)

    # Assert strict disjointness every time.
    s_tr, s_va, s_te = set(split["train_idx"].tolist()), set(split["val_idx"].tolist()), set(split["test_idx"].tolist())
    assert len(s_tr & s_va) == 0, "train/val overlap!"
    assert len(s_tr & s_te) == 0, "train/test overlap!"
    assert len(s_va & s_te) == 0, "val/test overlap!"
    assert np.array_equal(split["test_10k_idx"], split["test_idx"][:n_test_small]), "test_10k not prefix of test_idx!"
    return split


# ---------------------------------------------------------------------------
# Embedding loaders & GPU on-the-fly fallback encoders
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Florence-2 caption prefix stripping & source provenance audit (#8)
# ---------------------------------------------------------------------------
def strip_florence2_prefix(caption: str) -> tuple[str, bool]:
    """takeover: delegate to P2's frozen regex so P5 and P2 strip identically (P2 wrote the caches)."""
    from p2_scale_horizon import strip_florence_prefix as _p2_strip
    return _p2_strip(caption)


def _strip_florence2_prefix_v1_unused(caption: str) -> tuple[str, bool]:
    raw = str(caption) if caption is not None else ""
    m = FLORENCE2_PREFIX_RE.match(raw)
    if m:
        rest = raw[m.end() :].strip()
        if rest:
            return rest, True
    cleaned = raw.strip()
    return (cleaned if cleaned else " "), False


def load_stripped_captions_and_audit(
    pairs_parquet: Path = MONET_PAIRS_PARQUET,
) -> tuple[list[str], dict[str, Any]]:
    """Load MONET 250K captions, strip Florence-2 opening phrases, and audit source mix (#8)."""
    tbl = pq.read_table(pairs_parquet, columns=["caption_florence-2-large", "source"])
    raw_caps = [str(x) if x is not None else "" for x in tbl["caption_florence-2-large"].to_pylist()]
    srcs = [str(x) if x is not None else "" for x in tbl["source"].to_pylist()]
    n = len(raw_caps)

    stripped_caps: list[str] = []
    n_stripped = 0
    raw_word_lens = np.empty(n, dtype=np.int32)
    strip_word_lens = np.empty(n, dtype=np.int32)

    for i, c in enumerate(raw_caps):
        cleaned, did_strip = strip_florence2_prefix(c)
        stripped_caps.append(cleaned)
        if did_strip:
            n_stripped += 1
        raw_word_lens[i] = len(c.split())
        strip_word_lens[i] = len(cleaned.split())

    src_counts = Counter(srcs)
    n_syn_z = int(src_counts.get("synthetic-z-image", 0))
    n_syn_all = int(sum(v for k, v in src_counts.items() if k.startswith("synthetic-")))

    audit = {
        "n_pairs": int(n),
        "florence2_prefix_regex": __import__("p2_scale_horizon").FLORENCE_PREFIX_PATTERN,
        "florence2_stripped_count": int(n_stripped),
        "florence2_stripped_pct": round(100.0 * n_stripped / max(n, 1), 4),
        "source_synthetic_z_image_count": n_syn_z,
        "source_synthetic_z_image_pct": round(100.0 * n_syn_z / max(n, 1), 4),
        "source_all_synthetic_count": n_syn_all,
        "source_all_synthetic_pct": round(100.0 * n_syn_all / max(n, 1), 4),
        "source_counts": dict(sorted(src_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "median_words_raw": float(np.median(raw_word_lens)),
        "median_words_stripped": float(np.median(strip_word_lens)),
        "caveat_note": (
            "MONET captions are single-captioner Florence-2 outputs (median ~40 words, >95% opening with "
            "'The image shows ...') and include synthetic images (shares computed above from the `source` column). "
            "Opening phrases are stripped before embedding to avoid inflating caption-caption similarity."
        ),
    }
    return stripped_caps, audit


def _extract_feature_tensor(out: Any) -> Any:
    """Handle transformers 4.x Tensor returns and transformers 5.x BaseModelOutputWithPooling returns."""
    import torch

    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    raise TypeError(f"Cannot extract embedding tensor from {type(out)}")


def _pin_jina_rope_theta_250k(st_model: Any) -> None:
    """Pin EuroBERT rotary_emb.inv_freq to rope_theta=250,000 (matching p0_audit.py & May 2026 embeddings)."""
    import torch

    auto_model = st_model[0].auto_model
    head_dim = int(getattr(auto_model.config, "head_dim", 64))
    inv_250k = 1.0 / (JINA_ROPE_THETA_PIN ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    dev = next(auto_model.parameters()).device
    auto_model.rotary_emb.inv_freq = inv_250k.to(dev)


def load_or_embed_captions_jina(
    cache_dir: Path,
    stripped_caps: list[str] | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Reuse P2's stripped Jina v5 nano caption cache or compute on-the-fly with rope_theta=250_000."""
    out_path = cache_dir / "monet250k_captions_stripped_jina.f16.npy"
    if out_path.exists():
        arr = np.asarray(np.load(out_path), dtype=np.float32)
        assert arr.shape == (250_000, 768), arr.shape
        log(f"Reusing cached stripped Jina captions: {out_path} shape={arr.shape}")
        return np.asarray(l2_normalize(arr), dtype=np.float32)
    raise FileNotFoundError(f"takeover: P5-pre must reuse P2's caption cache {out_path}; run P2 first")

    import torch
    from sentence_transformers import SentenceTransformer

    caps = stripped_caps if stripped_caps is not None else load_stripped_captions_and_audit()[0]
    n = len(caps)
    log(f"Cache miss ({out_path}); embedding {n:,} stripped MONET captions with {MODEL_JINA} (rope_theta=250k)...")
    t0 = time.monotonic()
    with gpu_lease("p5_pre_embed_jina", "Embed 250K stripped MONET captions with jina-v5-nano (rope_theta=250k)", vram_gb=12):
        os.environ.setdefault("HF_HOME", "/data/hf")
        j_model = SentenceTransformer(
            MODEL_JINA,
            device="cuda",
            trust_remote_code=True,
            local_files_only=True,
        )
        j_model.max_seq_length = 512
        _pin_jina_rope_theta_250k(j_model)
        parts = []
        for a in range(0, n, batch_size * 16):
            b = min(n, a + batch_size * 16)
            emb = j_model.encode(
                caps[a:b],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            parts.append(np.asarray(emb, dtype=np.float32))
            log(f"  jina stripped {b:,}/{n:,} ({b / max(time.monotonic() - t0, 1e-3):.0f}/s)")
        del j_model
        torch.cuda.empty_cache()

    arr = np.asarray(l2_normalize(np.concatenate(parts, axis=0)), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr.astype(np.float16))
    _record_ledger("p5_pre_embed_jina", time.monotonic() - t0, gpu_used=True, notes=f"stripped n={n} dim={arr.shape[1]} rope_theta=250k")
    return arr


def load_or_embed_captions_qwen3(
    cache_dir: Path,
    stripped_caps: list[str] | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Reuse P2's stripped Qwen3-Embedding-0.6B caption cache or compute on-the-fly."""
    out_path = cache_dir / "monet250k_captions_stripped_qwen3.f16.npy"
    if out_path.exists():
        arr = np.asarray(np.load(out_path), dtype=np.float32)
        assert arr.shape == (250_000, 1024), arr.shape
        log(f"Reusing cached stripped Qwen3 captions: {out_path} shape={arr.shape}")
        return np.asarray(l2_normalize(arr), dtype=np.float32)
    raise FileNotFoundError(f"takeover: P5-pre must reuse P2's caption cache {out_path}; run P2 first")

    import torch
    from transformers import AutoModel, AutoTokenizer

    caps = stripped_caps if stripped_caps is not None else load_stripped_captions_and_audit()[0]
    n = len(caps)
    log(f"Cache miss ({out_path}); embedding {n:,} stripped MONET captions with {MODEL_QWEN3} on GPU...")
    t0 = time.monotonic()
    with gpu_lease("p5_pre_embed_qwen3", "Embed 250K stripped MONET captions with Qwen3-Embedding-0.6B", vram_gb=16):
        os.environ.setdefault("HF_HOME", "/data/hf")
        tok = AutoTokenizer.from_pretrained(MODEL_QWEN3, local_files_only=True, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModel.from_pretrained(MODEL_QWEN3, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
        parts = []
        with torch.no_grad():
            for a in range(0, n, batch_size):
                b = min(n, a + batch_size)
                inp = tok(caps[a:b], padding=True, truncation=True, max_length=512, return_tensors="pt")
                inp = {k: v.cuda() for k, v in inp.items()}
                h = model(**inp).last_hidden_state
                left_pad = (inp["attention_mask"][:, -1].sum() == inp["attention_mask"].shape[0])
                if left_pad:
                    pooled = h[:, -1].float()
                else:
                    seq_lens = inp["attention_mask"].sum(dim=1) - 1
                    pooled = h[torch.arange(h.shape[0], device=h.device), seq_lens].float()
                emb = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
                parts.append(emb)
                if (a // batch_size) % 200 == 0:
                    log(f"  qwen3 stripped {b:,}/{n:,} ({b / max(time.monotonic() - t0, 1e-3):.0f}/s)")
        del model
        torch.cuda.empty_cache()

    arr = np.asarray(l2_normalize(np.concatenate(parts, axis=0)), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr.astype(np.float16))
    _record_ledger("p5_pre_embed_qwen3", time.monotonic() - t0, gpu_used=True, notes=f"stripped n={n} dim={arr.shape[1]}")
    return arr


def load_or_embed_siglip2(
    cache_dir: Path,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    stripped_caps: list[str] | None = None,
    n_train_mean: int = 10_000,
    batch_img: int = 128,
    batch_txt: int = 256,
) -> dict[str, np.ndarray]:
    """Compute or load SigLIP 2 So400m image + stripped-caption embeddings for heldout 100K pairs + train means."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_path = cache_dir / "monet250k_siglip2_stripped_test100k_img.f16.npy"
    txt_path = cache_dir / "monet250k_siglip2_stripped_test100k_txt.f16.npy"
    means_path = cache_dir / "monet250k_siglip2_stripped_train_means.npz"

    if img_path.exists() and txt_path.exists() and means_path.exists():
        m = np.load(means_path)
        if np.array_equal(m["test_idx"], test_idx):
            log(f"Reusing cached SigLIP 2 So400m stripped test100k embeddings from {cache_dir}")
            return {
                "test_img": np.asarray(l2_normalize(np.asarray(np.load(img_path), dtype=np.float32)), dtype=np.float32),
                "test_txt": np.asarray(l2_normalize(np.asarray(np.load(txt_path), dtype=np.float32)), dtype=np.float32),
                "mu_img": np.asarray(m["mu_img"], dtype=np.float32),
                "mu_txt": np.asarray(m["mu_txt"], dtype=np.float32),
            }

    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    mean_idx = train_idx[: min(n_train_mean, len(train_idx))]
    need_idx = np.concatenate([test_idx, mean_idx])
    log(f"Embedding {len(test_idx):,} test + {len(mean_idx):,} train-mean MONET pairs (stripped captions) with {MODEL_SIGLIP2}...")

    tbl = pq.read_table(MONET_PAIRS_PARQUET, columns=["thumbnail"])
    thumbs_col = tbl["thumbnail"]
    caps = stripped_caps if stripped_caps is not None else load_stripped_captions_and_audit()[0]

    def _decode_pil(raw_bytes: bytes) -> Image.Image:
        return Image.open(io.BytesIO(bytes(raw_bytes))).convert("RGB")

    t0 = time.monotonic()
    n_need = len(need_idx)
    img_out = np.empty((n_need, 1152), dtype=np.float32)
    txt_out = np.empty((n_need, 1152), dtype=np.float32)

    with gpu_lease("p5_pre_embed_siglip2", "Embed 110K MONET pairs (stripped captions) with SigLIP2-So400m", vram_gb=16):
        os.environ.setdefault("HF_HOME", "/data/hf")
        proc = AutoProcessor.from_pretrained(MODEL_SIGLIP2, local_files_only=True)
        model = AutoModel.from_pretrained(MODEL_SIGLIP2, local_files_only=True, dtype=torch.bfloat16).cuda().eval()

        with ThreadPoolExecutor(max_workers=8) as ex, torch.no_grad():
            for a in range(0, n_need, batch_img):
                b = min(n_need, a + batch_img)
                raw_list = [thumbs_col[int(i)].as_py() for i in need_idx[a:b]]
                pils = list(ex.map(_decode_pil, raw_list))
                inp = proc(images=pils, return_tensors="pt")
                pv = inp["pixel_values"].to("cuda", dtype=torch.bfloat16, non_blocking=True)
                feats = _extract_feature_tensor(model.get_image_features(pixel_values=pv)).float()
                feats = torch.nn.functional.normalize(feats, dim=1)
                img_out[a:b] = feats.cpu().numpy()
                if (a // batch_img) % 100 == 0:
                    log(f"  siglip2 img {b:,}/{n_need:,} ({b / max(time.monotonic() - t0, 1e-3):.0f}/s)")

        t1 = time.monotonic()
        with torch.no_grad():
            for a in range(0, n_need, batch_txt):
                b = min(n_need, a + batch_txt)
                txts = [caps[int(i)].lower() for i in need_idx[a:b]]
                inp = proc(text=txts, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
                inp = {k: v.cuda() for k, v in inp.items() if hasattr(v, "cuda")}
                feats = _extract_feature_tensor(model.get_text_features(**inp)).float()
                feats = torch.nn.functional.normalize(feats, dim=1)
                txt_out[a:b] = feats.cpu().numpy()
                if (a // batch_txt) % 100 == 0:
                    log(f"  siglip2 txt {b:,}/{n_need:,} ({b / max(time.monotonic() - t1, 1e-3):.0f}/s)")

        del model
        torch.cuda.empty_cache()

    nt = len(test_idx)
    test_img = np.asarray(l2_normalize(img_out[:nt]), dtype=np.float32)
    test_txt = np.asarray(l2_normalize(txt_out[:nt]), dtype=np.float32)
    mu_img = img_out[nt:].mean(axis=0).astype(np.float32)
    mu_txt = txt_out[nt:].mean(axis=0).astype(np.float32)

    np.save(img_path, test_img.astype(np.float16))
    np.save(txt_path, test_txt.astype(np.float16))
    np.savez(means_path, test_idx=test_idx, mu_img=mu_img, mu_txt=mu_txt)
    _record_ledger("p5_pre_embed_siglip2", time.monotonic() - t0, gpu_used=True, notes=f"stripped n_test={nt} n_mean={len(mean_idx)}")
    return {"test_img": test_img, "test_txt": test_txt, "mu_img": mu_img, "mu_txt": mu_txt}


def load_neomme_centered_test(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    neomme_dir: Path = MONET_NEOMME_DIR,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Load NeoMME 500K substrate (`[0..250K)` images, `[250K..500K)` texts), fit per-modality means on train_idx."""
    sub = np.load(neomme_dir / "substrate.f32.npy", mmap_mode="r")
    n_pairs = sub.shape[0] // 2
    assert sub.shape == (2 * n_pairs, 1024), f"Unexpected NeoMME shape {sub.shape}"
    mod = np.load(neomme_dir / "modality.npy")
    pid = np.load(neomme_dir / "pair_id.npy")
    assert np.all(mod[:n_pairs] == 0) and np.all(mod[n_pairs:] == 1), "NeoMME modality layout"
    assert np.array_equal(pid[:n_pairs], np.arange(n_pairs)) and np.array_equal(pid[n_pairs:], np.arange(n_pairs))

    # Compute unbiased per-modality means on train_idx in chunks.
    mu_img = np.zeros(sub.shape[1], dtype=np.float64)
    mu_txt = np.zeros(sub.shape[1], dtype=np.float64)
    chunk = 25_000
    for a in range(0, len(train_idx), chunk):
        sl = train_idx[a : a + chunk]
        mu_img += np.asarray(sub[sl], dtype=np.float64).sum(axis=0)
        mu_txt += np.asarray(sub[n_pairs + sl], dtype=np.float64).sum(axis=0)
    mu_img = (mu_img / len(train_idx)).astype(np.float32)
    mu_txt = (mu_txt / len(train_idx)).astype(np.float32)

    raw_img = np.asarray(sub[test_idx], dtype=np.float32)
    raw_txt = np.asarray(sub[n_pairs + test_idx], dtype=np.float32)
    cent_img = np.asarray(l2_normalize(raw_img - mu_img[None, :]), dtype=np.float32)
    cent_txt = np.asarray(l2_normalize(raw_txt - mu_txt[None, :]), dtype=np.float32)

    cone = {
        "train_img_mean_norm": round(float(np.linalg.norm(mu_img)), 5),
        "train_txt_mean_norm": round(float(np.linalg.norm(mu_txt)), 5),
        "train_img_txt_mean_cos": round(
            float(np.dot(mu_img, mu_txt) / max(np.linalg.norm(mu_img) * np.linalg.norm(mu_txt), 1e-12)), 5
        ),
    }
    return cent_img, cent_txt, cone


PRH_REPO = Path("/data2/latent-basemap-research/plato-20261126/cache/prh-proof")


def build_prh_groundwork(out_root: Path) -> dict[str, Any]:
    """takeover rewrite: compute the P5-pre item-1 reading from the staged prh-proof CSVs.

    Every number comes from `paper/runs.csv` and `paper/data/{phase_real,references,bench_coco,
    phase_law_fit}.csv`. The checkpoint-release audit and theorem-scope notes are prose inherited
    from the previous agent's network audit (`prh_proof_groundwork.json`, 02:52Z); they cannot be
    re-verified offline and are carried with `inherited_unverified=True`."""
    import csv

    def _rows(rel: str) -> list[dict[str, str]]:
        with open(PRH_REPO / "paper" / rel, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _f(v: str) -> float | None:
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    runs = _rows("runs.csv")
    by_state = dict(Counter(r["state"] for r in runs))
    phase = _rows("data/phase_real.csv")
    curve = [
        {"model": r["model"], "objective": r["objective"], "encoder": r["encoder"] or None,
         "images_M": _f(r["images_M"]), "samples": _f(r["samples"]), "wit1024_mknn10": _f(r["wit"]),
         "seeds": int(r["seeds"]) if r["seeds"] else None}
        for r in phase
    ]
    refs = [{"model": r["model"], "wit1024_mknn10": _f(r["wit"]), "flickr_r1": _f(r["r1"]), "params_B": _f(r["params_B"])} for r in _rows("data/references.csv")]
    coco = [
        {"vision": r["vision"], "text": r["text"], "mknn": _f(r["score"])}
        for r in _rows("data/bench_coco.csv")
        if r["bench"] == "coco5k" and r["metric"] == "mutual-kNN" and r["vision"] == "dinov2"
    ]
    law = [{"law": r["law"], "param": r["param"], "value": _f(r["value"]), "stderr": _f(r["stderr"])} for r in _rows("data/phase_law_fit.csv")]

    good = [c for c in curve if c["objective"] == "good" and c["samples"] is not None]
    good_le_21p6m = [c for c in good if c["samples"] <= 21.6e6]
    llm_wit = [r for r in refs if r["wit1024_mknn10"] is not None]
    best_good_small = max(good_le_21p6m, key=lambda c: c["wit1024_mknn10"]) if good_le_21p6m else None
    best_good_any = max(good, key=lambda c: c["wit1024_mknn10"]) if good else None
    best_llm = max(llm_wit, key=lambda r: r["wit1024_mknn10"]) if llm_wit else None
    summary = {
        "n_runs": len(runs),
        "runs_by_state": by_state,
        "best_good_view_at_le_21p6m_samples": best_good_small,
        "best_good_view_any_samples": best_good_any,
        "best_reference_llm_wit1024": best_llm,
        "n_reference_llms_wit1024": len(llm_wit),
        "n_reference_llms_above_best_good_view_le_21p6m": int(sum(
            1 for r in llm_wit if best_good_small and r["wit1024_mknn10"] > best_good_small["wit1024_mknn10"])),
        "good_view_le_21p6m_beats_best_llm": bool(best_good_small and best_llm and best_good_small["wit1024_mknn10"] > best_llm["wit1024_mknn10"]),
        "good_view_any_beats_best_llm": bool(best_good_any and best_llm and best_good_any["wit1024_mknn10"] > best_llm["wit1024_mknn10"]),
        "eval_pool_note": "WIT-1024 (N=1,024) mutual 10-NN against DINOv2; COCO-5k rows are N=5,000",
    }
    inherited: dict[str, Any] = {}
    gp = out_root / "p5_pre" / "prh_proof_groundwork.json"
    if gp.exists():
        prev = json.loads(gp.read_text(encoding="utf-8"))
        inherited = {
            "inherited_unverified": True,
            "source": str(gp),
            "audited_utc": prev.get("audited_utc"),
            "paper": prev.get("paper"),
            "checkpoint_audit": prev.get("checkpoint_audit"),
            "s6_theoretical_scope_notes": prev.get("s6_theoretical_scope_notes"),
        }
    return {
        "schema": "plato-p5-pre-prh-groundwork-computed-v3",
        "source_files": [str(PRH_REPO / "paper" / x) for x in ("runs.csv", "data/phase_real.csv", "data/references.csv", "data/bench_coco.csv", "data/phase_law_fit.csv")],
        "summary": summary,
        "wit1024_alignment_vs_samples": curve,
        "reference_llms": refs,
        "coco5k_dinov2_mknn": coco,
        "phase_law_fit": law,
        "inherited_prose_audit": inherited,
        "checkpoint_audit": (inherited.get("checkpoint_audit") or {"checkpoint_released": False}),
    }


def load_prh_proof_groundwork(out_root: Path) -> dict[str, Any]:
    return build_prh_groundwork(out_root)


# ---------------------------------------------------------------------------
# Core Ambient & 3D Map Evaluation Metrics
# ---------------------------------------------------------------------------
def _select_eval_query_indices(n_pairs: int, max_queries_per_mod: int | None, seed: int = 42) -> np.ndarray:
    """Select deterministic image query indices in [0, n_pairs); caption queries are n_pairs + img_q."""
    if max_queries_per_mod is None or max_queries_per_mod <= 0 or max_queries_per_mod >= n_pairs:
        return np.arange(n_pairs, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_pairs, size=max_queries_per_mod, replace=False)).astype(np.int64)


def compute_exact_cosine_ranks(
    I: np.ndarray,
    T: np.ndarray,
    img_q: np.ndarray,
    batch_size: int = 1024,
    use_gpu: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 0-indexed matched-caption ranks in ambient cosine space for image queries `img_q`.

    Returns:
      - `joint_ranks`: number of non-self points in `vstack([I, T])` strictly closer than matched caption `N + i`.
      - `i2t_ranks`: number of captions in `T` strictly closer than matched caption `i`.
    """
    I = np.ascontiguousarray(I, dtype=np.float32)
    T = np.ascontiguousarray(T, dtype=np.float32)
    n_q = len(img_q)
    joint_ranks = np.empty(n_q, dtype=np.int64)
    i2t_ranks = np.empty(n_q, dtype=np.int64)

    if use_gpu:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        It = torch.from_numpy(I).cuda()
        Tt = torch.from_numpy(T).cuda()
        with torch.no_grad():
            for a in range(0, n_q, batch_size):
                b = min(n_q, a + batch_size)
                qi = img_q[a:b]
                Q = It[torch.from_numpy(qi).cuda()]
                sim_i = Q @ It.T  # (b, N)
                sim_t = Q @ Tt.T  # (b, N)
                # Exclude self from image similarities.
                rows = torch.arange(b - a, device=Q.device)
                qi_t = torch.from_numpy(qi).cuda()
                sim_i[rows, qi_t] = -2.0
                mcos = sim_t[rows, qi_t].unsqueeze(1)
                r_t = (sim_t > mcos).sum(dim=1)
                r_i = (sim_i > mcos).sum(dim=1)
                i2t_ranks[a:b] = r_t.cpu().numpy()
                joint_ranks[a:b] = (r_i + r_t).cpu().numpy()
        del It, Tt
        torch.cuda.empty_cache()
    else:
        for a in range(0, n_q, batch_size):
            b = min(n_q, a + batch_size)
            qi = img_q[a:b]
            Q = I[qi]
            sim_i = Q @ I.T
            sim_t = Q @ T.T
            rows = np.arange(b - a)
            sim_i[rows, qi] = -2.0
            mcos = sim_t[rows, qi][:, None]
            r_t = (sim_t > mcos).sum(axis=1)
            r_i = (sim_i > mcos).sum(axis=1)
            i2t_ranks[a:b] = r_t
            joint_ranks[a:b] = r_i + r_t

    return joint_ranks, i2t_ranks


def compute_exact_euclidean_ranks_3d(
    coords_img: np.ndarray,
    coords_txt: np.ndarray,
    img_q: np.ndarray,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 0-indexed matched-caption ranks in 3D Euclidean map space for image queries `img_q`."""
    Ci = np.ascontiguousarray(coords_img, dtype=np.float32)
    Ct = np.ascontiguousarray(coords_txt, dtype=np.float32)
    ci_norm2 = np.sum(Ci * Ci, axis=1)
    ct_norm2 = np.sum(Ct * Ct, axis=1)
    n_q = len(img_q)
    joint_ranks = np.empty(n_q, dtype=np.int64)
    i2t_ranks = np.empty(n_q, dtype=np.int64)

    for a in range(0, n_q, batch_size):
        b = min(n_q, a + batch_size)
        qi = img_q[a:b]
        Q = Ci[qi]
        q_norm2 = ci_norm2[qi][:, None]
        d2_i = np.maximum(0.0, q_norm2 + ci_norm2[None, :] - 2.0 * (Q @ Ci.T))
        d2_t = np.maximum(0.0, q_norm2 + ct_norm2[None, :] - 2.0 * (Q @ Ct.T))
        rows = np.arange(b - a)
        d2_i[rows, qi] = np.inf
        md2 = np.sum((Q - Ct[qi]) ** 2, axis=1)[:, None]
        r_t = (d2_t < md2).sum(axis=1)
        r_i = (d2_i < md2).sum(axis=1)
        i2t_ranks[a:b] = r_t
        joint_ranks[a:b] = r_i + r_t

    return joint_ranks, i2t_ranks


def _summarize_ranks(ranks: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    med = bootstrap_median_ci(ranks, n_resamples=n_boot, seed=seed)
    return {
        "median": round(med["median"], 2),
        "median_ci_low": round(med["ci_low"], 2),
        "median_ci_high": round(med["ci_high"], 2),
        "mean": round(float(np.mean(ranks)), 2),
        "recall_at_1": round(float((ranks < 1).mean()), 6),
        "recall_at_15": round(float((ranks < 15).mean()), 6),
        "recall_at_100": round(float((ranks < 100).mean()), 6),
        "n_queries": int(len(ranks)),
    }


def _drop_self_from_topk(topk_idx: np.ndarray, query_rows: np.ndarray, k: int) -> np.ndarray:
    """Remove self-index from top-(k+1) neighbor rows, returning exact (nq, k) int64 indices."""
    nq = len(query_rows)
    out = np.empty((nq, k), dtype=np.int64)
    for r in range(nq):
        q = int(query_rows[r])
        row = topk_idx[r]
        kept = row[row != q]
        out[r] = kept[:k]
    return out


def evaluate_ambient_space(
    I: np.ndarray,
    T: np.ndarray,
    max_queries_per_mod: int = 10_000,
    n_boot: int = 1000,
    use_gpu: bool = False,
    seed: int = 42,
    compute_mknn: bool = True,
) -> dict[str, Any]:
    """Evaluate all ambient cosine-space interleaving & retrieval metrics on N image+caption pairs."""
    I = np.asarray(l2_normalize(np.asarray(I, dtype=np.float32)), dtype=np.float32)
    T = np.asarray(l2_normalize(np.asarray(T, dtype=np.float32)), dtype=np.float32)
    n_pairs, dim = I.shape
    assert T.shape == (n_pairs, dim), f"Shape mismatch: I={I.shape}, T={T.shape}"

    joint = np.ascontiguousarray(np.vstack([I, T]), dtype=np.float32)
    mod = np.concatenate([np.zeros(n_pairs, dtype=np.int8), np.ones(n_pairs, dtype=np.int8)])

    img_q = _select_eval_query_indices(n_pairs, max_queries_per_mod, seed=seed)
    txt_q = n_pairs + img_q
    q_rows = np.concatenate([img_q, txt_q])
    q_mod = mod[q_rows]

    k_max = min(100, 2 * n_pairs - 1)
    k15 = min(15, k_max)
    raw_idx, _ = _call_faiss_topk(joint[q_rows], joint, k=k_max + 1, use_gpu=use_gpu)
    nb_100 = _drop_self_from_topk(raw_idx, q_rows, k=k_max)

    opp_mask_100 = mod[nb_100] != q_mod[:, None]
    opp15_per_q = opp_mask_100[:, :k15].mean(axis=1)
    opp100_per_q = opp_mask_100[:, :k_max].mean(axis=1)

    nq_half = len(img_q)
    opp_k15 = {
        "overall": _safe_bootstrap_mean_ci(opp15_per_q, n_resamples=n_boot, seed=seed),
        "image_queries": _safe_bootstrap_mean_ci(opp15_per_q[:nq_half], n_resamples=n_boot, seed=seed + 1),
        "text_queries": _safe_bootstrap_mean_ci(opp15_per_q[nq_half:], n_resamples=n_boot, seed=seed + 2),
    }
    opp_k100 = {
        "overall": _safe_bootstrap_mean_ci(opp100_per_q, n_resamples=n_boot, seed=seed + 3),
        "image_queries": _safe_bootstrap_mean_ci(opp100_per_q[:nq_half], n_resamples=n_boot, seed=seed + 4),
        "text_queries": _safe_bootstrap_mean_ci(opp100_per_q[nq_half:], n_resamples=n_boot, seed=seed + 5),
    }

    # Exact matched-caption ranks (both in joint 2N pool and cross-modal N captions).
    joint_ranks, i2t_ranks = compute_exact_cosine_ranks(I, T, img_q, use_gpu=use_gpu)

    # Matched vs random pair cosine diagnostic.
    rng = np.random.default_rng(seed)
    matched_cos = (I[img_q] * T[img_q]).sum(axis=1)
    perm_q = rng.permutation(img_q)
    random_cos = (I[img_q] * T[perm_q]).sum(axis=1)

    # Calibrated cross-modal mKNN@10 and proportional k = N/100 (S1, S4) over the full N pool.
    mknn_k10_res: dict[str, Any] | None = None
    mknn_prop_1pct_res: dict[str, Any] | None = None
    if compute_mknn and n_pairs >= 11:
        k10 = min(10, n_pairs - 1)
        k_prop = min(n_pairs - 1, max(10, n_pairs // 100))
        k_search = max(k10, k_prop)
        mknn_q = _select_eval_query_indices(n_pairs, min(len(img_q), 4096), seed=seed + 99)
        idx_i, _ = _call_faiss_topk(I[mknn_q], I, k=k_search + 1, use_gpu=use_gpu)
        idx_t, _ = _call_faiss_topk(T[mknn_q], T, k=k_search + 1, use_gpu=use_gpu)
        nb_i = _drop_self_from_topk(idx_i, mknn_q, k=k_search)
        nb_t = _drop_self_from_topk(idx_t, mknn_q, k=k_search)

        def _analytic_mknn(na: np.ndarray, nb: np.ndarray, k_val: int, b_seed: int) -> dict[str, Any]:
            per_q = np.array(
                [len(set(a[:k_val].tolist()) & set(b[:k_val].tolist())) / float(k_val) for a, b in zip(na, nb)],
                dtype=np.float64,
            )
            ci = _safe_bootstrap_mean_ci(per_q, n_resamples=n_boot, seed=b_seed)
            null_analytic = float(k_val / max(n_pairs - 1, 1))
            cal = float((ci["mean"] - null_analytic) / max(1.0 - null_analytic, 1e-12))
            return {
                "k": int(k_val),
                "n_pool": int(n_pairs),
                "n_queries": int(len(per_q)),
                "raw": round(ci["mean"], 6),
                "raw_ci_low": round(ci["ci_low"], 6),
                "raw_ci_high": round(ci["ci_high"], 6),
                "null_analytic": round(null_analytic, 6),
                "calibrated": round(cal, 6),
            }

        mknn_k10_res = _analytic_mknn(nb_i, nb_t, k10, seed + 30)
        # Cross-check permutation calibration on k=10 via shared mknn_calibrated (confirming analytic null).
        perm_check = mknn_calibrated(nb_i[:, :k10], nb_t[:, :k10], k=k10, n_perm=100, seed=seed)
        mknn_k10_res["perm_null_mean"] = round(float(perm_check["null_mean"]), 6)
        mknn_k10_res["perm_p_value"] = round(float(perm_check["p_value"]), 6)
        mknn_prop_1pct_res = _analytic_mknn(nb_i, nb_t, k_prop, seed + 31)

    return {
        "n_pairs": int(n_pairs),
        "n_points": int(2 * n_pairs),
        "dim": int(dim),
        "n_queries_per_modality": int(nq_half),
        "opp_mod_share_k15": opp_k15,
        "opp_mod_share_k100": opp_k100,
        "matched_caption_rank_joint": _summarize_ranks(joint_ranks, n_boot=n_boot, seed=seed + 10),
        "matched_caption_rank_i2t": _summarize_ranks(i2t_ranks, n_boot=n_boot, seed=seed + 11),
        "pair_cosine": {
            "matched_mean": round(float(matched_cos.mean()), 5),
            "random_mean": round(float(random_cos.mean()), 5),
            "margin": round(float(matched_cos.mean() - random_cos.mean()), 5),
        },
        "mknn_k10_cross_space": mknn_k10_res,
        "mknn_prop_1pct_cross_space": mknn_prop_1pct_res,
    }


# ---------------------------------------------------------------------------
# Matched 3D Joint Basemap Builder & Diagnostics
# ---------------------------------------------------------------------------
_CUML_EMBED_SNIPPET = r"""
import sys, numpy as np
from cuml.manifold import UMAP
in_p, out_p, seed, n_nb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
X = np.load(in_p).astype(np.float32)
Y = UMAP(
    n_components=3,
    n_neighbors=n_nb,
    min_dist=0.1,
    metric="cosine",
    random_state=seed,
    init="spectral",
).fit_transform(X)
Y = np.asarray(Y, dtype=np.float32)
assert np.isfinite(Y).all(), "Non-finite 3D UMAP coordinates"
np.save(out_p, Y)
"""


def build_3d_umap_coords(
    X: np.ndarray,
    seed: int,
    n_neighbors: int = 15,
    backend: str = "cuml",
    work_dir: Path | None = None,
) -> np.ndarray:
    """Build matched 3D basemap coordinates (n_points, 3) via cuML GPU UMAP or CPU umap-learn."""
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    n_nb = min(n_neighbors, max(2, len(Xf) - 1))

    if backend == "cuml":
        if not CUML_PY.exists():
            raise FileNotFoundError(f"cuML python wrapper missing: {CUML_PY}")
        base_dir = work_dir or (Path(OUT_ROOT) / "p5_pre" / "tmp_umap")
        base_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base_dir, prefix=f"cuml_s{seed}_") as td:
            in_p = Path(td) / "in.npy"
            out_p = Path(td) / "out.npy"
            np.save(in_p, Xf)
            with gpu_lease(f"p5_pre_umap_s{seed}", f"cuML 3D UMAP ({len(Xf)} pts, seed {seed})", vram_gb=20):
                proc = subprocess.run(
                    [str(CUML_PY), "-c", _CUML_EMBED_SNIPPET, str(in_p), str(out_p), str(seed), str(n_nb)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"cuML 3D UMAP failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            Y = np.asarray(np.load(out_p), dtype=np.float32)
            return Y

    if backend == "umap":
        import umap

        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=n_nb,
            min_dist=0.1,
            metric="cosine",
            random_state=seed,
            init="spectral" if len(Xf) > 30 else "random",
        )
        Y = np.asarray(reducer.fit_transform(Xf), dtype=np.float32)
        return Y

    raise ValueError(f"Unknown map backend: {backend!r}")


def modality_linear_separability_auc(
    coords_3d: np.ndarray,
    modality: np.ndarray,
    seed: int = 42,
    n_splits: int = 5,
) -> dict[str, float]:
    """5-fold stratified CV logistic regression ROC-AUC separating modalities in 3D map coordinates."""
    X = np.asarray(coords_3d, dtype=np.float64)
    y = np.asarray(modality, dtype=np.int32)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
        clf.fit(X[tr], y[tr])
        prob = clf.predict_proba(X[te])[:, 1]
        aucs.append(float(roc_auc_score(y[te], prob)))
    return {
        "mean_auc": round(float(np.mean(aucs)), 6),
        "std_auc": round(float(np.std(aucs)), 6),
        "fold_aucs": [round(a, 6) for a in aucs],
    }


def compute_within_image_b15(
    coords_img_3d: np.ndarray,
    true_dino_top15: np.ndarray,
    img_q: np.ndarray,
    workers: int = 8,
) -> np.ndarray:
    """Per-query within-image B15: fraction of true ambient DINOv2 top-15 image neighbors in 3D top-15 images."""
    k = true_dino_top15.shape[1]
    tree = cKDTree(np.asarray(coords_img_3d, dtype=np.float64))
    _, raw_nb = tree.query(np.asarray(coords_img_3d[img_q], dtype=np.float64), k=k + 1, workers=workers)
    nb_3d = _drop_self_from_topk(np.asarray(raw_nb, dtype=np.int64), img_q, k=k)
    b15 = np.empty(len(img_q), dtype=np.float64)
    for r in range(len(img_q)):
        b15[r] = len(set(nb_3d[r].tolist()) & set(true_dino_top15[r].tolist())) / float(k)
    return b15


def evaluate_3d_joint_map_seed(
    coords_3d: np.ndarray,
    n_pairs: int,
    true_dino_top15: np.ndarray,
    img_q: np.ndarray,
    dino_only_b15_mean: float | None = None,
    n_boot: int = 1000,
    seed: int = 42,
    workers: int = 8,
) -> dict[str, Any]:
    """Score one 3D joint basemap seed on all four P5-pre 3D metrics."""
    assert coords_3d.shape == (2 * n_pairs, 3), f"Expected ({2 * n_pairs}, 3), got {coords_3d.shape}"
    mod = np.concatenate([np.zeros(n_pairs, dtype=np.int8), np.ones(n_pairs, dtype=np.int8)])
    txt_q = n_pairs + img_q
    q_rows = np.concatenate([img_q, txt_q])
    q_mod = mod[q_rows]

    k_max = min(100, 2 * n_pairs - 1)
    k15 = min(15, k_max)
    tree = cKDTree(np.asarray(coords_3d, dtype=np.float64))
    _, raw_nb = tree.query(np.asarray(coords_3d[q_rows], dtype=np.float64), k=k_max + 1, workers=workers)
    nb_100 = _drop_self_from_topk(np.asarray(raw_nb, dtype=np.int64), q_rows, k=k_max)

    opp_mask = mod[nb_100] != q_mod[:, None]
    opp15_q = opp_mask[:, :k15].mean(axis=1)
    opp100_q = opp_mask[:, :k_max].mean(axis=1)
    nq_half = len(img_q)

    joint_ranks, i2t_ranks = compute_exact_euclidean_ranks_3d(coords_3d[:n_pairs], coords_3d[n_pairs:], img_q)
    sep_auc = modality_linear_separability_auc(coords_3d, mod, seed=seed, n_splits=5)

    b15_per_q = compute_within_image_b15(coords_3d[:n_pairs], true_dino_top15, img_q, workers=workers)
    b15_ci = _safe_bootstrap_mean_ci(b15_per_q, n_resamples=n_boot, seed=seed + 20)
    retention = (
        round(b15_ci["mean"] / dino_only_b15_mean, 6)
        if (dino_only_b15_mean is not None and dino_only_b15_mean > 0)
        else None
    )
    delta_pp = (
        round(100.0 * (b15_ci["mean"] - dino_only_b15_mean), 4)
        if dino_only_b15_mean is not None
        else None
    )

    return {
        "seed": int(seed),
        "opp_mod_share_k15": {
            "overall": _safe_bootstrap_mean_ci(opp15_q, n_resamples=n_boot, seed=seed),
            "image_queries": _safe_bootstrap_mean_ci(opp15_q[:nq_half], n_resamples=n_boot, seed=seed + 1),
            "text_queries": _safe_bootstrap_mean_ci(opp15_q[nq_half:], n_resamples=n_boot, seed=seed + 2),
        },
        "opp_mod_share_k100": {
            "overall": _safe_bootstrap_mean_ci(opp100_q, n_resamples=n_boot, seed=seed + 3),
            "image_queries": _safe_bootstrap_mean_ci(opp100_q[:nq_half], n_resamples=n_boot, seed=seed + 4),
            "text_queries": _safe_bootstrap_mean_ci(opp100_q[nq_half:], n_resamples=n_boot, seed=seed + 5),
        },
        "matched_caption_rank_joint": _summarize_ranks(joint_ranks, n_boot=n_boot, seed=seed + 10),
        "matched_caption_rank_i2t": _summarize_ranks(i2t_ranks, n_boot=n_boot, seed=seed + 11),
        "modality_linear_sep_auc": sep_auc,
        "within_image_b15": {
            **b15_ci,
            "dino_only_baseline_mean": round(float(dino_only_b15_mean), 6) if dino_only_b15_mean is not None else None,
            "retention_ratio": retention,
            "delta_pp_vs_dino_only": delta_pp,
        },
    }


def aggregate_3d_map_seeds(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate 3-seed 3D basemap results (mean, std across seeds + per-seed breakdown)."""
    def _ms(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(arr.mean()), 6), "std": round(float(arr.std()), 6)}

    agg = {
        "n_seeds": len(seed_results),
        "opp_mod_share_k15_overall": _ms([r["opp_mod_share_k15"]["overall"]["mean"] for r in seed_results]),
        "opp_mod_share_k100_overall": _ms([r["opp_mod_share_k100"]["overall"]["mean"] for r in seed_results]),
        "median_matched_caption_rank_joint": _ms([r["matched_caption_rank_joint"]["median"] for r in seed_results]),
        "median_matched_caption_rank_i2t": _ms([r["matched_caption_rank_i2t"]["median"] for r in seed_results]),
        "modality_linear_sep_auc": _ms([r["modality_linear_sep_auc"]["mean_auc"] for r in seed_results]),
        "within_image_b15": _ms([r["within_image_b15"]["mean"] for r in seed_results]),
        "per_seed": seed_results,
    }
    rets = [r["within_image_b15"]["retention_ratio"] for r in seed_results if r["within_image_b15"]["retention_ratio"] is not None]
    if rets:
        agg["within_image_b15_retention_ratio"] = _ms(rets)
    return agg


# ---------------------------------------------------------------------------
# Conditional 3D Map Trigger (#1) & P5-pre Gate Evaluation (v2: S6, S7, #1)
# ---------------------------------------------------------------------------
MAP_TRIGGER_ARMS = (
    "dino + qwen3-procrustes",
    "dino + qwen3-ridge",
    "dino + jina-procrustes",
    "dino + jina-ridge",
)
MAP_CONTROL_ARM = "siglip2-centered"
SHUFFLED_CONTROL_ARM = "ctrl-shuffled-dino-qwen3-procrustes"


def select_3d_map_arms(
    ambient_100k_by_arm: dict[str, dict[str, Any]],
    threshold: float = MAP_3D_TRIGGER_THRESHOLD,
    force_skip: bool = False,
) -> tuple[list[str], str | None]:
    """Conditional 3D map trigger (plan v2 #1), takeover reading: only the four separate-encoder
    linear arms (the linear-ceiling question) can trigger; `siglip2-centered` is the named control
    added beside clearing arms, and dual/unified encoders (SigLIP2, NeoMME) never trigger on their
    own. Strict `>` 5.0% opposite-modality share at k=15, N=100K, ambient cosine."""
    if force_skip:
        return [], "cli_skip_maps"
    clearing = []
    for arm_name in MAP_TRIGGER_ARMS:
        ad = ambient_100k_by_arm.get(arm_name)
        if not isinstance(ad, dict) or ad.get("skipped"):
            continue
        if float(ad["opp_mod_share_k15"]["overall"]["mean"]) > threshold:
            clearing.append(arm_name)
    if not clearing:
        return [], "no_separate_encoder_linear_arm_above_5pct_ambient_100k"
    return clearing + ([MAP_CONTROL_ARM] if MAP_CONTROL_ARM in ambient_100k_by_arm else []), None


def evaluate_p5_pre_gate(
    ambient_100k_by_arm: dict[str, dict[str, Any]],
    groundwork: dict[str, Any],
    threshold_opp_mod_k15: float = MAP_3D_TRIGGER_THRESHOLD,
) -> dict[str, Any]:
    """takeover rewrite: the ONLY pre-registered P5-pre gate is the 5% map trigger. The runs.csv
    reading is a measurement (reported, not a pass/fail condition), and the former 10% line and
    JEPA-training verdict are removed (P5 training is held out of this campaign by the plan)."""
    scores = {a: float(ambient_100k_by_arm[a]["opp_mod_share_k15"]["overall"]["mean"])
              for a in MAP_TRIGGER_ARMS if a in ambient_100k_by_arm and not ambient_100k_by_arm[a].get("skipped")}
    best_arm = max(scores, key=scores.get) if scores else None
    ctrl = ambient_100k_by_arm.get(SHUFFLED_CONTROL_ARM) or {}
    ctrl_val = float(ctrl["opp_mod_share_k15"]["overall"]["mean"]) if ctrl else None
    comparators = {a: float(ambient_100k_by_arm[a]["opp_mod_share_k15"]["overall"]["mean"])
                   for a in ("siglip2-raw", "siglip2-centered", "neomme-centered") if a in ambient_100k_by_arm}
    trig, reason = select_3d_map_arms(ambient_100k_by_arm, threshold=threshold_opp_mod_k15)
    return {
        "gate": "map_trigger_opp_mod_share_k15_N100K_gt_5pct",
        "threshold": threshold_opp_mod_k15,
        "trigger_arms_eligible": list(MAP_TRIGGER_ARMS),
        "per_arm_opp_mod_share_k15": {k: round(v, 6) for k, v in scores.items()},
        "best_linear_arm": best_arm,
        "best_linear_opp_mod_share_k15": round(scores[best_arm], 6) if best_arm else None,
        "maps_triggered": bool(trig),
        "maps_triggered_arms": trig,
        "maps_skipped_reason": reason,
        "control_shuffled_opp_mod_share_k15": ctrl_val,
        "control_fails_trigger": bool(ctrl_val is not None and ctrl_val <= threshold_opp_mod_k15),
        "comparators_not_eligible_opp_mod_share_k15": {k: round(v, 6) for k, v in comparators.items()},
        "runs_csv_reading_summary": groundwork.get("summary"),
    }


# ---------------------------------------------------------------------------
# Dry-run & Full Execution Entrypoints
# ---------------------------------------------------------------------------
def run_dry_run(out_root: Path) -> dict[str, Any]:
    """CPU-only verification of settings, MONET join, caption stripping/source audit, groundwork, and synthetic metrics."""
    t0 = time.monotonic()
    settings_doc, settings_sha = _safe_load_frozen_settings()
    groundwork = load_prh_proof_groundwork(out_root)

    # 1. Verify MONET pair-ID join & Florence-2 caption stripping / synthetic share on disk (CPU-only).
    pool_idx, _, join_stats = join_monet_pairs_to_pool20m()
    split = build_or_load_split(len(pool_idx), save_path=None)
    _, caption_audit = load_stripped_captions_and_audit()

    # 2. Check cache status (without touching GPU).
    cache_dir = out_root / "cache"
    cache_status = {
        "monet250k_dino_pca768": (cache_dir / "monet250k_dino_pca768.f16.npy").exists(),
        "monet250k_captions_stripped_jina": (cache_dir / "monet250k_captions_stripped_jina.f16.npy").exists(),
        "monet250k_captions_stripped_qwen3": (cache_dir / "monet250k_captions_stripped_qwen3.f16.npy").exists(),
        "monet250k_siglip2_stripped_test100k_img": (cache_dir / "monet250k_siglip2_stripped_test100k_img.f16.npy").exists(),
        "neomme_pairs_500k_substrate": (MONET_NEOMME_DIR / "substrate.f32.npy").exists(),
        "pca768_model": MONET_PCA768_PATH.exists(),
        "cuml_py": CUML_PY.exists(),
    }

    # 3. Synthetic CPU smoke test of Ambient metrics (incl. mKNN@10 & k=N/100), 5% trigger, and Gate.
    rng = np.random.default_rng(123)
    n_syn, d = 100, 16
    I_syn = np.asarray(l2_normalize(rng.standard_normal((n_syn, d)).astype(np.float32)), dtype=np.float32)
    T_syn = np.asarray(l2_normalize(I_syn + 0.25 * rng.standard_normal((n_syn, d)).astype(np.float32)), dtype=np.float32)
    amb_syn = evaluate_ambient_space(I_syn, T_syn, max_queries_per_mod=n_syn, n_boot=50, use_gpu=False, seed=42)
    gate_syn = evaluate_p5_pre_gate({"dino + qwen3-ridge": amb_syn}, groundwork)
    trig_arms, skip_reason = select_3d_map_arms({"dino + qwen3-ridge": {"opp_mod_share_k15": {"overall": {"mean": 0.02}}}})

    summary = {
        "mode": "dry_run",
        "settings_sha256": settings_sha,
        "join_verification": join_stats,
        "caption_audit": {
            "florence2_stripped_pct": caption_audit["florence2_stripped_pct"],
            "source_synthetic_z_image_pct": caption_audit["source_synthetic_z_image_pct"],
            "source_all_synthetic_pct": caption_audit["source_all_synthetic_pct"],
            "median_words_raw": caption_audit["median_words_raw"],
            "median_words_stripped": caption_audit["median_words_stripped"],
        },
        "split_sizes": {k: int(len(v)) for k, v in split.items()},
        "cache_status": cache_status,
        "prh_proof_runs_csv_total": groundwork["summary"]["n_runs"],
        "prh_proof_checkpoint_released": bool(groundwork.get("checkpoint_audit", {}).get("checkpoint_released", False)),
        "prh_good_view_le_21p6m_beats_best_llm": groundwork["summary"]["good_view_le_21p6m_beats_best_llm"],
        "synthetic_smoke": {
            "opp_mod_share_k15": round(amb_syn["opp_mod_share_k15"]["overall"]["mean"], 4),
            "mknn_k10_cal": amb_syn["mknn_k10_cross_space"]["calibrated"],
            "mknn_prop_1pct_cal": amb_syn["mknn_prop_1pct_cross_space"]["calibrated"],
            "median_rank_joint": amb_syn["matched_caption_rank_joint"]["median"],
            "low_arm_trigger_arms": trig_arms,
            "low_arm_skip_reason": skip_reason,
            "gate_maps_triggered": gate_syn["maps_triggered"],
        },
        "wall_s": round(time.monotonic() - t0, 2),
    }
    log("DRY-RUN OK:", json.dumps(summary, indent=2))
    return summary


def run_p5_pre(
    skip_maps: bool = False,
    seeds: tuple[int, ...] = (42, 43, 44),
    max_queries_per_mod: int = 10_000,
    n_boot: int = 1000,
    map_backend: str = "cuml",
    prh_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Run v2 Experiment P5-pre on consistent-domain MONET 250K pairs (ambient-first; conditional 3D maps >5%)."""
    t0 = time.monotonic()
    out_root = Path(OUT_ROOT)
    p5_dir = out_root / "p5_pre"
    cache_dir = out_root / "cache"
    p5_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    settings_doc, settings_sha = _safe_load_frozen_settings()
    from plato_settings import assert_settings_constants
    assert_settings_constants(settings_doc, {
        "p5_pre.split_seed": SPLIT_SEED, "p5_pre.n_fit": N_TRAIN, "p5_pre.n_val": N_VAL, "p5_pre.n_test": N_TEST,
        "p5_pre.n_test_small": N_TEST_SMALL, "p5_pre.ridge_alphas": list(RIDGE_ALPHAS),
        "p5_pre.map_trigger_opp_mod_share_k15_at_100k": MAP_3D_TRIGGER_THRESHOLD,
        "p5_pre.map_trigger_arms": list(MAP_TRIGGER_ARMS), "p5_pre.map_control_arm": MAP_CONTROL_ARM,
        "p5_pre.map_seeds": list(seeds), "p5_pre.max_queries_per_mod": max_queries_per_mod, "p5_pre.n_boot": n_boot,
    }, context="P5-pre")
    log(f"settings_sha256={settings_sha}")
    groundwork = load_prh_proof_groundwork(out_root)
    (p5_dir / "prh_groundwork_computed.json").parent.mkdir(parents=True, exist_ok=True)
    write_json_result(p5_dir / "prh_groundwork_computed.json", groundwork, settings_doc, settings_sha)

    # 1. Join MONET 250K pairs to pool-20m DINOv2-1536 -> frozen PCA-768 + Florence-2 stripped caption audit.
    dino_pca768, _, join_stats = load_or_build_monet_dino_pca768(cache_dir)
    stripped_caps, caption_audit = load_stripped_captions_and_audit()
    split = build_or_load_split(len(dino_pca768), save_path=p5_dir / "monet250k_split.npz")
    tr_idx, va_idx, te_idx = split["train_idx"], split["val_idx"], split["test_idx"]

    # 2. Load or compute all required embeddings (reusing P2's stripped caption cache!).
    jina_caps = load_or_embed_captions_jina(cache_dir, stripped_caps=stripped_caps)
    qwen3_caps = load_or_embed_captions_qwen3(cache_dir, stripped_caps=stripped_caps)
    siglip2 = load_or_embed_siglip2(cache_dir, tr_idx, te_idx, stripped_caps=stripped_caps)
    neomme_img_te, neomme_txt_te, neomme_cone = load_neomme_centered_test(tr_idx, te_idx)

    dino_tr = dino_pca768[tr_idx]
    dino_va = dino_pca768[va_idx]
    dino_te = dino_pca768[te_idx]

    # 3. Fit linear maps (CONTROL FIRST per Plan §2 rule 3!).
    rng_ctrl = np.random.default_rng(9999)
    shuf_tr = rng_ctrl.permutation(len(tr_idx))
    log("Fitting negative control: ctrl-shuffled-dino-qwen3-procrustes...")
    ctrl_qwen3_shuf_te = _call_fit_apply_procrustes(qwen3_caps[tr_idx], dino_tr[shuf_tr], qwen3_caps[te_idx])

    log("Fitting linear maps (Procrustes + val-tuned Ridge) for stripped Qwen3 & Jina -> DINOv2 PCA-768...")
    qwen3_proc_te = _call_fit_apply_procrustes(qwen3_caps[tr_idx], dino_tr, qwen3_caps[te_idx])
    qwen3_ridge_te, qwen3_ridge_info = _call_fit_apply_ridge_tuned(
        qwen3_caps[tr_idx], dino_tr, qwen3_caps[va_idx], dino_va, qwen3_caps[te_idx]
    )
    jina_proc_te = _call_fit_apply_procrustes(jina_caps[tr_idx], dino_tr, jina_caps[te_idx])
    jina_ridge_te, jina_ridge_info = _call_fit_apply_ridge_tuned(
        jina_caps[tr_idx], dino_tr, jina_caps[va_idx], dino_va, jina_caps[te_idx]
    )

    siglip2_cent_img = np.asarray(l2_normalize(siglip2["test_img"] - siglip2["mu_img"][None, :]), dtype=np.float32)
    siglip2_cent_txt = np.asarray(l2_normalize(siglip2["test_txt"] - siglip2["mu_txt"][None, :]), dtype=np.float32)

    arms: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {
        "ctrl-shuffled-dino-qwen3-procrustes": (dino_te, ctrl_qwen3_shuf_te, {"is_control": True, "captions": "stripped"}),
        "siglip2-raw": (siglip2["test_img"], siglip2["test_txt"], {"family": "dual_encoder", "captions": "stripped"}),
        "siglip2-centered": (siglip2_cent_img, siglip2_cent_txt, {"family": "dual_encoder_centered", "captions": "stripped"}),
        "neomme-centered": (
            neomme_img_te,
            neomme_txt_te,
            {"family": "unified_mme_centered", "captions": "raw_preexisting_substrate", "cone": neomme_cone},
        ),
        "dino + qwen3-procrustes": (
            dino_te,
            qwen3_proc_te,
            {"family": "separate_linear", "regime": "wider_to_narrower_1024_to_768", "captions": "stripped"},
        ),
        "dino + qwen3-ridge": (
            dino_te,
            qwen3_ridge_te,
            {"family": "separate_linear", "regime": "wider_to_narrower_1024_to_768", "captions": "stripped", **qwen3_ridge_info},
        ),
        "dino + jina-procrustes": (
            dino_te,
            jina_proc_te,
            {"family": "separate_linear", "regime": "equal_width_768_to_768", "captions": "stripped", "jina_rope_theta": JINA_ROPE_THETA_PIN},
        ),
        "dino + jina-ridge": (
            dino_te,
            jina_ridge_te,
            {"family": "separate_linear", "regime": "equal_width_768_to_768", "captions": "stripped", "jina_rope_theta": JINA_ROPE_THETA_PIN, **jina_ridge_info},
        ),
    }

    skipped_arms: dict[str, dict[str, Any]] = {}
    if prh_ckpt is None:
        skipped_arms["dino + prh-proof-jepa-procrustes"] = {
            "skipped": True,
            "reason": "no_public_prh_proof_checkpoint_released",
        }

    # 4. PHASE A (AMBIENT-FIRST): Evaluate ambient cosine space at BOTH N=10K and N=100K across ALL arms.
    results_by_scale: dict[str, Any] = {}
    img_q_by_scale: dict[str, np.ndarray] = {}
    for scale_name, n_eval in (("N10K", N_TEST_SMALL), ("N100K", N_TEST)):
        log(f"=== Phase A (Ambient): scale {scale_name} (N={n_eval:,} pairs, 2N={2 * n_eval:,} points) ===")
        img_q_by_scale[scale_name] = _select_eval_query_indices(n_eval, max_queries_per_mod, seed=42)
        ambient_arms: dict[str, Any] = {}

        for arm_name, (I_full, T_full, arm_meta) in arms.items():
            log(f"  [{scale_name}] Ambient eval: {arm_name}")
            I_s, T_s = I_full[:n_eval], T_full[:n_eval]
            with gpu_lease(f"p5_pre_amb_{scale_name}", f"Ambient eval {arm_name} ({scale_name})", vram_gb=12):
                amb = evaluate_ambient_space(
                    I_s, T_s, max_queries_per_mod=max_queries_per_mod, n_boot=n_boot, use_gpu=True, seed=42
                )
            amb["meta"] = arm_meta
            ambient_arms[arm_name] = amb
            log(
                f"    -> opp_mod@15={amb['opp_mod_share_k15']['overall']['mean']*100:.2f}% "
                f"opp_mod@100={amb['opp_mod_share_k100']['overall']['mean']*100:.2f}% "
                f"mKNN@10_cal={amb['mknn_k10_cross_space']['calibrated']*100:.2f}% "
                f"mKNN@1%_cal={amb['mknn_prop_1pct_cross_space']['calibrated']*100:.2f}% "
                f"med_rank_joint={amb['matched_caption_rank_joint']['median']:.1f}"
            )

        for sk_name, sk_info in skipped_arms.items():
            ambient_arms[sk_name] = sk_info

        ctrl_opp15 = ambient_arms["ctrl-shuffled-dino-qwen3-procrustes"]["opp_mod_share_k15"]["overall"]["mean"]
        results_by_scale[scale_name] = {
            "n_pairs": n_eval,
            "control_opp_mod_k15_fails_5pct_trigger": bool(ctrl_opp15 <= MAP_3D_TRIGGER_THRESHOLD),
            "ambient": ambient_arms,
            "dino_only_3d_baseline": None,
            "map_3d": {},
        }

    # 5. PHASE B (CONDITIONAL 3D MAPS, #1): Only run 3-seed joint 3D maps for arms > 5.0% at k=15, N=100K ambient!
    triggered_3d_arms, maps_skipped_reason = select_3d_map_arms(
        results_by_scale["N100K"]["ambient"],
        threshold=MAP_3D_TRIGGER_THRESHOLD,
        force_skip=skip_maps,
    )
    if not triggered_3d_arms:
        log(
            f"=== Phase B (3D Maps): SKIPPED ALL 36 JOINT 3D MAPS "
            f"(reason={maps_skipped_reason!r}, threshold={MAP_3D_TRIGGER_THRESHOLD*100:.1f}% at k=15, N=100K) ==="
        )
        for scale_name in ("N10K", "N100K"):
            results_by_scale[scale_name]["map_3d"] = {
                "skipped": True,
                "maps_skipped_reason": maps_skipped_reason,
            }
    else:
        log(
            f"=== Phase B (3D Maps): TRIGGERED for {len(triggered_3d_arms)} arm(s) "
            f"clearing >{MAP_3D_TRIGGER_THRESHOLD*100:.1f}% at N=100K ambient: {triggered_3d_arms} ==="
        )
        for scale_name, n_eval in (("N10K", N_TEST_SMALL), ("N100K", N_TEST)):
            img_q = img_q_by_scale[scale_name]
            dino_sub = dino_te[:n_eval]
            with gpu_lease(f"p5_pre_dino_truth_{scale_name}", f"Exact DINOv2 top-15 image truth ({scale_name})", vram_gb=12):
                raw_dino_nb, _ = _call_faiss_topk(dino_sub[img_q], dino_sub, k=16, use_gpu=True)
            true_dino_top15 = _drop_self_from_topk(raw_dino_nb, img_q, k=15)

            log(f"  [{scale_name}] Building {len(seeds)}-seed image-only DINOv2 3D baseline map...")
            base_b15s = []
            for s in seeds:
                coords_base = build_3d_umap_coords(dino_sub, seed=s, backend=map_backend, work_dir=p5_dir / "tmp_umap")
                b15_q = compute_within_image_b15(coords_base, true_dino_top15, img_q)
                base_b15s.append({"seed": s, **_safe_bootstrap_mean_ci(b15_q, n_resamples=n_boot, seed=s)})
            dino_only_b15_mean = float(np.mean([x["mean"] for x in base_b15s]))
            results_by_scale[scale_name]["dino_only_3d_baseline"] = {
                "mean_b15": round(dino_only_b15_mean, 6),
                "std_b15": round(float(np.std([x["mean"] for x in base_b15s])), 6),
                "per_seed": base_b15s,
            }

            map3d_arms: dict[str, Any] = {}
            for arm_name, (I_full, T_full, _) in arms.items():
                if arm_name not in triggered_3d_arms:
                    map3d_arms[arm_name] = {"skipped": True, "reason": "below_5pct_ambient_100k_trigger"}
                    continue
                log(f"  [{scale_name}] 3D joint map ({len(seeds)} seeds): {arm_name}")
                I_s, T_s = I_full[:n_eval], T_full[:n_eval]
                joint_emb = np.ascontiguousarray(np.vstack([I_s, T_s]), dtype=np.float32)
                seed_res = []
                for s in seeds:
                    coords_3d = build_3d_umap_coords(joint_emb, seed=s, backend=map_backend, work_dir=p5_dir / "tmp_umap")
                    sr = evaluate_3d_joint_map_seed(
                        coords_3d,
                        n_pairs=n_eval,
                        true_dino_top15=true_dino_top15,
                        img_q=img_q,
                        dino_only_b15_mean=dino_only_b15_mean,
                        n_boot=n_boot,
                        seed=s,
                    )
                    seed_res.append(sr)
                map3d_arms[arm_name] = aggregate_3d_map_seeds(seed_res)
            for sk_name, sk_info in skipped_arms.items():
                map3d_arms[sk_name] = sk_info
            results_by_scale[scale_name]["map_3d"] = map3d_arms

    # 6. Evaluate P5-pre gate (with S7 runs.csv curve & S6 scope notes embedded directly).
    gate = evaluate_p5_pre_gate(results_by_scale["N100K"]["ambient"], groundwork)
    wall_s = round(time.monotonic() - t0, 2)

    final_doc = {
        "experiment": "P5-pre",
        "title": "PRH-Proof Scaling-Law Reading & Ambient Linear Multimodal Ceiling (v2)",
        "p5_pre_config": {
            "split_seed": SPLIT_SEED,
            "n_train": N_TRAIN,
            "n_val": N_VAL,
            "n_test_small": N_TEST_SMALL,
            "n_test": N_TEST,
            "ridge_alphas": list(RIDGE_ALPHAS),
            "seeds": list(seeds),
            "max_queries_per_mod": max_queries_per_mod,
            "n_boot": n_boot,
            "skip_maps": skip_maps,
            "map_backend": map_backend,
            "map_3d_trigger_threshold": MAP_3D_TRIGGER_THRESHOLD,
            "jina_rope_theta": JINA_ROPE_THETA_PIN,
        },
        "join_verification": join_stats,
        "caption_audit": caption_audit,
        "maps_triggered": bool(len(triggered_3d_arms) > 0),
        "maps_trigger_threshold": MAP_3D_TRIGGER_THRESHOLD,
        "maps_triggered_arms": triggered_3d_arms,
        "maps_skipped_reason": maps_skipped_reason,
        "prh_proof_groundwork_computed": groundwork,
        "scales": results_by_scale,
        "gate": gate,
        "wall_s": wall_s,
    }

    out_path = p5_dir / "p5_pre_results.json"
    write_json_result(out_path, final_doc, settings_doc, settings_sha)
    _record_ledger(
        "p5_pre_linear_ceiling",
        wall_s,
        gpu_used=True,
        notes=(
            f"maps_triggered={bool(triggered_3d_arms)} maps_skipped_reason={maps_skipped_reason} "
            f"best_linear={gate['best_linear_arm']}:{gate['best_linear_opp_mod_share_k15']}"
        ),
    )
    log(f"Wrote {out_path} in {wall_s:.1f}s | maps_triggered={gate['maps_triggered']}")
    return final_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true", help="CPU-only verification of join, cache, groundwork, and synthetic metrics.")
    p.add_argument("--skip-maps", action="store_true", help="Run full ambient evaluation at N=10K and N=100K, skipping 3D basemaps.")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random seeds for matched 3D basemaps (default: 42 43 44).")
    p.add_argument("--max-queries-per-mod", type=int, default=10_000, help="Max queries per modality (10K covers 100% of N=10K and 10% of N=100K).")
    p.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for 95% query CIs (default: 1000).")
    p.add_argument("--map-backend", choices=("cuml", "umap"), default="cuml", help="3D UMAP backend (default: cuml).")
    p.add_argument("--prh-ckpt", type=Path, default=None, help="Optional path to a released prh-proof text-JEPA checkpoint.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.prh_ckpt is not None:
        raise NotImplementedError("--prh-ckpt is not implemented (no public prh-proof checkpoint exists)")
    if args.dry_run:
        run_dry_run(Path(OUT_ROOT))
        return 0
    run_p5_pre(
        skip_maps=args.skip_maps,
        seeds=tuple(args.seeds),
        max_queries_per_mod=args.max_queries_per_mod,
        n_boot=args.n_boot,
        map_backend=args.map_backend,
        prh_ckpt=args.prh_ckpt,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
