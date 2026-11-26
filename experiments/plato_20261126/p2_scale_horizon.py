#!/usr/bin/env python3
"""Experiment P2: Scale Horizon & Macro-Atlas Room Ceiling (Plato Campaign 2026-11-26).

Measures:
  1. Neighbor overlap across pool size N (`--section neighbors`):
     - Headline: proportional-k mKNN (k = max(10, floor(0.001 * N))), raw + permutation null-calibrated (K=200, alpha=0.05)
     - Secondary: fixed-k mKNN (k in {10, 15, 100}), raw + permutation null-calibrated
     - Global linear CKA (raw + permutation null-calibrated, capped at N <= 100K subsample)
  2. Macro-Atlas room agreement K* at LARGEST N per pair ONLY (`--section rooms`):
     - Spherical e-means at K in {64, 150, 512, 1800, 8192}, 2 independent seeds (42, 43) per encoder
     - Same-encoder seed ceiling: ARI_same, AMI_same (NO raw NMI!)
     - Cross-encoder ratios: ARI_cross / ARI_same_mean, AMI_cross / AMI_same_mean
     - 6-room containment: cross_contain_6, native_A_contain_6, mass_share_6,
       and excess_contain_6 = (cross - mass) / (native_A - mass)
     - Pre-registered K*: largest K where (ari_ratio >= 0.60 or ami_ratio >= 0.70) and excess_contain_6 >= 0.75
  3. Topology & spectral diagnostics on ONE shared 4,096-row sample (`--section topology`):
     - H0 merge-hierarchy agreement (primary) + MST edge overlap (secondary)
     - Latent Functional Map band diagonal dominance on shared 4,096-row 15-NN Laplacian eigenbases

Pairs covered:
  (a) MONET 19.3M: DINOv2 PCA-768 <-> CLIP 512, N in {1K, 10K, 100K, 1M, 4M, 19.3M}
  (b) MONET 2M: CLIP <-> SigLIP 2 and DINOv2 PCA-768 <-> SigLIP 2, N in {1K, 10K, 100K, 1M, 2M}
  (c) FineWeb-Edu 1.5M: Jina v5 nano <-> Qwen3-0.6B, N in {1K, 10K, 100K, 500K, 1.5M}
  (d) True separate-encoder cross-modal: 250K MONET captions (embedded with jina-v5-nano & Qwen3-0.6B,
      cached to OUT_ROOT/cache/monet250k_captions_{jina,qwen3}.f16.npy for P5-pre) <-> matched DINOv2 PCA-768,
      N in {1K, 10K, 50K, 250K}
  (e) NeoMME images <-> captions (explicitly labeled single-model contrastive comparator),
      N in {1K, 10K, 50K, 250K}

Usage:
  /data/venvs/latent-basemap/bin/python experiments/plato_20261126/p2_scale_horizon.py --dry-run
  /data/venvs/latent-basemap/bin/python experiments/plato_20261126/p2_scale_horizon.py --section all
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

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

PY_EMEANS = Path("/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python")
PCA768_PATH = Path("/data2/monet/random-dino-6m/pca768-model.npz")
MONET_POOL20M_DIR = Path("/data2/monet/pool-20m")
MONET_RANDOM2M_DIR = Path("/data2/monet/random-2m")
MONET_SIGLIP2M_PATH = Path("/data2/monet/siglip-random-2m/substrate.f32.npy")
NEOMME_250K_PARQUET = Path("/data2/monet/neomme-pairs-250k/pairs.parquet")
NEOMME_500K_DIR = Path("/data2/monet/neomme-pairs-500k")
FW500_JINA_DIR = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/train")
FW500_QWEN3_DIR = Path("/data/embeddings/fineweb-edu-sample-10BT-chunked-500-qwen3-0.6b/train")

JINA_MODEL_ID = "jinaai/jina-embeddings-v5-text-nano-retrieval"
QWEN3_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

ROOM_K_GRID = [64, 150, 512, 1800, 8192]
ROOM_SEEDS = [42, 43]
FIXED_KS = [10, 15, 100]
PERM_K_SWEEP = 200
PERM_ALPHA = 0.05
CKA_MAX_N = 100_000
N_QUERIES = 4096
TOPO_SAMPLE_N = 4096
EMEANS_EPOCHS = 10

# Decision-rule thresholds (Plan Section 6)
MACRO_ATLAS_ARI_RATIO_MIN = 0.60
MACRO_ATLAS_AMI_RATIO_MIN = 0.70
MACRO_ATLAS_EXCESS_CONTAIN_MIN = 0.75


def log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[P2]", *args, flush=True)


def _record_ledger(step: str, wall_s: float, *, is_gpu: bool = True, notes: str = "") -> None:
    """Record step accounting via plato_settings.append_ledger exact signature."""
    gpu_h = (wall_s / 3600.0) if is_gpu else 0.0
    cpu_h = wall_s / 3600.0
    peak_gb = 0.0
    if is_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        except Exception:
            pass
    append_ledger(step=step, gpu_h=gpu_h, cpu_core_h=cpu_h, peak_vram_gb=peak_gb, disk_gib=0.0, notes=notes)


# ---------------------------------------------------------------------------
# Pure helper functions (CPU-testable)
# ---------------------------------------------------------------------------


def proportional_k(n: int) -> int:
    """Proportional-k headline rule: max(10, floor(0.001 * N))."""
    if n <= 1:
        raise ValueError(f"Pool size n must be > 1, got {n}")
    return min(n - 1, max(10, int(math.floor(0.001 * n))))


def load_pca768_model(path: Path = PCA768_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load frozen DINO 1536 -> 768 PCA basis (mean, components)."""
    npz = np.load(path)
    mean = np.ascontiguousarray(npz["mean"], dtype=np.float32)
    comps = np.ascontiguousarray(npz["components"], dtype=np.float32)
    return mean, comps


def apply_pca768(
    x1536: np.ndarray,
    mean: np.ndarray | None = None,
    comps: np.ndarray | None = None,
) -> np.ndarray:
    """Apply frozen DINO 1536 -> 768 centered PCA + L2 normalization."""
    if mean is None or comps is None:
        mean, comps = load_pca768_model()
    x = np.asarray(x1536, dtype=np.float32)
    proj = (x - mean) @ comps
    return l2_normalize(proj).astype(np.float32, copy=False)


def _call_compat(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a shared plato_metrics helper, filtering optional kwargs to accepted params."""
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **accepted)


def _unpack_ci(res: Any) -> dict[str, float]:
    """Normalize bootstrap CI return value (dict or tuple) into {mean, lo, hi}."""
    if isinstance(res, dict):
        mean = float(res.get("mean", res.get("point", res.get("estimate", np.nan))))
        lo = float(res.get("ci_low", res.get("lo", res.get("low", res.get("ci_lo", np.nan)))))
        hi = float(res.get("ci_high", res.get("hi", res.get("high", res.get("ci_hi", np.nan)))))
        return {"mean": mean, "ci_low": lo, "ci_high": hi}
    if isinstance(res, (tuple, list)) and len(res) >= 3:
        return {"mean": float(res[0]), "ci_low": float(res[1]), "ci_high": float(res[2])}
    raise TypeError(f"Unsupported bootstrap CI return type: {type(res)}")


def _unpack_mknn_calibrated(res: Any, raw_fallback: float) -> dict[str, Any]:
    """Normalize mknn_calibrated return value into a consistent JSON dict."""
    if isinstance(res, dict):
        out = dict(res)
        out.setdefault("raw", float(raw_fallback))
        return out
    if isinstance(res, (tuple, list)):
        # Handle common tuple shapes: (raw, cal, null_mean, p_val) or (cal, null_mean, p_val)
        if len(res) >= 4:
            return {
                "raw": float(res[0]),
                "calibrated": float(res[1]),
                "null_mean": float(res[2]),
                "p_value": float(res[3]),
            }
        if len(res) == 3:
            return {
                "raw": float(raw_fallback),
                "calibrated": float(res[0]),
                "null_mean": float(res[1]),
                "p_value": float(res[2]),
            }
    return {"raw": float(raw_fallback), "calibrated": float(res)}


def fast_mutual_info_nats(labels_a: np.ndarray, labels_b: np.ndarray) -> tuple[float, float, float]:
    """Exact mutual information and entropies (in nats) via sparse key grouping.

    Returns (mi, h_a, h_b) without building dense K x K arrays, scaling to N=19.3M, K=8192.
    """
    a = np.asarray(labels_a, dtype=np.int64)
    b = np.asarray(labels_b, dtype=np.int64)
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    _, a_inv, a_counts = np.unique(a, return_inverse=True, return_counts=True)
    _, b_inv, b_counts = np.unique(b, return_inverse=True, return_counts=True)
    kb = int(len(b_counts))

    pa = a_counts.astype(np.float64) / n
    pb = b_counts.astype(np.float64) / n
    h_a = float(-np.sum(pa * np.log(pa)))
    h_b = float(-np.sum(pb * np.log(pb)))

    # Joint counts via int64 composite key
    keys = a_inv.astype(np.int64) * kb + b_inv.astype(np.int64)
    uniq_keys, joint_counts = np.unique(keys, return_counts=True)
    i_idx = uniq_keys // kb
    j_idx = uniq_keys % kb

    pij = joint_counts.astype(np.float64) / n
    denom = pa[i_idx] * pb[j_idx]
    mi = float(np.sum(pij * np.log(pij / denom)))
    return max(0.0, mi), h_a, h_b


def compute_ari_ami(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    *,
    exact_pair_limit: int = 1_000_000,
    n_perm_emi: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute ARI and AMI ONLY (never raw NMI!).

    Uses exact sklearn adjusted_rand_score (always fast via sparse contingency) and exact
    sklearn adjusted_mutual_info_score when K_a * K_b <= exact_pair_limit (e.g. K <= 512).
    For larger K (e.g. K=1800, 8192 at N up to 19.3M) where sklearn's O(K_a * K_b * mean_size)
    hypergeometric loop stalls, computes the exact hypergeometric null E[MI] via full-N
    uniform random permutations (unbiased estimator of the exact Vinh-Epps-Bailey E[MI]).
    """
    a = np.asarray(labels_a, dtype=np.int32)
    b = np.asarray(labels_b, dtype=np.int32)
    assert len(a) == len(b), f"Label length mismatch: {len(a)} vs {len(b)}"

    ari = float(adjusted_rand_score(a, b))
    ka = int(len(np.unique(a)))
    kb = int(len(np.unique(b)))

    if ka * kb <= exact_pair_limit:
        ami = float(adjusted_mutual_info_score(a, b, average_method="arithmetic"))
        return {
            "ari": ari,
            "ami": ami,
            "ka_active": ka,
            "kb_active": kb,
            "ami_emi_method": "exact_sklearn",
            "ami_emi_se": 0.0,
        }

    mi, h_a, h_b = fast_mutual_info_nats(a, b)
    normalizer = 0.5 * (h_a + h_b)
    if normalizer <= 1e-12:
        return {
            "ari": ari,
            "ami": 1.0 if mi <= 1e-12 else 0.0,
            "ka_active": ka,
            "kb_active": kb,
            "ami_emi_method": "degenerate_zero_entropy",
            "ami_emi_se": 0.0,
        }

    rng = np.random.default_rng(seed)
    null_mis = np.empty(n_perm_emi, dtype=np.float64)
    for r in range(n_perm_emi):
        b_perm = b[rng.permutation(len(b))]
        null_mis[r], _, _ = fast_mutual_info_nats(a, b_perm)
    emi = float(null_mis.mean())
    emi_se = float(null_mis.std(ddof=1) / math.sqrt(n_perm_emi)) if n_perm_emi > 1 else 0.0
    denom = normalizer - emi
    ami = float((mi - emi) / denom) if abs(denom) > 1e-12 else 0.0
    return {
        "ari": ari,
        "ami": ami,
        "ka_active": ka,
        "kb_active": kb,
        "ami_emi_method": f"full_n_permutation_mc_{n_perm_emi}",
        "ami_emi_se": emi_se / max(abs(denom), 1e-12),
    }


def compute_six_room_containment(
    centroids_a: np.ndarray,
    labels_a: np.ndarray,
    query_idx: np.ndarray,
    nn_a_k15: np.ndarray,
    nn_b_k15: np.ndarray,
    *,
    n_rooms_window: int = 6,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 6-room containment with native ceiling and exact corpus mass-share chance baseline.

    For each query q with assigned A-room r = labels_a[q], let R6(r) be {r} union the
    (n_rooms_window - 1) nearest A-centroids to centroid r by cosine similarity.
    Returns cross_contain_6, native_A_contain_6, mass_share_6, excess_contain_6, plus
    95% query bootstrap CIs.
    """
    ca = l2_normalize(np.asarray(centroids_a, dtype=np.float32))
    k_rooms = len(ca)
    win = min(n_rooms_window, k_rooms)

    # Exact room-to-room cosine neighbor table: (K, win)
    sim_cc = ca @ ca.T
    # Ensure self room r is ALWAYS included first
    np.fill_diagonal(sim_cc, np.inf)
    if win < k_rooms:
        part = np.argpartition(-sim_cc, win - 1, axis=1)[:, :win]
        # Sort the top-win by similarity descending (puts self at col 0)
        row_ar = np.arange(k_rooms)[:, None]
        ord_idx = np.argsort(-sim_cc[row_ar, part], axis=1)
        room_win = part[row_ar, ord_idx]
    else:
        room_win = np.argsort(-sim_cc, axis=1)

    labels_a = np.asarray(labels_a, dtype=np.int32)
    n_total = len(labels_a)
    room_counts = np.bincount(labels_a, minlength=k_rooms).astype(np.float64)
    room_mass = room_counts / max(n_total, 1)

    q_idx = np.asarray(query_idx, dtype=np.int64)
    q_rooms = labels_a[q_idx]  # (Q,)
    q_win = room_win[q_rooms]  # (Q, win)

    # Exact mass share of those 6 rooms for each query
    mass_per_q = room_mass[q_win].sum(axis=1)  # (Q,)

    # Neighborhood room labels for B's top-15 and A's own top-15
    nb_rooms = labels_a[np.asarray(nn_b_k15, dtype=np.int64)]  # (Q, 15)
    na_rooms = labels_a[np.asarray(nn_a_k15, dtype=np.int64)]  # (Q, 15)

    # Vectorized membership test: (Q, 15, 1) == (Q, 1, win)
    cross_per_q = (nb_rooms[:, :, None] == q_win[:, None, :]).any(axis=2).mean(axis=1).astype(np.float64)
    native_per_q = (na_rooms[:, :, None] == q_win[:, None, :]).any(axis=2).mean(axis=1).astype(np.float64)

    cross_mean = float(cross_per_q.mean())
    native_mean = float(native_per_q.mean())
    mass_mean = float(mass_per_q.mean())
    denom = native_mean - mass_mean
    excess = float((cross_mean - mass_mean) / denom) if denom > 1e-12 else 0.0

    # Paired bootstrap over queries for excess containment + individual CIs
    rng = np.random.default_rng(seed)
    n_q = len(q_idx)
    boot_idx = rng.integers(0, n_q, size=(n_boot, n_q))
    b_cross = cross_per_q[boot_idx].mean(axis=1)
    b_native = native_per_q[boot_idx].mean(axis=1)
    b_mass = mass_per_q[boot_idx].mean(axis=1)
    b_denom = np.maximum(b_native - b_mass, 1e-12)
    b_excess = (b_cross - b_mass) / b_denom

    return {
        "n_rooms_window": int(win),
        "n_queries": int(n_q),
        "cross_contain_6": cross_mean,
        "cross_contain_6_ci": [float(np.percentile(b_cross, 2.5)), float(np.percentile(b_cross, 97.5))],
        "native_A_contain_6": native_mean,
        "native_A_contain_6_ci": [float(np.percentile(b_native, 2.5)), float(np.percentile(b_native, 97.5))],
        "mass_share_6": mass_mean,
        "mass_share_6_ci": [float(np.percentile(b_mass, 2.5)), float(np.percentile(b_mass, 97.5))],
        "excess_contain_6": excess,
        "excess_contain_6_ci": [float(np.percentile(b_excess, 2.5)), float(np.percentile(b_excess, 97.5))],
    }


def evaluate_macro_atlas_k_star(room_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply pre-registered P2 Macro-Atlas decision rule across K in {64, 150, 512, 1800, 8192}.

    Rule (Plan Section 6):
      Largest K where:
        (ari_ratio >= 0.60 OR ami_ratio >= 0.70)
        AND excess_contain_6 >= 0.75
    """
    passing_ks: list[int] = []
    per_k_flags: dict[str, bool] = {}
    for row in sorted(room_rows, key=lambda r: int(r["K"])):
        k_val = int(row["K"])
        ari_ratio = float(row["ari_ratio"])
        ami_ratio = float(row["ami_ratio"])
        excess = float(row["containment_6_B_in_A"]["excess_contain_6"])
        ok = (
            (ari_ratio >= MACRO_ATLAS_ARI_RATIO_MIN or ami_ratio >= MACRO_ATLAS_AMI_RATIO_MIN)
            and (excess >= MACRO_ATLAS_EXCESS_CONTAIN_MIN)
        )
        row["passes_macro_atlas"] = bool(ok)
        per_k_flags[str(k_val)] = bool(ok)
        if ok:
            passing_ks.append(k_val)

    k_star = max(passing_ks) if passing_ks else None
    return {
        "K_star": k_star,
        "passing_Ks": passing_ks,
        "per_K_pass": per_k_flags,
        "passes_ge_150": bool(k_star is not None and k_star >= 150),
        "thresholds": {
            "ari_ratio_min": MACRO_ATLAS_ARI_RATIO_MIN,
            "ami_ratio_min": MACRO_ATLAS_AMI_RATIO_MIN,
            "excess_contain_6_min": MACRO_ATLAS_EXCESS_CONTAIN_MIN,
        },
    }


def fit_spherical_kmeans_cpu(
    x: np.ndarray,
    k: int,
    seed: int = 42,
    n_iter: int = 25,
) -> np.ndarray:
    """Deterministic spherical k-means fallback on CPU (used in unit tests / tiny N)."""
    x_unit = l2_normalize(np.asarray(x, dtype=np.float32))
    n, d = x_unit.shape
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    c = x_unit[init_idx].copy()
    for _ in range(n_iter):
        # Assign in blocks to bound RAM
        labels = np.empty(n, dtype=np.int32)
        for a in range(0, n, 16384):
            b = min(n, a + 16384)
            labels[a:b] = np.argmax(x_unit[a:b] @ c.T, axis=1)
        new_c = np.zeros_like(c)
        counts = np.bincount(labels, minlength=k)
        np.add.at(new_c, labels, x_unit)
        empty = counts == 0
        if empty.any():
            reseed = rng.choice(n, size=int(empty.sum()), replace=False)
            new_c[empty] = x_unit[reseed]
        new_c = l2_normalize(new_c)
        shift = float(np.max(1.0 - np.sum(c * new_c, axis=1)))
        c = new_c
        if shift < 1e-5:
            break
    return c.astype(np.float32)


# ---------------------------------------------------------------------------
# Vector sources & streamed readers (memory-safe up to 19.3M rows)
# ---------------------------------------------------------------------------


@dataclass
class VectorSource:
    """Lazy, block-readable L2-normalized float32 vector source."""

    tag: str
    n_rows: int
    dim: int
    read_block: Callable[[int, int], np.ndarray]
    gather: Callable[[np.ndarray], np.ndarray]
    emeans_spec: dict[str, Any]


def _make_npy_source(
    tag: str,
    path: Path,
    *,
    pca_path: Path | None = None,
    row_slice: tuple[int, int] | None = None,
    indices: np.ndarray | None = None,
) -> VectorSource:
    arr = np.load(path, mmap_mode="r")
    n_raw, d_raw = int(arr.shape[0]), int(arr.shape[1])
    mean, comps = load_pca768_model(pca_path) if pca_path is not None else (None, None)
    dim = int(comps.shape[1]) if comps is not None else d_raw

    if indices is not None:
        idx = np.asarray(indices, dtype=np.int64)
        n_rows = int(len(idx))
    elif row_slice is not None:
        s0, s1 = row_slice
        idx = None
        n_rows = int(s1 - s0)
    else:
        s0, s1 = 0, n_raw
        idx = None
        n_rows = n_raw

    def _post(x: np.ndarray) -> np.ndarray:
        if mean is not None and comps is not None:
            return apply_pca768(x, mean, comps)
        return l2_normalize(np.asarray(x, dtype=np.float32)).astype(np.float32, copy=False)

    def read_block(a: int, b: int) -> np.ndarray:
        if idx is not None:
            sel = idx[a:b]
            o = np.argsort(sel)
            buf = np.empty((len(sel), d_raw), dtype=np.float32)
            buf[o] = np.asarray(arr[sel[o]], dtype=np.float32)
            return _post(buf)
        off = row_slice[0] if row_slice is not None else 0
        return _post(np.asarray(arr[off + a : off + b], dtype=np.float32))

    def gather(rows: np.ndarray) -> np.ndarray:
        r = np.asarray(rows, dtype=np.int64)
        if idx is not None:
            sel = idx[r]
        elif row_slice is not None:
            sel = r + row_slice[0]
        else:
            sel = r
        o = np.argsort(sel)
        buf = np.empty((len(sel), d_raw), dtype=np.float32)
        buf[o] = np.asarray(arr[sel[o]], dtype=np.float32)
        return _post(buf)

    spec: dict[str, Any] = {
        "mode": "npy",
        "path": str(path),
        "pca_path": str(pca_path) if pca_path is not None else None,
        "row_slice": list(row_slice) if row_slice is not None else None,
        "indices": None,  # populated on disk only if needed
    }
    return VectorSource(tag=tag, n_rows=n_rows, dim=dim, read_block=read_block, gather=gather, emeans_spec=spec)


def _make_sharded_fw500_sources(out_root: Path) -> tuple[VectorSource, VectorSource, int]:
    """Load aligned FineWeb-Edu 500-tok Jina & Qwen3 shards (11 shards x 140K = 1.54M).

    Respects P0's verified alignment map if OUT_ROOT/p0/fw500_row_map.json exists.
    """
    q_shards = sorted(glob.glob(str(FW500_QWEN3_DIR / "data-*.npy")))
    j_shards = sorted(glob.glob(str(FW500_JINA_DIR / "data-*.npy")))
    assert q_shards and j_shards, "FineWeb-Edu 500-tok shards missing"

    # Check if P0 wrote a verified shard row map
    p0_map_path = out_root / "p0" / "fw500_row_map.json"
    p0_map = json.loads(p0_map_path.read_text()) if p0_map_path.exists() else None
    prefix_per_shard: dict[str, int] = {}
    if p0_map and isinstance(p0_map.get("shard_counts"), dict):
        prefix_per_shard = {str(k): int(v) for k, v in p0_map["shard_counts"].items()}

    j_by_name = {Path(p).name: Path(p) for p in j_shards}
    q_items: list[tuple[np.ndarray, int, Path]] = []
    j_items: list[tuple[np.ndarray, int, Path]] = []
    starts = [0]

    for qp in q_shards:
        name = Path(qp).name
        assert name in j_by_name, f"Missing matching Jina shard for {name}"
        qa = np.load(qp, mmap_mode="r")
        ja = np.load(j_by_name[name], mmap_mode="r")
        n_use = prefix_per_shard.get(name, min(int(qa.shape[0]), int(ja.shape[0])))
        assert n_use <= int(qa.shape[0]) and n_use <= int(ja.shape[0])
        q_items.append((qa, n_use, Path(qp)))
        j_items.append((ja, n_use, j_by_name[name]))
        starts.append(starts[-1] + n_use)

    total = starts[-1]

    def _build_concat(tag: str, items: list[tuple[np.ndarray, int, Path]]) -> VectorSource:
        dim = int(items[0][0].shape[1])

        def read_block(a: int, b: int) -> np.ndarray:
            parts = []
            for (arr, n_i, _), s0, s1 in zip(items, starts[:-1], starts[1:]):
                lo, hi = max(a, s0), min(b, s1)
                if lo < hi:
                    parts.append(np.asarray(arr[lo - s0 : hi - s0], dtype=np.float32))
            x = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            return l2_normalize(x).astype(np.float32, copy=False)

        def gather(rows: np.ndarray) -> np.ndarray:
            r = np.asarray(rows, dtype=np.int64)
            out = np.empty((len(r), dim), dtype=np.float32)
            for (arr, n_i, _), s0, s1 in zip(items, starts[:-1], starts[1:]):
                m = (r >= s0) & (r < s1)
                if not m.any():
                    continue
                loc = r[m] - s0
                o = np.argsort(loc)
                tmp = np.empty((len(loc), dim), dtype=np.float32)
                tmp[o] = np.asarray(arr[loc[o]], dtype=np.float32)
                out[m] = tmp
            return l2_normalize(out).astype(np.float32, copy=False)

        spec = {
            "mode": "concat",
            "items": [{"path": str(p), "n_rows": int(n_i)} for (_, n_i, p) in items],
        }
        return VectorSource(tag=tag, n_rows=total, dim=dim, read_block=read_block, gather=gather, emeans_spec=spec)

    return _build_concat("fw15m_jina", j_items), _build_concat("fw15m_qwen3", q_items), total


# ---------------------------------------------------------------------------
# MONET 250K captions + DINOv2 PCA-768 staging (reused directly by P5-pre!)
# ---------------------------------------------------------------------------


def _pick_jina_doc_prompt(model: Any) -> tuple[str, str]:
    """Match lab convention (p2_jina_embed.py): always apply Jina's document-side prompt."""
    prompts = getattr(model, "prompts", None) or {}
    for key in ("passage", "document", "retrieval.passage", "doc"):
        if key in prompts:
            return key, prompts[key]
    return "__manual__", "Document: "


def ensure_monet250k_caches(out_root: Path) -> dict[str, Path]:
    """Stage & cache 250K MONET matched DINOv2 PCA-768 + Jina & Qwen3 caption embeddings.

    Writes:
      - OUT_ROOT/cache/monet250k_pool20m_row_idx.i64.npy   (250000,)
      - OUT_ROOT/cache/monet250k_dino_pca768.f16.npy       (250000, 768) fp16 L2-normed
      - OUT_ROOT/cache/monet250k_captions_jina.f16.npy     (250000, 768) fp16 L2-normed
      - OUT_ROOT/cache/monet250k_captions_qwen3.f16.npy    (250000, 1024) fp16 L2-normed
    Reused directly by P5-pre!
    """
    cache_dir = out_root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "row_idx": cache_dir / "monet250k_pool20m_row_idx.i64.npy",
        "dino": cache_dir / "monet250k_dino_pca768.f16.npy",
        "jina": cache_dir / "monet250k_captions_jina.f16.npy",
        "qwen3": cache_dir / "monet250k_captions_qwen3.f16.npy",
    }

    import pyarrow.parquet as pq

    # 1. Join pairs.parquet IDs to pool-20m/id.npy -> extract matched DINOv2 PCA-768
    if not paths["dino"].exists() or not paths["row_idx"].exists():
        t0 = time.monotonic()
        log("Joining 250K MONET pairs.parquet IDs against pool-20m/id.npy ...")
        pair_ids = pq.read_table(NEOMME_250K_PARQUET, columns=["id"]).column("id").to_pylist()
        p20_ids = np.load(MONET_POOL20M_DIR / "id.npy")
        # Fast sorted searchjoin (250K in 19.3M)
        order = np.argsort(p20_ids)
        sorted_ids = p20_ids[order]
        query_arr = np.asarray(pair_ids, dtype=p20_ids.dtype)
        pos = np.searchsorted(sorted_ids, query_arr)
        valid = (pos < len(sorted_ids)) & (sorted_ids[np.minimum(pos, len(sorted_ids) - 1)] == query_arr)
        n_miss = int((~valid).sum())
        assert n_miss == 0, f"MONET 250K -> pool-20m ID join missed {n_miss} rows!"
        row_idx = order[pos].astype(np.int64)
        np.save(paths["row_idx"], row_idx)

        dino1536 = np.load(MONET_POOL20M_DIR / "dino1536.f16.npy", mmap_mode="r")
        mean, comps = load_pca768_model()
        out_dino = np.empty((len(row_idx), 768), dtype=np.float16)
        # Read in sorted disk order for sequential NVMe I/O
        read_ord = np.argsort(row_idx)
        for s in range(0, len(row_idx), 32768):
            sl = read_ord[s : s + 32768]
            raw = np.asarray(dino1536[row_idx[sl]], dtype=np.float32)
            out_dino[sl] = apply_pca768(raw, mean, comps).astype(np.float16)
        tmp = paths["dino"].with_suffix(".tmp.npy")
        np.save(tmp, out_dino)
        tmp.rename(paths["dino"])
        log(f"Cached {paths['dino']} {out_dino.shape} in {time.monotonic() - t0:.1f}s")

    # 2. Embed 250K MONET captions with Jina v5 nano & Qwen3-0.6B (under GPU lease)
    need_jina = not paths["jina"].exists()
    need_qwen = not paths["qwen3"].exists()
    if need_jina or need_qwen:
        captions = (
            pq.read_table(NEOMME_250K_PARQUET, columns=["caption_florence-2-large"])
            .column("caption_florence-2-large")
            .to_pylist()
        )
        captions = [c[:3000] if (c and c.strip()) else " " for c in captions]
        assert len(captions) == 250_000, f"Expected 250,000 captions, got {len(captions)}"

        import torch
        from sentence_transformers import SentenceTransformer

        if need_jina:
            t0 = time.monotonic()
            log("Embedding 250K MONET captions with jina-v5-nano (document prompt) ...")
            with gpu_lease("p2-embed-monet250k-jina", "Embed 250K MONET captions with Jina v5 nano"):
                model = SentenceTransformer(
                    JINA_MODEL_ID,
                    device="cuda",
                    trust_remote_code=True,
                    model_kwargs={"torch_dtype": torch.bfloat16},
                    local_files_only=True,
                )
                pkey, ptext = _pick_jina_doc_prompt(model)
                out = np.empty((len(captions), 768), dtype=np.float16)
                for s in range(0, len(captions), 4096):
                    batch = captions[s : s + 4096]
                    if pkey == "__manual__":
                        vecs = model.encode(
                            [ptext + t for t in batch],
                            batch_size=128,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )
                    else:
                        vecs = model.encode(
                            batch,
                            prompt_name=pkey,
                            batch_size=128,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )
                    out[s : s + len(batch)] = l2_normalize(vecs).astype(np.float16)
                del model
                torch.cuda.empty_cache()
            tmp = paths["jina"].with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.rename(paths["jina"])
            wall = time.monotonic() - t0
            _record_ledger("p2_embed_monet250k_jina", wall, is_gpu=True, notes=f"n={len(captions)}, dim=768")
            log(f"Cached {paths['jina']} {out.shape} in {wall:.1f}s")

        if need_qwen:
            t0 = time.monotonic()
            log("Embedding 250K MONET captions with Qwen3-Embedding-0.6B (document contract) ...")
            with gpu_lease("p2-embed-monet250k-qwen3", "Embed 250K MONET captions with Qwen3-0.6B"):
                model = SentenceTransformer(
                    QWEN3_MODEL_ID,
                    device="cuda",
                    model_kwargs={"torch_dtype": torch.bfloat16},
                    tokenizer_kwargs={"padding_side": "left"},
                    local_files_only=True,
                )
                model.max_seq_length = 512
                out = np.empty((len(captions), 1024), dtype=np.float16)
                for s in range(0, len(captions), 4096):
                    batch = captions[s : s + 4096]
                    vecs = model.encode(
                        batch,
                        batch_size=128,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                    out[s : s + len(batch)] = l2_normalize(vecs).astype(np.float16)
                del model
                torch.cuda.empty_cache()
            tmp = paths["qwen3"].with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.rename(paths["qwen3"])
            wall = time.monotonic() - t0
            _record_ledger("p2_embed_monet250k_qwen3", wall, is_gpu=True, notes=f"n={len(captions)}, dim=1024")
            log(f"Cached {paths['qwen3']} {out.shape} in {wall:.1f}s")

    return paths


# ---------------------------------------------------------------------------
# Exact GPU top-k search (handles BOTH k <= 2048 via FAISS and k > 2048 via torch)
# ---------------------------------------------------------------------------


def exact_topk_streamed_gpu(
    src: VectorSource,
    pool_indices: np.ndarray,
    query_local_idx: np.ndarray,
    k: int,
    *,
    exclude_self: bool = True,
    db_block: int = 262_144,
    q_block: int = 256,
) -> np.ndarray:
    """Exact float32 cosine top-k of queries against pool_indices on GPU (TF32 off).

    Automatically delegates to `faiss_exact_topk` when the pool fits comfortably in memory
    AND `k_search <= 2048` (FAISS GPU hardware cap), and uses streamed PyTorch GPU blockwise
    matmul + merge when `k_search > 2048` (needed for proportional-k at N=4M, 19.3M!) or
    when `len(pool_indices) > 2_500_000`.
    Returns int32 neighbor indices in local pool coordinates [0..N-1], shape (Q, k).
    """
    n_pool = len(pool_indices)
    n_q = len(query_local_idx)
    k_search = min(n_pool, k + (1 if exclude_self else 0))

    q_vecs = src.gather(pool_indices[query_local_idx])

    # Fast path: contiguous in-RAM + exact GPU top-k via plato_metrics.faiss_exact_topk (returns scores, indices)
    if n_pool <= 2_500_000 and k_search <= 2048:
        db_vecs = src.gather(pool_indices)
        _, nn_ids = faiss_exact_topk(q_vecs, db_vecs, k=k_search, use_gpu=True)
        nn_ids = np.asarray(nn_ids, dtype=np.int32)
        if exclude_self:
            out = np.empty((n_q, k), dtype=np.int32)
            for i in range(n_q):
                row = nn_ids[i]
                filt = row[row != query_local_idx[i]]
                out[i] = filt[:k]
            return out
        return nn_ids[:, :k]

    # Streamed PyTorch float32 GPU top-k (supports arbitrary k up to 19,344+ and N=19.3M!)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    q_t = torch.from_numpy(np.ascontiguousarray(q_vecs, dtype=np.float32)).cuda()
    q_local_t = torch.from_numpy(np.asarray(query_local_idx, dtype=np.int64)).cuda()

    best_scores = torch.full((n_q, k), -1e9, dtype=torch.float32, device="cuda")
    best_ids = torch.full((n_q, k), -1, dtype=torch.int64, device="cuda")

    for a in range(0, n_pool, db_block):
        b = min(n_pool, a + db_block)
        m = b - a
        db_blk = src.gather(pool_indices[a:b])
        db_t = torch.from_numpy(np.ascontiguousarray(db_blk, dtype=np.float32)).cuda()
        k_blk = min(k_search, m)
        # Cap matmul workspace (qb * m * 4 B) <= 512 MiB
        qb = max(32, min(q_block, (128 * 1024 * 1024) // max(m, 1)))

        for qs in range(0, n_q, qb):
            qe = min(n_q, qs + qb)
            sc = q_t[qs:qe] @ db_t.T  # (qb, m)
            if exclude_self:
                ql = q_local_t[qs:qe]
                in_blk = (ql >= a) & (ql < b)
                if in_blk.any():
                    rows_hit = torch.nonzero(in_blk, as_tuple=False).squeeze(-1)
                    cols_hit = ql[in_blk] - a
                    sc[rows_hit, cols_hit] = -1e9
            blk_val, blk_loc = torch.topk(sc, k_blk, dim=1)
            blk_ids = blk_loc + a

            cat_val = torch.cat([best_scores[qs:qe], blk_val], dim=1)
            cat_ids = torch.cat([best_ids[qs:qe], blk_ids], dim=1)
            new_val, pos = torch.topk(cat_val, k, dim=1)
            best_scores[qs:qe] = new_val
            best_ids[qs:qe] = torch.gather(cat_ids, 1, pos)
            del sc, blk_val, blk_loc, blk_ids, cat_val, cat_ids, new_val, pos
        del db_t, db_blk

    out_np = best_ids.int().cpu().numpy()
    del q_t, q_local_t, best_scores, best_ids
    torch.cuda.empty_cache()
    return out_np


# ---------------------------------------------------------------------------
# Spherical e-means fitting via PY_EMEANS (handles 19.3M + on-the-fly PCA768)
# ---------------------------------------------------------------------------

_EMEANS_INLINE_WORKER = r'''
import json, queue, sys, threading, time
from pathlib import Path
import numpy as np
import torch
from faiss.contrib.e_means import Emeans

spec = json.loads(Path(sys.argv[1]).read_text())
k = int(spec["k"])
seed = int(spec["seed"])
epochs = int(spec["epochs"])
out_path = Path(spec["out_path"])
vspec = spec["vec_spec"]

def load_source(vs):
    if vs["mode"] == "npy":
        arr = np.load(vs["path"], mmap_mode="r")
        row_slice = vs.get("row_slice")
        s0, s1 = (int(row_slice[0]), int(row_slice[1])) if row_slice else (0, int(arr.shape[0]))
        n = s1 - s0
        pca_path = vs.get("pca_path")
        if pca_path:
            npz = np.load(pca_path)
            mean = np.ascontiguousarray(npz["mean"], np.float32)
            comps = np.ascontiguousarray(npz["components"], np.float32)
            d = int(comps.shape[1])
        else:
            mean = comps = None
            d = int(arr.shape[1])

        def post(x):
            x = np.asarray(x, np.float32)
            if mean is not None:
                x = (x - mean) @ comps
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

        def read_block(a, b):
            return post(arr[s0 + a : s0 + b])

        def gather(rows):
            rows = np.asarray(rows, np.int64) + s0
            o = np.argsort(rows)
            buf = np.empty((len(rows), int(arr.shape[1])), np.float32)
            buf[o] = np.asarray(arr[rows[o]], np.float32)
            return post(buf)

        return n, d, read_block, gather

    if vs["mode"] == "concat":
        items = []
        starts = [0]
        d = None
        for it in vs["items"]:
            arr = np.load(it["path"], mmap_mode="r")
            ni = int(it["n_rows"])
            d = int(arr.shape[1])
            items.append((arr, ni))
            starts.append(starts[-1] + ni)
        total = starts[-1]

        def post(x):
            x = np.asarray(x, np.float32)
            return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

        def read_block(a, b):
            parts = []
            for (arr, _), s0, s1 in zip(items, starts[:-1], starts[1:]):
                lo, hi = max(a, s0), min(b, s1)
                if lo < hi:
                    parts.append(np.asarray(arr[lo - s0 : hi - s0], np.float32))
            return post(np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0])

        def gather(rows):
            rows = np.asarray(rows, np.int64)
            out = np.empty((len(rows), d), np.float32)
            for (arr, _), s0, s1 in zip(items, starts[:-1], starts[1:]):
                m = (rows >= s0) & (rows < s1)
                if not m.any():
                    continue
                loc = rows[m] - s0
                o = np.argsort(loc)
                tmp = np.empty((len(loc), d), np.float32)
                tmp[o] = np.asarray(arr[loc[o]], np.float32)
                out[m] = tmp
            return post(out)

        return total, d, read_block, gather

    raise ValueError(vs["mode"])

n, d, read_block, gather = load_source(vspec)
assert k <= n, f"k={k} > n={n}"
rng = np.random.default_rng(seed)
t0 = time.monotonic()

em = Emeans(d, k, nepochs=epochs, seed=seed, spherical=True)
if n * d * 4 <= 4 * (1024 ** 3):
    X = read_block(0, n)
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)).cuda()
    del X
    C, _ = em.train(Xt)
    del Xt
else:
    init_idx = np.sort(rng.choice(n, k, replace=False))
    start_parts = [gather(init_idx[a : a + 65536]) for a in range(0, k, 65536)]
    start = np.concatenate(start_parts, axis=0)
    em.begin(n, torch.from_numpy(np.ascontiguousarray(start, np.float32)).cuda())
    del start, start_parts

    BLOCK = 65536
    nblk = (n + BLOCK - 1) // BLOCK
    rs = np.random.default_rng(seed + 7)
    B = int(em.recipe["batch_size"])
    P = 1 << 18

    def blocks(order, depth=4):
        q = queue.Queue(depth)
        end = object()
        err_tag = object()
        stop_ev = threading.Event()
        def work():
            try:
                for j in order:
                    if stop_ev.is_set():
                        break
                    a = int(j) * BLOCK
                    x = read_block(a, min(n, a + BLOCK))
                    q.put(x[rs.permutation(len(x))])
            except BaseException as exc:
                q.put((err_tag, exc))
            finally:
                q.put(end)
        th = threading.Thread(target=work, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is end:
                    break
                if isinstance(item, tuple) and len(item) == 2 and item[0] is err_tag:
                    raise RuntimeError(f"reader failed: {item[1]!r}") from item[1]
                yield item
        finally:
            stop_ev.set()
            while th.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    th.join(timeout=0.05)

    for e, nrows in enumerate(em.recipe["epoch_rows"]):
        fed = 0
        inb = 0
        buf = []
        for x in blocks(rng.permutation(nblk)):
            buf.append(x)
            while buf and fed < nrows:
                cur = np.concatenate(buf) if len(buf) > 1 else buf[0]
                buf = []
                take = min(B - inb, nrows - fed, len(cur), P)
                piece, rest = cur[:take], cur[take:]
                r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece, np.float32)).cuda())
                inb += take
                fed += take
                if inb == B or fed == nrows:
                    em.update(r)
                    inb = 0
                if len(rest):
                    buf = [rest]
            if fed >= nrows:
                break
        em.end_epoch()
    C = em.finalize()

torch.cuda.synchronize()
C_np = C.float().cpu().numpy()
del C
torch.cuda.empty_cache()
C_np /= np.maximum(np.linalg.norm(C_np, axis=1, keepdims=True), 1e-12)
assert np.isfinite(C_np).all() and len(C_np) == k
out_path.parent.mkdir(parents=True, exist_ok=True)
tmp = out_path.with_suffix(".tmp.npy")
np.save(tmp, C_np.astype(np.float32))
tmp.rename(out_path)
'''


def fit_or_load_spherical_emeans(
    src: VectorSource,
    k: int,
    seed: int,
    rooms_dir: Path,
    *,
    epochs: int = EMEANS_EPOCHS,
) -> np.ndarray:
    """Fit (or resume from cache) spherical e-means centroids via PY_EMEANS under GPU lease."""
    out_path = rooms_dir / f"{src.tag}_k{k}_s{seed}.npy"
    if out_path.exists():
        c = np.load(out_path)
        assert c.shape == (k, src.dim), f"Cached centroid shape mismatch: {c.shape}"
        return c.astype(np.float32)

    rooms_dir.mkdir(parents=True, exist_ok=True)
    spec_path = rooms_dir / f"{src.tag}_k{k}_s{seed}.spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "k": int(k),
                "seed": int(seed),
                "epochs": int(epochs),
                "out_path": str(out_path),
                "vec_spec": src.emeans_spec,
            },
            indent=2,
        )
    )

    t0 = time.monotonic()
    log(f"Fitting spherical e-means {src.tag} N={src.n_rows:,} d={src.dim} K={k} seed={seed} ...")
    with gpu_lease(f"p2-emeans-{src.tag}-k{k}-s{seed}", f"P2 spherical e-means {src.tag} K={k} s={seed}"):
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "4"
        subprocess.run(
            [str(PY_EMEANS), "-c", _EMEANS_INLINE_WORKER, str(spec_path)],
            check=True,
            env=env,
        )
    spec_path.unlink(missing_ok=True)
    wall = time.monotonic() - t0
    _record_ledger(f"p2_emeans_{src.tag}_k{k}_s{seed}", wall, is_gpu=True, notes=f"n={src.n_rows}, k={k}, seed={seed}")
    c = np.load(out_path).astype(np.float32)
    log(f"Fitted {out_path.name} in {wall:.1f}s")
    return c


def assign_centroids_gpu(src: VectorSource, centroids: np.ndarray, *, block: int = 262_144) -> np.ndarray:
    """Exact cosine nearest-centroid assignment on GPU for all src.n_rows rows."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    c_t = torch.from_numpy(np.ascontiguousarray(l2_normalize(centroids), dtype=np.float32)).cuda()
    k = len(centroids)
    qb = max(256, min(4096, (128 * 1024 * 1024) // max(k, 1)))
    labels = np.empty(src.n_rows, dtype=np.int32)
    for a in range(0, src.n_rows, block):
        b = min(src.n_rows, a + block)
        x_blk = src.read_block(a, b)
        x_t = torch.from_numpy(np.ascontiguousarray(x_blk, dtype=np.float32)).cuda()
        parts = []
        for s in range(0, len(x_t), qb):
            sc = x_t[s : s + qb] @ c_t.T
            parts.append(torch.argmax(sc, dim=1).int().cpu().numpy())
            del sc
        labels[a:b] = np.concatenate(parts, axis=0)
        del x_t, x_blk
    del c_t
    torch.cuda.empty_cache()
    return labels


# ---------------------------------------------------------------------------
# Pair registry
# ---------------------------------------------------------------------------


@dataclass
class PairSpec:
    pair_id: str
    label: str
    category: str
    separate_encoders: bool
    single_model_comparator: bool
    enc_a_name: str
    enc_b_name: str
    n_grid: list[int]
    build_sources: Callable[[Path], tuple[VectorSource, VectorSource]]


def build_pair_specs(out_root: Path) -> list[PairSpec]:
    """Build all 6 P2 pair specifications matching Plan Section 6."""
    # Exact row counts from on-disk headers (instant mmap header reads)
    n_monet19m = int(np.load(MONET_POOL20M_DIR / "clip512.f32.npy", mmap_mode="r").shape[0])
    n_monet2m = int(np.load(MONET_RANDOM2M_DIR / "clip-substrate.f32.npy", mmap_mode="r").shape[0])

    # FineWeb-Edu 1.5M aligned count
    q_shards = sorted(glob.glob(str(FW500_QWEN3_DIR / "data-*.npy")))
    n_fw15m = sum(int(np.load(p, mmap_mode="r").shape[0]) for p in q_shards)

    def _monet19m(_root: Path) -> tuple[VectorSource, VectorSource]:
        sa = _make_npy_source("monet19m_dino768", MONET_POOL20M_DIR / "dino1536.f16.npy", pca_path=PCA768_PATH)
        sb = _make_npy_source("monet19m_clip512", MONET_POOL20M_DIR / "clip512.f32.npy")
        return sa, sb

    def _monet2m_clip_siglip(_root: Path) -> tuple[VectorSource, VectorSource]:
        sa = _make_npy_source("monet2m_clip512", MONET_RANDOM2M_DIR / "clip-substrate.f32.npy")
        sb = _make_npy_source("monet2m_siglip1152", MONET_SIGLIP2M_PATH)
        return sa, sb

    def _monet2m_dino_siglip(_root: Path) -> tuple[VectorSource, VectorSource]:
        sa = _make_npy_source("monet2m_dino768", MONET_RANDOM2M_DIR / "dino-substrate.f32.npy", pca_path=PCA768_PATH)
        sb = _make_npy_source("monet2m_siglip1152", MONET_SIGLIP2M_PATH)
        return sa, sb

    def _fw15m_jina_qwen3(root: Path) -> tuple[VectorSource, VectorSource]:
        sa, sb, _ = _make_sharded_fw500_sources(root)
        return sa, sb

    def _monet250k_dino_jina(root: Path) -> tuple[VectorSource, VectorSource]:
        cp = ensure_monet250k_caches(root)
        sa = _make_npy_source("monet250k_dino768", cp["dino"])
        sb = _make_npy_source("monet250k_cap_jina768", cp["jina"])
        return sa, sb

    def _monet250k_dino_qwen3(root: Path) -> tuple[VectorSource, VectorSource]:
        cp = ensure_monet250k_caches(root)
        sa = _make_npy_source("monet250k_dino768", cp["dino"])
        sb = _make_npy_source("monet250k_cap_qwen1024", cp["qwen3"])
        return sa, sb

    def _neomme250k(_root: Path) -> tuple[VectorSource, VectorSource]:
        # Verify modality layout: [0..250000) images (mod=0), [250000..500000) captions (mod=1), pair_id=0..249999
        mod = np.load(NEOMME_500K_DIR / "modality.npy")
        pid = np.load(NEOMME_500K_DIR / "pair_id.npy")
        assert np.all(mod[:250_000] == 0) and np.all(mod[250_000:] == 1)
        assert np.array_equal(pid[:250_000], np.arange(250_000))
        assert np.array_equal(pid[250_000:], np.arange(250_000))
        sub = NEOMME_500K_DIR / "substrate.f32.npy"
        sa = _make_npy_source("neomme250k_img1024", sub, row_slice=(0, 250_000))
        sb = _make_npy_source("neomme250k_cap1024", sub, row_slice=(250_000, 500_000))
        return sa, sb

    return [
        PairSpec(
            pair_id="monet19m_dino_clip",
            label="MONET 19.3M: DINOv2 PCA-768 <-> CLIP 512",
            category="vision_cross_objective",
            separate_encoders=True,
            single_model_comparator=False,
            enc_a_name="DINOv2_PCA768",
            enc_b_name="CLIP_512",
            n_grid=[1_000, 10_000, 100_000, 1_000_000, 4_000_000, n_monet19m],
            build_sources=_monet19m,
        ),
        PairSpec(
            pair_id="monet2m_clip_siglip2",
            label="MONET 2M: CLIP 512 <-> SigLIP 2 1152",
            category="vision_same_objective",
            separate_encoders=True,
            single_model_comparator=False,
            enc_a_name="CLIP_512",
            enc_b_name="SigLIP2_1152",
            n_grid=[1_000, 10_000, 100_000, 1_000_000, n_monet2m],
            build_sources=_monet2m_clip_siglip,
        ),
        PairSpec(
            pair_id="monet2m_dino_siglip2",
            label="MONET 2M: DINOv2 PCA-768 <-> SigLIP 2 1152",
            category="vision_cross_objective",
            separate_encoders=True,
            single_model_comparator=False,
            enc_a_name="DINOv2_PCA768",
            enc_b_name="SigLIP2_1152",
            n_grid=[1_000, 10_000, 100_000, 1_000_000, n_monet2m],
            build_sources=_monet2m_dino_siglip,
        ),
        PairSpec(
            pair_id="fineweb15m_jina_qwen3",
            label="FineWeb-Edu 1.5M: Jina v5 nano <-> Qwen3-0.6B",
            category="text_same_modality",
            separate_encoders=True,
            single_model_comparator=False,
            enc_a_name="Jina_v5_nano_768",
            enc_b_name="Qwen3_0.6B_1024",
            n_grid=[1_000, 10_000, 100_000, 500_000, n_fw15m],
            build_sources=_fw15m_jina_qwen3,
        ),
        PairSpec(
            pair_id="monet250k_dino_jina",
            label="MONET 250K (True Cross-Modal Separate Encoders): DINOv2 PCA-768 <-> Jina v5 nano captions",
            category="cross_modal_separate_encoders",
            separate_encoders=True,
            single_model_comparator=False,
            enc_a_name="DINOv2_PCA768",
            enc_b_name="Jina_v5_nano_768_caption",
            n_grid=[1_000, 10_000, 50_000, 250_000],
            build_sources=_monet250k_dino_jina,
        ),
        PairSpec(
            pair_id="monet250k_dino_qwen3",
            label="MONET 250K (True Cross-Modal Separate Encoders): DINOv2 PCA-768 <-> Qwen3-0.6B captions",
            category="cross_modal_separate_encoders",
            separate_encoders=True,
            single_model_comparator=False,
            enc_a_name="DINOv2_PCA768",
            enc_b_name="Qwen3_0.6B_1024_caption",
            n_grid=[1_000, 10_000, 50_000, 250_000],
            build_sources=_monet250k_dino_qwen3,
        ),
        PairSpec(
            pair_id="neomme250k_img_cap",
            label="NeoMME 250K (Single-Model Contrastive Comparator): images <-> captions",
            category="cross_modal_single_model_comparator",
            separate_encoders=False,
            single_model_comparator=True,
            enc_a_name="NeoMME_image_1024",
            enc_b_name="NeoMME_caption_1024",
            n_grid=[1_000, 10_000, 50_000, 250_000],
            build_sources=_neomme250k,
        ),
    ]


# ---------------------------------------------------------------------------
# Section 1: Neighbor overlap across N (proportional-k headline + fixed-k + CKA)
# ---------------------------------------------------------------------------


def run_neighbors_for_pair(
    spec: PairSpec,
    src_a: VectorSource,
    src_b: VectorSource,
    seed: int = 42,
) -> dict[str, Any]:
    """Run nested N-sweep neighbor overlap + CKA (capped at 100K) for one encoder pair."""
    assert src_a.n_rows == src_b.n_rows, f"Row mismatch: {src_a.n_rows} vs {src_b.n_rows}"
    n_total = src_a.n_rows
    rng = np.random.default_rng(seed)
    perm_all = rng.permutation(n_total).astype(np.int64)

    rows_out: list[dict[str, Any]] = []
    # Compute CKA once on the largest N <= 100K subsample (reused for N > 100K)
    cka_100k_cache: dict[str, Any] | None = None

    for n_pool in spec.n_grid:
        n_use = min(int(n_pool), n_total)
        t0 = time.monotonic()
        pool_idx = perm_all[:n_use]
        n_q = min(N_QUERIES, n_use)
        q_local = np.arange(n_q, dtype=np.int64)

        k_prop = proportional_k(n_use)
        ks_eval = sorted(set([k_prop] + [k for k in FIXED_KS if k < n_use]))
        k_max = max(ks_eval)

        log(f"[{spec.pair_id}] neighbors N={n_use:,} n_q={n_q} k_prop={k_prop} k_max={k_max}")
        with gpu_lease(f"p2-nn-{spec.pair_id}-n{n_use}", f"P2 exact top-{k_max} {spec.pair_id} N={n_use}"):
            nn_a = exact_topk_streamed_gpu(src_a, pool_idx, q_local, k=k_max, exclude_self=True)
            nn_b = exact_topk_streamed_gpu(src_b, pool_idx, q_local, k=k_max, exclude_self=True)

        mknn_results: dict[str, Any] = {}
        for k in ks_eval:
            pq_scores = mknn_per_query(nn_a, nn_b, k)
            raw_mean = float(np.mean(pq_scores))
            ci = _unpack_ci(bootstrap_mean_ci(pq_scores, n_boot=1000, seed=seed))
            cal_res = mknn_calibrated(
                nn_a,
                nn_b,
                k=k,
                n_perm=PERM_K_SWEEP,
                alpha=PERM_ALPHA,
                seed=seed,
            )
            entry = _unpack_mknn_calibrated(cal_res, raw_fallback=raw_mean)
            entry["k"] = int(k)
            entry["raw_ci"] = [ci["ci_low"], ci["ci_high"]]
            entry["is_proportional_headline"] = bool(k == k_prop)
            mknn_results[str(k)] = entry

        # CKA null-calibration capped at N <= 100K (Review #18)
        cka_n = min(n_use, CKA_MAX_N)
        cka_capped = bool(n_use > CKA_MAX_N)
        if cka_capped and cka_100k_cache is not None:
            cka_entry = dict(cka_100k_cache)
            cka_entry["cka_capped_at_100k"] = True
            cka_entry["cka_subsample_n"] = int(cka_n)
        else:
            xa_c = src_a.gather(pool_idx[:cka_n])
            xb_c = src_b.gather(pool_idx[:cka_n])
            cka_raw_res = cka_linear_calibrated(
                xa_c,
                xb_c,
                n_perm=PERM_K_SWEEP,
                alpha=PERM_ALPHA,
                seed=seed,
                max_n=CKA_MAX_N,
            )
            cka_entry = dict(cka_raw_res) if isinstance(cka_raw_res, dict) else {"value": float(cka_raw_res)}
            cka_entry["cka_capped_at_100k"] = cka_capped
            cka_entry["cka_subsample_n"] = int(cka_n)
            if cka_n == CKA_MAX_N:
                cka_100k_cache = dict(cka_entry)
            del xa_c, xb_c

        wall = time.monotonic() - t0
        _record_ledger(f"p2_neighbors_{spec.pair_id}_n{n_use}", wall, is_gpu=True, notes=f"n={n_use}, k_prop={k_prop}")
        rows_out.append(
            {
                "N": int(n_use),
                "n_queries": int(n_q),
                "k_proportional": int(k_prop),
                "headline_proportional_mknn": mknn_results[str(k_prop)],
                "fixed_k_mknn": {str(k): mknn_results[str(k)] for k in FIXED_KS if str(k) in mknn_results},
                "cka_linear": cka_entry,
                "wall_s": round(wall, 2),
            }
        )

    return {
        "pair_id": spec.pair_id,
        "label": spec.label,
        "category": spec.category,
        "separate_encoders": spec.separate_encoders,
        "single_model_comparator": spec.single_model_comparator,
        "enc_a": spec.enc_a_name,
        "enc_b": spec.enc_b_name,
        "n_total": int(n_total),
        "perm_k": PERM_K_SWEEP,
        "perm_alpha": PERM_ALPHA,
        "cka_max_n": CKA_MAX_N,
        "curve": rows_out,
    }


# ---------------------------------------------------------------------------
# Section 2: Macro-Atlas Room Agreement K* at LARGEST N per pair ONLY
# ---------------------------------------------------------------------------


def run_rooms_for_pair(
    spec: PairSpec,
    src_a: VectorSource,
    src_b: VectorSource,
    rooms_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit spherical e-means (seeds 42, 43) at K in {64, 150, 512, 1800, 8192} at largest N."""
    assert src_a.n_rows == src_b.n_rows
    n_total = src_a.n_rows

    # Deterministic 4,096 queries + exact top-15 neighbors in A and B for 6-room containment
    rng = np.random.default_rng(seed)
    query_idx = np.sort(rng.choice(n_total, size=min(N_QUERIES, n_total), replace=False)).astype(np.int64)
    full_pool = np.arange(n_total, dtype=np.int64)

    log(f"[{spec.pair_id}] rooms: computing exact top-15 neighbors for {len(query_idx)} queries at N={n_total:,}")
    with gpu_lease(f"p2-rooms-nn15-{spec.pair_id}", f"P2 exact top-15 for room containment {spec.pair_id}"):
        nn_a15 = exact_topk_streamed_gpu(src_a, full_pool, query_idx, k=15, exclude_self=True)
        nn_b15 = exact_topk_streamed_gpu(src_b, full_pool, query_idx, k=15, exclude_self=True)

    room_rows: list[dict[str, Any]] = []
    for k_rooms in ROOM_K_GRID:
        if k_rooms >= n_total:
            continue
        t0 = time.monotonic()
        c_a: dict[int, np.ndarray] = {}
        c_b: dict[int, np.ndarray] = {}
        lab_a: dict[int, np.ndarray] = {}
        lab_b: dict[int, np.ndarray] = {}

        for s in ROOM_SEEDS:
            c_a[s] = fit_or_load_spherical_emeans(src_a, k_rooms, s, rooms_dir)
            c_b[s] = fit_or_load_spherical_emeans(src_b, k_rooms, s, rooms_dir)

        with gpu_lease(f"p2-assign-{spec.pair_id}-k{k_rooms}", f"P2 room assignment {spec.pair_id} K={k_rooms}"):
            for s in ROOM_SEEDS:
                lab_a[s] = assign_centroids_gpu(src_a, c_a[s])
                lab_b[s] = assign_centroids_gpu(src_b, c_b[s])

        # Same-encoder seed ceiling (ARI & AMI ONLY — NO raw NMI!)
        same_a = compute_ari_ami(lab_a[ROOM_SEEDS[0]], lab_a[ROOM_SEEDS[1]], seed=seed)
        same_b = compute_ari_ami(lab_b[ROOM_SEEDS[0]], lab_b[ROOM_SEEDS[1]], seed=seed + 1)
        ari_same_mean = 0.5 * (same_a["ari"] + same_b["ari"])
        ami_same_mean = 0.5 * (same_a["ami"] + same_b["ami"])

        # Cross-encoder across all 4 seed pairings
        cross_aris, cross_amis = [], []
        emi_methods = set()
        for sa in ROOM_SEEDS:
            for sb in ROOM_SEEDS:
                res = compute_ari_ami(lab_a[sa], lab_b[sb], seed=seed + sa * 10 + sb)
                cross_aris.append(res["ari"])
                cross_amis.append(res["ami"])
                emi_methods.add(res["ami_emi_method"])

        ari_cross = float(np.mean(cross_aris))
        ami_cross = float(np.mean(cross_amis))
        ari_ratio = float(ari_cross / max(ari_same_mean, 1e-12))
        ami_ratio = float(ami_cross / max(ami_same_mean, 1e-12))

        # 6-room containment (seed 42 primary, plus B-in-A and A-in-B directions)
        contain_b_in_a = compute_six_room_containment(
            c_a[ROOM_SEEDS[0]], lab_a[ROOM_SEEDS[0]], query_idx, nn_a15, nn_b15, seed=seed
        )
        contain_a_in_b = compute_six_room_containment(
            c_b[ROOM_SEEDS[0]], lab_b[ROOM_SEEDS[0]], query_idx, nn_b15, nn_a15, seed=seed + 1
        )

        wall = time.monotonic() - t0
        row = {
            "K": int(k_rooms),
            "N": int(n_total),
            "ari_same_A": float(same_a["ari"]),
            "ari_same_B": float(same_b["ari"]),
            "ari_same_mean": float(ari_same_mean),
            "ami_same_A": float(same_a["ami"]),
            "ami_same_B": float(same_b["ami"]),
            "ami_same_mean": float(ami_same_mean),
            "ari_cross": ari_cross,
            "ari_cross_spread": [float(min(cross_aris)), float(max(cross_aris))],
            "ami_cross": ami_cross,
            "ami_cross_spread": [float(min(cross_amis)), float(max(cross_amis))],
            "ari_ratio": ari_ratio,
            "ami_ratio": ami_ratio,
            "ami_emi_methods": sorted(emi_methods),
            "containment_6_B_in_A": contain_b_in_a,
            "containment_6_A_in_B": contain_a_in_b,
            "wall_s": round(wall, 2),
        }
        room_rows.append(row)
        log(
            f"[{spec.pair_id}] K={k_rooms}: ARI={ari_cross:.3f}/{ari_same_mean:.3f} (ratio={ari_ratio:.3f}), "
            f"AMI={ami_cross:.3f}/{ami_same_mean:.3f} (ratio={ami_ratio:.3f}), "
            f"contain6={contain_b_in_a['cross_contain_6']:.3f} "
            f"(native={contain_b_in_a['native_A_contain_6']:.3f}, mass={contain_b_in_a['mass_share_6']:.3f}, "
            f"excess={contain_b_in_a['excess_contain_6']:.3f})"
        )

    decision = evaluate_macro_atlas_k_star(room_rows)
    return {
        "pair_id": spec.pair_id,
        "label": spec.label,
        "category": spec.category,
        "separate_encoders": spec.separate_encoders,
        "single_model_comparator": spec.single_model_comparator,
        "enc_a": spec.enc_a_name,
        "enc_b": spec.enc_b_name,
        "N": int(n_total),
        "seeds": ROOM_SEEDS,
        "rooms": room_rows,
        "decision_macro_atlas": decision,
    }


# ---------------------------------------------------------------------------
# Section 3: Shared 4,096-row H0 Topology & Laplacian Functional Map Bands
# ---------------------------------------------------------------------------


def run_topology_for_pair(
    spec: PairSpec,
    src_a: VectorSource,
    src_b: VectorSource,
    seed: int = 42,
) -> dict[str, Any]:
    """Run H0 merge-hierarchy/MST overlap + shared-node Laplacian functional map on exact same 4,096 rows."""
    t0 = time.monotonic()
    n_total = src_a.n_rows
    n_sub = min(TOPO_SAMPLE_N, n_total)
    rng = np.random.default_rng(seed + 100)
    shared_rows = np.sort(rng.choice(n_total, size=n_sub, replace=False)).astype(np.int64)

    xa = src_a.gather(shared_rows)
    xb = src_b.gather(shared_rows)

    log(f"[{spec.pair_id}] topology & spectral on exact same {n_sub} shared rows (NOT centroids)")
    h0_res = h0_merge_and_mst_overlap(xa, xb, n_perm=PERM_K_SWEEP, seed=seed)
    spec_res = laplacian_functional_map_bands(xa, xb, k_nn=15, n_eigs=64)
    wall = time.monotonic() - t0
    _record_ledger(f"p2_topology_{spec.pair_id}", wall, is_gpu=False, notes=f"n_shared={n_sub}")
    return {
        "pair_id": spec.pair_id,
        "label": spec.label,
        "category": spec.category,
        "separate_encoders": spec.separate_encoders,
        "single_model_comparator": spec.single_model_comparator,
        "shared_nodes_type": "exact_shared_rows",
        "n_shared_rows": int(n_sub),
        "h0_merge_and_mst": h0_res,
        "laplacian_functional_map": spec_res,
        "wall_s": round(wall, 2),
    }


# ---------------------------------------------------------------------------
# Dry-run & CLI
# ---------------------------------------------------------------------------


def run_dry_run(settings: dict[str, Any], settings_sha: str, out_root: Path) -> dict[str, Any]:
    """Validate all input assets, shapes, and execution plan on CPU without touching GPU."""
    checks = {
        "pca768_exists": PCA768_PATH.exists(),
        "monet_pool20m_dino_exists": (MONET_POOL20M_DIR / "dino1536.f16.npy").exists(),
        "monet_pool20m_clip_exists": (MONET_POOL20M_DIR / "clip512.f32.npy").exists(),
        "monet_pool20m_ids_exists": (MONET_POOL20M_DIR / "id.npy").exists(),
        "monet_random2m_dino_exists": (MONET_RANDOM2M_DIR / "dino-substrate.f32.npy").exists(),
        "monet_random2m_clip_exists": (MONET_RANDOM2M_DIR / "clip-substrate.f32.npy").exists(),
        "monet_siglip2m_exists": MONET_SIGLIP2M_PATH.exists(),
        "neomme_250k_parquet_exists": NEOMME_250K_PARQUET.exists(),
        "neomme_500k_substrate_exists": (NEOMME_500K_DIR / "substrate.f32.npy").exists(),
        "fw500_jina_shards": len(glob.glob(str(FW500_JINA_DIR / "data-*.npy"))),
        "fw500_qwen3_shards": len(glob.glob(str(FW500_QWEN3_DIR / "data-*.npy"))),
        "py_emeans_exists": PY_EMEANS.exists(),
    }
    assert all(
        v if isinstance(v, bool) else v > 0 for v in checks.values()
    ), f"Dry-run asset check failed: {checks}"

    specs = build_pair_specs(out_root)
    summary = {
        "mode": "dry_run",
        "settings_sha256": settings_sha,
        "checks": checks,
        "pairs": [
            {
                "pair_id": s.pair_id,
                "category": s.category,
                "separate_encoders": s.separate_encoders,
                "single_model_comparator": s.single_model_comparator,
                "n_grid": s.n_grid,
                "k_prop_at_largest_n": proportional_k(s.n_grid[-1]),
                "room_K_grid": ROOM_K_GRID,
                "room_seeds": ROOM_SEEDS,
                "topo_shared_n": TOPO_SAMPLE_N,
            }
            for s in specs
        ],
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plato Campaign P2: Scale Horizon & Macro-Atlas")
    ap.add_argument(
        "--section",
        choices=["all", "neighbors", "rooms", "topology"],
        default="all",
        help="Which P2 section(s) to execute.",
    )
    ap.add_argument("--dry-run", action="store_true", help="CPU-only asset & plan validation; no GPU lease.")
    ap.add_argument("--pairs", nargs="*", default=None, help="Optional subset of pair_ids to run.")
    args = ap.parse_args(argv)

    out_root = Path(OUT_ROOT)
    p2_dir = out_root / "p2"
    rooms_dir = p2_dir / "rooms"

    if args.dry_run:
        try:
            settings, settings_sha = load_frozen_settings()
        except FileNotFoundError:
            settings, settings_sha = build_default_settings(), "<unfrozen-dry-run>"
        run_dry_run(settings, settings_sha, out_root)
        return 0

    settings, settings_sha = load_frozen_settings()
    p2_dir.mkdir(parents=True, exist_ok=True)
    specs = build_pair_specs(out_root)
    if args.pairs:
        wanted = set(args.pairs)
        specs = [s for s in specs if s.pair_id in wanted]
        assert specs, f"No matching pairs for {args.pairs}"

    seed = int(settings.get("seed", 42))
    sections = ["neighbors", "rooms", "topology"] if args.section == "all" else [args.section]

    results_neighbors: dict[str, Any] = {}
    results_rooms: dict[str, Any] = {}
    results_topo: dict[str, Any] = {}

    # Load existing partial results if resuming a single section
    for fname, dest in [
        ("p2_neighbors.json", results_neighbors),
        ("p2_rooms.json", results_rooms),
        ("p2_topology.json", results_topo),
    ]:
        fpath = p2_dir / fname
        if fpath.exists():
            prev = json.loads(fpath.read_text())
            if isinstance(prev.get("pairs"), dict):
                dest.update(prev["pairs"])

    for spec in specs:
        src_a, src_b = spec.build_sources(out_root)
        if "neighbors" in sections:
            results_neighbors[spec.pair_id] = run_neighbors_for_pair(spec, src_a, src_b, seed=seed)
            write_json_result(
                p2_dir / "p2_neighbors.json",
                {
                    "experiment": "P2_neighbors",
                    "headline_metric": "proportional_k_mknn",
                    "secondary_metrics": ["fixed_k_mknn_10_15_100", "cka_linear_capped_100k"],
                    "pairs": results_neighbors,
                },
                settings,
                settings_sha,
            )
        if "rooms" in sections:
            results_rooms[spec.pair_id] = run_rooms_for_pair(spec, src_a, src_b, rooms_dir, seed=seed)
            write_json_result(
                p2_dir / "p2_rooms.json",
                {
                    "experiment": "P2_rooms",
                    "metrics_used": ["ARI", "AMI", "containment_6"],
                    "raw_nmi_excluded": True,
                    "pairs": results_rooms,
                },
                settings,
                settings_sha,
            )
        if "topology" in sections:
            results_topo[spec.pair_id] = run_topology_for_pair(spec, src_a, src_b, seed=seed)
            write_json_result(
                p2_dir / "p2_topology.json",
                {
                    "experiment": "P2_topology",
                    "shared_nodes_type": "exact_shared_rows",
                    "n_shared_rows": TOPO_SAMPLE_N,
                    "pairs": results_topo,
                },
                settings,
                settings_sha,
            )

    write_json_result(
        p2_dir / "p2_summary.json",
        {
            "experiment": "P2_scale_horizon",
            "sections_run": sections,
            "k_star_decisions": {
                pid: r.get("decision_macro_atlas") for pid, r in results_rooms.items()
            },
            "neighbors_pairs": sorted(results_neighbors.keys()),
            "rooms_pairs": sorted(results_rooms.keys()),
            "topology_pairs": sorted(results_topo.keys()),
        },
        settings,
        settings_sha,
    )
    log("P2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
