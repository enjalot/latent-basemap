"""Experiment P1 — Three-Stage Cross-Encoder Docking Funnel (`p1_docking.py`).

Stages (from `plan-plato-campaign-20261126.md` & `review-plato-campaign-20261126.md`):
  - Stage 1 (Exact GPU Search Funnel):
      * 6 directed pairs (`Qwen3<->Jina`, `CLIP->DINO`, `SigLIP2->DINO`, `SigLIP2<->CLIP`)
        + equal-width `Nomic <-> Jina` (embeds 1M+ FineWeb chunks with cached Nomic once).
      * Explicit dimensional regime labels (`equal`, `narrower_to_wider`, `wider_to_narrower`).
      * Controls first (`ctrl-random-rot`, `ctrl-shuffled-pair`), `procrustes`,
        `procrustes-centered-only`, `ridge-rescaled`, `whitened-procrustes`,
        `procrustes-pca-r` (`r in {32,64,96,128,256,384,512,full}`) + single-encoder
        truncation baselines (`A@r`, `B@r`), 2 vision chains + 1 text chain, anchor sweep
        (`1K, 5K, 25K, 100K`), 1 fit + 1,000 query bootstrap 95% CIs.
      * Evaluates BOTH (i) docked query into native A pool (`A`-truth & `B`-truth) and
        (ii) docked query into docked B pool (`B`-truth projection distortion).
  - Stage 2 (4,096 Query Map Placement + Practical Competitors):
      * Top 3 embedding-docking arms from Stage 1 + controls placed on frozen target maps
        (`Jina` 1M chained 3D map, frozen `M1` MONET centroids via `place_rows_ms10`).
      * Compares against `direct-to-pos` (3-seed residual MLP width 1024 on 25K & 100K anchors)
        and `native-B-procrustes3d` (3-seed native B 3D map aligned in 3D via Umeyama Procrustes).
      * Evaluates Pre-registered Rules 1 & 2 and picks 1 winner for Stage 3.
  - Stage 3 (Whole-Pool 2M Docking, 50/50 Mixed Upgrade & `dock-plus-surgery`):
      * Single Stage-2 winner on `FineWeb 1M: Qwen3->Jina`, `MONET 2M: SigLIP2->DINO`,
        and `MONET 2M: CLIP->DINO`.
      * Whole-pool docking, 50/50 mixed-population upgrade (`native_A`, `arriving_B`,
        `cross_cohort_mixed` queries), and `dock-plus-surgery` reusing
        `local_surgery_20261123.r4_core.apply_arrival_r4` (`fit_all`, `margin=0.033`).
      * Evaluates Pre-registered Rule 3 (`existing_centroid_share >= 50%`,
        `arriving_B B15 lift >= +5.0 pts`, `native_A drop <= 0.5 pt`).

CLI:
  python p1_docking.py --stage {1,2,3,all} [--dry-run] [--out-root PATH]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.local_surgery_20261123.common import apply_frozen_pca, load_pca_model
from experiments.plato_20261126.p0_audit import (
    gather_fw500_texts,
    gather_fw500_vectors,
    list_fw500_aligned_shards,
)
from experiments.plato_20261126.plato_metrics import (
    apply_pca_procrustes,
    apply_procrustes,
    apply_ridge_rescaled,
    apply_single_pca_trunc,
    apply_whitened_procrustes,
    bootstrap_mean_ci,
    faiss_exact_topk,
    fit_pca_procrustes,
    fit_procrustes,
    fit_ridge_rescaled,
    fit_single_pca_trunc,
    fit_whitened_procrustes,
    l2_normalize,
    mknn_calibrated,
    mknn_per_query,
)
from experiments.plato_20261126.plato_settings import (
    OUT_ROOT,
    append_ledger,
    build_default_settings,
    check_disk_headroom,
    gpu_lease,
    load_frozen_settings,
    write_json_result,
)


def _log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[p1_docking]", *args, flush=True)


# ------------------------------------------------------------------ Common helpers
def _random_orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    if rows >= cols:
        Q, _ = np.linalg.qr(rng.standard_normal((rows, cols)))
        return Q[:, :cols].astype(np.float32)
    Q, _ = np.linalg.qr(rng.standard_normal((cols, rows)))
    return Q[:, :rows].T.astype(np.float32)


def fit_control_random_rot(X_src: np.ndarray, Y_tgt: np.ndarray, seed: int = 12345) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d_s, d_t = int(X_src.shape[1]), int(Y_tgt.shape[1])
    R = _random_orthonormal(rng, d_s, d_t)
    mu_src = np.asarray(X_src, np.float32).mean(axis=0)
    mu_tgt = np.asarray(Y_tgt, np.float32).mean(axis=0)
    return {
        "method": "ctrl_random_rot",
        "mu_src": mu_src,
        "mu_tgt": mu_tgt,
        "R": R,
        "scale": 1.0,
        "dim_src": d_s,
        "dim_tgt": d_t,
        "regime": "equal" if d_s == d_t else ("narrower_to_wider" if d_s < d_t else "wider_to_narrower"),
        "center": True,
        "frob_scale": False,
        "add_mu_tgt": True,
    }


def fit_control_shuffled_pair(X_src: np.ndarray, Y_tgt: np.ndarray, seed: int = 54321) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Y_tgt))
    model = fit_procrustes(X_src, Y_tgt[perm], center=True, frob_scale=True)
    model["method"] = "ctrl_shuffled_pair"
    return model


def _apply_arm(X: np.ndarray, model: dict[str, Any], renorm: bool = True) -> np.ndarray:
    m = model["method"]
    if m in ("procrustes", "ctrl_random_rot", "ctrl_shuffled_pair", "procrustes_centered_only"):
        return apply_procrustes(X, model, renorm=renorm)
    if m == "pca_procrustes":
        return apply_pca_procrustes(X, model, renorm=renorm)
    if m == "ridge_rescaled":
        return apply_ridge_rescaled(X, model, renorm=renorm)
    if m == "whitened_procrustes":
        return apply_whitened_procrustes(X, model, renorm=renorm)
    if m == "single_pca_trunc":
        return apply_single_pca_trunc(X, model, renorm=renorm)
    raise ValueError(f"Unknown docking model method: {m!r}")


def _score_nn_against_truths(
    nn_pred: np.ndarray,
    truth_a: np.ndarray,
    truth_b: np.ndarray | None,
    ks: list[int],
    n_boot: int = 1000,
    seed: int = 42,
    trunc_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"A_truth": {}}
    for k in ks:
        k_eff = min(k, nn_pred.shape[1], truth_a.shape[1])
        pq_a = mknn_per_query(nn_pred, truth_a, k=k_eff)
        out["A_truth"][f"k{k}"] = bootstrap_mean_ci(pq_a, n_boot=n_boot, seed=seed + k)
        if trunc_mask is not None and k == 400 and trunc_mask.any() and (~trunc_mask).any():
            out["A_truth"]["k400_truncated"] = bootstrap_mean_ci(pq_a[trunc_mask], n_boot=n_boot, seed=seed + 901)
            out["A_truth"]["k400_untruncated"] = bootstrap_mean_ci(pq_a[~trunc_mask], n_boot=n_boot, seed=seed + 902)
    if truth_b is not None:
        out["B_truth"] = {}
        for k in ks:
            k_eff = min(k, nn_pred.shape[1], truth_b.shape[1])
            pq_b = mknn_per_query(nn_pred, truth_b, k=k_eff)
            out["B_truth"][f"k{k}"] = bootstrap_mean_ci(pq_b, n_boot=n_boot, seed=seed + 1000 + k)
    return out


def score_3d_queries(
    q_coords: np.ndarray,
    ref_coords: np.ndarray,
    truth_a: np.ndarray,
    truth_b: np.ndarray | None,
    ks: list[int],
    use_gpu: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact 3D Euclidean nearest-neighbor scoring of queries against ref_coords."""
    k_max = min(max(ks), len(ref_coords))
    qc = np.ascontiguousarray(q_coords, dtype=np.float32)
    rc = np.ascontiguousarray(ref_coords, dtype=np.float32)

    if use_gpu and torch.cuda.is_available():
        nq = len(qc)
        nr = len(rc)
        R_t = torch.from_numpy(rc).cuda()
        Q_t = torch.from_numpy(qc).cuda()
        ids_out = np.empty((nq, k_max), dtype=np.int32)
        CH = 1 << 19
        for q0 in range(0, nq, 256):
            q1 = min(nq, q0 + 256)
            qb = Q_t[q0:q1]
            bd = torch.full((q1 - q0, k_max), float("inf"), device="cuda", dtype=torch.float32)
            bi = torch.zeros((q1 - q0, k_max), device="cuda", dtype=torch.int32)
            for a in range(0, nr, CH):
                r = R_t[a:a + CH]
                d = (qb[:, 0:1] - r[None, :, 0]) ** 2 + (qb[:, 1:2] - r[None, :, 1]) ** 2 + (qb[:, 2:3] - r[None, :, 2]) ** 2
                k_loc = min(k_max, len(r))
                dv, di = torch.topk(d, k_loc, dim=1, largest=False)
                del d
                di = di.to(torch.int32) + a
                cat_d = torch.cat([bd, dv], dim=1)
                cat_i = torch.cat([bi, di], dim=1)
                bd, sel = torch.topk(cat_d, k_max, dim=1, largest=False)
                bi = torch.gather(cat_i, 1, sel)
                del dv, di, cat_d, cat_i, sel
            ids_out[q0:q1] = bi.cpu().numpy()
        del R_t, Q_t
        torch.cuda.empty_cache()
    else:
        import faiss
        index = faiss.IndexFlatL2(3)
        index.add(rc)
        _, ids = index.search(qc, k_max)
        ids_out = ids.astype(np.int32)

    return _score_nn_against_truths(ids_out, truth_a, truth_b, ks=ks, n_boot=n_boot, seed=seed)


# ------------------------------------------------------------------ 3D Umeyama Procrustes & Direct-to-Pos MLP
def fit_umeyama_3d(X_src_3d: np.ndarray, Y_tgt_3d: np.ndarray) -> dict[str, Any]:
    """Fit 3D similarity Procrustes (rotation + isotropic scale + translation) X_src_3d -> Y_tgt_3d."""
    X = np.asarray(X_src_3d, dtype=np.float64)
    Y = np.asarray(Y_tgt_3d, dtype=np.float64)
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    Yc = Y - my
    cov = (Xc.T @ Yc) / max(len(X), 1)
    U, S, Vt = np.linalg.svd(cov)
    R = U @ Vt
    var_x = float(np.sum(Xc * Xc) / max(len(X), 1))
    scale = float(S.sum() / max(var_x, 1e-12))
    return {"mx": mx, "my": my, "R": R, "scale": scale}


def apply_umeyama_3d(X_3d: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    X = np.asarray(X_3d, dtype=np.float64)
    Y = float(model["scale"]) * ((X - model["mx"]) @ model["R"]) + model["my"]
    return Y.astype(np.float32)


class ResidualPosMLP(nn.Module):
    """3-layer residual MLP (width=1024) mapping Encoder B embedding -> Encoder A 3D coordinates."""

    def __init__(self, in_dim: int, width: int = 1024, n_layers: int = 3):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(width, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Linear(width, width),
                nn.LayerNorm(width),
            )
            for _ in range(max(1, n_layers - 1))
        ])
        self.act = nn.GELU()
        self.head = nn.Linear(width, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return self.head(h)


def train_direct_to_pos(
    X_tr: np.ndarray,
    Y_tr_3d: np.ndarray,
    X_val: np.ndarray,
    Y_val_3d: np.ndarray,
    X_q: np.ndarray,
    *,
    width: int = 1024,
    n_layers: int = 3,
    epochs: int = 40,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 42,
    use_gpu: bool = True,
) -> tuple[np.ndarray, dict[str, float]]:
    """Train 3-layer residual MLP `B_emb -> A_3d_pos` and return predicted 3D query coords."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

    # Standardize target 3D coordinates on train for stable optimization
    y_mu = Y_tr_3d.mean(axis=0, keepdims=True).astype(np.float32)
    y_sd = np.maximum(Y_tr_3d.std(axis=0, keepdims=True), 1e-6).astype(np.float32)

    Xt = torch.from_numpy(np.ascontiguousarray(X_tr, np.float32)).to(device)
    Yt = torch.from_numpy(np.ascontiguousarray((Y_tr_3d - y_mu) / y_sd, np.float32)).to(device)
    Xv = torch.from_numpy(np.ascontiguousarray(X_val, np.float32)).to(device)
    Yv = torch.from_numpy(np.ascontiguousarray((Y_val_3d - y_mu) / y_sd, np.float32)).to(device)

    model = ResidualPosMLP(X_tr.shape[1], width=width, n_layers=n_layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    n = len(Xt)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen, device=device)
        for a in range(0, n, batch_size):
            idx = perm[a:a + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(Xt[idx])
            loss = loss_fn(pred, Yt[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vloss = float(loss_fn(model(Xv), Yv).item())
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        Xq_t = torch.from_numpy(np.ascontiguousarray(X_q, np.float32)).to(device)
        pred_norm = model(Xq_t).cpu().numpy()
    pred_3d = (pred_norm * y_sd + y_mu).astype(np.float32)
    del Xt, Yt, Xv, Yv, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pred_3d, {"best_val_mse_std": round(best_val, 6)}


# ------------------------------------------------------------------ Nomic FineWeb embedding helper
def ensure_nomic_fw500(
    shards: list[dict[str, Any]],
    splits_fw: dict[str, np.ndarray],
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    """Embed FineWeb anchor_100k, val, query, and ref with cached `nomic-ai/nomic-embed-text-v1.5`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    roles = ("anchor_100k", "val", "query", "ref")
    paths = {r: cache_dir / f"nomic_{r}.f16.npy" for r in roles}
    if all(p.exists() for p in paths.values()):
        return {r: l2_normalize(np.asarray(np.load(paths[r]), np.float32)) for r in roles}

    _log("Embedding FineWeb splits with cached nomic-ai/nomic-embed-text-v1.5...")
    try:
        import einops  # noqa: F401
    except ImportError:
        for _cand in (
            "/data/venvs/latent-scope/lib/python3.12/site-packages",
            "/data/venvs/latent-data-modal/lib/python3.12/site-packages",
        ):
            if (Path(_cand) / "einops").is_dir() and _cand not in sys.path:
                sys.path.append(_cand)
                break
    t0 = time.monotonic()
    with gpu_lease("plato-p1-embed-nomic", "P1 Stage 1 Nomic v1.5 FineWeb 1.12M embed", vram_gb=16):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1.5",
            device="cuda",
            trust_remote_code=True,
            model_kwargs={"torch_dtype": torch.bfloat16},
            local_files_only=True,
        )
        model.max_seq_length = 512
        total_bytes = 0
        for r in roles:
            if paths[r].exists():
                continue
            idx = splits_fw[r]
            texts = [f"search_document: {t}" for t in gather_fw500_texts(shards, idx)]
            parts = []
            bs = 256
            for a in range(0, len(texts), bs * 32):
                sub = texts[a:a + bs * 32]
                emb = model.encode(sub, batch_size=bs, normalize_embeddings=True, show_progress_bar=False)
                parts.append(np.asarray(emb, dtype=np.float16))
            arr = np.concatenate(parts, axis=0)
            np.save(paths[r], arr)
            total_bytes += paths[r].stat().st_size
            _log(f"  nomic {r}: {arr.shape} saved")
        peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        del model
        torch.cuda.empty_cache()

    append_ledger(
        "p1_embed_nomic_fw500",
        gpu_h=(time.monotonic() - t0) / 3600.0,
        cpu_core_h=0.0,
        peak_vram_gb=peak_gb,
        disk_gib=total_bytes / (1024 ** 3),
    )
    return {r: l2_normalize(np.asarray(np.load(paths[r]), np.float32)) for r in roles}


# ------------------------------------------------------------------ Stage 1 Core Evaluation
def evaluate_directed_pair_stage1(
    pair_name: str,
    X_anc_full: np.ndarray,
    Y_anc_full: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_q: np.ndarray,
    Y_q: np.ndarray,
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    nn_a: np.ndarray,
    nn_b: np.ndarray,
    *,
    settings: dict[str, Any],
    use_gpu: bool = True,
    trunc_mask: np.ndarray | None = None,
    fast: bool = False,
) -> dict[str, Any]:
    p1_cfg = settings["p1"]
    ks = [15, 100] if fast else list(p1_cfg["eval_ks"])
    k_max = min(max(ks), len(Y_ref))
    n_boot = 100 if fast else int(settings["stats"]["query_n_boot"])
    prim_n = min(int(p1_cfg["primary_anchor_n"]), len(X_anc_full))
    X_a = X_anc_full[:prim_n]
    Y_a = Y_anc_full[:prim_n]
    d_s, d_t = int(X_a.shape[1]), int(Y_a.shape[1])
    regime = "equal" if d_s == d_t else ("narrower_to_wider" if d_s < d_t else "wider_to_narrower")

    def _eval_model(model: dict[str, Any], eval_docked_ref: bool = True) -> dict[str, Any]:
        q_dock = _apply_arm(X_q, model, renorm=True)
        _, pred_vs_a = faiss_exact_topk(q_dock, Y_ref, k=k_max, use_gpu=use_gpu)
        res = {
            "docked_q_vs_native_A": _score_nn_against_truths(
                pred_vs_a, nn_a, nn_b, ks=ks, n_boot=n_boot, seed=42, trunc_mask=trunc_mask
            )
        }
        if eval_docked_ref:
            # Dock references in chunks to keep RAM modest
            r_dock = np.empty((len(X_ref), d_t), dtype=np.float32)
            for a in range(0, len(X_ref), 131072):
                b = min(len(X_ref), a + 131072)
                r_dock[a:b] = _apply_arm(X_ref[a:b], model, renorm=True)
            _, pred_vs_b = faiss_exact_topk(q_dock, r_dock, k=k_max, use_gpu=use_gpu)
            res["docked_q_vs_docked_B"] = _score_nn_against_truths(
                pred_vs_b, nn_a, nn_b, ks=ks, n_boot=n_boot, seed=142
            )
            del r_dock
        return res

    arms: dict[str, Any] = {}
    # Controls FIRST
    arms["ctrl-random-rot"] = _eval_model(fit_control_random_rot(X_a, Y_a), eval_docked_ref=False)
    arms["ctrl-shuffled-pair"] = _eval_model(fit_control_shuffled_pair(X_a, Y_a), eval_docked_ref=False)

    # Core linear/orthogonal arms
    m_proc = fit_procrustes(X_a, Y_a, center=True, frob_scale=True)
    arms["procrustes"] = _eval_model(m_proc, eval_docked_ref=True)

    m_cent = copy.deepcopy(m_proc)
    m_cent["method"] = "procrustes_centered_only"
    m_cent["add_mu_tgt"] = False
    arms["procrustes-centered-only"] = _eval_model(m_cent, eval_docked_ref=False)

    m_ridge = fit_ridge_rescaled(X_a, Y_a, X_val, Y_val, alphas=tuple(p1_cfg["ridge_alphas"]))
    arms["ridge-rescaled"] = _eval_model(m_ridge, eval_docked_ref=True)
    arms["ridge-rescaled"]["best_alpha"] = m_ridge["best_alpha"]

    m_white = fit_whitened_procrustes(X_a, Y_a, eps=float(p1_cfg["whitened_eps"]))
    arms["whitened-procrustes"] = _eval_model(m_white, eval_docked_ref=True)

    # PCA-r rank curve + single-encoder truncation baselines (Review #3)
    ranks = [16, 32] if fast else list(p1_cfg["pca_ranks"])
    max_r = min(d_s, d_t, len(X_a))
    pca_curve: dict[str, Any] = {}
    single_trunc_A: dict[str, Any] = {}
    single_trunc_B: dict[str, Any] = {}
    for r in ranks:
        if r >= max_r:
            continue
        m_pr = fit_pca_procrustes(X_a, Y_a, rank=r)
        pca_curve[f"r{r}"] = _eval_model(m_pr, eval_docked_ref=False)

        # Single-encoder truncation baseline: A@r vs A@full
        m_ta = fit_single_pca_trunc(Y_a, rank=r)
        qa_tr = apply_single_pca_trunc(Y_q, m_ta, renorm=True)
        ra_tr = apply_single_pca_trunc(Y_ref, m_ta, renorm=True)
        _, pred_ta = faiss_exact_topk(qa_tr, ra_tr, k=k_max, use_gpu=use_gpu)
        single_trunc_A[f"r{r}"] = {
            "explained_variance_ratio": round(m_ta["explained_variance_ratio"], 5),
            "scores": _score_nn_against_truths(pred_ta, nn_a, None, ks=ks, n_boot=n_boot, seed=200 + r),
        }
        del ra_tr

        # Single-encoder truncation baseline: B@r vs B@full
        m_tb = fit_single_pca_trunc(X_a, rank=r)
        qb_tr = apply_single_pca_trunc(X_q, m_tb, renorm=True)
        rb_tr = apply_single_pca_trunc(X_ref, m_tb, renorm=True)
        _, pred_tb = faiss_exact_topk(qb_tr, rb_tr, k=k_max, use_gpu=use_gpu)
        single_trunc_B[f"r{r}"] = {
            "explained_variance_ratio": round(m_tb["explained_variance_ratio"], 5),
            "scores": _score_nn_against_truths(pred_tb, nn_b, None, ks=ks, n_boot=n_boot, seed=300 + r),
        }
        del rb_tr

    # Anchor sweep (1K, 5K, 25K, 100K)
    sweep_ns = [64, 128] if fast else [n for n in p1_cfg["anchor_sweep"] if n <= len(X_anc_full)]
    anchor_sweep: dict[str, Any] = {}
    for n_anc in sweep_ns:
        mp = fit_procrustes(X_anc_full[:n_anc], Y_anc_full[:n_anc], center=True, frob_scale=True)
        mr = fit_ridge_rescaled(
            X_anc_full[:n_anc], Y_anc_full[:n_anc], X_val, Y_val, alphas=tuple(p1_cfg["ridge_alphas"])
        )
        anchor_sweep[str(n_anc)] = {
            "procrustes": _eval_model(mp, eval_docked_ref=False),
            "ridge-rescaled": _eval_model(mr, eval_docked_ref=False),
        }

    return {
        "pair": pair_name,
        "dim_src": d_s,
        "dim_tgt": d_t,
        "regime": regime,
        "primary_anchor_n": int(prim_n),
        "arms": arms,
        "pca_procrustes_curve": pca_curve,
        "single_encoder_truncation_A": single_trunc_A,
        "single_encoder_truncation_B": single_trunc_B,
        "anchor_sweep": anchor_sweep,
    }


def _select_top_stage1_arms(stage1_pairs: dict[str, Any], top_k: int = 3) -> list[str]:
    candidates = ("procrustes", "ridge-rescaled", "whitened-procrustes", "procrustes-centered-only")
    scores: dict[str, list[float]] = {c: [] for c in candidates}
    for pdata in stage1_pairs.values():
        arms = pdata.get("arms") or {}
        for c in candidates:
            if c not in arms:
                continue
            vs_a = arms[c]["docked_q_vs_native_A"]
            k_key = "k400" if "k400" in vs_a["A_truth"] else "k100"
            a_sc = float(vs_a["A_truth"][k_key]["mean"])
            b_sc = float(vs_a["B_truth"][k_key]["mean"])
            scores[c].append(0.5 * (a_sc + b_sc))
    ranked = sorted(
        [(float(np.mean(v)), k) for k, v in scores.items() if v],
        key=lambda x: -x[0],
    )
    return [k for _, k in ranked[:top_k]]


# ------------------------------------------------------------------ Frozen 3D map builders for Stage 2/3
def _plato_gpu_emeans(
    X_arr: np.ndarray,
    k: int,
    seed: int,
    epochs: int = 5,
    batch_size: int = 65536,
    tag: str = "plato-km",
) -> np.ndarray:
    """In-process spherical k-means on CUDA under Plato's exclusive GPU lease (zero writes outside Plato)."""
    n, d = X_arr.shape
    k = max(1, min(int(k), int(n)))
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    C0 = np.asarray(X_arr[init_idx], dtype=np.float32)
    C0 /= np.maximum(np.linalg.norm(C0, axis=1, keepdims=True), 1e-12)

    with gpu_lease(f"plato-km-{tag}", f"P1 spherical k-means {tag} k={k}", vram_gb=20):
        device = torch.device("cuda")
        C = torch.from_numpy(C0).to(device=device, dtype=torch.float32)
        for _ in range(epochs):
            perm = rng.permutation(n)
            sums = torch.zeros((k, d), device=device, dtype=torch.float32)
            cnts = torch.zeros(k, device=device, dtype=torch.float32)
            Ct = C.t().contiguous()
            for a in range(0, n, batch_size):
                b = min(n, a + batch_size)
                xb = torch.from_numpy(np.asarray(X_arr[perm[a:b]], dtype=np.float32)).to(device, non_blocking=True)
                xb = torch.nn.functional.normalize(xb, dim=1)
                if k <= 16384:
                    best_i = (xb @ Ct).argmax(dim=1)
                else:
                    best_s = torch.full((b - a,), -1e9, device=device, dtype=torch.float32)
                    best_i = torch.zeros(b - a, device=device, dtype=torch.long)
                    for ca in range(0, k, 16384):
                        cb = min(k, ca + 16384)
                        sc = xb @ Ct[:, ca:cb]
                        ms, mi = sc.max(dim=1)
                        up = ms > best_s
                        best_s = torch.where(up, ms, best_s)
                        best_i = torch.where(up, mi + ca, best_i)
                sums.index_add_(0, best_i, xb)
                cnts.index_add_(0, best_i, torch.ones(b - a, device=device, dtype=torch.float32))
            alive = cnts > 0
            if alive.any():
                C[alive] = torch.nn.functional.normalize(sums[alive], dim=1)
            dead = (~alive).nonzero(as_tuple=False).squeeze(1)
            if dead.numel() > 0:
                re_idx = rng.choice(n, size=int(dead.numel()), replace=(dead.numel() > n))
                xr = torch.from_numpy(np.asarray(X_arr[re_idx], dtype=np.float32)).to(device)
                C[dead] = torch.nn.functional.normalize(xr, dim=1)
        out = C.cpu().numpy()
        del C, sums, cnts
        torch.cuda.empty_cache()
    return out


_PLATO_CUML_SNIPPET = r"""
import sys, numpy as np
from cuml.manifold import UMAP
v_path, out_path, seed, n_nb = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
V = np.load(v_path).astype(np.float32)
Y = UMAP(n_components=3, n_neighbors=n_nb, min_dist=0.1, metric="cosine", random_state=seed, init="spectral").fit_transform(V)
Y = np.asarray(Y, dtype=np.float64)
assert np.isfinite(Y).all(), "Non-finite cuML 3D UMAP coords"
np.save(out_path, Y)
"""


def _plato_cuml_umap(V_path: Path, out_path: Path, seed: int = 42, n_neighbors: int = 15, tag: str = "umap") -> np.ndarray:
    """Run cuML 3D UMAP under Plato's exclusive GPU lease (zero writes outside Plato)."""
    import subprocess
    out_path = Path(out_path)
    if out_path.exists():
        return np.load(out_path).astype(np.float64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gpu_lease(f"plato-umap-{tag}-s{seed}", f"P1 cuML 3D UMAP {tag} s{seed}", vram_gb=20):
        subprocess.run(
            ["/data/latent-basemap/cuml_py", "-c", _PLATO_CUML_SNIPPET, str(V_path), str(out_path), str(seed), str(n_neighbors)],
            check=True,
        )
    return np.load(out_path).astype(np.float64)


class _PlatoLeaseAdapter:
    """Adapter exposing `.release()` while delegating exclusively to `plato_settings.gpu_lease`."""

    def __init__(self, tag: str, vram_gb: int = 22):
        self._cm = gpu_lease(f"plato-surg-{tag}", f"P1 Stage 3 surgery {tag}", vram_gb=vram_gb)
        self._cm.__enter__()

    def release(self) -> None:
        self._cm.__exit__(None, None, None)


def _patch_local_surgery_guards():
    """Context manager redirecting local_surgery_20261123 lease & ledger exclusively to Plato."""
    import contextlib

    @contextlib.contextmanager
    def _cm():
        from experiments.local_surgery_20261123 import (
            common,
            r2_b3_placement,
            r3_c3_undersupply,
            r3_c4_whole_recipe,
            r4_core,
            surgery_core,
        )
        # 2026-11-26 takeover fix: r3_c3_undersupply (`_build_top_up_children`, used by the frozen
        # `top_up` recipe) and r2_b3_placement import `lease`/`log_ledger` by name, so they must be
        # patched too; otherwise they fall through to the read-only ruler-20261109 lease/ledger.
        mods = (common, surgery_core, r2_b3_placement, r3_c3_undersupply, r3_c4_whole_recipe, r4_core)
        saved_lease = [(m, getattr(m, "lease", None)) for m in mods]
        saved_ledger = [(m, getattr(m, "log_ledger", None)) for m in mods]
        try:
            for m in mods:
                if hasattr(m, "lease"):
                    setattr(m, "lease", lambda tag="surg": _PlatoLeaseAdapter(str(tag)))
                if hasattr(m, "log_ledger"):
                    setattr(m, "log_ledger", lambda *a, **kw: None)
            yield
        finally:
            for m, fn in saved_lease:
                if fn is not None:
                    setattr(m, "lease", fn)
            for m, fn in saved_ledger:
                if fn is not None:
                    setattr(m, "log_ledger", fn)

    return _cm()


def build_or_load_chained_3d_map(
    X_ref: np.ndarray,
    X_anc: np.ndarray,
    X_val: np.ndarray,
    X_q: np.ndarray,
    cache_dir: Path,
    *,
    tag: str,
    seed: int = 42,
    k_coarse: int = 2048,
    k_fine: int = 32768,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build or load a frozen 2-level chained 3D basemap (e-means + cuML 3D UMAP + chain_step + ms10)."""
    req = ("c_coarse.npy", "w_coarse.npy", "c_fine.npy", "w_fine.npy", "pos_ref.f32.npy", "pos_anc.f32.npy", "pos_val.f32.npy", "pos_q.f32.npy")
    if not dry_run and all((cache_dir / f).exists() for f in req):
        return {f.split(".")[0]: np.load(cache_dir / f) for f in req}

    if dry_run:
        # Fast deterministic CPU PCA-3D chained map surrogate for dry-run (writes nothing to disk)
        rng = np.random.default_rng(seed)
        mu = X_ref.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(X_ref - mu, full_matrices=False)
        P3 = Vt[:3].T.astype(np.float32)
        c_idx = rng.choice(len(X_ref), size=min(32, len(X_ref)), replace=False)
        c_fine = l2_normalize(X_ref[c_idx])
        w_fine = ((c_fine - mu) @ P3).astype(np.float64)
        c_coarse = c_fine[:min(8, len(c_fine))]
        w_coarse = w_fine[:len(c_coarse)]
        return {
            "c_coarse": c_coarse,
            "w_coarse": w_coarse,
            "c_fine": c_fine,
            "w_fine": w_fine,
            "pos_ref": ((X_ref - mu) @ P3).astype(np.float32),
            "pos_anc": ((X_anc - mu) @ P3).astype(np.float32),
            "pos_val": ((X_val - mu) @ P3).astype(np.float32),
            "pos_q": ((X_q - mu) @ P3).astype(np.float32),
        }

    cache_dir.mkdir(parents=True, exist_ok=True)
    from experiments.local_surgery_20261123.surgery_core import chain_step, place_rows_ms10

    k_c = min(k_coarse, max(64, len(X_ref) // 64))
    k_f = min(k_fine, max(k_c * 2, len(X_ref) // 16))
    t0 = time.monotonic()

    c_coarse = _plato_gpu_emeans(X_ref, k_c, seed=seed, epochs=5, tag=f"{tag}-cc-s{seed}")
    c_fine = _plato_gpu_emeans(X_ref, k_f, seed=seed + 1000, epochs=5, tag=f"{tag}-cf-s{seed}")
    np.save(cache_dir / "c_coarse.npy", c_coarse)
    np.save(cache_dir / "c_fine.npy", c_fine)

    w_coarse = _plato_cuml_umap(
        cache_dir / "c_coarse.npy", cache_dir / "w_coarse.npy", seed=seed, n_neighbors=15, tag=f"{tag}-s{seed}"
    ).astype(np.float64)
    np.save(cache_dir / "w_coarse.npy", w_coarse)

    with gpu_lease(f"plato-map-{tag}-s{seed}", f"P1 chained 3D map {tag} seed {seed}", vram_gb=20):
        _, par_fc = faiss_exact_topk(c_fine, c_coarse, k=min(15, len(c_coarse)), use_gpu=True)
        w_fine = chain_step(c_fine, c_coarse, w_coarse, par_fc.astype(np.int32), rfrac=0.45, K=15)
        np.save(cache_dir / "w_fine.npy", w_fine)
        _, i15_ref = faiss_exact_topk(X_ref, c_fine, k=15, use_gpu=True)
        _, i15_anc = faiss_exact_topk(X_anc, c_fine, k=15, use_gpu=True)
        _, i15_val = faiss_exact_topk(X_val, c_fine, k=15, use_gpu=True)
        _, i15_q = faiss_exact_topk(X_q, c_fine, k=15, use_gpu=True)
        peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    pos_ref = place_rows_ms10(i15_ref.astype(np.int32), lambda s: np.asarray(X_ref[np.asarray(s)], np.float32), w_fine, c_fine, threads=12)
    pos_anc = place_rows_ms10(i15_anc.astype(np.int32), lambda s: np.asarray(X_anc[np.asarray(s)], np.float32), w_fine, c_fine, threads=12)
    pos_val = place_rows_ms10(i15_val.astype(np.int32), lambda s: np.asarray(X_val[np.asarray(s)], np.float32), w_fine, c_fine, threads=12)
    pos_q = place_rows_ms10(i15_q.astype(np.int32), lambda s: np.asarray(X_q[np.asarray(s)], np.float32), w_fine, c_fine, threads=12)

    np.save(cache_dir / "pos_ref.f32.npy", pos_ref)
    np.save(cache_dir / "pos_anc.f32.npy", pos_anc)
    np.save(cache_dir / "pos_val.f32.npy", pos_val)
    np.save(cache_dir / "pos_q.f32.npy", pos_q)
    append_ledger(
        f"p1_map_{tag}_s{seed}",
        gpu_h=(time.monotonic() - t0) / 3600.0,
        cpu_core_h=0.0,
        peak_vram_gb=peak_gb,
        disk_gib=sum((cache_dir / f).stat().st_size for f in req) / (1024 ** 3),
    )
    return {
        "c_coarse": c_coarse, "w_coarse": w_coarse, "c_fine": c_fine, "w_fine": w_fine,
        "pos_ref": pos_ref, "pos_anc": pos_anc, "pos_val": pos_val, "pos_q": pos_q,
    }


def place_vectors_on_frozen_map(
    X: np.ndarray,
    c_fine: np.ndarray,
    w_fine: np.ndarray,
    use_gpu: bool = True,
    dry_run: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place vectors `X` onto frozen centroids `(c_fine, w_fine)` via exact top-15 + `place_rows_ms10`."""
    k = min(15, len(c_fine))
    s15, i15 = faiss_exact_topk(X, c_fine, k=k, use_gpu=use_gpu)
    if dry_run:
        # Lightweight barycentric placement surrogate for CPU dry-run
        w = np.clip(s15, 1e-4, None)
        w = w / w.sum(axis=1, keepdims=True)
        pos = np.einsum("bk,bkd->bd", w, w_fine[i15]).astype(np.float32)
        return pos, i15.astype(np.int32), s15.astype(np.float32)
    from experiments.local_surgery_20261123.surgery_core import place_rows_ms10
    pos = place_rows_ms10(
        i15.astype(np.int32),
        lambda s: np.asarray(X[np.asarray(s)], np.float32),
        np.asarray(w_fine, np.float64),
        np.asarray(c_fine, np.float32),
        threads=12,
    )
    return pos, i15.astype(np.int32), s15.astype(np.float32)


# ------------------------------------------------------------------ Stage 1, 2, 3 Drivers
def _load_monet2m_data(settings: dict[str, Any], splits_m2: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    assets = settings["assets"]
    pca_mean, pca_comps = load_pca_model()
    r2_dino = np.load(assets["monet_random_2m_dino"], mmap_mode="r")
    r2_clip = np.load(assets["monet_random_2m_clip"], mmap_mode="r")
    r2_sig = np.load(assets["monet_random_2m_siglip2"], mmap_mode="r")

    def _gather_dino(idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), 768), dtype=np.float32)
        for a in range(0, len(idx), 262144):
            b = min(len(idx), a + 262144)
            out[a:b], _ = apply_frozen_pca(np.asarray(r2_dino[idx[a:b]], np.float32), pca_mean, pca_comps)
        return out

    out: dict[str, dict[str, np.ndarray]] = {"dino": {}, "clip": {}, "siglip2": {}}
    for role in ("anchor_100k", "val", "query", "ref"):
        idx = splits_m2[role]
        out["dino"][role] = _gather_dino(idx)
        out["clip"][role] = l2_normalize(np.asarray(r2_clip[idx], np.float32))
        out["siglip2"][role] = l2_normalize(np.asarray(r2_sig[idx], np.float32))
    return out


def _build_synthetic_dryrun_bundle(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_anc, n_val, n_q, n_ref = 128, 64, 64, 512
    n_tot = n_anc + n_val + n_q + n_ref
    # Shared 24-d latent topics + encoder-specific noise
    Z = rng.standard_normal((n_tot, 24)).astype(np.float32)

    def _make_enc(dim: int, noise: float) -> dict[str, np.ndarray]:
        P = _random_orthonormal(rng, 24, dim)
        X = l2_normalize(Z @ P + rng.standard_normal((n_tot, dim)).astype(np.float32) * noise)
        c = 0
        d = {}
        d["anchor_100k"] = X[c:c + n_anc]; c += n_anc
        d["val"] = X[c:c + n_val]; c += n_val
        d["query"] = X[c:c + n_q]; c += n_q
        d["ref"] = X[c:c + n_ref]
        return d

    encs = {
        "jina": _make_enc(48, 0.15),
        "qwen3": _make_enc(64, 0.15),
        "nomic": _make_enc(48, 0.18),
        "dino": _make_enc(48, 0.15),
        "clip": _make_enc(32, 0.20),
        "siglip2": _make_enc(64, 0.16),
    }
    nns = {}
    for k, ed in encs.items():
        _, idx = faiss_exact_topk(ed["query"], ed["ref"], k=100, use_gpu=False)
        nns[k] = idx.astype(np.int32)
    return {"encs": encs, "nns": nns}


def run_stage1(
    out_root: Path = OUT_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    p1_dir = out_root / "p1"
    if dry_run:
        settings = build_default_settings()
        sha = "dry-run"
        bundle = _build_synthetic_dryrun_bundle(seed=int(settings["seed"]))
        encs, nns = bundle["encs"], bundle["nns"]
        fw_trunc = None
        use_gpu = False
    else:
        check_disk_headroom()
        settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
        p1_dir.mkdir(parents=True, exist_ok=True)
        shards = list_fw500_aligned_shards(settings)
        splits_fw = dict(np.load(out_root / "p0" / "splits_fw500.npz"))
        splits_m2 = dict(np.load(out_root / "p0" / "splits_monet2m.npz"))
        nn_dir = out_root / "p0" / "native_nn"
        top_k = int(settings["p0"]["native_topk"])

        encs = {"jina": {}, "qwen3": {}, "nomic": {}}
        for role in ("anchor_100k", "val", "query", "ref"):
            encs["jina"][role] = gather_fw500_vectors(shards, splits_fw[role], "jina")
            encs["qwen3"][role] = gather_fw500_vectors(shards, splits_fw[role], "qwen3")
        encs["nomic"] = ensure_nomic_fw500(shards, splits_fw, p1_dir / "nomic_fw500")

        # Native top-2000 for Nomic + Jina<->Nomic ceiling
        nomic_nn_path = nn_dir / f"fw1m_nomic_top{top_k}.i32.npy"
        if not nomic_nn_path.exists():
            with gpu_lease("plato-p1-nn-nomic", "P1 native top-2000 for Nomic FineWeb 1M", vram_gb=20):
                _, ids = faiss_exact_topk(encs["nomic"]["query"], encs["nomic"]["ref"], k=top_k, use_gpu=True)
            np.save(nomic_nn_path, ids.astype(np.int32))

        m2_data = _load_monet2m_data(settings, splits_m2)
        encs.update(m2_data)
        nns = {
            "jina": np.load(nn_dir / f"fw1m_jina_top{top_k}.i32.npy"),
            "qwen3": np.load(nn_dir / f"fw1m_qwen3_top{top_k}.i32.npy"),
            "nomic": np.load(nomic_nn_path),
            "dino": np.load(nn_dir / f"monet2m_dino_top{top_k}.i32.npy"),
            "clip": np.load(nn_dir / f"monet2m_clip_top{top_k}.i32.npy"),
            "siglip2": np.load(nn_dir / f"monet2m_siglip2_top{top_k}.i32.npy"),
        }
        trunc_p = out_root / "p0" / "fw_query_truncated.npy"
        fw_trunc = np.load(trunc_p) if trunc_p.exists() else None
        use_gpu = True

    pair_specs = [
        ("qwen3_to_jina", "qwen3", "jina", True),
        ("jina_to_qwen3", "jina", "qwen3", True),
        ("nomic_to_jina", "nomic", "jina", False),
        ("jina_to_nomic", "jina", "nomic", False),
        ("clip_to_dino", "clip", "dino", False),
        ("siglip2_to_dino", "siglip2", "dino", False),
        ("siglip2_to_clip", "siglip2", "clip", False),
        ("clip_to_siglip2", "clip", "siglip2", False),
    ]

    pairs_out: dict[str, Any] = {}
    for pname, src, tgt, use_trunc in pair_specs:
        _log(f"Stage 1 evaluating {pname} ({src} -> {tgt})...")
        if use_gpu:
            with gpu_lease(f"plato-p1-s1-{pname}", f"P1 Stage 1 exact search {pname}", vram_gb=22):
                pairs_out[pname] = evaluate_directed_pair_stage1(
                    pname,
                    encs[src]["anchor_100k"], encs[tgt]["anchor_100k"],
                    encs[src]["val"], encs[tgt]["val"],
                    encs[src]["query"], encs[tgt]["query"],
                    encs[src]["ref"], encs[tgt]["ref"],
                    nns[tgt], nns[src],
                    settings=settings,
                    use_gpu=True,
                    trunc_mask=fw_trunc if use_trunc else None,
                    fast=dry_run,
                )
        else:
            pairs_out[pname] = evaluate_directed_pair_stage1(
                pname,
                encs[src]["anchor_100k"], encs[tgt]["anchor_100k"],
                encs[src]["val"], encs[tgt]["val"],
                encs[src]["query"], encs[tgt]["query"],
                encs[src]["ref"], encs[tgt]["ref"],
                nns[tgt], nns[src],
                settings=settings,
                use_gpu=False,
                trunc_mask=None,
                fast=dry_run,
            )

    # 3 chains: 2 vision (wider middle vs narrower middle) + 1 text
    prim_n = min(int(settings["p1"]["primary_anchor_n"]), len(encs["dino"]["anchor_100k"]))
    ks = [15, 100] if dry_run else list(settings["p1"]["eval_ks"])
    n_boot = 100 if dry_run else int(settings["stats"]["query_n_boot"])
    chain_specs = [
        ("clip_to_siglip2_to_dino", "clip", "siglip2", "dino", "wider_middle", "clip_to_dino"),
        ("siglip2_to_clip_to_dino", "siglip2", "clip", "dino", "narrower_middle", "siglip2_to_dino"),
        ("qwen3_to_nomic_to_jina", "qwen3", "nomic", "jina", "equal_width_middle", "qwen3_to_jina"),
    ]
    chains_out: dict[str, Any] = {}
    for cname, s0, s1, s2, bneck, direct_key in chain_specs:
        m1 = fit_procrustes(encs[s0]["anchor_100k"][:prim_n], encs[s1]["anchor_100k"][:prim_n])
        m2 = fit_procrustes(encs[s1]["anchor_100k"][:prim_n], encs[s2]["anchor_100k"][:prim_n])
        q_mid = apply_procrustes(encs[s0]["query"], m1, renorm=True)
        q_end = apply_procrustes(q_mid, m2, renorm=True)
        k_max = min(max(ks), len(encs[s2]["ref"]))
        if use_gpu:
            with gpu_lease(f"plato-p1-chain-{cname}", f"P1 Stage 1 chain {cname}", vram_gb=20):
                _, pred = faiss_exact_topk(q_end, encs[s2]["ref"], k=k_max, use_gpu=True)
        else:
            _, pred = faiss_exact_topk(q_end, encs[s2]["ref"], k=k_max, use_gpu=False)
        k_ref = "k400" if "k400" in pairs_out[direct_key]["arms"]["procrustes"]["docked_q_vs_native_A"]["A_truth"] else "k100"
        chains_out[cname] = {
            "bottleneck": bneck,
            "docked_q_vs_native_A": _score_nn_against_truths(pred, nns[s2], nns[s0], ks=ks, n_boot=n_boot, seed=77),
            "direct_ref_A_k400": pairs_out[direct_key]["arms"]["procrustes"]["docked_q_vs_native_A"]["A_truth"][k_ref],
        }

    # Nomic <-> Jina raw cross-encoder ceiling
    k_prop = max(10, int(len(encs["jina"]["ref"]) * float(settings["p0"]["proportional_k_frac"])))
    nomic_jina_ceiling = {
        "n_ref": int(len(encs["jina"]["ref"])),
        "mknn@15": mknn_calibrated(nns["nomic"], nns["jina"], k=15, n_perm=20 if dry_run else 200, seed=42),
        f"mknn@0.1pct(k={k_prop})": mknn_calibrated(
            nns["nomic"], nns["jina"], k=min(k_prop, nns["jina"].shape[1]), n_perm=20 if dry_run else 200, seed=42
        ),
    }

    top3 = _select_top_stage1_arms(pairs_out, top_k=int(settings["p1"]["stage2_top_arms"]))
    payload = {
        "dry_run": bool(dry_run),
        "wall_s": round(time.monotonic() - t0, 2),
        "top3_arms": top3,
        "nomic_vs_jina_ceiling": nomic_jina_ceiling,
        "pairs": pairs_out,
        "chains": chains_out,
    }
    if not dry_run:
        write_json_result(p1_dir / "p1_stage1.json", payload, settings, sha)
        append_ledger("p1_stage1", gpu_h=(time.monotonic() - t0) / 3600.0, cpu_core_h=0.0, peak_vram_gb=0.0, disk_gib=0.0)
        _log(f"Stage 1 done; top3={top3}")
    return payload


def run_stage2(
    out_root: Path = OUT_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    p1_dir = out_root / "p1"
    if dry_run:
        settings = build_default_settings()
        sha = "dry-run"
        s1_doc = run_stage1(out_root=out_root, dry_run=True)
        top3 = s1_doc["top3_arms"]
        bundle = _build_synthetic_dryrun_bundle(seed=int(settings["seed"]))
        encs, nns = bundle["encs"], bundle["nns"]
        use_gpu = False
        seeds = [42]
        ks = [15, 100]
        n_boot = 100
        mlp_epochs = 3
        mlp_width = 64
        anc_ns = [64, 128]
    else:
        check_disk_headroom()
        settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
        s1_doc = json.loads((p1_dir / "p1_stage1.json").read_text(encoding="utf-8"))
        top3 = list(s1_doc["top3_arms"])
        shards = list_fw500_aligned_shards(settings)
        splits_fw = dict(np.load(out_root / "p0" / "splits_fw500.npz"))
        splits_m2 = dict(np.load(out_root / "p0" / "splits_monet2m.npz"))
        nn_dir = out_root / "p0" / "native_nn"
        top_k = int(settings["p0"]["native_topk"])

        encs = {"jina": {}, "qwen3": {}, "nomic": {}}
        for role in ("anchor_100k", "val", "query", "ref"):
            encs["jina"][role] = gather_fw500_vectors(shards, splits_fw[role], "jina")
            encs["qwen3"][role] = gather_fw500_vectors(shards, splits_fw[role], "qwen3")
        encs["nomic"] = ensure_nomic_fw500(shards, splits_fw, p1_dir / "nomic_fw500")
        encs.update(_load_monet2m_data(settings, splits_m2))
        nns = {
            "jina": np.load(nn_dir / f"fw1m_jina_top{top_k}.i32.npy"),
            "qwen3": np.load(nn_dir / f"fw1m_qwen3_top{top_k}.i32.npy"),
            "nomic": np.load(nn_dir / f"fw1m_nomic_top{top_k}.i32.npy"),
            "dino": np.load(nn_dir / f"monet2m_dino_top{top_k}.i32.npy"),
            "clip": np.load(nn_dir / f"monet2m_clip_top{top_k}.i32.npy"),
            "siglip2": np.load(nn_dir / f"monet2m_siglip2_top{top_k}.i32.npy"),
        }
        use_gpu = True
        seeds = list(settings["stochastic_seeds"])
        ks = list(settings["p1"]["eval_ks"])
        n_boot = int(settings["stats"]["query_n_boot"])
        mlp_epochs = int(settings["p1"]["direct_to_pos_epochs"])
        mlp_width = int(settings["p1"]["direct_to_pos_width"])
        anc_ns = list(settings["p1"]["direct_to_pos_anchors"])

    # Frozen target maps: Jina 1M and M1 DINO PCA-768
    jina_map = build_or_load_chained_3d_map(
        encs["jina"]["ref"], encs["jina"]["anchor_100k"], encs["jina"]["val"], encs["jina"]["query"],
        p1_dir / "frozen_jina1m_map", tag="jina1m", seed=42, dry_run=dry_run,
    )
    if dry_run:
        dino_map = build_or_load_chained_3d_map(
            encs["dino"]["ref"], encs["dino"]["anchor_100k"], encs["dino"]["val"], encs["dino"]["query"],
            p1_dir / "dry_dino_map", tag="dino", seed=42, dry_run=True,
        )
    else:
        m1_dir = Path(settings["assets"]["monet_m1_dir"])
        c18 = l2_normalize(np.load(m1_dir / "levels" / "18" / "centroids.npy"))
        w18 = np.load(m1_dir / "map" / "world-18.npy").astype(np.float64)
        dino_cache = p1_dir / "frozen_m1_on_monet2m"
        dino_cache.mkdir(parents=True, exist_ok=True)
        dino_map = {"c_fine": c18, "w_fine": w18}
        for role in ("ref", "anchor_100k", "val", "query"):
            rp = dino_cache / f"pos_{role}.f32.npy"
            if rp.exists():
                dino_map[f"pos_{role}"] = np.load(rp)
            else:
                with gpu_lease(f"plato-p1-m1place-{role}", f"P1 place MONET 2M {role} on M1", vram_gb=20):
                    pos, _, _ = place_vectors_on_frozen_map(encs["dino"][role], c18, w18, use_gpu=True)
                np.save(rp, pos)
                dino_map[f"pos_{role}"] = pos
        dino_map["pos_anc"] = dino_map["pos_anchor_100k"]
        dino_map["pos_q"] = dino_map["pos_query"]

    target_maps = {"jina": jina_map, "dino": dino_map}
    stage2_pairs = [
        ("qwen3_to_jina", "qwen3", "jina"),
        ("nomic_to_jina", "nomic", "jina"),
        ("clip_to_dino", "clip", "dino"),
        ("siglip2_to_dino", "siglip2", "dino"),
    ]

    prim_n = min(int(settings["p1"]["primary_anchor_n"]), len(encs["dino"]["anchor_100k"]))
    results_pairs: dict[str, Any] = {}
    arm_b400_scores: dict[str, list[float]] = {a: [] for a in top3}
    rule1_checks: dict[str, bool] = {}

    for pname, src, tgt in stage2_pairs:
        _log(f"Stage 2 map placement for {pname}...")
        tmap = target_maps[tgt]
        c_fine, w_fine = tmap["c_fine"], tmap["w_fine"]
        pos_ref_A, pos_anc_A, pos_val_A, pos_q_A = tmap["pos_ref"], tmap["pos_anc"], tmap["pos_val"], tmap["pos_q"]
        rms_scale = max(float(np.linalg.norm(pos_q_A - pos_q_A.mean(0), axis=1).mean()), 1e-6)

        X_a = encs[src]["anchor_100k"][:prim_n]
        Y_a = encs[tgt]["anchor_100k"][:prim_n]
        X_val, Y_val = encs[src]["val"], encs[tgt]["val"]
        X_q = encs[src]["query"]

        methods_out: dict[str, Any] = {}
        # Native A reference map score
        methods_out["native_A_map"] = score_3d_queries(
            pos_q_A, pos_ref_A, nns[tgt], nns[src], ks=ks, use_gpu=use_gpu, n_boot=n_boot, seed=42
        )
        methods_out["native_A_map"]["rms_drift_3d"] = 0.0

        # Controls + Top 3 embedding docking arms
        fitters = {
            "ctrl-random-rot": lambda: fit_control_random_rot(X_a, Y_a),
            "ctrl-shuffled-pair": lambda: fit_control_shuffled_pair(X_a, Y_a),
            "procrustes": lambda: fit_procrustes(X_a, Y_a, center=True, frob_scale=True),
            "procrustes-centered-only": lambda: {**fit_procrustes(X_a, Y_a, center=True, frob_scale=True), "method": "procrustes_centered_only", "add_mu_tgt": False},
            "ridge-rescaled": lambda: fit_ridge_rescaled(X_a, Y_a, X_val, Y_val, alphas=tuple(settings["p1"]["ridge_alphas"])),
            "whitened-procrustes": lambda: fit_whitened_procrustes(X_a, Y_a, eps=float(settings["p1"]["whitened_eps"])),
        }
        for arm_name in ["ctrl-random-rot", "ctrl-shuffled-pair"] + top3:
            model = fitters[arm_name]()
            q_dock = _apply_arm(X_q, model, renorm=True)
            if use_gpu:
                with gpu_lease(f"plato-p1-s2-{pname}-{arm_name}", f"P1 Stage 2 place {pname} {arm_name}", vram_gb=20):
                    pos_q_dock, _, _ = place_vectors_on_frozen_map(q_dock, c_fine, w_fine, use_gpu=True)
                    sc = score_3d_queries(pos_q_dock, pos_ref_A, nns[tgt], nns[src], ks=ks, use_gpu=True, n_boot=n_boot)
            else:
                pos_q_dock, _, _ = place_vectors_on_frozen_map(q_dock, c_fine, w_fine, use_gpu=False, dry_run=True)
                sc = score_3d_queries(pos_q_dock, pos_ref_A, nns[tgt], nns[src], ks=ks, use_gpu=False, n_boot=n_boot)
            sc["rms_drift_3d"] = round(float(np.sqrt(np.mean(np.sum((pos_q_dock - pos_q_A) ** 2, axis=1))) / rms_scale), 4)
            methods_out[arm_name] = sc
            if arm_name in arm_b400_scores:
                k_key = "k400" if "k400" in sc["A_truth"] else "k100"
                arm_b400_scores[arm_name].append(0.5 * (float(sc["A_truth"][k_key]["mean"]) + float(sc["B_truth"][k_key]["mean"])))

        # Practical competitor 1: `direct-to-pos` (3 seeds, 25K & 100K anchors)
        for n_anc in anc_ns:
            n_use = min(int(n_anc), len(encs[src]["anchor_100k"]))
            seed_runs = []
            for sd in seeds:
                if use_gpu:
                    with gpu_lease(f"plato-p1-d2p-{pname}-{n_use}-s{sd}", f"P1 direct-to-pos {pname} {n_use} s{sd}", vram_gb=12):
                        pq_pred, meta = train_direct_to_pos(
                            encs[src]["anchor_100k"][:n_use], pos_anc_A[:n_use],
                            X_val, pos_val_A, X_q,
                            width=mlp_width, n_layers=int(settings["p1"]["direct_to_pos_layers"]),
                            epochs=mlp_epochs, batch_size=int(settings["p1"]["direct_to_pos_batch_size"]),
                            lr=float(settings["p1"]["direct_to_pos_lr"]), seed=sd, use_gpu=True,
                        )
                        sc = score_3d_queries(pq_pred, pos_ref_A, nns[tgt], nns[src], ks=ks, use_gpu=True, n_boot=n_boot, seed=sd)
                else:
                    pq_pred, meta = train_direct_to_pos(
                        encs[src]["anchor_100k"][:n_use], pos_anc_A[:n_use],
                        X_val, pos_val_A, X_q,
                        width=mlp_width, n_layers=3, epochs=mlp_epochs, batch_size=64, lr=1e-3, seed=sd, use_gpu=False,
                    )
                    sc = score_3d_queries(pq_pred, pos_ref_A, nns[tgt], nns[src], ks=ks, use_gpu=False, n_boot=n_boot, seed=sd)
                sc["rms_drift_3d"] = round(float(np.sqrt(np.mean(np.sum((pq_pred - pos_q_A) ** 2, axis=1))) / rms_scale), 4)
                sc["train_meta"] = meta
                seed_runs.append(sc)
            # Aggregate across seeds (mean over seeds; keep seed 0 CIs + seed spread)
            agg = copy.deepcopy(seed_runs[0])
            for tr_k in ("A_truth", "B_truth"):
                for k_lbl in list(agg[tr_k].keys()):
                    vals = [float(r[tr_k][k_lbl]["mean"]) for r in seed_runs]
                    agg[tr_k][k_lbl]["mean"] = float(np.mean(vals))
                    agg[tr_k][k_lbl]["seed_min"] = float(np.min(vals))
                    agg[tr_k][k_lbl]["seed_max"] = float(np.max(vals))
            agg["rms_drift_3d"] = round(float(np.mean([r["rms_drift_3d"] for r in seed_runs])), 4)
            methods_out[f"direct-to-pos-{n_use // 1000 if n_use >= 1000 else n_use}{'k' if n_use >= 1000 else ''}"] = agg

        # Practical competitor 2: `native-B-procrustes3d` (3 seeds)
        nat_runs = []
        for sd in seeds:
            b_map = build_or_load_chained_3d_map(
                encs[src]["ref"], encs[src]["anchor_100k"], encs[src]["val"], encs[src]["query"],
                p1_dir / f"native_{src}_map_s{sd}", tag=f"native-{src}", seed=sd, dry_run=dry_run,
            )
            um = fit_umeyama_3d(b_map["pos_anc"][:prim_n], pos_anc_A[:prim_n])
            pos_ref_B_al = apply_umeyama_3d(b_map["pos_ref"], um)
            pos_q_B_al = apply_umeyama_3d(b_map["pos_q"], um)
            sc = score_3d_queries(pos_q_B_al, pos_ref_B_al, nns[tgt], nns[src], ks=ks, use_gpu=use_gpu, n_boot=n_boot, seed=sd)
            sc["rms_drift_3d"] = round(float(np.sqrt(np.mean(np.sum((pos_q_B_al - pos_q_A) ** 2, axis=1))) / rms_scale), 4)
            nat_runs.append(sc)
        agg_nat = copy.deepcopy(nat_runs[0])
        for tr_k in ("A_truth", "B_truth"):
            for k_lbl in list(agg_nat[tr_k].keys()):
                vals = [float(r[tr_k][k_lbl]["mean"]) for r in nat_runs]
                agg_nat[tr_k][k_lbl]["mean"] = float(np.mean(vals))
                agg_nat[tr_k][k_lbl]["seed_min"] = float(np.min(vals))
                agg_nat[tr_k][k_lbl]["seed_max"] = float(np.max(vals))
        agg_nat["rms_drift_3d"] = round(float(np.mean([r["rms_drift_3d"] for r in nat_runs])), 4)
        methods_out["native-B-procrustes3d"] = agg_nat

        # Per-pair best embedding arm (diagnostic only; the Rule 1 decision uses the single
        # Stage-2 winner below, so a best-of-3 pick per pair cannot add chances to pass).
        best_emb_pair = max(
            top3,
            key=lambda a: 0.5 * (
                float(methods_out[a]["A_truth"]["k400" if "k400" in methods_out[a]["A_truth"] else "k100"]["mean"])
                + float(methods_out[a]["B_truth"]["k400" if "k400" in methods_out[a]["B_truth"] else "k100"]["mean"])
            ),
        )
        results_pairs[pname] = {
            "best_embedding_arm_diagnostic": best_emb_pair,
            "methods": methods_out,
        }

    winner = max(top3, key=lambda a: float(np.mean(arm_b400_scores[a])))

    # Rule 1 (takeover rewrite): the Stage-2 winner vs direct-to-pos trained on the SAME 25K anchors
    # (matched anchor budget; the 100K direct-to-pos gap is reported beside it). Gap = d2p - arm in pts
    # of map-level B400, A-truth AND B-truth; pass iff both gaps <= 1.0 for EVERY pair. The same
    # computation is run for the two controls, which must fail.
    max_gap = float(settings["p1"]["rule1_max_b400_gap_pts"])

    def _gap(meth: dict[str, Any], arm: str, d2p: str, truth: str) -> float:
        kk = "k400" if "k400" in meth[arm][truth] else "k100"
        return 100.0 * (float(meth[d2p][truth][kk]["mean"]) - float(meth[arm][truth][kk]["mean"]))

    rule1_detail: dict[str, Any] = {}
    for pname, pres in results_pairs.items():
        meth = pres["methods"]
        d2p_keys = sorted([k for k in meth if k.startswith("direct-to-pos-")], key=lambda k: float(k.split("-")[-1].rstrip("k") or 0))
        d2p_match = d2p_keys[0]
        row: dict[str, Any] = {"d2p_matched": d2p_match, "d2p_other": d2p_keys[1:]}
        for arm in [winner, "ctrl-random-rot", "ctrl-shuffled-pair"]:
            ga = _gap(meth, arm, d2p_match, "A_truth")
            gb = _gap(meth, arm, d2p_match, "B_truth")
            row[arm] = {
                "gap_A_pts": round(ga, 3), "gap_B_pts": round(gb, 3),
                "pass": bool(ga <= max_gap and gb <= max_gap),
                "gap_vs_other_d2p": {k: {"gap_A_pts": round(_gap(meth, arm, k, "A_truth"), 3),
                                          "gap_B_pts": round(_gap(meth, arm, k, "B_truth"), 3)} for k in d2p_keys[1:]},
            }
        rule1_detail[pname] = row
        rule1_checks[pname] = bool(row[winner]["pass"])
        pres["rule1_gap_A_pts"] = row[winner]["gap_A_pts"]
        pres["rule1_gap_B_pts"] = row[winner]["gap_B_pts"]
        pres["rule1_pass"] = row[winner]["pass"]
    controls_fail_rule1 = {c: bool(not all(rule1_detail[p][c]["pass"] for p in rule1_detail)) for c in ("ctrl-random-rot", "ctrl-shuffled-pair")}

    # Rule 2 (takeover rewrite, conservative): docking-specific extra loss at rank 256 =
    # (full-width procrustes - procrustes-pca-256) - (100 - single-encoder PCA-256 truncation score),
    # computed for A-truth against the A@256 baseline AND for B-truth against the B@256 baseline,
    # at exact-search B400 (Stage 1). Pass iff both <= 3.0 pts for EVERY pair. Note: a null aligner
    # has ~chance full-width score and so "loses" nothing at 256; the rule is only meaningful beside
    # the full-width docking score, which is reported with each row (controls cannot be run through
    # it; see learning page).
    rule2_details: dict[str, Any] = {}
    thr2 = float(settings["p1"]["rule2_max_pca256_extra_loss_pts"])
    for pname, pdata in (s1_doc.get("pairs") or {}).items():
        cur = pdata.get("pca_procrustes_curve") or {}
        ta = pdata.get("single_encoder_truncation_A") or {}
        tb = pdata.get("single_encoder_truncation_B") or {}
        if "r256" not in cur or "r256" not in ta or "r256" not in tb:
            continue
        full = pdata["arms"]["procrustes"]["docked_q_vs_native_A"]
        p256 = cur["r256"]["docked_q_vs_native_A"]
        row2: dict[str, Any] = {}
        for truth, base in (("A_truth", ta), ("B_truth", tb)):
            f_ = 100.0 * float(full[truth]["k400"]["mean"])
            p_ = 100.0 * float(p256[truth]["k400"]["mean"])
            tl = 100.0 * (1.0 - float(base["r256"]["scores"]["A_truth"]["k400"]["mean"]))
            row2[truth] = {
                "full_width_b400_pts": round(f_, 3),
                "pca256_b400_pts": round(p_, 3),
                "total_pca256_drop_pts": round(f_ - p_, 3),
                "single_encoder_trunc_loss_pts": round(tl, 3),
                "docking_specific_extra_loss_pts": round((f_ - p_) - tl, 3),
            }
        row2["pass"] = bool(all(row2[t]["docking_specific_extra_loss_pts"] <= thr2 for t in ("A_truth", "B_truth")))
        ctrl = pdata["arms"]["ctrl-random-rot"]["docked_q_vs_native_A"]
        row2["ctrl_random_rot_full_width_b400_pts"] = {t: round(100.0 * float(ctrl[t]["k400"]["mean"]), 3) for t in ("A_truth", "B_truth")}
        rule2_details[pname] = row2

    payload = {
        "dry_run": bool(dry_run),
        "wall_s": round(time.monotonic() - t0, 2),
        "stage2_winner": winner,
        "top3_evaluated": top3,
        "pairs": results_pairs,
        "decision_rules": {
            "rule1_arm": winner,
            "rule1_per_pair": rule1_checks,
            "rule1_detail": rule1_detail,
            "rule1_controls_fail": controls_fail_rule1,
            "rule1_pass": bool(all(rule1_checks.values())),
            "rule2_per_pair": rule2_details,
            "rule2_pass": bool(all(d["pass"] for d in rule2_details.values())) if rule2_details else None,
        },
    }
    if not dry_run:
        write_json_result(p1_dir / "p1_stage2.json", payload, settings, sha)
        append_ledger("p1_stage2", gpu_h=(time.monotonic() - t0) / 3600.0, cpu_core_h=0.0, peak_vram_gb=0.0, disk_gib=0.0)
        _log(f"Stage 2 done; winner={winner}")
    return payload


def run_stage3(
    out_root: Path = OUT_ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.monotonic()
    p1_dir = out_root / "p1"
    if dry_run:
        settings = build_default_settings()
        sha = "dry-run"
        winner = "procrustes"
        bundle = _build_synthetic_dryrun_bundle(seed=int(settings["seed"]))
        encs, nns = bundle["encs"], bundle["nns"]
        use_gpu = False
        ks = [15, 100]
        n_boot = 100
        surgery_frozen = {"novelty_mode": "fit_all", "fit_all_margin": 0.033, "min_group_size": 30}
    else:
        check_disk_headroom()
        settings, sha = load_frozen_settings(out_root / "frozen-settings.json")
        s2_doc = json.loads((p1_dir / "p1_stage2.json").read_text(encoding="utf-8"))
        winner = str(s2_doc["stage2_winner"])
        shards = list_fw500_aligned_shards(settings)
        splits_fw = dict(np.load(out_root / "p0" / "splits_fw500.npz"))
        splits_m2 = dict(np.load(out_root / "p0" / "splits_monet2m.npz"))
        nn_dir = out_root / "p0" / "native_nn"
        top_k = int(settings["p0"]["native_topk"])

        encs = {"jina": {}, "qwen3": {}}
        for role in ("anchor_100k", "val", "query", "ref"):
            encs["jina"][role] = gather_fw500_vectors(shards, splits_fw[role], "jina")
            encs["qwen3"][role] = gather_fw500_vectors(shards, splits_fw[role], "qwen3")
        encs.update(_load_monet2m_data(settings, splits_m2))
        nns = {
            "jina": np.load(nn_dir / f"fw1m_jina_top{top_k}.i32.npy"),
            "qwen3": np.load(nn_dir / f"fw1m_qwen3_top{top_k}.i32.npy"),
            "dino": np.load(nn_dir / f"monet2m_dino_top{top_k}.i32.npy"),
            "clip": np.load(nn_dir / f"monet2m_clip_top{top_k}.i32.npy"),
            "siglip2": np.load(nn_dir / f"monet2m_siglip2_top{top_k}.i32.npy"),
        }
        use_gpu = True
        ks = list(settings["p1"]["eval_ks"])
        n_boot = int(settings["stats"]["query_n_boot"])
        surgery_frozen = json.loads(Path(settings["assets"]["surgery_frozen_settings"]).read_text(encoding="utf-8"))

    # Target frozen maps
    jina_map = build_or_load_chained_3d_map(
        encs["jina"]["ref"], encs["jina"]["anchor_100k"], encs["jina"]["val"], encs["jina"]["query"],
        p1_dir / "frozen_jina1m_map", tag="jina1m", seed=42, dry_run=dry_run,
    )
    if dry_run:
        dino_map = build_or_load_chained_3d_map(
            encs["dino"]["ref"], encs["dino"]["anchor_100k"], encs["dino"]["val"], encs["dino"]["query"],
            p1_dir / "dry_dino_map", tag="dino", seed=42, dry_run=True,
        )
    else:
        m1_dir = Path(settings["assets"]["monet_m1_dir"])
        c18 = l2_normalize(np.load(m1_dir / "levels" / "18" / "centroids.npy"))
        w18 = np.load(m1_dir / "map" / "world-18.npy").astype(np.float64)
        c15 = l2_normalize(np.load(m1_dir / "levels" / "15" / "centroids.npy"))
        w15 = np.load(m1_dir / "map" / "top-15.npy").astype(np.float64)
        dino_cache = p1_dir / "frozen_m1_on_monet2m"
        dino_map = {
            "c_coarse": c15, "w_coarse": w15, "c_fine": c18, "w_fine": w18,
            "pos_ref": np.load(dino_cache / "pos_ref.f32.npy"),
            "pos_q": np.load(dino_cache / "pos_query.f32.npy"),
        }

    target_maps = {"jina": jina_map, "dino": dino_map}
    stage3_specs = [
        ("fw1m_qwen3_to_jina", "qwen3", "jina"),
        ("monet2m_siglip2_to_dino", "siglip2", "dino"),
        ("monet2m_clip_to_dino", "clip", "dino"),
    ]
    prim_n = min(int(settings["p1"]["primary_anchor_n"]), len(encs["dino"]["anchor_100k"]))
    pairs_out: dict[str, Any] = {}

    for pname, src, tgt in stage3_specs:
        _log(f"Stage 3 whole-pool + 50/50 mixed + surgery for {pname} (winner={winner})...")
        tmap = target_maps[tgt]
        c_fine, w_fine = tmap["c_fine"], tmap["w_fine"]
        pos_ref_A, pos_q_A = tmap["pos_ref"], tmap["pos_q"]
        X_a = encs[src]["anchor_100k"][:prim_n]
        Y_a = encs[tgt]["anchor_100k"][:prim_n]
        X_val, Y_val = encs[src]["val"], encs[tgt]["val"]

        if winner == "ridge-rescaled":
            model = fit_ridge_rescaled(X_a, Y_a, X_val, Y_val, alphas=tuple(settings["p1"]["ridge_alphas"]))
        elif winner == "whitened-procrustes":
            model = fit_whitened_procrustes(X_a, Y_a, eps=float(settings["p1"]["whitened_eps"]))
        else:
            model = fit_procrustes(X_a, Y_a, center=True, frob_scale=True)

        # Dock whole reference pool + queries
        n_ref = len(encs[src]["ref"])
        d_tgt = int(Y_a.shape[1])
        ref_dock = np.empty((n_ref, d_tgt), dtype=np.float32)
        for a in range(0, n_ref, 131072):
            b = min(n_ref, a + 131072)
            ref_dock[a:b] = _apply_arm(encs[src]["ref"][a:b], model, renorm=True)
        q_dock = _apply_arm(encs[src]["query"], model, renorm=True)

        # Use Case 1: Whole-pool docking placed on frozen A map
        if use_gpu:
            with gpu_lease(f"plato-p1-s3-whole-{pname}", f"P1 Stage 3 whole-pool place {pname}", vram_gb=22):
                pos_ref_dock, _, _ = place_vectors_on_frozen_map(ref_dock, c_fine, w_fine, use_gpu=True)
                pos_q_dock, _, _ = place_vectors_on_frozen_map(q_dock, c_fine, w_fine, use_gpu=True)
        else:
            pos_ref_dock, _, _ = place_vectors_on_frozen_map(ref_dock, c_fine, w_fine, use_gpu=False, dry_run=True)
            pos_q_dock, _, _ = place_vectors_on_frozen_map(q_dock, c_fine, w_fine, use_gpu=False, dry_run=True)

        sc_whole = score_3d_queries(pos_q_dock, pos_ref_dock, nns[tgt], nns[src], ks=ks, use_gpu=use_gpu, n_boot=n_boot)

        # Use Case 2: 50/50 Mixed-population upgrade
        rng = np.random.default_rng(int(settings["seed"]) + 77)
        half_b_mask = np.zeros(n_ref, dtype=bool)
        half_b_idx = np.sort(rng.choice(n_ref, size=n_ref // 2, replace=False))
        half_b_mask[half_b_idx] = True

        pos_ref_mixed = pos_ref_A.copy()
        pos_ref_mixed[half_b_idx] = pos_ref_dock[half_b_idx]

        # Identify cross-cohort mixed queries (20-80% of true top-100 in half_B)
        k_mix = min(100, nns[tgt].shape[1])
        frac_b = half_b_mask[nns[tgt][:, :k_mix]].mean(axis=1)
        cross_q = np.flatnonzero((frac_b >= 0.20) & (frac_b <= 0.80))
        if len(cross_q) == 0:
            cross_q = np.arange(len(pos_q_A))

        def _extract_cohort_means(sc_dict: dict[str, Any], truth_key: str) -> dict[str, float]:
            return {k: round(float(v["mean"]), 5) for k, v in sc_dict[truth_key].items()}

        sc_mix_nat_a = score_3d_queries(pos_q_A, pos_ref_mixed, nns[tgt], nns[src], ks=ks, use_gpu=use_gpu, n_boot=n_boot)
        sc_mix_arr_b = score_3d_queries(pos_q_dock, pos_ref_mixed, nns[tgt], nns[src], ks=ks, use_gpu=use_gpu, n_boot=n_boot)
        sc_mix_cross = score_3d_queries(
            pos_q_dock[cross_q], pos_ref_mixed, nns[tgt][cross_q], nns[src][cross_q], ks=ks, use_gpu=use_gpu, n_boot=n_boot
        )

        # Use Case 3: `dock-plus-surgery` reusing Local Surgery R4 (`apply_arrival_r4`, fit_all margin=0.033)
        if dry_run:
            # Lightweight fit_all dry-run check using exact `compute_fit_all_candidates_stats`
            from experiments.local_surgery_20261123.r4_core import compute_fit_all_candidates_stats
            X_arr = ref_dock[half_b_idx]
            s_ex, _ = faiss_exact_topk(X_arr, c_fine, k=1, use_gpu=False)
            k_cand = max(4, len(X_arr) // 32)
            c_cand = l2_normalize(X_arr[:k_cand])
            s_c, i_c = faiss_exact_topk(X_arr, c_cand, k=1, use_gpu=False)
            cnt_b, mean_g, beats = compute_fit_all_candidates_stats(i_c, s_c, s_ex[:, 0], k_cand)
            keep = np.flatnonzero((cnt_b >= 5) & (mean_g >= 0.033))
            ex_share = float(1.0 - (beats & np.isin(i_c[:, 0], keep)).mean())
            surg_mode = {
                "existing_centroid_share": round(ex_share, 4),
                "new_rooms_minted": int(len(keep)),
                "native_A": _extract_cohort_means(sc_mix_nat_a, "A_truth"),
                "arriving_B": _extract_cohort_means(sc_mix_arr_b, "B_truth"),
                "cross_cohort_mixed": _extract_cohort_means(sc_mix_cross, "B_truth"),
                "arriving_B_b15_lift_pts": 0.0,
                "native_A_b15_delta_pts": 0.0,
                "rule3_pass": False,
            }
        else:
            from experiments.local_surgery_20261123.r4_core import apply_arrival_r4
            from experiments.local_surgery_20261123.surgery_core import (
                compute_centroid_radii_gpu,
                cut_rooms_kmeans,
                room_stats,
            )

            X_arr = ref_dock[half_b_idx]
            c_coarse = tmap["c_coarse"]
            w_coarse = tmap["w_coarse"]
            with _patch_local_surgery_guards():
                rad_cur = compute_centroid_radii_gpu(c_fine, k=15, tag=f"plato-{pname}-rad")
                # Cut coarse obstacles for push_outside_spheres
                k_obs = min(512, max(16, len(c_fine) // 64))
                node_room, _ = cut_rooms_kmeans(w_fine, np.ones(len(c_fine), np.float64), k_rooms=k_obs, seed=42)
                _, obs_cen, obs_rad = room_stats(w_fine, np.ones(len(c_fine), np.float64), node_room, k_obs)

                # Frozen R4 final settings (`fit_all`, margin=0.033); in-process GPU e-means under Plato lease
                arr_res = apply_arrival_r4(
                    X_arr=X_arr,
                    C_cur=c_fine,
                    W_cur=w_fine,
                    rad_cur=rad_cur,
                    C15_t0=c_coarse,
                    W15_t0=w_coarse,
                    obs_cen=obs_cen,
                    obs_rad=obs_rad,
                    frozen=surgery_frozen,
                    cos1_p01=0.0,
                    seed=42,
                    tag=f"plato-{pname}-m033",
                    use_subproc_emeans_threshold=10**9,
                    tmp_dir=p1_dir / "tmp_surgery",
                )
            pos_ref_surg = pos_ref_A.copy()
            pos_ref_surg[half_b_idx] = arr_res["pos_arr"]

            # Place arriving B queries onto C_next / W_next
            with gpu_lease(f"plato-p1-s3-sq-{pname}", f"P1 Stage 3 surgery query place {pname}", vram_gb=20):
                pos_q_surg, _, _ = place_vectors_on_frozen_map(q_dock, arr_res["C_next"], arr_res["W_next"], use_gpu=True)

            sc_surg_nat_a = score_3d_queries(pos_q_A, pos_ref_surg, nns[tgt], nns[src], ks=ks, use_gpu=True, n_boot=n_boot)
            sc_surg_arr_b = score_3d_queries(pos_q_surg, pos_ref_surg, nns[tgt], nns[src], ks=ks, use_gpu=True, n_boot=n_boot)
            sc_surg_cross = score_3d_queries(
                pos_q_surg[cross_q], pos_ref_surg, nns[tgt][cross_q], nns[src][cross_q], ks=ks, use_gpu=True, n_boot=n_boot
            )

            ex_share = float(arr_res["meta"]["existing_centroid_share"])
            arr_lift_15 = 100.0 * (float(sc_surg_arr_b["B_truth"]["k15"]["mean"]) - float(sc_mix_arr_b["B_truth"]["k15"]["mean"]))
            nat_delta_15 = 100.0 * (float(sc_surg_nat_a["A_truth"]["k15"]["mean"]) - float(sc_mix_nat_a["A_truth"]["k15"]["mean"]))
            r3_ok = bool(
                ex_share >= float(settings["p1"]["rule3_min_existing_centroid_share"])
                and arr_lift_15 >= float(settings["p1"]["rule3_min_arriving_b15_lift_pts"])
                and (-nat_delta_15) <= float(settings["p1"]["rule3_max_native_a_drop_pts"])
            )
            surg_mode = {
                "existing_centroid_share": round(ex_share, 4),
                "new_rooms_minted": int(arr_res["meta"]["k_nc"]),
                "new_fine_centroids_minted": int(arr_res["meta"]["k_nf_final"]),
                "arrival_meta": arr_res["meta"],
                "native_A": _extract_cohort_means(sc_surg_nat_a, "A_truth"),
                "arriving_B": _extract_cohort_means(sc_surg_arr_b, "B_truth"),
                "cross_cohort_mixed": _extract_cohort_means(sc_surg_cross, "B_truth"),
                "arriving_B_b15_lift_pts": round(arr_lift_15, 3),
                "native_A_b15_delta_pts": round(nat_delta_15, 3),
                "rule3_pass": r3_ok,
            }

        pairs_out[pname] = {
            "winner_arm": winner,
            "n_ref": int(n_ref),
            "n_cross_cohort_queries": int(len(cross_q)),
            "modes": {
                "whole_pool_docking": {
                    "existing_centroid_share": 1.0,
                    "new_rooms_minted": 0,
                    "native_A": _extract_cohort_means(sc_whole, "A_truth"),
                    "arriving_B": _extract_cohort_means(sc_whole, "B_truth"),
                    "cross_cohort_mixed": {},
                    "rule3_pass": "baseline",
                },
                "mixed_50_50_pure_dock": {
                    "existing_centroid_share": 1.0,
                    "new_rooms_minted": 0,
                    "native_A": _extract_cohort_means(sc_mix_nat_a, "A_truth"),
                    "arriving_B": _extract_cohort_means(sc_mix_arr_b, "B_truth"),
                    "cross_cohort_mixed": _extract_cohort_means(sc_mix_cross, "B_truth"),
                    "rule3_pass": "baseline",
                },
                "dock_plus_surgery_m033": surg_mode,
            },
        }

    payload = {
        "dry_run": bool(dry_run),
        "wall_s": round(time.monotonic() - t0, 2),
        "stage2_winner": winner,
        "pairs": pairs_out,
    }
    if not dry_run:
        write_json_result(p1_dir / "p1_stage3.json", payload, settings, sha)
        append_ledger("p1_stage3", gpu_h=(time.monotonic() - t0) / 3600.0, cpu_core_h=0.0, peak_vram_gb=0.0, disk_gib=0.0)
        _log("Stage 3 done.")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Plato Experiment P1 — 3-Stage Docking Funnel")
    ap.add_argument("--stage", required=True, choices=["1", "2", "3", "all"])
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU synthetic pipeline verification without GPU")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    if args.stage in ("1", "all"):
        run_stage1(out_root=args.out_root, dry_run=args.dry_run)
    if args.stage in ("2", "all"):
        run_stage2(out_root=args.out_root, dry_run=args.dry_run)
    if args.stage in ("3", "all"):
        run_stage3(out_root=args.out_root, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
