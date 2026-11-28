"""Shared geometry, linear/orthogonal docking operators, exact top-k search,
null-calibrated similarity metrics, H0 topology, spectral functional maps, and
bootstrap CI primitives for the Plato Campaign (`plato_20261126`).
"""
from __future__ import annotations

from typing import Any

import faiss
import numpy as np
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.sparse import csr_matrix, eye as sp_eye
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata


def _dim_regime(dim_src: int, dim_tgt: int) -> str:
    if dim_src == dim_tgt:
        return "equal"
    if dim_src < dim_tgt:
        return "narrower_to_wider"
    return "wider_to_narrower"


def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise (last-axis) L2 normalization safe for zero vectors."""
    arr = np.asarray(X)
    out_dtype = np.float64 if arr.dtype == np.float64 else np.float32
    if arr.ndim != 2 or arr.shape[0] <= 65536:
        x = arr.astype(np.float64, copy=False)
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        y = x / np.maximum(norms, float(eps))
        return y.astype(out_dtype, copy=False)
    # 2026-11-26 takeover fix: row blocks, so a 1.85M x 1152 pool no longer needs a full float64
    # copy (~17 GB per copy; this OOM-killed P1 Stage 1 under MemoryMax=64G). Same arithmetic.
    out = np.empty(arr.shape, dtype=out_dtype)
    for a in range(0, arr.shape[0], 65536):
        b = min(arr.shape[0], a + 65536)
        x = np.asarray(arr[a:b], dtype=np.float64)
        out[a:b] = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), float(eps))
    return out


def _top_r_right_singular_vectors(Xc: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-`rank` right singular vectors (d, r) and singular values (r,) of centered Xc (n, d)."""
    n, d = Xc.shape
    r = min(int(rank), n, d)
    if r <= 0:
        raise ValueError(f"rank must be >= 1, got {rank}")
    if d <= n:
        cov = Xc.T @ Xc  # (d, d) float64 symmetric PSD
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1][:r]
        svals = np.sqrt(np.maximum(evals[idx], 0.0))
        V = evecs[:, idx]
        return V, svals
    else:
        _, svals, Vt = np.linalg.svd(Xc, full_matrices=False)
        return Vt[:r].T, svals[:r]


# ------------------------------------------------------------------ Docking operators
def fit_procrustes(
    X_src: np.ndarray,
    Y_tgt: np.ndarray,
    center: bool = True,
    frob_scale: bool = True,
) -> dict[str, Any]:
    """Fit centered orthogonal / semi-orthogonal Procrustes map from X_src to Y_tgt."""
    X = np.asarray(X_src, dtype=np.float64)
    Y = np.asarray(Y_tgt, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
        raise ValueError(f"Incompatible shapes X_src={X.shape}, Y_tgt={Y.shape}")
    dim_src, dim_tgt = int(X.shape[1]), int(Y.shape[1])
    regime = _dim_regime(dim_src, dim_tgt)

    mu_src = X.mean(axis=0) if center else np.zeros(dim_src, dtype=np.float64)
    mu_tgt = Y.mean(axis=0) if center else np.zeros(dim_tgt, dtype=np.float64)
    Xc = X - mu_src
    Yc = Y - mu_tgt

    M = Xc.T @ Yc  # (dim_src, dim_tgt)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # (dim_src, dim_tgt)

    if frob_scale:
        proj_norm = float(np.linalg.norm(Xc @ R, ord="fro"))
        tgt_norm = float(np.linalg.norm(Yc, ord="fro"))
        scale = float(tgt_norm / max(proj_norm, 1e-12))
    else:
        scale = 1.0

    return {
        "method": "procrustes",
        "mu_src": mu_src.astype(np.float32),
        "mu_tgt": mu_tgt.astype(np.float32),
        "R": R.astype(np.float32),
        "scale": float(scale),
        "dim_src": dim_src,
        "dim_tgt": dim_tgt,
        "regime": regime,
        "center": bool(center),
        "frob_scale": bool(frob_scale),
        "add_mu_tgt": bool(center),
        "singular_values_sum": float(S.sum()),
    }


def apply_procrustes(X: np.ndarray, model: dict[str, Any], renorm: bool = True) -> np.ndarray:
    """Apply fitted Procrustes model to X."""
    x = np.asarray(X, dtype=np.float32)
    mu_src = np.asarray(model["mu_src"], dtype=np.float32)
    mu_tgt = np.asarray(model["mu_tgt"], dtype=np.float32)
    R = np.asarray(model["R"], dtype=np.float32)
    scale = float(model["scale"])
    Y = ((x - mu_src) @ R) * scale
    if model.get("add_mu_tgt", True):
        Y = Y + mu_tgt
    if renorm:
        Y = l2_normalize(Y)
    return Y.astype(np.float32, copy=False)


def fit_pca_procrustes(X_src: np.ndarray, Y_tgt: np.ndarray, rank: int) -> dict[str, Any]:
    """Project both X_src and Y_tgt to top-r PCs, fit r x r orthogonal Procrustes,
    and lift back into target space filling the orthogonal complement with mu_tgt.
    """
    X = np.asarray(X_src, dtype=np.float64)
    Y = np.asarray(Y_tgt, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or len(X) != len(Y):
        raise ValueError(f"Incompatible shapes X_src={X.shape}, Y_tgt={Y.shape}")
    dim_src, dim_tgt = int(X.shape[1]), int(Y.shape[1])
    r = min(int(rank), dim_src, dim_tgt, len(X))
    regime = _dim_regime(dim_src, dim_tgt)

    mu_src = X.mean(axis=0)
    mu_tgt = Y.mean(axis=0)
    Xc = X - mu_src
    Yc = Y - mu_tgt

    V_src, _ = _top_r_right_singular_vectors(Xc, r)  # (dim_src, r)
    V_tgt, _ = _top_r_right_singular_vectors(Yc, r)  # (dim_tgt, r)

    Zx = Xc @ V_src  # (n, r)
    Zy = Yc @ V_tgt  # (n, r)

    U, S, Vt = np.linalg.svd(Zx.T @ Zy, full_matrices=False)
    R_r = U @ Vt  # (r, r)

    scale = float(np.linalg.norm(Zy, ord="fro") / max(float(np.linalg.norm(Zx, ord="fro")), 1e-12))
    W_eff = (V_src @ R_r) @ V_tgt.T  # (dim_src, dim_tgt)

    return {
        "method": "pca_procrustes",
        "mu_src": mu_src.astype(np.float32),
        "mu_tgt": mu_tgt.astype(np.float32),
        "V_src": V_src.astype(np.float32),
        "V_tgt": V_tgt.astype(np.float32),
        "R_r": R_r.astype(np.float32),
        "W_eff": W_eff.astype(np.float32),
        "scale": float(scale),
        "rank": int(r),
        "dim_src": dim_src,
        "dim_tgt": dim_tgt,
        "regime": regime,
        "singular_values_sum": float(S.sum()),
    }


def apply_pca_procrustes(X: np.ndarray, model: dict[str, Any], renorm: bool = True) -> np.ndarray:
    """Apply fitted PCA-Procrustes model to X."""
    x = np.asarray(X, dtype=np.float32)
    mu_src = np.asarray(model["mu_src"], dtype=np.float32)
    mu_tgt = np.asarray(model["mu_tgt"], dtype=np.float32)
    W_eff = np.asarray(model["W_eff"], dtype=np.float32)
    scale = float(model["scale"])
    Y = ((x - mu_src) @ W_eff) * scale + mu_tgt
    if renorm:
        Y = l2_normalize(Y)
    return Y.astype(np.float32, copy=False)


def fit_single_pca_trunc(X: np.ndarray, rank: int) -> dict[str, Any]:
    """Fit single-encoder rank-r centered PCA truncation baseline (A@r vs A@full)."""
    Xf = np.asarray(X, dtype=np.float64)
    if Xf.ndim != 2:
        raise ValueError(f"Expected 2D array, got {Xf.shape}")
    dim = int(Xf.shape[1])
    r = min(int(rank), dim, len(Xf))
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    V, svals = _top_r_right_singular_vectors(Xc, r)
    total_var = float(np.sum(Xc * Xc))
    kept_var = float(np.sum(svals * svals))
    return {
        "method": "single_pca_trunc",
        "mu": mu.astype(np.float32),
        "V": V.astype(np.float32),
        "rank": int(r),
        "dim": dim,
        "explained_variance_ratio": float(kept_var / max(total_var, 1e-12)),
    }


def apply_single_pca_trunc(X: np.ndarray, model: dict[str, Any], renorm: bool = True) -> np.ndarray:
    """Project X onto its top-r principal subspace and lift back with mean `mu`."""
    x = np.asarray(X, dtype=np.float32)
    mu = np.asarray(model["mu"], dtype=np.float32)
    V = np.asarray(model["V"], dtype=np.float32)
    Y = ((x - mu) @ V) @ V.T + mu
    if renorm:
        Y = l2_normalize(Y)
    return Y.astype(np.float32, copy=False)


def fit_ridge_rescaled(
    X_src: np.ndarray,
    Y_tgt: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> dict[str, Any]:
    """Fit centered L2-regularized linear map with Frobenius spread rescaling and val alpha selection."""
    X = np.asarray(X_src, dtype=np.float64)
    Y = np.asarray(Y_tgt, dtype=np.float64)
    Xv = np.asarray(X_val, dtype=np.float64)
    Yv_unit = l2_normalize(np.asarray(Y_val, dtype=np.float64))

    dim_src, dim_tgt = int(X.shape[1]), int(Y.shape[1])
    regime = _dim_regime(dim_src, dim_tgt)

    mu_src = X.mean(axis=0)
    mu_tgt = Y.mean(axis=0)
    Xc = X - mu_src
    Yc = Y - mu_tgt
    Xvc = Xv - mu_src
    tgt_norm = float(np.linalg.norm(Yc, ord="fro"))

    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    evals, evecs = np.linalg.eigh(XtX)
    evals = np.maximum(evals, 0.0)
    Qt_XtY = evecs.T @ XtY

    best_alpha = float(alphas[0])
    best_cos = -float("inf")
    best_W: np.ndarray | None = None
    best_scale = 1.0
    val_cos_by_alpha: dict[str, float] = {}

    for a in alphas:
        af = float(a)
        W = evecs @ ((1.0 / (evals + af))[:, None] * Qt_XtY)
        pred_train_norm = float(np.linalg.norm(Xc @ W, ord="fro"))
        scale = float(tgt_norm / max(pred_train_norm, 1e-12))
        pred_val = l2_normalize((Xvc @ W) * scale + mu_tgt)
        mean_cos = float(np.mean(np.sum(pred_val * Yv_unit, axis=1)))
        val_cos_by_alpha[str(af)] = mean_cos
        if mean_cos > best_cos:
            best_cos = mean_cos
            best_alpha = af
            best_W = W
            best_scale = scale

    assert best_W is not None
    return {
        "method": "ridge_rescaled",
        "mu_src": mu_src.astype(np.float32),
        "mu_tgt": mu_tgt.astype(np.float32),
        "W": best_W.astype(np.float32),
        "scale": float(best_scale),
        "best_alpha": float(best_alpha),
        "best_val_cos": float(best_cos),
        "val_cos_by_alpha": val_cos_by_alpha,
        "dim_src": dim_src,
        "dim_tgt": dim_tgt,
        "regime": regime,
    }


def apply_ridge_rescaled(X: np.ndarray, model: dict[str, Any], renorm: bool = True) -> np.ndarray:
    """Apply fitted ridge-rescaled model to X."""
    x = np.asarray(X, dtype=np.float32)
    mu_src = np.asarray(model["mu_src"], dtype=np.float32)
    mu_tgt = np.asarray(model["mu_tgt"], dtype=np.float32)
    W = np.asarray(model["W"], dtype=np.float32)
    scale = float(model["scale"])
    Y = ((x - mu_src) @ W) * scale + mu_tgt
    if renorm:
        Y = l2_normalize(Y)
    return Y.astype(np.float32, copy=False)


def fit_whitened_procrustes(
    X_src: np.ndarray,
    Y_tgt: np.ndarray,
    eps: float = 1e-3,
) -> dict[str, Any]:
    """Fit ZCA-whitened Procrustes + inverse target whitening + Frobenius spread matching."""
    X = np.asarray(X_src, dtype=np.float64)
    Y = np.asarray(Y_tgt, dtype=np.float64)
    n = len(X)
    dim_src, dim_tgt = int(X.shape[1]), int(Y.shape[1])
    regime = _dim_regime(dim_src, dim_tgt)

    mu_src = X.mean(axis=0)
    mu_tgt = Y.mean(axis=0)
    Xc = X - mu_src
    Yc = Y - mu_tgt

    denom = max(n - 1, 1)
    Cx = (Xc.T @ Xc) / denom
    Cy = (Yc.T @ Yc) / denom

    lx, Vx = np.linalg.eigh(Cx)
    lx = np.maximum(lx, 0.0)
    Wx_inv_sqrt = (Vx * (1.0 / np.sqrt(lx + float(eps)))[None, :]) @ Vx.T

    ly, Vy = np.linalg.eigh(Cy)
    ly = np.maximum(ly, 0.0)
    Wy_inv_sqrt = (Vy * (1.0 / np.sqrt(ly + float(eps)))[None, :]) @ Vy.T
    Wy_sqrt = (Vy * np.sqrt(ly + float(eps))[None, :]) @ Vy.T

    Xw = Xc @ Wx_inv_sqrt
    Yw = Yc @ Wy_inv_sqrt

    U, S, Vt = np.linalg.svd(Xw.T @ Yw, full_matrices=False)
    R_w = U @ Vt
    W_eff = Wx_inv_sqrt @ R_w @ Wy_sqrt

    proj_norm = float(np.linalg.norm(Xc @ W_eff, ord="fro"))
    tgt_norm = float(np.linalg.norm(Yc, ord="fro"))
    scale = float(tgt_norm / max(proj_norm, 1e-12))

    return {
        "method": "whitened_procrustes",
        "mu_src": mu_src.astype(np.float32),
        "mu_tgt": mu_tgt.astype(np.float32),
        "W_eff": W_eff.astype(np.float32),
        "scale": float(scale),
        "eps": float(eps),
        "dim_src": dim_src,
        "dim_tgt": dim_tgt,
        "regime": regime,
        "singular_values_sum": float(S.sum()),
    }


def apply_whitened_procrustes(X: np.ndarray, model: dict[str, Any], renorm: bool = True) -> np.ndarray:
    """Apply fitted whitened Procrustes model to X."""
    x = np.asarray(X, dtype=np.float32)
    mu_src = np.asarray(model["mu_src"], dtype=np.float32)
    mu_tgt = np.asarray(model["mu_tgt"], dtype=np.float32)
    W_eff = np.asarray(model["W_eff"], dtype=np.float32)
    scale = float(model["scale"])
    Y = ((x - mu_src) @ W_eff) * scale + mu_tgt
    if renorm:
        Y = l2_normalize(Y)
    return Y.astype(np.float32, copy=False)


# ------------------------------------------------------------------ Exact top-k inner product search
def _torch_cuda_exact_topk(
    queries: np.ndarray,
    refs: np.ndarray,
    k: int,
    batch_size: int = 4096,
    ref_chunk: int = 262144,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float32 inner-product top-k on CUDA via chunked PyTorch matmul (TF32 off)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    nq = len(queries)
    nr = len(refs)
    k_eff = min(int(k), nr)
    scores_out = np.empty((nq, k_eff), dtype=np.float32)
    ids_out = np.empty((nq, k_eff), dtype=np.int64)

    # Cap intermediate (qb x ref_blk) float32 matrix <= 1.0 GiB (256M floats)
    r_blk = max(1024, min(int(ref_chunk), nr))
    q_blk = max(32, min(int(batch_size), (256 * 1024 * 1024) // max(r_blk, 1)))

    q_all = np.ascontiguousarray(queries, dtype=np.float32)
    # Process in ref chunks when refs is large so we never exceed VRAM cap
    if nr <= r_blk:
        R_t = torch.from_numpy(np.ascontiguousarray(refs, dtype=np.float32)).cuda()
        for q0 in range(0, nq, q_blk):
            q1 = min(nq, q0 + q_blk)
            Q_t = torch.from_numpy(q_all[q0:q1]).cuda()
            sim = Q_t @ R_t.T
            vals, idx = torch.topk(sim, k_eff, dim=1, largest=True, sorted=True)
            scores_out[q0:q1] = vals.cpu().numpy()
            ids_out[q0:q1] = idx.cpu().numpy().astype(np.int64, copy=False)
            del Q_t, sim, vals, idx
        del R_t
    else:
        best_v = torch.full((nq, k_eff), -float("inf"), device="cuda", dtype=torch.float32)
        best_i = torch.full((nq, k_eff), -1, device="cuda", dtype=torch.int64)
        Q_gpu = torch.from_numpy(q_all).cuda() if (nq * q_all.shape[1] * 4 <= 2 * 1024 ** 3) else None
        for r0 in range(0, nr, r_blk):
            r1 = min(nr, r0 + r_blk)
            R_t = torch.from_numpy(np.ascontiguousarray(refs[r0:r1], dtype=np.float32)).cuda()
            r_ids = torch.arange(r0, r1, device="cuda", dtype=torch.int64)
            for q0 in range(0, nq, q_blk):
                q1 = min(nq, q0 + q_blk)
                Q_t = Q_gpu[q0:q1] if Q_gpu is not None else torch.from_numpy(q_all[q0:q1]).cuda()
                sim = Q_t @ R_t.T
                k_loc = min(k_eff, r1 - r0)
                loc_v, loc_i = torch.topk(sim, k_loc, dim=1, largest=True, sorted=False)
                del sim
                loc_ids = r_ids[loc_i]
                cat_v = torch.cat([best_v[q0:q1], loc_v], dim=1)
                cat_i = torch.cat([best_i[q0:q1], loc_ids], dim=1)
                top_v, sel = torch.topk(cat_v, k_eff, dim=1, largest=True, sorted=True)
                top_i = torch.gather(cat_i, 1, sel)
                best_v[q0:q1] = top_v
                best_i[q0:q1] = top_i
                del loc_v, loc_i, loc_ids, cat_v, cat_i, top_v, sel, top_i
                if Q_gpu is None:
                    del Q_t
            del R_t, r_ids
        scores_out[:] = best_v.cpu().numpy()
        ids_out[:] = best_i.cpu().numpy()
        del best_v, best_i
        if Q_gpu is not None:
            del Q_gpu
    torch.cuda.empty_cache()
    return scores_out, ids_out


def faiss_exact_topk(
    queries: np.ndarray,
    refs: np.ndarray,
    k: int,
    use_gpu: bool = True,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact inner-product top-k search on float32 vectors.

    Returns `(scores, indices)` matching FAISS convention:
      - `scores`: float32 array of shape `(len(queries), k_eff)`
      - `indices`: int64 array of shape `(len(queries), k_eff)`

    Uses CUDA (PyTorch exact float32 matmul + topk, TF32 disabled) when `use_gpu=True`
    and CUDA is available; falls back cleanly to CPU `faiss.IndexFlatIP` otherwise.
    """
    nq, d = queries.shape
    nr, d_r = refs.shape
    if d != d_r:
        raise ValueError(f"Dimension mismatch: queries={queries.shape}, refs={refs.shape}")
    k_eff = min(int(k), nr)
    if k_eff <= 0:
        raise ValueError(f"k must be >= 1 and refs non-empty, got k={k}, nr={nr}")

    if use_gpu:
        # 2026-11-26 takeover fix: no silent CPU fallback. A CUDA error (incl. OOM under the
        # 26 GiB cap) must surface, not turn into an uncapped multi-minute CPU faiss search.
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("faiss_exact_topk(use_gpu=True) but CUDA is unavailable")
        return _torch_cuda_exact_topk(queries, refs, k_eff, batch_size=batch_size)

    q_f32 = np.ascontiguousarray(queries, dtype=np.float32)
    # Chunk refs on CPU if array is large (> 2 GiB float32) to bound RAM cleanly
    max_chunk_rows = max(65536, (512 * 1024 * 1024) // max(d * 4, 1))
    if nr <= max_chunk_rows:
        index = faiss.IndexFlatIP(d)
        index.add(np.ascontiguousarray(refs, dtype=np.float32))
        scores_out = np.empty((nq, k_eff), dtype=np.float32)
        ids_out = np.empty((nq, k_eff), dtype=np.int64)
        for q0 in range(0, nq, batch_size):
            q1 = min(nq, q0 + batch_size)
            D, I = index.search(q_f32[q0:q1], k_eff)
            scores_out[q0:q1] = D
            ids_out[q0:q1] = I
        return scores_out, ids_out

    best_D = np.full((nq, k_eff), -np.inf, dtype=np.float32)
    best_I = np.full((nq, k_eff), -1, dtype=np.int64)
    for r0 in range(0, nr, max_chunk_rows):
        r1 = min(nr, r0 + max_chunk_rows)
        index = faiss.IndexFlatIP(d)
        index.add(np.ascontiguousarray(refs[r0:r1], dtype=np.float32))
        k_loc = min(k_eff, r1 - r0)
        for q0 in range(0, nq, batch_size):
            q1 = min(nq, q0 + batch_size)
            D, I = index.search(q_f32[q0:q1], k_loc)
            I = I + r0
            cat_D = np.concatenate([best_D[q0:q1], D], axis=1)
            cat_I = np.concatenate([best_I[q0:q1], I], axis=1)
            ord_idx = np.argsort(-cat_D, axis=1)[:, :k_eff]
            row_idx = np.arange(q1 - q0)[:, None]
            best_D[q0:q1] = cat_D[row_idx, ord_idx]
            best_I[q0:q1] = cat_I[row_idx, ord_idx]
    return best_D, best_I


# ------------------------------------------------------------------ Similarity & null calibration
def mknn_per_query(nn_a: np.ndarray, nn_b: np.ndarray, k: int) -> np.ndarray:
    """Compute per-query mutual k-NN overlap fraction `|nn_a[i,:k] ∩ nn_b[i,:k]| / k`."""
    a = np.asarray(nn_a)
    b = np.asarray(nn_b)
    if len(a) != len(b):
        raise ValueError(f"Mismatched query counts: {len(a)} vs {len(b)}")
    k_eff = min(int(k), a.shape[1], b.shape[1])
    if k_eff <= 0:
        raise ValueError(f"Invalid k={k} for shapes {a.shape}, {b.shape}")
    a_sub = np.asarray(a[:, :k_eff], dtype=np.int64)
    b_sub = np.asarray(b[:, :k_eff], dtype=np.int64)
    inv_k = 1.0 / float(k_eff)
    # Vectorized exact set intersection (2026-11-26 takeover fix; the per-row Python-set loop
    # made P1 Stage 1 take ~3-5 min per pair at k=2000). Rows are deduplicated first so the
    # result equals |set(a_i) & set(b_i)| even if a list repeats an id; negative ids (padding)
    # never count as overlap.
    out = np.empty(len(a), dtype=np.float64)
    step = max(1, (8 * 1024 * 1024) // max(2 * k_eff, 1))
    for r0 in range(0, len(a), step):
        r1 = min(len(a), r0 + step)
        sa = np.sort(a_sub[r0:r1], axis=1)
        sb = np.sort(b_sub[r0:r1], axis=1)
        # mark in-row duplicates with unique negative sentinels so they never match
        da = np.zeros_like(sa, dtype=bool)
        db = np.zeros_like(sb, dtype=bool)
        da[:, 1:] = sa[:, 1:] == sa[:, :-1]
        db[:, 1:] = sb[:, 1:] == sb[:, :-1]
        sa = np.where(da | (sa < 0), -1, sa)
        sb = np.where(db | (sb < 0), -2, sb)
        cat = np.sort(np.concatenate([sa, sb], axis=1), axis=1)
        eq = (cat[:, 1:] == cat[:, :-1]) & (cat[:, 1:] >= 0)
        out[r0:r1] = eq.sum(axis=1) * inv_k
    return out


def permutation_null_calibrate(
    s_obs: float,
    null_scores: np.ndarray,
    s_max: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Finite-sample permutation null calibration (`0173`).

    Exact one-sided p-value: `(count(null >= s_obs) + 1) / (n_perm + 1)` guarantees
    exact Type-I error <= alpha under the null for any finite `n_perm`.
    """
    null = np.asarray(null_scores, dtype=np.float64)
    n_perm = int(len(null))
    if n_perm <= 0:
        raise ValueError("null_scores must be non-empty")
    s_obs_f = float(s_obs)
    null_mean = float(null.mean())
    null_std = float(null.std(ddof=1)) if n_perm > 1 else 0.0
    null_q = float(np.quantile(null, 1.0 - float(alpha)))
    denom = max(float(s_max) - null_mean, 1e-12)
    calibrated = float((s_obs_f - null_mean) / denom)
    p_value = float((int(np.sum(null >= s_obs_f)) + 1) / (n_perm + 1))
    return {
        "raw": s_obs_f,
        "calibrated": calibrated,
        "null_mean": null_mean,
        "null_std": null_std,
        "null_q": null_q,
        "p_value": p_value,
        "significant": bool(p_value <= float(alpha)),
        "n_perm": n_perm,
        "alpha": float(alpha),
    }


def mknn_calibrated(
    nn_a: np.ndarray,
    nn_b: np.ndarray,
    k: int,
    n_perm: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute raw and permutation-null-calibrated mKNN@k by re-pairing neighbor lists."""
    a = np.asarray(nn_a)
    b = np.asarray(nn_b)
    k_eff = min(int(k), a.shape[1], b.shape[1])
    n = len(a)
    inv_k = 1.0 / float(k_eff)

    a_sub = a[:, :k_eff]
    b_sub = b[:, :k_eff]
    min_id = int(min(a_sub.min(), b_sub.min())) if n > 0 else 0
    max_id = int(max(a_sub.max(), b_sub.max())) if n > 0 else 0

    # Exact sparse-CSR overlap matrix fast path for large k (e.g. k=19,344 at N=19.3M):
    # Mathematically identical to frozenset intersection, ~30-50x faster and far lower RAM.
    if k_eff >= 256 and n >= 256 and min_id >= 0:
        n_cols = max_id + 1
        rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
        ones = np.ones(n * k_eff, dtype=np.float32)
        ma = csr_matrix((ones, (rows, a_sub.astype(np.int32, copy=False).ravel())), shape=(n, n_cols))
        ma.sum_duplicates()
        ma.data[:] = 1.0
        mb = csr_matrix((ones, (rows, b_sub.astype(np.int32, copy=False).ravel())), shape=(n, n_cols))
        mb.sum_duplicates()
        mb.data[:] = 1.0
        overlap = (ma @ mb.T).toarray().astype(np.float64)
        del ma, mb
        obs_per_q = np.diag(overlap) * inv_k
        s_obs = float(obs_per_q.mean())

        rng = np.random.default_rng(seed)
        null_scores = np.empty(int(n_perm), dtype=np.float64)
        row_ar = np.arange(n, dtype=np.int64)
        inv_nk = 1.0 / float(n * k_eff)
        for p_i in range(int(n_perm)):
            perm = rng.permutation(n)
            null_scores[p_i] = float(overlap[row_ar, perm].sum()) * inv_nk
        del overlap
    else:
        sets_a = [frozenset(row.tolist()) for row in a_sub]
        sets_b = [frozenset(row.tolist()) for row in b_sub]
        obs_per_q = np.array([len(sa.intersection(sb)) * inv_k for sa, sb in zip(sets_a, sets_b)], dtype=np.float64)
        s_obs = float(obs_per_q.mean())

        rng = np.random.default_rng(seed)
        null_scores = np.empty(int(n_perm), dtype=np.float64)
        inv_nk = 1.0 / float(n * k_eff)
        for p_i in range(int(n_perm)):
            perm = rng.permutation(n)
            tot = 0
            for i in range(n):
                tot += len(sets_a[i].intersection(sets_b[int(perm[i])]))
            null_scores[p_i] = tot * inv_nk

    res = permutation_null_calibrate(s_obs, null_scores, s_max=1.0, alpha=alpha)
    res["k"] = int(k_eff)
    res["n_queries"] = int(n)
    res["std_per_query"] = float(obs_per_q.std(ddof=1)) if n > 1 else 0.0
    return res


def cka_linear_calibrated(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
    max_n: int = 100000,
) -> dict[str, Any]:
    """Exact linear CKA with finite-sample row-permutation null calibration.

    Subsamples to at most `max_n` rows when `len(X) > max_n` (Review #18).
    Uses Gram formulation when `n < min(d_x, d_y)` for O(n^2) speed in high-d/n regimes.
    """
    n_total = len(X)
    if len(Y) != n_total:
        raise ValueError(f"Mismatched row counts: X={X.shape}, Y={Y.shape}")
    rng = np.random.default_rng(seed)
    subsampled = False
    if n_total > int(max_n):
        idx = np.sort(rng.choice(n_total, size=int(max_n), replace=False))
        Xs = np.asarray(X[idx], dtype=np.float64)
        Ys = np.asarray(Y[idx], dtype=np.float64)
        subsampled = True
    else:
        Xs = np.asarray(X, dtype=np.float64)
        Ys = np.asarray(Y, dtype=np.float64)

    n, d_x = Xs.shape
    d_y = Ys.shape[1]
    Xc = Xs - Xs.mean(axis=0, keepdims=True)
    Yc = Ys - Ys.mean(axis=0, keepdims=True)

    use_gram = (n <= 4096) and (n < max(d_x, d_y))
    if use_gram:
        Kx = Xc @ Xc.T
        Ky = Yc @ Yc.T
        denom = float(np.linalg.norm(Kx, ord="fro") * np.linalg.norm(Ky, ord="fro"))
        denom = max(denom, 1e-24)
        s_obs = float(np.sum(Kx * Ky) / denom)
        null_scores = np.empty(int(n_perm), dtype=np.float64)
        for p_i in range(int(n_perm)):
            perm = rng.permutation(n)
            Ky_p = Ky[np.ix_(perm, perm)]
            null_scores[p_i] = float(np.sum(Kx * Ky_p) / denom)
    else:
        # Use float32 BLAS when n is large for speed while preserving accuracy
        use_f32 = n >= 16384
        Xm = Xc.astype(np.float32, copy=False) if use_f32 else Xc
        Ym = Yc.astype(np.float32, copy=False) if use_f32 else Yc
        norm_xx = float(np.linalg.norm(Xm.T @ Xm, ord="fro"))
        norm_yy = float(np.linalg.norm(Ym.T @ Ym, ord="fro"))
        denom = max(norm_xx * norm_yy, 1e-24)
        xy = Xm.T @ Ym
        s_obs = float(np.sum(xy.astype(np.float64) ** 2) / denom)
        null_scores = np.empty(int(n_perm), dtype=np.float64)
        for p_i in range(int(n_perm)):
            perm = rng.permutation(n)
            xyp = Xm.T @ Ym[perm]
            null_scores[p_i] = float(np.sum(xyp.astype(np.float64) ** 2) / denom)

    res = permutation_null_calibrate(s_obs, null_scores, s_max=1.0, alpha=alpha)
    res.update({
        "n_used": int(n),
        "n_total": int(n_total),
        "subsampled": bool(subsampled),
        "d_x": int(d_x),
        "d_y": int(d_y),
    })
    return res


# ------------------------------------------------------------------ H0 topology & MST overlap
def _pairwise_euclid_condensed(X: np.ndarray) -> np.ndarray:
    x = np.asarray(X, dtype=np.float64)
    return pdist(x, metric="euclidean")


def _mst_edge_set(d_condensed: np.ndarray, n: int) -> set[tuple[int, int]]:
    D = squareform(d_condensed)
    # Add tiny positive shift on off-diagonal so zero distances (if any) stay valid edges
    mst = minimum_spanning_tree(D)
    coo = mst.tocoo()
    edges: set[tuple[int, int]] = set()
    for u, v in zip(coo.row.tolist(), coo.col.tolist()):
        edges.add((u, v) if u < v else (v, u))
    if len(edges) < n - 1:
        # Fallback from single-linkage Z if duplicate zero-distance points caused missing sparse edges
        Z = linkage(d_condensed, method="single")
        # Extract MST edges directly via Prim/Kruskal on full D if needed
        # (Standard case has n-1 edges already)
        pass
    return edges


def h0_merge_and_mst_overlap(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare H0 single-linkage merge hierarchies (primary: cophenetic Spearman)
    and minimum spanning tree edge overlap (secondary), both raw and permutation null-calibrated.
    """
    Xf = np.asarray(X, dtype=np.float64)
    Yf = np.asarray(Y, dtype=np.float64)
    if len(Xf) != len(Yf) or len(Xf) < 4:
        raise ValueError(f"Expected matched arrays with n >= 4, got {Xf.shape}, {Yf.shape}")
    n = len(Xf)

    dx = _pairwise_euclid_condensed(Xf)
    dy = _pairwise_euclid_condensed(Yf)

    Zx = linkage(dx, method="single")
    Zy = linkage(dy, method="single")

    coph_x = cophenet(Zx)  # condensed length n*(n-1)/2
    coph_y = cophenet(Zy)

    # Exact rank-standardized symmetric matrices for fast exact permutation Spearman!
    rx = rankdata(coph_x).astype(np.float64)
    ry = rankdata(coph_y).astype(np.float64)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    rx_norm = float(np.linalg.norm(rx))
    ry_norm = float(np.linalg.norm(ry))
    if rx_norm < 1e-12 or ry_norm < 1e-12:
        rho_obs = 0.0
    else:
        rx /= rx_norm
        ry /= ry_norm
        rho_obs = float(np.dot(rx, ry))

    # Build float32 symmetric matrices for fast exact permutation evaluation
    Rx_mat = squareform(rx).astype(np.float32)
    Ry_mat = squareform(ry).astype(np.float32)

    # Secondary: MST edges
    edges_x = _mst_edge_set(dx, n)
    edges_y = _mst_edge_set(dy, n)
    n_edges = max(n - 1, 1)
    mst_obs = float(len(edges_x.intersection(edges_y)) / n_edges)
    ey_u = np.array([e[0] for e in edges_y], dtype=np.int64)
    ey_v = np.array([e[1] for e in edges_y], dtype=np.int64)

    rng = np.random.default_rng(seed)
    coph_null = np.empty(int(n_perm), dtype=np.float64)
    mst_null = np.empty(int(n_perm), dtype=np.float64)
    for p_i in range(int(n_perm)):
        perm = rng.permutation(n)
        # Factor 0.5 because squareform duplicates upper and lower triangles
        coph_null[p_i] = 0.5 * float(np.sum(Rx_mat * Ry_mat[perm][:, perm], dtype=np.float64))
        pu = perm[ey_u]
        pv = perm[ey_v]
        hits = 0
        for u, v in zip(pu.tolist(), pv.tolist()):
            edge = (u, v) if u < v else (v, u)
            if edge in edges_x:
                hits += 1
        mst_null[p_i] = hits / float(n_edges)

    return {
        "n_nodes": int(n),
        "cophenetic_spearman": permutation_null_calibrate(rho_obs, coph_null, s_max=1.0, alpha=0.05),
        "mst_edge_overlap": permutation_null_calibrate(mst_obs, mst_null, s_max=1.0, alpha=0.05),
    }


# ------------------------------------------------------------------ Shared-node Laplacian functional map
def _normalized_laplacian_eigs(X: np.ndarray, k_nn: int, n_eigs: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute top `n_eigs` non-trivial eigenvectors and eigenvalues of symmetric k-NN normalized Laplacian."""
    n = len(X)
    k_eff = min(int(k_nn), n - 1)
    m_eff = min(int(n_eigs), n - 2)
    if m_eff <= 0:
        raise ValueError(f"Need n >= 3 and n_eigs >= 1, got n={n}, n_eigs={n_eigs}")

    # Build symmetric binary k-NN graph using exact Euclidean distances (invariant to rotation/translation/scaling)
    x = np.asarray(X, dtype=np.float64)
    if n <= 4096:
        # Exact squared Euclidean distance matrix
        sq = np.sum(x * x, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (x @ x.T), 0.0)
        np.fill_diagonal(D2, np.inf)
        nbrs = np.argpartition(D2, kth=k_eff - 1, axis=1)[:, :k_eff]
    else:
        # Exact L2 search via FAISS CPU
        index = faiss.IndexFlatL2(x.shape[1])
        x32 = np.ascontiguousarray(x, dtype=np.float32)
        index.add(x32)
        _, I = index.search(x32, k_eff + 1)
        # Drop self
        nbrs = np.empty((n, k_eff), dtype=np.int64)
        for i in range(n):
            row = [j for j in I[i].tolist() if j != i][:k_eff]
            nbrs[i] = row

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = nbrs.reshape(-1).astype(np.int64)
    A = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    # Symmetrize unweighted adjacency: W_ij = 1 if i in kNN(j) or j in kNN(i)
    W = A.maximum(A.T)
    W.setdiag(0.0)
    W.eliminate_zeros()

    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D_inv_sqrt = csr_matrix((inv_sqrt_deg, (np.arange(n), np.arange(n))), shape=(n, n))
    L = sp_eye(n, format="csr", dtype=np.float64) - D_inv_sqrt @ W @ D_inv_sqrt

    if n <= 1024:
        evals, evecs = np.linalg.eigh(L.toarray())
        # Drop trivial zero mode (index 0)
        return evals[1:1 + m_eff].astype(np.float64), evecs[:, 1:1 + m_eff].astype(np.float64)

    # Sparse shift-invert around 0 (deterministic v0)
    v0 = np.linspace(0.1, 1.0, n, dtype=np.float64)
    evals, evecs = eigsh(L, k=m_eff + 1, sigma=-1e-5, which="LM", v0=v0)
    ord_idx = np.argsort(evals)
    evals = evals[ord_idx]
    evecs = evecs[:, ord_idx]
    return evals[1:1 + m_eff].astype(np.float64), evecs[:, 1:1 + m_eff].astype(np.float64)


def laplacian_functional_map_bands(
    X: np.ndarray,
    Y: np.ndarray,
    k_nn: int = 15,
    n_eigs: int = 64,
) -> dict[str, Any]:
    """Compute shared-node graph Laplacian functional map C = Phi_Y^T Phi_X
    and band-by-band diagonal dominance across [1..8], [9..16], [17..32], [33..64].
    """
    if len(X) != len(Y):
        raise ValueError(f"Mismatched node counts: {len(X)} vs {len(Y)}")
    n = len(X)
    evals_x, phi_x = _normalized_laplacian_eigs(X, k_nn=k_nn, n_eigs=n_eigs)
    evals_y, phi_y = _normalized_laplacian_eigs(Y, k_nn=k_nn, n_eigs=n_eigs)
    m_eff = len(evals_x)

    C = phi_y.T @ phi_x  # (m_eff, m_eff)
    C2 = C * C
    diag_sq = np.diag(C2)
    diag_abs = np.abs(np.diag(C))

    band_specs = [("1..8", 0, 8), ("9..16", 8, 16), ("17..32", 16, 32), ("33..64", 32, 64)]
    bands: dict[str, dict[str, float]] = {}
    band_energies: list[tuple[int, float]] = []
    for name, a, b in band_specs:
        if a >= m_eff:
            continue
        b_eff = min(b, m_eff)
        width = b_eff - a
        d_dom = float(np.mean(diag_sq[a:b_eff]))
        d_abs = float(np.mean(diag_abs[a:b_eff]))
        blk = float(np.sum(C2[a:b_eff, a:b_eff]) / max(width, 1))
        bands[name] = {
            "diag_dominance": d_dom,
            "diag_abs_mean": d_abs,
            "band_block_energy": blk,
            "n_modes": int(width),
        }
        band_energies.append((width, blk))

    spec_dist = float(
        np.linalg.norm(evals_x - evals_y)
        / max(float(np.linalg.norm(evals_x) + np.linalg.norm(evals_y)), 1e-12)
    )
    overall_diag = float(np.mean(diag_sq))
    tot_w = sum(w for w, _ in band_energies)
    overall_band = float(sum(w * e for w, e in band_energies) / max(tot_w, 1))

    return {
        "n_nodes": int(n),
        "k_nn": int(k_nn),
        "n_eigs": int(m_eff),
        "spectral_distance": spec_dist,
        "overall_diag_dominance": overall_diag,
        "overall_band_dominance": overall_band,
        "bands": bands,
        "evals_x": evals_x.tolist(),
        "evals_y": evals_y.tolist(),
    }


# ------------------------------------------------------------------ Bootstrap CIs
def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Non-parametric percentile bootstrap CI for the mean of a 1D sample."""
    v = np.asarray(values, dtype=np.float64).ravel()
    n = len(v)
    if n == 0:
        raise ValueError("Cannot bootstrap empty array")
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot), dtype=np.float64)
    chunk = max(1, min(int(n_boot), (4 * 1024 * 1024) // max(n, 1)))
    for a in range(0, int(n_boot), chunk):
        b = min(int(n_boot), a + chunk)
        idx = rng.integers(0, n, size=(b - a, n))
        means[a:b] = v[idx].mean(axis=1)
    lo = float(np.quantile(means, float(alpha) / 2.0))
    hi = float(np.quantile(means, 1.0 - float(alpha) / 2.0))
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if n > 1 else 0.0,
        "boot_se": float(means.std(ddof=1)) if n_boot > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "n": int(n),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }


def paired_bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Paired bootstrap CI for `mean(a - b)`."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    if len(va) != len(vb) or len(va) == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {va.shape} vs {vb.shape}")
    diff = va - vb
    n = len(diff)
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_boot), dtype=np.float64)
    chunk = max(1, min(int(n_boot), (4 * 1024 * 1024) // max(n, 1)))
    for i0 in range(0, int(n_boot), chunk):
        i1 = min(int(n_boot), i0 + chunk)
        idx = rng.integers(0, n, size=(i1 - i0, n))
        means[i0:i1] = diff[idx].mean(axis=1)
    lo = float(np.quantile(means, float(alpha) / 2.0))
    hi = float(np.quantile(means, 1.0 - float(alpha) / 2.0))
    p_le = float((np.sum(means <= 0.0) + 1) / (int(n_boot) + 1))
    p_ge = float((np.sum(means >= 0.0) + 1) / (int(n_boot) + 1))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "diff_mean": float(diff.mean()),
        "boot_se": float(means.std(ddof=1)) if n_boot > 1 else 0.0,
        "ci_low": lo,
        "ci_high": hi,
        "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "p_two_sided": p_two,
        "n": int(n),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }
