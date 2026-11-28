"""Mid-Layer Bridge core: centring, cone statistic, exact kNN, Procrustes / ridge / whitened /
rank-r Procrustes, Doshi layer residual, docking A@k, mKNN with analytic null, same-document
recall, ambient opposite-modality share and true-pair recall, bootstrap intervals.

Device-agnostic torch code. Production runs on CUDA (float32 search, TF32 off; fits in float64);
the unit tests run the same functions on CPU. Every fitted object takes ONLY fit-split rows; the
`FitGuard` helper records which row ids a fit saw so callers can assert no val/test leakage.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

F32 = torch.float32
F64 = torch.float64


def dev() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def T(x: Any, device: torch.device | None = None, dtype: torch.dtype = F32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device or x.device, dtype)
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dtype, device=device or dev())


def l2n(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(eps)


class FitGuard:
    """Records the row ids a fitted object has seen; `check(ids)` raises if any are held out."""

    def __init__(self, fit_ids: np.ndarray):
        self.fit = set(np.asarray(fit_ids).tolist())

    def check_disjoint(self, ids: np.ndarray, what: str) -> None:
        bad = self.fit.intersection(np.asarray(ids).tolist())
        if bad:
            raise AssertionError(f"LEAK: {len(bad)} {what} rows were used in a fit")


# ------------------------------------------------------------------ centring and the cone
def fit_center(X_fit: torch.Tensor) -> torch.Tensor:
    """Fit-split mean of the raw states (plan: centre on the fit split, then L2-normalise)."""
    return X_fit.to(F64).mean(0).to(F32)


def center_l2(X: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return l2n(X.to(F32) - mu[None, :])


def cone_stat(U: torch.Tensor) -> float:
    """Norm of the mean of the unit vectors (1 = all identical direction, ~0 = isotropic)."""
    return float(l2n(U.to(F32)).mean(0).norm())


# ------------------------------------------------------------------ exact kNN
@torch.no_grad()
def knn(Q: torch.Tensor, R: torch.Tensor, k: int, self_pool: bool = False, block: int = 4096) -> torch.Tensor:
    """Exact inner-product top-k (float32, TF32 must be off). If self_pool, Q is R and each row's
    own index is excluded (leave-one-out)."""
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 must be disabled for exact search"
    Q = Q.to(F32)
    R = R.to(F32)
    out = torch.empty((Q.shape[0], k), dtype=torch.long, device=Q.device)
    for a in range(0, Q.shape[0], block):
        s = Q[a:a + block] @ R.T
        if self_pool:
            ar = torch.arange(a, a + s.shape[0], device=Q.device)
            s[torch.arange(s.shape[0], device=Q.device), ar] = -float("inf")
        out[a:a + block] = torch.topk(s, k, dim=1).indices
    return out


def overlap_per_query(nn_a: torch.Tensor, nn_b: torch.Tensor, k: int, block: int = 2048) -> np.ndarray:
    a = nn_a[:, :k]
    b = nn_b[:, :k]
    out = []
    for i in range(0, a.shape[0], block):
        out.append((a[i:i + block, :, None] == b[i:i + block, None, :]).any(-1).float().mean(1))
    return torch.cat(out).cpu().numpy().astype(np.float64)


def mknn(U_a: torch.Tensor, U_b: torch.Tensor, k: int) -> dict[str, Any]:
    """Mutual kNN overlap between two spaces over the same rows (self excluded), with the analytic
    permutation null k/(n-1) (note 0173 / review S4)."""
    n = U_a.shape[0]
    pq = overlap_per_query(knn(U_a, U_a, k, self_pool=True), knn(U_b, U_b, k, self_pool=True), k)
    null = k / (n - 1)
    raw = float(pq.mean())
    return {"k": int(k), "n": int(n), "raw": raw, "null": null, "calibrated": (raw - null) / (1.0 - null), "per_query": pq}


# ------------------------------------------------------------------ linear maps (fit split only)
def _center(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mu = X.mean(0)
    return X - mu, mu


def fit_procrustes(X: torch.Tensor, Y: torch.Tensor) -> dict[str, Any]:
    """Centred (semi-)orthogonal Procrustes + Frobenius spread scale (Plato's Key / round 1)."""
    X = X.to(F64)
    Y = Y.to(F64)
    Xc, mx = _center(X)
    Yc, my = _center(Y)
    U, S, Vh = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R = U @ Vh
    s = float(Yc.norm() / (Xc @ R).norm().clamp_min(1e-12))
    return {"kind": "procrustes", "mx": mx, "my": my, "W": R * s}


def fit_rank_procrustes(X: torch.Tensor, Y: torch.Tensor, r: int) -> dict[str, Any]:
    """Project both spaces onto their own top-r principal directions (fit split), rotate in r
    dimensions, lift back into the target's top-r subspace (complement filled with the target
    mean). Effective map has rank <= r by construction."""
    X = X.to(F64)
    Y = Y.to(F64)
    Xc, mx = _center(X)
    Yc, my = _center(Y)
    r = int(min(r, X.shape[1], Y.shape[1], X.shape[0]))
    Vx = torch.linalg.svd(Xc, full_matrices=False).Vh[:r].T
    Vy = torch.linalg.svd(Yc, full_matrices=False).Vh[:r].T
    Zx, Zy = Xc @ Vx, Yc @ Vy
    U, S, Vh = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
    Rr = U @ Vh
    s = float(Zy.norm() / (Zx @ Rr).norm().clamp_min(1e-12))
    return {"kind": f"procrustes_rank{r}", "mx": mx, "my": my, "W": (Vx @ Rr @ Vy.T) * s, "rank": r}


def fit_single_pca(Y: torch.Tensor, r: int) -> dict[str, Any]:
    """Single-encoder rank-r truncation baseline (target space only)."""
    Y = Y.to(F64)
    Yc, my = _center(Y)
    V = torch.linalg.svd(Yc, full_matrices=False).Vh[:r].T
    return {"kind": f"single_pca{r}", "mx": my, "my": my, "W": V @ V.T}


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, Xv: torch.Tensor, Yv: torch.Tensor, alphas: Sequence[float]) -> dict[str, Any]:
    """Centred ridge with Frobenius rescaling; lambda chosen by mean validation cosine."""
    X = X.to(F64)
    Y = Y.to(F64)
    Xc, mx = _center(X)
    Yc, my = _center(Y)
    ev, Q = torch.linalg.eigh(Xc.T @ Xc)
    ev = ev.clamp_min(0)
    QtXtY = Q.T @ (Xc.T @ Yc)
    Xvc = Xv.to(F64) - mx
    Yvu = l2n(Yv.to(F64))
    best = None
    by = {}
    for a in alphas:
        W = Q @ ((1.0 / (ev + float(a)))[:, None] * QtXtY)
        s = float(Yc.norm() / (Xc @ W).norm().clamp_min(1e-12))
        c = float((l2n(Xvc @ W * s + my) * Yvu).sum(1).mean())
        by[str(float(a))] = c
        if best is None or c > best[0]:
            best = (c, float(a), W * s)
    return {"kind": "ridge", "mx": mx, "my": my, "W": best[2], "alpha": best[1], "val_cos": best[0], "val_cos_by_alpha": by}


def fit_whitened(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-3) -> dict[str, Any]:
    """ZCA-whitened Procrustes, inverse target whitening, Frobenius spread (round 1's arm)."""
    X = X.to(F64)
    Y = Y.to(F64)
    n = X.shape[0]
    Xc, mx = _center(X)
    Yc, my = _center(Y)
    lx, Vx = torch.linalg.eigh(Xc.T @ Xc / (n - 1))
    ly, Vy = torch.linalg.eigh(Yc.T @ Yc / (n - 1))
    lx, ly = lx.clamp_min(0), ly.clamp_min(0)
    Wx = (Vx * (1.0 / torch.sqrt(lx + eps))[None, :]) @ Vx.T
    Wyi = (Vy * (1.0 / torch.sqrt(ly + eps))[None, :]) @ Vy.T
    Wy = (Vy * torch.sqrt(ly + eps)[None, :]) @ Vy.T
    U, S, Vh = torch.linalg.svd((Xc @ Wx).T @ (Yc @ Wyi), full_matrices=False)
    W = Wx @ (U @ Vh) @ Wy
    s = float(Yc.norm() / (Xc @ W).norm().clamp_min(1e-12))
    return {"kind": "whitened", "mx": mx, "my": my, "W": W * s}


def apply_map(X: torch.Tensor, m: dict[str, Any]) -> torch.Tensor:
    return l2n(((X.to(F64) - m["mx"]) @ m["W"] + m["my"]).to(F32))


# ------------------------------------------------------------------ Doshi layer residual (0319)
def fit_doshi(H_prev: torch.Tensor, H: torch.Tensor, Hv_prev: torch.Tensor, Hv: torch.Tensor, alphas: Sequence[float]) -> dict[str, Any]:
    """h~_l = h_l - W h_{l-1} (+ intercept), ridge W fitted on fit rows only; lambda by validation
    R^2 of the prediction. Inputs are raw (uncentred, unnormalised) pooled states."""
    Xp = H_prev.to(F64)
    Y = H.to(F64)
    Xc, mx = _center(Xp)
    Yc, my = _center(Y)
    ev, Q = torch.linalg.eigh(Xc.T @ Xc)
    ev = ev.clamp_min(0)
    QtXtY = Q.T @ (Xc.T @ Yc)
    Xvc = Hv_prev.to(F64) - mx
    Yv = Hv.to(F64)
    tot = float(((Yv - my) ** 2).sum())
    best = None
    by = {}
    for a in alphas:
        W = Q @ ((1.0 / (ev + float(a)))[:, None] * QtXtY)
        r2 = 1.0 - float(((Yv - (Xvc @ W + my)) ** 2).sum()) / max(tot, 1e-30)
        by[str(float(a))] = r2
        if best is None or r2 > best[0]:
            best = (r2, float(a), W)
    return {"mx": mx, "my": my, "W": best[2], "alpha": best[1], "val_r2": best[0], "val_r2_by_alpha": by}


def apply_doshi(H_prev: torch.Tensor, H: torch.Tensor, m: dict[str, Any]) -> torch.Tensor:
    return (H.to(F64) - ((H_prev.to(F64) - m["mx"]) @ m["W"] + m["my"])).to(F32)


# ------------------------------------------------------------------ docking A@k
def dock_scores(D: torch.Tensor, Y: torch.Tensor, ks: Sequence[int], nn_truth: torch.Tensor | None = None) -> dict[int, np.ndarray]:
    """Docked queries D (source rows mapped into the target space) searched among the target's
    native vectors of the same pool, own row excluded; overlap with the target's own top-k of that
    row (own row excluded). Returns per-query overlap for each k."""
    kmax = max(ks)
    if nn_truth is None:
        nn_truth = knn(Y, Y, kmax, self_pool=True)
    nn_pred = knn(D, Y, kmax, self_pool=True)
    return {int(k): overlap_per_query(nn_pred, nn_truth, k) for k in ks}


# ------------------------------------------------------------------ semantic-utility guard
def same_doc_recall(U: torch.Tensor, guard_rows: np.ndarray, sib_lists: list[list[int]], k: int = 15) -> np.ndarray:
    """For each guard row (pool position), 1 if any of its adjacent same-document siblings (pool
    positions) is in its own k nearest neighbours (self excluded)."""
    nn = knn(U[torch.as_tensor(guard_rows, device=U.device)], U, k + 1, self_pool=False).cpu().numpy()
    out = np.zeros(len(guard_rows))
    for j, (r, sibs) in enumerate(zip(guard_rows.tolist(), sib_lists)):
        row = [x for x in nn[j].tolist() if x != r][:k]
        out[j] = float(any(s in row for s in sibs))
    return out


# ------------------------------------------------------------------ cross-modal
def ambient_and_recall(I: torch.Tensor, Tx: torch.Tensor, k_opp: int = 15, recall_ks: Sequence[int] = (1, 10, 50)) -> dict[str, np.ndarray]:
    """Joint pool of n images and n captions (row i of each is a true pair). Returns per-query
    opposite-modality share at k_opp (2n queries, self excluded) and per-query true-pair hit
    indicators for I->T and T->I at each recall k."""
    I = l2n(I.to(F32))
    Tx = l2n(Tx.to(F32))
    n = I.shape[0]
    J = torch.cat([I, Tx])
    nn = knn(J, J, k_opp, self_pool=True)
    mod = torch.cat([torch.zeros(n, device=J.device), torch.ones(n, device=J.device)])
    opp = (mod[nn] != mod[:, None]).float().mean(1).cpu().numpy().astype(np.float64)
    kmax = max(recall_ks)
    nn_it = knn(I, Tx, kmax)
    nn_ti = knn(Tx, I, kmax)
    ar = torch.arange(n, device=J.device)[:, None]
    out = {"opp": opp}
    for k in recall_ks:
        out[f"i2t_r{k}"] = (nn_it[:, :k] == ar).any(1).float().cpu().numpy().astype(np.float64)
        out[f"t2i_r{k}"] = (nn_ti[:, :k] == ar).any(1).float().cpu().numpy().astype(np.float64)
    return out


# ------------------------------------------------------------------ bootstrap
def boot_ci(v: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    v = np.asarray(v, np.float64).ravel()
    rng = np.random.default_rng(seed)
    n = len(v)
    means = np.empty(n_boot)
    ch = max(1, min(n_boot, (1 << 22) // max(n, 1)))
    for a in range(0, n_boot, ch):
        b = min(n_boot, a + ch)
        means[a:b] = v[rng.integers(0, n, size=(b - a, n))].mean(1)
    return {"mean": float(v.mean()), "lo": float(np.quantile(means, 0.025)), "hi": float(np.quantile(means, 0.975)), "n": int(n)}


def boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    r = boot_ci(d, n_boot, seed)
    r["clear_of_zero_pos"] = bool(r["lo"] > 0)
    return r


def symmetric_recall(per: dict[str, np.ndarray], k: int) -> np.ndarray:
    return 0.5 * (per[f"i2t_r{k}"] + per[f"t2i_r{k}"])


# ------------------------------------------------------------------ controls
def length_features(char_len: np.ndarray, tok_len: np.ndarray, mean_word_len: np.ndarray, fit_rows: np.ndarray,
                    noise: float, seed: int) -> np.ndarray:
    """ctrl-length-only: 16-d polynomial (degree <= 3, fixed monomial order, first 16) of the three
    z-scored length features (means/stds from fit rows only) + small Gaussian noise."""
    F = np.stack([char_len, tok_len, mean_word_len], 1).astype(np.float64)
    mu, sd = F[fit_rows].mean(0), F[fit_rows].std(0) + 1e-9
    z = (F - mu) / sd
    a, b, c = z[:, 0], z[:, 1], z[:, 2]
    mons = [a, b, c, a * a, b * b, c * c, a * b, a * c, b * c, a ** 3, b ** 3, c ** 3, a * a * b, a * a * c, b * b * a, b * b * c]
    X = np.stack(mons, 1)
    X = X + np.random.default_rng(seed).normal(0, noise, X.shape)
    return X.astype(np.float32)


# ------------------------------------------------------------------ cached fits (one eigendecomposition per space)
class Fitted:
    """Fit-split statistics of one space (float64): mean, centred rows, X^T X and its eigh.
    Built ONLY from fit rows; every map below uses these and nothing else."""

    def __init__(self, U_fit: torch.Tensor):
        X = U_fit.to(F64)
        self.n = X.shape[0]
        self.mu = X.mean(0)
        self.Xc = X - self.mu
        self.C = self.Xc.T @ self.Xc
        ev, Q = torch.linalg.eigh(self.C)
        self.ev = ev.clamp_min(0)
        self.Q = Q

    def top(self, r: int) -> torch.Tensor:
        return self.Q[:, -r:].flip(1)


def c_procrustes(A: Fitted, B: Fitted) -> dict[str, Any]:
    U, S, Vh = torch.linalg.svd(A.Xc.T @ B.Xc, full_matrices=False)
    R = U @ Vh
    s = float(B.Xc.norm() / (A.Xc @ R).norm().clamp_min(1e-12))
    return {"kind": "procrustes", "mx": A.mu, "my": B.mu, "W": R * s}


def c_rank_procrustes(A: Fitted, B: Fitted, r: int) -> dict[str, Any]:
    r = int(min(r, A.Q.shape[0], B.Q.shape[0], A.n))
    Vx, Vy = A.top(r), B.top(r)
    Zx, Zy = A.Xc @ Vx, B.Xc @ Vy
    U, S, Vh = torch.linalg.svd(Zx.T @ Zy, full_matrices=False)
    Rr = U @ Vh
    s = float(Zy.norm() / (Zx @ Rr).norm().clamp_min(1e-12))
    return {"kind": f"procrustes_rank{r}", "mx": A.mu, "my": B.mu, "W": (Vx @ Rr @ Vy.T) * s, "rank": r}


def c_single_pca(B: Fitted, r: int) -> dict[str, Any]:
    V = B.top(r)
    return {"kind": f"single_pca{r}", "mx": B.mu, "my": B.mu, "W": V @ V.T}


def c_ridge(A: Fitted, B: Fitted, Xv: torch.Tensor, Yv: torch.Tensor, alphas: Sequence[float]) -> dict[str, Any]:
    QtXtY = A.Q.T @ (A.Xc.T @ B.Xc)
    Xvc = Xv.to(F64) - A.mu
    Yvu = l2n(Yv.to(F64))
    best, by = None, {}
    tn = B.Xc.norm()
    for a in alphas:
        W = A.Q @ ((1.0 / (A.ev + float(a)))[:, None] * QtXtY)
        s = float(tn / (A.Xc @ W).norm().clamp_min(1e-12))
        c = float((l2n(Xvc @ W * s + B.mu) * Yvu).sum(1).mean())
        by[str(float(a))] = c
        if best is None or c > best[0]:
            best = (c, float(a), W * s)
    return {"kind": "ridge", "mx": A.mu, "my": B.mu, "W": best[2], "alpha": best[1], "val_cos": best[0], "val_cos_by_alpha": by}


def c_whitened(A: Fitted, B: Fitted, eps: float = 1e-3) -> dict[str, Any]:
    lx, ly = A.ev / (A.n - 1), B.ev / (B.n - 1)
    Wx = (A.Q * (1.0 / torch.sqrt(lx + eps))[None, :]) @ A.Q.T
    Wyi = (B.Q * (1.0 / torch.sqrt(ly + eps))[None, :]) @ B.Q.T
    Wy = (B.Q * torch.sqrt(ly + eps)[None, :]) @ B.Q.T
    U, S, Vh = torch.linalg.svd((A.Xc @ Wx).T @ (B.Xc @ Wyi), full_matrices=False)
    W = Wx @ (U @ Vh) @ Wy
    s = float(B.Xc.norm() / (A.Xc @ W).norm().clamp_min(1e-12))
    return {"kind": "whitened", "mx": A.mu, "my": B.mu, "W": W * s}
