"""Standalone optional centroid top-layout MLP trainer (``net-c100``).

Self-contained neural top-level layout trainer with zero campaign dependencies. Provided as an
optional parametric top-layout alternative when a user wants a smooth neural projector on the
coarsest centroids (``Recipe v2`` defaults to the 35-second network-free ``DREAMS-openTSNE`` top).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .topk import exact_topk


class TopCentroidMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int = 3, width: int = 1024, depth: int = 3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(width, width // 2), nn.GELU(),
                nn.Linear(width // 2, width), nn.LayerNorm(width),
            )
            for _ in range(depth)
        ])
        self.head = nn.Linear(width, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = torch.nn.functional.gelu(h + blk(h))
        return self.head(h)


def train_top_mlp(
    C: np.ndarray,
    dim: int = 3,
    k_nn: int = 30,
    steps: int = 20_000,
    batch_size: int = 1024,
    n_neg: int = 9,
    pca_tether: float = 0.03,
    seed: int = 0,
    device: str = 'cuda',
    save_path: Path | str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train a self-contained centroid MLP on ``C (n, d)`` unit vectors using Cauchy neighbor loss + PCA tether."""
    from sklearn.decomposition import PCA

    t0 = time.monotonic()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device if (device == 'cpu' or torch.cuda.is_available()) else 'cpu')

    X = np.asarray(C, dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n, d = X.shape
    k_eff = min(int(k_nn), n - 1)

    P = PCA(n_components=dim, svd_solver='randomized', random_state=int(seed)).fit_transform(X).astype(np.float32)
    P -= P.mean(axis=0, keepdims=True)
    P /= max(float(np.sqrt(np.mean(np.sum(P * P, axis=1)))), 1e-8)

    knn_i, _ = exact_topk(X, n, X, k=k_eff + 1, device=str(dev))
    nbrs = torch.from_numpy(knn_i[:, 1:k_eff + 1].astype(np.int64)).to(dev)
    Xt = torch.from_numpy(np.ascontiguousarray(X)).to(dev)
    Pt = torch.from_numpy(np.ascontiguousarray(P)).to(dev)

    model = TopCentroidMLP(d, dim, width=1024, depth=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=1e-5)

    model.train()
    for _ in range(int(steps)):
        src = torch.randint(0, n, (batch_size,), device=dev)
        col = torch.randint(0, k_eff, (batch_size,), device=dev)
        dst = nbrs[src, col]
        neg = torch.randint(0, n, (batch_size * n_neg,), device=dev)

        ys = model(Xt[src])
        yd = model(Xt[dst])
        yn = model(Xt[neg]).view(batch_size, n_neg, dim)

        d2_pos = ((ys - yd) ** 2).sum(dim=-1)
        d2_neg = ((ys.unsqueeze(1) - yn) ** 2).sum(dim=-1)
        loss_pos = torch.log1p(d2_pos).mean()
        loss_neg = torch.log1p(1.0 / (d2_neg + 1e-4)).mean()
        loss = loss_pos + loss_neg
        if pca_tether > 0.0:
            ps = Pt[src]
            alpha = (ys.detach().norm() / ps.norm().clamp_min(1e-8))
            loss = loss + float(pca_tether) * ((ys - alpha * ps) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    W = np.empty((n, dim), dtype=np.float64)
    with torch.no_grad():
        for a in range(0, n, 8192):
            b = min(n, a + 8192)
            W[a:b] = model(Xt[a:b]).cpu().numpy()
    W -= W.mean(axis=0, keepdims=True)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'state_dict': model.state_dict(), 'd_in': d, 'd_out': dim, 'width': 1024, 'depth': 3}, save_path)

    meta = {
        'method': 'top_mlp',
        'n': int(n),
        'dim': int(dim),
        'steps': int(steps),
        'wall_s': round(time.monotonic() - t0, 2),
    }
    return W, meta
