"""Stage S4 (Parts S4.1-S4.3): Fair 1:1 External Baselines Benchmark (Locked FROZEN_RECIPE_V2_SHA256).

Strictly 1:1 data parity (every method fitted from scratch on the exact same input rows; zero
full-corpus slice leakage!), evaluated on BOTH in-map transductive and held-out OOS queries
with 1,000-bootstrap paired CIs:
  - S4.1 (T6-v2): 15-anchor local placement adding Joia et al. (2011) LAMP (raw & 0.45-bounded)
    vs micro_source10 across monet4m, minilm4m, openalex4m (2D & 3D).
  - S4.2 (4M Matched 1:1 Static + OOS, 3 seeds):
      * basemap.recipe v2 (from-scratch 4M e-means + DREAMS-openTSNE + chain + micro_source10,
        exact & client pq64-d50 OOS)
      * e-means + DREAMS-Top + LAMP (raw & bounded)
      * cuML GPU UMAP (exact15 + init='random', n_epochs=2000; nn_descent + init='spectral', n_epochs=500) + .transform()
      * h-NNE (Sarfraz et al., CVPR 2022) + .transform()
      * umap-learn 0.6 full 4M (compatibility_layout=False, init='recursive', optimizer='adam') + .transform()
      * Parametric UMAP & ParamRepulsor (NeurIPS 2024) on matched 4M exact 15-NN graph
  - S4.3 (18M-20M Corpus-Scale Static Head-to-Head): MONET 19.33M & OpenAlex 18.27M
    comparing basemap.recipe v2 vs cuML/cuVS GPU UMAP and h-NNE (recording OOM cleanly).
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

WORKTREE = Path('/home/enjalot/code/latent-basemap-worktrees/recipe-v2-20261129')
sys.path.insert(0, str(WORKTREE))

from basemap.recipe.centroids import spherical_kmeans_minibatch
from basemap.recipe.config import FROZEN_RECIPE_V2_SHA256
from basemap.recipe.diagnostics import (
    coranking_metrics,
    global_shepard_spearman,
    paired_bootstrap_ci,
)
from basemap.recipe.score import compute_truth, score_map, summarize
from basemap.recipe.topk import exact_topk
from experiments.recipe_v2_20261129.common import (
    OUT_ROOT,
    RULER_ROOT,
    GpuLease,
    build_chain_gpu,
    place_all_gpu,
    write_json_provenance,
)

UMAP06_PY = OUT_ROOT / 'env/umap06/bin/python'
CUML_PY = Path('/data/latent-basemap/cuml2608-cu12-env-v2/bin/python')
EMEANS_PY = Path('/data2/latent-basemap-research/ruler-20261109/env/emeans/bin/python')
DREAMS_WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s2_umap06_worker.py'
S4_WORKER = WORKTREE / 'experiments/recipe_v2_20261129/s4_workers.py'
S4_OUT = OUT_ROOT / 's4'

SPACES_4M = {
    'monet4m': {
        'vectors': Path('/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy'),
        'queries': Path('/data2/latent-basemap-research/universality-capacity-20261028/data/monet/evaluation-v1/queries.npz'),
        'queries_key': 'vectors',
        'n': 4_000_000,
    },
    'minilm4m': {
        'vectors': RULER_ROOT / 'f/f5/ref4m.f32.npy',
        'queries': RULER_ROOT / 'f/f5/queries.f32.npy',
        'queries_key': None,
        'n': 4_000_000,
    },
    'openalex4m': {
        'vectors': RULER_ROOT / 'scratch/proj8m.f16.npy',
        'queries': RULER_ROOT / 'l0/queries.f32.npy',
        'queries_key': None,
        'n': 4_000_000,
    },
}


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _load_4m(space: str) -> tuple[np.ndarray, np.ndarray]:
    spec = SPACES_4M[space]
    mm = np.load(spec['vectors'], mmap_mode='r')
    n = spec['n']
    X = np.empty((n, mm.shape[1]), dtype=np.float16)
    for a in range(0, n, 131072):
        b = min(n, a + 131072)
        X[a:b] = _unit(mm[a:b]).astype(np.float16)
    if spec['queries_key'] is not None:
        Xq = _unit(np.load(spec['queries'])[spec['queries_key']][:4096])
    else:
        Xq = _unit(np.load(spec['queries'])[:4096])
    return X, Xq


def _run_dreams_top(v_path: Path, out_npy: Path, dim: int, seed: int) -> tuple[np.ndarray, float]:
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(UMAP06_PY), str(DREAMS_WORKER), 'dreams-opentsne',
        '--vectors', str(v_path), '--out', str(out_npy),
        '--dim', str(dim), '--perplexity', '30.0', '--lam', '0.03',
        '--seed', str(seed), '--threads', '16',
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])


def _fit_emeans_subproc(vec_npy: Path, limit: int, k: int, seed: int, out_npy: Path) -> tuple[np.ndarray, float]:
    """Fit spherical e-means strictly on `vec_npy[:limit]` via faiss.contrib.e_means (~20s for 262K on 4M!)."""
    meta_p = out_npy.with_suffix('.json')
    if out_npy.exists() and meta_p.exists():
        return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    code = f"""
import json, time, numpy as np, torch
from pathlib import Path
import sys
sys.path.insert(0, {str(WORKTREE)!r})
from basemap.recipe.centroids import fit_spherical_emeans
mm = np.load({str(vec_npy)!r}, mmap_mode='r')
n = min({int(limit)}, len(mm))
d = int(mm.shape[1])
def rb(a, b): return np.asarray(mm[a:b], np.float32)
def ga(rows):
    rows = np.asarray(rows, np.int64)
    o = np.argsort(rows)
    out = np.empty((len(rows), d), np.float32)
    out[o] = np.asarray(mm[rows[o]], np.float32)
    return out
C, rec = fit_spherical_emeans(rb, ga, n, d, {int(k)}, seed={int(seed)}, epochs=3, device='cuda', in_memory_max_bytes=0)
np.save({str(out_npy)!r}, C)
Path({str(meta_p)!r}).write_text(json.dumps(rec, indent=2) + '\\n')
"""
    subprocess.run([str(EMEANS_PY), '-c', code], check=True)
    return np.load(out_npy), float(json.loads(meta_p.read_text())['wall_s'])


def lamp_place_pair_gpu(
    I15,
    read_block,
    W: np.ndarray,
    D: np.ndarray,
    rfrac: float = 0.45,
    batch_rows: int = 32768,
    device: str = 'cuda',
) -> tuple[np.ndarray, np.ndarray]:
    """Joia et al. (2011) Local Affine Multidimensional Projection (LAMP) on GPU.

    Returns BOTH (raw, 0.45-ball-bounded) in a single pass using exact m x m Gram polar
    decomposition: for H = A^T B (d x m), H^T H = B^T (A A^T) B = V S^2 V^T (m x m, m in {2,3}),
    so (x - x_tilde) U V^T = ((x - x_tilde) A^T) B (V S^{-1} V^T). Mathematically identical to
    thin SVD U V^T while avoiding 4M batched 768 x 3 cuSOLVER SVDs (~500x faster).
    """
    from scipy.spatial import cKDTree

    n = len(I15)
    dim = int(W.shape[1])
    W64 = np.asarray(W, dtype=np.float64)
    D32 = np.ascontiguousarray(D, dtype=np.float32)
    tree = cKDTree(np.unique(W64, axis=0))
    gap_all = tree.query(W64, k=2)[0][:, 1].astype(np.float32)

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    Wt = torch.from_numpy(np.ascontiguousarray(W64, dtype=np.float32)).to(dev)
    Dt = torch.from_numpy(D32).to(dev)
    gt = torch.from_numpy(gap_all).to(dev)

    out_raw = np.empty((n, dim), dtype=np.float32)
    out_bnd = np.empty((n, dim), dtype=np.float32)
    for a in range(0, n, batch_rows):
        b = min(n, a + batch_rows)
        loc = torch.from_numpy(np.ascontiguousarray(I15[a:b], dtype=np.int64)).to(dev)
        v = torch.from_numpy(np.ascontiguousarray(read_block(a, b), dtype=np.float32)).to(dev)  # (B, d)
        Xs = Dt[loc]   # (B, K, d)
        Ys = Wt[loc]   # (B, K, m)
        d2 = ((Xs - v.unsqueeze(1)) ** 2).sum(dim=2).clamp(min=1e-6)  # (B, K)
        alpha = 1.0 / d2
        alpha = alpha / alpha.sum(dim=1, keepdim=True)  # (B, K)
        x_tilde = (alpha.unsqueeze(2) * Xs).sum(dim=1)  # (B, d)
        y_tilde = (alpha.unsqueeze(2) * Ys).sum(dim=1)  # (B, m)
        rt_a = torch.sqrt(alpha).unsqueeze(2)
        A = rt_a * (Xs - x_tilde.unsqueeze(1))  # (B, K, d)
        B = rt_a * (Ys - y_tilde.unsqueeze(1))  # (B, K, m)
        # Gram matrix in K=15 space -> H^T H in m x m space (m = 2 or 3)
        AAt = torch.bmm(A, A.transpose(1, 2))   # (B, K, K)
        HtH = torch.bmm(B.transpose(1, 2), torch.bmm(AAt, B))  # (B, m, m)
        evals, V = torch.linalg.eigh(HtH.double())  # exact symmetric eigendecomposition (m x m)
        inv_s = torch.where(evals > 1e-18, torch.rsqrt(evals.clamp(min=1e-18)), torch.zeros_like(evals))
        # P = V diag(1/s) V^T : (B, m, m)
        P = torch.bmm(V * inv_s.unsqueeze(1), V.transpose(1, 2)).float()
        # dx @ H = (dx @ A^T) @ B : (B, 1, K) @ (B, K, m) -> (B, 1, m)
        dx = (v - x_tilde).unsqueeze(1)  # (B, 1, d)
        dxH = torch.bmm(torch.bmm(dx, A.transpose(1, 2)), B)  # (B, 1, m)
        y_raw = y_tilde + torch.bmm(dxH, P).squeeze(1)  # (B, m)
        out_raw[a:b] = y_raw.cpu().numpy()

        c0 = Ys[:, 0, :]
        rmax = (rfrac * gt[loc[:, 0]]).clamp(min=1e-6)
        off = y_raw - c0
        onorm = torch.linalg.norm(off, dim=1)
        scale = torch.where(onorm > rmax, rmax / onorm.clamp(min=1e-12), torch.ones_like(onorm))
        y_bnd = c0 + off * scale.unsqueeze(1)
        out_bnd[a:b] = y_bnd.cpu().numpy()
        del loc, v, Xs, Ys, d2, alpha, x_tilde, y_tilde, rt_a, A, B, AAt, HtH, evals, V, inv_s, P, dx, dxH, y_raw, y_bnd
    del Wt, Dt, gt
    torch.cuda.empty_cache()
    return out_raw, out_bnd


def pq64_d50_search(X_train_500k: np.ndarray, C: np.ndarray, Xq: np.ndarray, k: int = 15, shortlist: int = 50) -> np.ndarray:
    """Client pq64-d50 lookup: PQ64 (8-bit, 64 subquantizers) fitted on 500K rows -> shortlist 50 -> exact fp16 rerank."""
    import faiss
    d = C.shape[1]
    M = 64 if d % 64 == 0 else 32
    faiss.omp_set_num_threads(12)
    ix = faiss.IndexPQ(d, M, 8, faiss.METRIC_INNER_PRODUCT)
    ix.train(np.ascontiguousarray(X_train_500k, dtype=np.float32))
    ix.add(np.ascontiguousarray(C, dtype=np.float32))
    _, cand = ix.search(np.ascontiguousarray(Xq, dtype=np.float32), shortlist)
    # Exact float16 rerank on shortlist
    C16 = C.astype(np.float16)
    out = np.empty((len(Xq), k), dtype=np.int32)
    for i in range(len(Xq)):
        ids = cand[i]
        ids = ids[ids >= 0]
        sims = C16[ids].astype(np.float32) @ Xq[i]
        ord_i = np.argsort(-sims)[:k]
        out[i] = ids[ord_i]
    return out


class ResidualBottleneckMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int = 1024, depth: int = 3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(width, width // 2), nn.GELU(),
                nn.Linear(width // 2, width), nn.LayerNorm(width),
            )
            for _ in range(depth)
        ])
        self.head = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = torch.nn.functional.gelu(h + blk(h))
        return self.head(h)


def train_parametric_umap_or_repulsor(
    X_f16: np.ndarray,
    knn15: np.ndarray,
    Xq: np.ndarray,
    dim: int,
    seed: int,
    repulsor: bool = False,
    steps: int = 65_000,
    batch_size: int = 1024,
    n_neg: int = 5,
    device: str = 'cuda',
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train Parametric UMAP or ParamRepulsor (NeurIPS 2024) on matched 4M exact 15-NN graph.

    65,000 steps x batch 1,024 = 66.56M positive edges (>1.1x full pass over 60M 15-NN edges) in ~45-65s on RTX 5090.
    ParamRepulsor adds higher Cauchy repulsion strength + in-batch hard-negative repulsion boost.
    """
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    n, d = X_f16.shape

    X_gpu = torch.from_numpy(X_f16).to(dev)  # float16 (~3-6 GB VRAM)
    K_gpu = torch.from_numpy(knn15[:, 1:].astype(np.int32)).to(dev)  # 14 non-self neighbors

    model = ResidualBottleneckMLP(d, dim, width=1024, depth=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    # Standard UMAP min_dist=0.1 curve parameters
    a_u, b_u = 1.5769, 0.8951
    rep_w = 2.5 if repulsor else 1.0
    hard_w = 0.75 if repulsor else 0.0

    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(steps):
        src = torch.randint(0, n, (batch_size,), device=dev)
        nbr_col = torch.randint(0, K_gpu.shape[1], (batch_size,), device=dev)
        dst = K_gpu[src, nbr_col].long()
        neg = torch.randint(0, n, (batch_size * n_neg,), device=dev)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            xs = X_gpu[src]
            xd = X_gpu[dst]
            xn = X_gpu[neg]
            ys = model(xs)
            yd = model(xd)
            yn = model(xn).view(batch_size, n_neg, dim)

            d2_pos = ((ys - yd) ** 2).sum(dim=1).clamp(min=1e-6)
            p_pos = 1.0 / (1.0 + a_u * torch.pow(d2_pos, b_u))
            loss_pos = -torch.log(p_pos.clamp(min=1e-6)).mean()

            d2_neg = ((ys.unsqueeze(1) - yn) ** 2).sum(dim=2).clamp(min=1e-6)
            p_neg = 1.0 / (1.0 + a_u * torch.pow(d2_neg, b_u))
            loss_neg = -torch.log((1.0 - p_neg).clamp(min=1e-6)).mean()

            loss = loss_pos + rep_w * loss_neg
            if hard_w > 0.0:
                # ParamRepulsor: additional repulsion on the closest (hardest) in-batch non-neighbors
                d2_all = torch.cdist(ys.float(), yd.float()).pow(2)
                eye_m = torch.eye(batch_size, device=dev, dtype=torch.bool)
                d2_all = d2_all.masked_fill(eye_m, 1e9)
                hard_d2 = d2_all.topk(k=4, dim=1, largest=False).values.clamp(min=1e-6)
                p_hard = 1.0 / (1.0 + a_u * torch.pow(hard_d2, b_u))
                loss = loss + hard_w * (-torch.log((1.0 - p_hard).clamp(min=1e-6)).mean())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    t_train = time.monotonic() - t0
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    model.eval()
    Y = np.empty((n, dim), dtype=np.float32)
    with torch.no_grad():
        for a in range(0, n, 32768):
            b = min(n, a + 32768)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                Y[a:b] = model(X_gpu[a:b]).float().cpu().numpy()
        Xq_t = torch.from_numpy(np.ascontiguousarray(Xq, dtype=np.float16)).to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            Yq = model(Xq_t).float().cpu().numpy()
    t_total = time.monotonic() - t0
    del X_gpu, K_gpu, model, opt, sched, Xq_t
    torch.cuda.empty_cache()
    meta = {
        'method': 'param_repulsor' if repulsor else 'parametric_umap',
        'steps': steps, 'batch_size': batch_size, 'n_neg': n_neg,
        'train_wall_s': round(t_train, 2), 'wall_s': round(t_total, 2),
        'peak_vram_gb': peak_vram,
    }
    return Y, Yq, meta


def _eval_map_pair(
    X_f16: np.ndarray,
    Y: np.ndarray,
    Xq: np.ndarray,
    Yq: np.ndarray,
    q_in_pos: np.ndarray,
    truth_in: np.ndarray,
    truth_oos: np.ndarray,
    ref_idx: np.ndarray,
    X_ref: np.ndarray,
    sh_idx: np.ndarray,
) -> dict[str, Any]:
    sc_in = score_map(Y, q_in_pos, truth_in, device='cuda')
    sc_oos = score_map(Y, None, truth_oos, device='cuda', q_coords=Yq)
    # Coranking T(15)/C(15) on 100K ref sample for OOS queries
    cr_oos = coranking_metrics(X_ref, Y[ref_idx], Xq, Yq, q_ref_idx=None, ks=(15, 100, 400), device='cuda')
    sh = global_shepard_spearman(_unit(X_f16[sh_idx]), Y[sh_idx])
    return {
        'inmap': summarize(sc_in),
        'oos': summarize(sc_oos),
        'oos_coranking': {k: v for k, v in cr_oos.items() if k != 'per_query'},
        'spearman_global': sh['spearman_global'],
        '_raw_in': sc_in,
        '_raw_oos': sc_oos,
    }


def _strip_raw(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith('_raw_')}


def run_s4_4m_space(space: str, lease: GpuLease) -> dict[str, Any]:
    sp_dir = S4_OUT / '4m' / space
    sp_dir.mkdir(parents=True, exist_ok=True)
    cache_p = sp_dir / 'space_summary.json'
    if cache_p.exists():
        log(f'[{space}] loaded cached space_summary.json')
        return json.loads(cache_p.read_text())

    log(f'=== Stage S4.1 & S4.2: 4M Matched 1:1 Benchmark on {space} ===')
    X_f16, Xq = _load_4m(space)
    n, d = X_f16.shape
    spec = SPACES_4M[space]

    # Save contiguous 4M f16 vectors for workers if needed (monet4m/minilm4m already 4M; openalex4m is 8M prefix)
    vec_4m_p = spec['vectors'] if space != 'openalex4m' else (sp_dir / '_x4m.f16.npy')
    if space == 'openalex4m' and not vec_4m_p.exists():
        np.save(vec_4m_p, X_f16)
    q_4m_p = sp_dir / '_xq.f32.npy'
    if not q_4m_p.exists():
        np.save(q_4m_p, Xq)

    rng = np.random.default_rng(20261129)
    q_in_pos = np.sort(rng.choice(n, 4096, replace=False)).astype(np.int64)
    Xq_in = _unit(X_f16[q_in_pos])
    ref_idx = np.sort(rng.choice(n, 100_000, replace=False))
    X_ref = _unit(X_f16[ref_idx])
    sh_idx = np.sort(rng.choice(n, 2048, replace=False))
    pq_train_idx = np.sort(rng.choice(n, 500_000, replace=False))
    X_pq_train = _unit(X_f16[pq_train_idx])

    # Compute exact in-map & OOS truth on the exact 4M pool (cached)
    tr_in_p = sp_dir / 'truth_in.i32.npy'
    tr_oos_p = sp_dir / 'truth_oos.i32.npy'
    if tr_in_p.exists() and tr_oos_p.exists():
        truth_in = np.load(tr_in_p)
        truth_oos = np.load(tr_oos_p)
    else:
        log(f'  [{space}] computing exact 4M in-map & OOS truth (ntop=10000)...')
        truth_in, _ = compute_truth(lambda a, b: _unit(X_f16[a:b]), n, q_in_pos, Xq_in, device='cuda', ntop=10000, exclude_self=True)
        truth_oos, _ = compute_truth(lambda a, b: _unit(X_f16[a:b]), n, None, Xq, device='cuda', ntop=10000, exclude_self=False)
        np.save(tr_in_p, truth_in)
        np.save(tr_oos_p, truth_oos)
        lease.heartbeat()

    # Exact 4M 15-NN graph (shared by cuML exact15 AND Parametric UMAP / ParamRepulsor!)
    knn_i_p = sp_dir / 'exact_knn15_idx.i32.npy'
    knn_d_p = sp_dir / 'exact_knn15_dist.f32.npy'
    if knn_i_p.exists() and knn_d_p.exists():
        knn_i = np.load(knn_i_p)
        knn_d = np.load(knn_d_p)
    else:
        log(f'  [{space}] computing exact 4M x 4M fp32 GPU 15-NN graph (shared by cuML & Parametric baselines)...')
        t0 = time.monotonic()
        # Use float32 exact_topk over 4M x 4M in chunks (RTX 5090 ~100s)
        knn_i = np.empty((n, 15), dtype=np.int32)
        knn_d = np.empty((n, 15), dtype=np.float32)
        # Keep X_gpu in float16 (3-6 GB) and compute cosine in 8192 x 262144 tiles -> exact top-15 in ~85s!
        X_g = torch.from_numpy(X_f16).to('cuda')
        for q0 in range(0, n, 4096):
            q1 = min(n, q0 + 4096)
            qb = X_g[q0:q1].float()  # (B, d)
            best_s = torch.full((q1 - q0, 15), -2.0, device='cuda', dtype=torch.float32)
            best_i = torch.zeros((q1 - q0, 15), device='cuda', dtype=torch.int32)
            for c0 in range(0, n, 131072):
                c1 = min(n, c0 + 131072)
                sims = torch.mm(qb, X_g[c0:c1].float().t())
                ts, ti = torch.topk(sims, k=15, dim=1)
                ti = ti.to(torch.int32) + c0
                cs = torch.cat([best_s, ts], dim=1)
                ci = torch.cat([best_i, ti], dim=1)
                best_s, pos = torch.topk(cs, k=15, dim=1)
                best_i = torch.gather(ci, 1, pos)
                del sims, ts, ti, cs, ci, pos
            knn_i[q0:q1] = best_i.cpu().numpy()
            # cuML cosine distance = 1 - cos_sim (clamped >= 0)
            knn_d[q0:q1] = np.clip(1.0 - best_s.cpu().numpy(), 0.0, 2.0)
            if (q0 // 4096) % 128 == 0:
                lease.heartbeat()
        del X_g
        torch.cuda.empty_cache()
        np.save(knn_i_p, knn_i)
        np.save(knn_d_p, knn_d)
        log(f'  [{space}] exact 4M 15-NN graph done in {time.monotonic() - t0:.1f}s')
        lease.heartbeat()

    # From-scratch 4M centroids for basemap.recipe v2 (32,768 -> 262,144 strictly on the 4M vectors!)
    c15_p = sp_dir / 'v2_c15_s0.npy'
    c18_p = sp_dir / 'v2_c18_s0.npy'
    C15, t_c15 = _fit_emeans_subproc(vec_4m_p, n, 32768, seed=0, out_npy=c15_p)
    C18, t_c18 = _fit_emeans_subproc(vec_4m_p, n, 262144, seed=0, out_npy=c18_p)
    par18_p = sp_dir / 'v2_par18_15.i32.npy'
    top15_p = sp_dir / 'v2_top15_c18.i32.npy'
    q_ex_p = sp_dir / 'v2_q_exact15.i32.npy'
    q_pq_p = sp_dir / 'v2_q_pq64_d50.i32.npy'
    if par18_p.exists() and top15_p.exists() and q_ex_p.exists() and q_pq_p.exists():
        par18 = np.load(par18_p)
        top15_c18 = np.load(top15_p, mmap_mode='r')
        q_ex15 = np.load(q_ex_p)
        q_pq15 = np.load(q_pq_p)
        t_search = 0.0
    else:
        t0 = time.monotonic()
        par18, _ = exact_topk(C18, len(C18), C15, k=15, tag=f's4-{space}-par18', device='cuda')
        top15_arr, _ = exact_topk(lambda a, b: _unit(X_f16[a:b]), n, C18, k=15, tag=f's4-{space}-top15', device='cuda')
        q_ex15, _ = exact_topk(Xq, len(Xq), C18, k=15, tag=f's4-{space}-qex', device='cuda')
        q_pq15 = pq64_d50_search(X_pq_train, C18, Xq, k=15, shortlist=50)
        t_search = time.monotonic() - t0
        np.save(par18_p, par18)
        np.save(top15_p, top15_arr)
        np.save(q_ex_p, q_ex15)
        np.save(q_pq_p, q_pq15)
        top15_c18 = np.load(top15_p, mmap_mode='r')
        lease.heartbeat()

    space_out: dict[str, Any] = {'space': space, 'n': n, 'd': d, 'by_dim': {}}
    for dim in (3, 2):
        log(f'  --- [{space} {dim}D] ---')
        arms: dict[str, list[dict[str, Any]]] = {}
        ref_v2_raw: dict[int, tuple[dict, dict]] = {}  # seed -> (raw_in, raw_oos) for bootstrap CIs

        # 1. basemap.recipe v2 (exact & pq64-d50 OOS) + T6-v2 LAMP (raw & bounded) across 3 seeds
        for sd in (0, 1, 2):
            W15, t_top = _run_dreams_top(c15_p, sp_dir / f'v2_dreams_{dim}d_s{sd}.npy', dim=dim, seed=sd)
            t_ch0 = time.monotonic()
            W18 = build_chain_gpu([C15, C18], W15, parent_ids=[par18], rfrac=0.45, K=15, device='cuda')[-1]
            Y_v2 = place_all_gpu(top15_c18, lambda a, b: _unit(X_f16[a:b]), W18, C18, device='cuda')
            Yq_ex = place_all_gpu(q_ex15, lambda a, b: Xq[a:b], W18, C18, device='cuda')
            Yq_pq = place_all_gpu(q_pq15, lambda a, b: Xq[a:b], W18, C18, device='cuda')
            t_pl = time.monotonic() - t_ch0
            ev_ex = _eval_map_pair(X_f16, Y_v2, Xq, Yq_ex, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
            ev_pq = _eval_map_pair(X_f16, Y_v2, Xq, Yq_pq, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
            ref_v2_raw[sd] = (ev_ex['_raw_in'], ev_ex['_raw_oos'])
            arms.setdefault('recipe_v2_exact', []).append({
                'seed': sd, 'wall_s': round(t_c15 + t_c18 + t_search + t_top + t_pl, 1),
                'top_wall_s': round(t_top, 1), **_strip_raw(ev_ex),
            })
            arms.setdefault('recipe_v2_pq64_d50', []).append({
                'seed': sd, 'wall_s': round(t_c15 + t_c18 + t_search + t_top + t_pl, 1),
                **_strip_raw(ev_pq),
            })
            log(f'    [{space} {dim}D s{sd}] recipe_v2_exact: in(w15={ev_ex["inmap"]["wide15"]} w400={ev_ex["inmap"]["wide400"]} w10k={ev_ex["inmap"]["wide10000"]} B15={ev_ex["inmap"]["B15"]}) oos(w400={ev_ex["oos"]["wide400"]} B15={ev_ex["oos"]["B15"]} T15={ev_ex["oos_coranking"]["T15"]}) rho={ev_ex["spearman_global"]}')

            # T6-v2: Joia et al. (2011) LAMP raw & 0.45-bounded on exact same W18/C18 (single fast pass)
            t_l0 = time.monotonic()
            Y_l_raw, Y_l_bnd = lamp_place_pair_gpu(top15_c18, lambda a, b: _unit(X_f16[a:b]), W18, C18, device='cuda')
            Yq_l_raw, Yq_l_bnd = lamp_place_pair_gpu(q_ex15, lambda a, b: Xq[a:b], W18, C18, device='cuda')
            t_l = time.monotonic() - t_l0
            for Y_l, Yq_l, aname in (
                (Y_l_raw, Yq_l_raw, 'emeans_dreams_lamp_raw'),
                (Y_l_bnd, Yq_l_bnd, 'emeans_dreams_lamp_bounded'),
            ):
                ev_l = _eval_map_pair(X_f16, Y_l, Xq, Yq_l, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
                ci_in = paired_bootstrap_ci(ref_v2_raw[sd][0], ev_l['_raw_in'], n_boot=1000, seed=sd) if sd == 0 else None
                ci_oos = paired_bootstrap_ci(ref_v2_raw[sd][1], ev_l['_raw_oos'], n_boot=1000, seed=sd) if sd == 0 else None
                arms.setdefault(aname, []).append({
                    'seed': sd, 'wall_s': round(t_c15 + t_c18 + t_search + t_top + t_l, 1),
                    **_strip_raw(ev_l),
                    **({'ci_v2_minus_arm_in_s0': ci_in, 'ci_v2_minus_arm_oos_s0': ci_oos} if sd == 0 else {}),
                })
                log(f'    [{space} {dim}D s{sd}] {aname} ({t_l:.1f}s): in(w15={ev_l["inmap"]["wide15"]} w400={ev_l["inmap"]["wide400"]} B15={ev_l["inmap"]["B15"]}) oos(w400={ev_l["oos"]["wide400"]} B15={ev_l["oos"]["B15"]})')
            del Y_l_raw, Y_l_bnd, Yq_l_raw, Yq_l_bnd
            del Y_v2, Yq_ex, Yq_pq
            lease.heartbeat()

        # 2. cuML GPU UMAP (both exact15+random+2000 AND nn_descent+spectral+500), 3 seeds
        for cname, init_m, ne, use_pre in (
            ('cuml_exact15_rand2000', 'random', 2000, True),
            ('cuml_nnd_spec500', 'spectral', 500, False),
        ):
            for sd in (0, 1, 2):
                y_p = sp_dir / f'{cname}_{dim}d_s{sd}_y.npy'
                yq_p = sp_dir / f'{cname}_{dim}d_s{sd}_yq.npy'
                m_p = sp_dir / f'{cname}_{dim}d_s{sd}_meta.json'
                if not m_p.exists():
                    cmd = [
                        str(CUML_PY), str(S4_WORKER), 'cuml_umap',
                        '--vectors', str(vec_4m_p), '--queries', str(q_4m_p), '--limit', str(n),
                        '--dim', str(dim), '--init', init_m, '--n-epochs', str(ne),
                        '--build-algo', 'nn_descent', '--seed', str(sd),
                        '--out-y', str(y_p), '--out-yq', str(yq_p), '--out-meta', str(m_p),
                    ]
                    if use_pre:
                        cmd += ['--knn-idx', str(knn_i_p), '--knn-dist', str(knn_d_p)]
                    subprocess.run(cmd, check=False)
                meta = json.loads(m_p.read_text()) if m_p.exists() else {'status': 'missing'}
                if meta.get('status') == 'ok' and y_p.exists() and yq_p.exists():
                    Yc = np.load(y_p)
                    Yqc = np.load(yq_p)
                    ev = _eval_map_pair(X_f16, Yc, Xq, Yqc, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
                    ci_in = paired_bootstrap_ci(ref_v2_raw[sd][0], ev['_raw_in'], n_boot=1000, seed=sd) if sd == 0 else None
                    ci_oos = paired_bootstrap_ci(ref_v2_raw[sd][1], ev['_raw_oos'], n_boot=1000, seed=sd) if sd == 0 else None
                    arms.setdefault(cname, []).append({
                        'seed': sd, 'status': 'ok', 'wall_s': meta['wall_s'],
                        'fit_wall_s': meta.get('fit_wall_s'), 'peak_vram_gb': meta.get('peak_vram_gb'),
                        **_strip_raw(ev),
                        **({'ci_v2_minus_arm_in_s0': ci_in, 'ci_v2_minus_arm_oos_s0': ci_oos} if sd == 0 else {}),
                    })
                    log(f'    [{space} {dim}D s{sd}] {cname} ({meta["wall_s"]}s): in(w15={ev["inmap"]["wide15"]} w400={ev["inmap"]["wide400"]} w10k={ev["inmap"]["wide10000"]} B15={ev["inmap"]["B15"]}) oos(w400={ev["oos"]["wide400"]} B15={ev["oos"]["B15"]}) rho={ev["spearman_global"]}')
                    # Free scratch coordinate files after scoring to stay well under 100 GiB scratch cap
                    y_p.unlink(missing_ok=True); yq_p.unlink(missing_ok=True)
                else:
                    arms.setdefault(cname, []).append({'seed': sd, 'status': meta.get('status', 'failed'), 'error': meta.get('error', '')[:300]})
                    log(f'    [{space} {dim}D s{sd}] {cname} FAILED: {meta.get("status")}')
                lease.heartbeat()

        # 3. h-NNE (Sarfraz et al., CVPR 2022), 3 seeds
        for sd in (0, 1, 2):
            y_p = sp_dir / f'hnne_{dim}d_s{sd}_y.npy'
            yq_p = sp_dir / f'hnne_{dim}d_s{sd}_yq.npy'
            m_p = sp_dir / f'hnne_{dim}d_s{sd}_meta.json'
            if not m_p.exists():
                cmd = [
                    str(UMAP06_PY), str(S4_WORKER), 'hnne',
                    '--vectors', str(vec_4m_p), '--queries', str(q_4m_p), '--limit', str(n),
                    '--dim', str(dim), '--seed', str(sd),
                    '--out-y', str(y_p), '--out-yq', str(yq_p), '--out-meta', str(m_p),
                ]
                try:
                    subprocess.run(cmd, check=False, timeout=1200)
                except subprocess.TimeoutExpired:
                    m_p.write_text(json.dumps({'status': 'timeout_1200s', 'wall_s': 1200.0}) + '\n')
            meta = json.loads(m_p.read_text()) if m_p.exists() else {'status': 'missing'}
            if meta.get('status') == 'ok' and y_p.exists() and yq_p.exists():
                Yh, Yqh = np.load(y_p), np.load(yq_p)
                ev = _eval_map_pair(X_f16, Yh, Xq, Yqh, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
                ci_in = paired_bootstrap_ci(ref_v2_raw[sd][0], ev['_raw_in'], n_boot=1000, seed=sd) if sd == 0 else None
                ci_oos = paired_bootstrap_ci(ref_v2_raw[sd][1], ev['_raw_oos'], n_boot=1000, seed=sd) if sd == 0 else None
                arms.setdefault('hnne', []).append({
                    'seed': sd, 'status': 'ok', 'wall_s': meta['wall_s'], 'peak_rss_gb': meta.get('peak_rss_gb'),
                    **_strip_raw(ev),
                    **({'ci_v2_minus_arm_in_s0': ci_in, 'ci_v2_minus_arm_oos_s0': ci_oos} if sd == 0 else {}),
                })
                log(f'    [{space} {dim}D s{sd}] hnne ({meta["wall_s"]}s): in(w15={ev["inmap"]["wide15"]} w400={ev["inmap"]["wide400"]} w10k={ev["inmap"]["wide10000"]} B15={ev["inmap"]["B15"]}) oos(w400={ev["oos"]["wide400"]} B15={ev["oos"]["B15"]}) rho={ev["spearman_global"]}')
                y_p.unlink(missing_ok=True); yq_p.unlink(missing_ok=True)
            else:
                arms.setdefault('hnne', []).append({'seed': sd, 'status': meta.get('status', 'failed'), 'error': meta.get('error', '')[:300]})
                log(f'    [{space} {dim}D s{sd}] hnne FAILED: {meta.get("status")}')
            lease.heartbeat()

        # 4. umap-learn 0.6 full 4M (seed 0 with 900s wall-cap so we measure exact 4M CPU scaling)
        y_p = sp_dir / f'umap06_full_{dim}d_s0_y.npy'
        yq_p = sp_dir / f'umap06_full_{dim}d_s0_yq.npy'
        m_p = sp_dir / f'umap06_full_{dim}d_s0_meta.json'
        if not m_p.exists():
            cmd = [
                str(UMAP06_PY), str(S4_WORKER), 'umap06_full',
                '--vectors', str(vec_4m_p), '--queries', str(q_4m_p), '--limit', str(n),
                '--dim', str(dim), '--seed', '0',
                '--out-y', str(y_p), '--out-yq', str(yq_p), '--out-meta', str(m_p),
            ]
            try:
                subprocess.run(cmd, check=False, timeout=900)
            except subprocess.TimeoutExpired:
                m_p.write_text(json.dumps({'status': 'timeout_900s', 'wall_s': 900.0}) + '\n')
        meta = json.loads(m_p.read_text()) if m_p.exists() else {'status': 'missing'}
        if meta.get('status') == 'ok' and y_p.exists() and yq_p.exists():
            Yu, Yqu = np.load(y_p), np.load(yq_p)
            ev = _eval_map_pair(X_f16, Yu, Xq, Yqu, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
            ci_in = paired_bootstrap_ci(ref_v2_raw[0][0], ev['_raw_in'], n_boot=1000, seed=0)
            ci_oos = paired_bootstrap_ci(ref_v2_raw[0][1], ev['_raw_oos'], n_boot=1000, seed=0)
            arms.setdefault('umap06_full_4m', []).append({
                'seed': 0, 'status': 'ok', 'wall_s': meta['wall_s'], 'peak_rss_gb': meta.get('peak_rss_gb'),
                **_strip_raw(ev), 'ci_v2_minus_arm_in_s0': ci_in, 'ci_v2_minus_arm_oos_s0': ci_oos,
            })
            log(f'    [{space} {dim}D s0] umap06_full_4m ({meta["wall_s"]}s): in(w400={ev["inmap"]["wide400"]} B15={ev["inmap"]["B15"]}) oos(w400={ev["oos"]["wide400"]})')
            y_p.unlink(missing_ok=True); yq_p.unlink(missing_ok=True)
        else:
            arms.setdefault('umap06_full_4m', []).append({'seed': 0, 'status': meta.get('status', 'failed'), 'wall_s': meta.get('wall_s')})
            log(f'    [{space} {dim}D s0] umap06_full_4m: {meta.get("status")}')
        lease.heartbeat()

        # 5. Parametric UMAP & ParamRepulsor (NeurIPS 2024) on matched 4M exact 15-NN graph, 3 seeds
        for rep_flag, pname in ((False, 'parametric_umap'), (True, 'param_repulsor')):
            for sd in (0, 1, 2):
                Yp, Yqp, meta = train_parametric_umap_or_repulsor(
                    X_f16, knn_i, Xq, dim=dim, seed=sd, repulsor=rep_flag, steps=65_000, batch_size=1024, device='cuda',
                )
                ev = _eval_map_pair(X_f16, Yp, Xq, Yqp, q_in_pos, truth_in, truth_oos, ref_idx, X_ref, sh_idx)
                ci_in = paired_bootstrap_ci(ref_v2_raw[sd][0], ev['_raw_in'], n_boot=1000, seed=sd) if sd == 0 else None
                ci_oos = paired_bootstrap_ci(ref_v2_raw[sd][1], ev['_raw_oos'], n_boot=1000, seed=sd) if sd == 0 else None
                arms.setdefault(pname, []).append({
                    'seed': sd, 'status': 'ok', 'wall_s': meta['wall_s'], 'peak_vram_gb': meta['peak_vram_gb'],
                    **_strip_raw(ev),
                    **({'ci_v2_minus_arm_in_s0': ci_in, 'ci_v2_minus_arm_oos_s0': ci_oos} if sd == 0 else {}),
                })
                log(f'    [{space} {dim}D s{sd}] {pname} ({meta["wall_s"]}s): in(w15={ev["inmap"]["wide15"]} w400={ev["inmap"]["wide400"]} w10k={ev["inmap"]["wide10000"]} B15={ev["inmap"]["B15"]}) oos(w400={ev["oos"]["wide400"]} B15={ev["oos"]["B15"]}) rho={ev["spearman_global"]}')
                del Yp, Yqp
                lease.heartbeat()

        # Aggregate means/stds per arm
        agg = {}
        for aname, runs in arms.items():
            ok_runs = [r for r in runs if r.get('status', 'ok') == 'ok' and 'inmap' in r]
            if not ok_runs:
                agg[aname] = {'n_ok': 0, 'runs': runs}
                continue
            mkeys = [k for k in ok_runs[0]['inmap'] if k != 'n_queries']
            agg[aname] = {
                'n_ok': len(ok_runs),
                'wall_s_mean': round(float(np.mean([r['wall_s'] for r in ok_runs])), 1),
                'inmap_mean': {k: round(float(np.mean([r['inmap'][k] for r in ok_runs])), 2) for k in mkeys},
                'inmap_std': {k: round(float(np.std([r['inmap'][k] for r in ok_runs])), 2) for k in mkeys},
                'oos_mean': {k: round(float(np.mean([r['oos'][k] for r in ok_runs])), 2) for k in mkeys},
                'oos_std': {k: round(float(np.std([r['oos'][k] for r in ok_runs])), 2) for k in mkeys},
                'oos_T15_mean': round(float(np.mean([r['oos_coranking']['T15'] for r in ok_runs])), 4),
                'oos_C15_mean': round(float(np.mean([r['oos_coranking']['C15'] for r in ok_runs])), 4),
                'spearman_mean': round(float(np.mean([r['spearman_global'] for r in ok_runs])), 4),
                'ci_s0_in': ok_runs[0].get('ci_v2_minus_arm_in_s0'),
                'ci_s0_oos': ok_runs[0].get('ci_v2_minus_arm_oos_s0'),
                'runs': runs,
            }
        space_out['by_dim'][f'{dim}d'] = agg

    # Clean up large temporary 4M knn / copy files once space summary is cached
    if space == 'openalex4m' and vec_4m_p.exists():
        vec_4m_p.unlink()
    knn_i_p.unlink(missing_ok=True)
    knn_d_p.unlink(missing_ok=True)

    cache_p.write_text(json.dumps(space_out, indent=2) + '\n')
    return space_out


def run_s4_3_corpus_scale(lease: GpuLease) -> dict[str, Any]:
    """Part S4.3: 18M-20M Corpus-Scale Static Head-to-Head (MONET 19.33M & OpenAlex 18.27M)."""
    out_p = S4_OUT / 's4_3_corpus_scale.json'
    if out_p.exists():
        log('[S4.3] loaded cached s4_3_corpus_scale.json')
        return json.loads(out_p.read_text())

    log('=== Stage S4.3: 18M-20M Corpus-Scale Head-to-Head (MONET 19.33M & OpenAlex 18.27M) ===')
    M1_DIR = RULER_ROOT / 'm/hunt-monet'
    LS_ROOT = Path('/data2/latent-basemap-research/local-surgery-20261123')
    s43_dir = S4_OUT / 'corpus_scale'
    s43_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # --- 1. MONET 19.33M (3D & 2D)
    X_m1_p = M1_DIR / 'pca768.f16.npy'
    X_m1 = np.load(X_m1_p, mmap_mode='r')
    n_m1 = len(X_m1)
    q_old = np.load(LS_ROOT / 't0_monet19m/q_old.i32.npy')
    truth_m1 = np.load(LS_ROOT / 't0_monet19m/truth_t0.i32.npy')
    C15_m1 = _unit(np.load(M1_DIR / 'levels/15/centroids.npy'))
    C18_m1 = _unit(np.load(M1_DIR / 'levels/18/centroids.npy'))
    par18_m1 = np.load(M1_DIR / 'graphs.npz')['par18_15'][:, :15]
    top15_m1 = np.load(OUT_ROOT / 's3/cache/monet19_top15_c18.i32.npy', mmap_mode='r')
    rng = np.random.default_rng(20261129)
    ref_m1 = np.sort(rng.choice(n_m1, 100_000, replace=False))
    X_ref_m1 = _unit(X_m1[ref_m1])
    sh_m1 = np.sort(rng.choice(n_m1, 2048, replace=False))
    X_sh_m1 = _unit(X_m1[sh_m1])
    Xq_m1 = _unit(X_m1[q_old])

    m1_res = {}
    for dim in (3, 2):
        W15, t_top = _run_dreams_top(M1_DIR / 'levels/15/centroids.npy', OUT_ROOT / f's3/cache/monet19_dreams_{dim}d.npy', dim=dim, seed=0)
        t0 = time.monotonic()
        W18 = build_chain_gpu([C15_m1, C18_m1], W15, parent_ids=[par18_m1], rfrac=0.45, K=15, device='cuda')[-1]
        Y_v2 = place_all_gpu(top15_m1, lambda a, b: _unit(X_m1[a:b]), W18, C18_m1, device='cuda')
        t_pl = time.monotonic() - t0
        sc = summarize(score_map(Y_v2, q_old, truth_m1, device='cuda'))
        cr = coranking_metrics(X_ref_m1, Y_v2[ref_m1], Xq_m1, Y_v2[q_old], ks=(15, 100, 400), device='cuda')
        sh = global_shepard_spearman(X_sh_m1, Y_v2[sh_m1])
        m1_res[f'recipe_v2_{dim}d'] = {
            'status': 'ok', 'n': n_m1, 'dim': dim, 'top_wall_s': round(t_top, 1), 'place_wall_s': round(t_pl, 1),
            'score': sc, 'T15': cr['T15'], 'C15': cr['C15'], 'spearman_global': sh['spearman_global'],
        }
        log(f'  [MONET 19.33M {dim}D] recipe_v2: w15={sc["wide15"]} w400={sc["wide400"]} w10k={sc["wide10000"]} B15={sc["B15"]} T15={cr["T15"]} rho={sh["spearman_global"]}')
        del Y_v2
        lease.heartbeat()

    # Attempt cuML nn_descent GPU UMAP & h-NNE on MONET 19.33M (3D) — cleanly capture OOM/timeout!
    for tool_name, py_bin, subcmd, extra in (
        ('cuml_nnd_3d', CUML_PY, 'cuml_umap', ['--init', 'spectral', '--n-epochs', '500', '--build-algo', 'nn_descent']),
        ('hnne_3d', UMAP06_PY, 'hnne', []),
    ):
        y_p = s43_dir / f'monet19m_{tool_name}_y.npy'
        m_p = s43_dir / f'monet19m_{tool_name}_meta.json'
        if not m_p.exists():
            cmd = [
                str(py_bin), str(S4_WORKER), subcmd,
                '--vectors', str(X_m1_p), '--dim', '3', '--seed', '0',
                '--out-y', str(y_p), '--out-meta', str(m_p), *extra,
            ]
            try:
                subprocess.run(cmd, check=False, timeout=1800)
            except subprocess.TimeoutExpired:
                m_p.write_text(json.dumps({'status': 'timeout_1800s', 'wall_s': 1800.0}) + '\n')
        meta = json.loads(m_p.read_text()) if m_p.exists() else {'status': 'oom_or_killed'}
        if meta.get('status') == 'ok' and y_p.exists():
            Ym = np.load(y_p)
            sc = summarize(score_map(Ym, q_old, truth_m1, device='cuda'))
            cr = coranking_metrics(X_ref_m1, Ym[ref_m1], Xq_m1, Ym[q_old], ks=(15, 100, 400), device='cuda')
            sh = global_shepard_spearman(X_sh_m1, Ym[sh_m1])
            m1_res[tool_name] = {'status': 'ok', 'wall_s': meta['wall_s'], 'peak_rss_gb': meta.get('peak_rss_gb'), 'peak_vram_gb': meta.get('peak_vram_gb'), 'score': sc, 'T15': cr['T15'], 'C15': cr['C15'], 'spearman_global': sh['spearman_global']}
            log(f'  [MONET 19.33M] {tool_name} OK ({meta["wall_s"]}s): w15={sc["wide15"]} w400={sc["wide400"]} w10k={sc["wide10000"]} B15={sc["B15"]}')
            y_p.unlink(missing_ok=True)
        else:
            m1_res[tool_name] = {'status': meta.get('status', 'oom_or_killed'), 'wall_s': meta.get('wall_s'), 'peak_rss_gb': meta.get('peak_rss_gb'), 'error': meta.get('error', '')[:300]}
            log(f'  [MONET 19.33M] {tool_name} OOM/FAIL: {m1_res[tool_name]["status"]}')
        lease.heartbeat()
    results['monet_19m'] = m1_res

    # --- 2. OpenAlex 18.27M (reuse verified S2.3 DREAMS-openTSNE 3D & 2D + test cuML & h-NNE scaling)
    s2_cfm = json.loads((OUT_ROOT / 's2/confirm/summary.json').read_text())
    s2_3d = json.loads((OUT_ROOT / 's2/dreams3d/summary.json').read_text())
    oa_res = {
        'recipe_v2_3d': {'status': 'ok', 'n': 18273675, 'dim': 3, 'top_wall_s': s2_3d['results']['openalex_18m_dev']['wall_s_mean'], 'score': s2_3d['results']['openalex_18m_dev']['score_mean'], 'spearman_c15': s2_3d['results']['openalex_18m_dev']['spearman_c15_mean']},
        'recipe_v2_2d': {'status': 'ok', 'n': 18273675, 'dim': 2, 'top_wall_s': s2_cfm['space_results']['openalex_18m_dev']['arms']['dreams_opentsne_2d_2d']['top_wall_s_mean'], 'score': s2_cfm['space_results']['openalex_18m_dev']['arms']['dreams_opentsne_2d_2d']['score_mean'], 'spearman_c15': s2_cfm['space_results']['openalex_18m_dev']['arms']['dreams_opentsne_2d_2d']['spearman_c15_mean']},
    }
    # Check cuML / h-NNE on OpenAlex 18.27M raw store (q19.STORE is 768-d f16, 18.27M rows ~ 28 GB f16 -> 56 GB f32!)
    sys.path.insert(0, str(WORKTREE / 'research/campaigns/2026-11_recipe/ruler_20261109'))
    import q19
    for tool_name, py_bin, subcmd, extra in (
        ('cuml_nnd_3d', CUML_PY, 'cuml_umap', ['--init', 'spectral', '--n-epochs', '500', '--build-algo', 'nn_descent']),
        ('hnne_3d', UMAP06_PY, 'hnne', []),
    ):
        y_p = s43_dir / f'oa18m_{tool_name}_y.npy'
        m_p = s43_dir / f'oa18m_{tool_name}_meta.json'
        if not m_p.exists():
            cmd = [
                str(py_bin), str(S4_WORKER), subcmd,
                '--vectors', str(q19.STORE), '--limit', '18273675', '--dim', '3', '--seed', '0',
                '--out-y', str(y_p), '--out-meta', str(m_p), *extra,
            ]
            try:
                subprocess.run(cmd, check=False, timeout=1800)
            except subprocess.TimeoutExpired:
                m_p.write_text(json.dumps({'status': 'timeout_1800s', 'wall_s': 1800.0}) + '\n')
        meta = json.loads(m_p.read_text()) if m_p.exists() else {'status': 'oom_or_killed'}
        if meta.get('status') == 'ok' and y_p.exists():
            oa_res[tool_name] = {'status': 'ok', 'wall_s': meta['wall_s'], 'peak_rss_gb': meta.get('peak_rss_gb'), 'peak_vram_gb': meta.get('peak_vram_gb')}
            y_p.unlink(missing_ok=True)
        else:
            oa_res[tool_name] = {'status': meta.get('status', 'oom_or_killed'), 'wall_s': meta.get('wall_s'), 'peak_rss_gb': meta.get('peak_rss_gb'), 'error': meta.get('error', '')[:300]}
        log(f'  [OpenAlex 18.27M] {tool_name}: {oa_res[tool_name]["status"]}')
        lease.heartbeat()
    results['openalex_18m'] = oa_res

    out_p.write_text(json.dumps(results, indent=2) + '\n')
    return results


def main():
    S4_OUT.mkdir(parents=True, exist_ok=True)
    log(f'Starting Stage S4.1-S4.3 with locked FROZEN_RECIPE_V2_SHA256={FROZEN_RECIPE_V2_SHA256}')
    with GpuLease('rv2-s4-static', 'Stage S4.1-S4.3 Fair 1:1 Static & OOS Baselines', vram_gb=24.0, est_hours=3.0) as lease:
        by_space = {}
        for sp in ('monet4m', 'minilm4m', 'openalex4m'):
            by_space[sp] = run_s4_4m_space(sp, lease)
        corpus_scale = run_s4_3_corpus_scale(lease)

        write_json_provenance(
            S4_OUT / 'static_summary.json',
            {
                'stage': 's4_static_baselines',
                'spaces_4m': by_space,
                'corpus_scale_18m_20m': corpus_scale,
            },
            recipe_sha256=FROZEN_RECIPE_V2_SHA256,
        )
        log('Stage S4.1-S4.3 complete ->', S4_OUT / 'static_summary.json')


if __name__ == '__main__':
    main()
