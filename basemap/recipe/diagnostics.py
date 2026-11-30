"""Distortion, global order, spatial clumping, and paired bootstrap diagnostics (Recipe v2).

Implements the Stage S1 diagnostic panel:
  - Monte-Carlo Trustworthiness T(k), Continuity C(k), Q_NX(k), and Rescaled Co-Ranking R_NX(k)
    for k in (15, 100, 400, 2000) against a deterministic 100,000-row reference subsample.
  - False-Neighbor Source-Distance Excess (excess15_mean, excess15_p95, dist_ratio15).
  - Global Shepard Correlation (spearman_global) over 2,048 stratified points (~2.09M pairs).
  - Spatial Clumping Panel: depth-8 & depth-13 quadtree (2D) / octree (3D) over64_share and
    cell_entropy_bits, Gap Index (Ros et al., 2026), and within-cell radial ratio.
  - Paired Bootstrap Uncertainty (paired_bootstrap_ci, 1,000 resamples, 95% / 99% CIs).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.stats import spearmanr


def _writable_f32(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, np.float32)
    return out if out.flags.writeable else out.copy()


def _unit_f32(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def coranking_metrics(
    X_ref: np.ndarray,
    Y_ref: np.ndarray,
    q_vecs: np.ndarray,
    q_coords: np.ndarray,
    q_ref_idx: np.ndarray | None = None,
    ks: tuple[int, ...] = (15, 100, 400, 2000),
    device: str = 'cuda',
    block_q: int = 128,
) -> dict[str, Any]:
    """Monte-Carlo Trustworthiness T(k), Continuity C(k), Q_NX(k), and R_NX(k).

    Evaluates ``q_vecs`` / ``q_coords`` against ``X_ref`` / ``Y_ref`` (e.g. a deterministic
    100,000-row reference subsample). When ``q_ref_idx`` is provided (int array of length ``nq``
    with indices in ``0..len(X_ref)-1`` or ``-1`` if not in ``X_ref``), that self-reference entry
    is excluded from both source and map rankings.

    Exact Venna & Kaski (2001) and Lee & Verleysen (2015) definitions:
      M = number of non-self reference points (len(X_ref) - 1 if self in ref else len(X_ref))
      T(k) = 1 - (2 / (k * (2*M - 3*k + 1))) * sum_{j in U_k} (r_src(j) - k)
      C(k) = 1 - (2 / (k * (2*M - 3*k + 1))) * sum_{j in V_k} (r_map(j) - k)
      Q_NX(k) = |N_k^src intersect N_k^map| / k
      R_NX(k) = (M * Q_NX(k) - k) / (M - k)

    Returns summary means (in [0, 1]) plus per-query arrays in ``per_query``.
    """
    import torch

    n_ref = len(X_ref)
    nq = len(q_vecs)
    ks_eff = tuple(int(k) for k in ks if int(k) < n_ref // 2)
    if not ks_eff:
        raise ValueError(f'coranking_metrics requires n_ref > 2 * min(ks), got n_ref={n_ref}, ks={ks}')
    max_k = max(ks_eff)

    if device != 'cpu':
        torch.backends.cuda.matmul.allow_tf32 = False

    Xr = torch.from_numpy(_writable_f32(_unit_f32(X_ref))).to(device)
    Yr = torch.from_numpy(_writable_f32(Y_ref)).to(device)
    Qv = torch.from_numpy(_writable_f32(_unit_f32(q_vecs))).to(device)
    Qc = torch.from_numpy(_writable_f32(q_coords)).to(device)
    yr_sq = (Yr * Yr).sum(dim=1)  # (n_ref,)

    T_arr = np.zeros((nq, len(ks_eff)), dtype=np.float64)
    C_arr = np.zeros((nq, len(ks_eff)), dtype=np.float64)
    Q_arr = np.zeros((nq, len(ks_eff)), dtype=np.float64)
    R_arr = np.zeros((nq, len(ks_eff)), dtype=np.float64)

    q_ref = None if q_ref_idx is None else np.asarray(q_ref_idx, dtype=np.int64)

    for q0 in range(0, nq, block_q):
        q1 = min(nq, q0 + block_q)
        B = q1 - q0
        # Source similarity (higher = closer)
        sim = Qv[q0:q1] @ Xr.T  # (B, n_ref)
        # Map Euclidean distance (scale-invariant, avoids ||q||^2 + ||y||^2 - 2 q.y FP32 cancellation)
        qc_b = Qc[q0:q1]
        d2 = torch.cdist(qc_b, Yr, compute_mode='donot_use_mm_for_euclid_dist')

        excl_row = np.zeros(B, dtype=bool)
        if q_ref is not None:
            for j in range(B):
                idx = int(q_ref[q0 + j])
                if 0 <= idx < n_ref:
                    sim[j, idx] = -1e9
                    d2[j, idx] = float('inf')
                    excl_row[j] = True

        # Exact ranks in 1..n_ref (self gets rank n_ref when excluded, never in top-k)
        # Source: descending similarity
        src_order = torch.argsort(sim, dim=1, descending=True)
        src_rank = torch.empty_like(src_order)
        arange_r = torch.arange(1, n_ref + 1, device=device, dtype=src_order.dtype).unsqueeze(0).expand(B, -1)
        src_rank.scatter_(1, src_order, arange_r)

        # Map: ascending squared distance
        map_order = torch.argsort(d2, dim=1, descending=False)
        map_rank = torch.empty_like(map_order)
        map_rank.scatter_(1, map_order, arange_r)

        # For each query in block, gather source ranks of top-max_k map neighbors,
        # and map ranks of top-max_k source neighbors.
        map_top_ids = map_order[:, :max_k]           # (B, max_k)
        src_top_ids = src_order[:, :max_k]           # (B, max_k)
        r_src_of_map_top = torch.gather(src_rank, 1, map_top_ids).cpu().numpy()  # (B, max_k)
        r_map_of_src_top = torch.gather(map_rank, 1, src_top_ids).cpu().numpy()  # (B, max_k)

        del sim, d2, src_order, src_rank, map_order, map_rank, map_top_ids, src_top_ids

        for ki, k in enumerate(ks_eff):
            # False map neighbors: in map top-k, but source rank > k
            rs = r_src_of_map_top[:, :k]
            exc_u = np.maximum(rs - k, 0).sum(axis=1).astype(np.float64)
            # Missing source neighbors: in source top-k, but map rank > k
            rm = r_map_of_src_top[:, :k]
            exc_v = np.maximum(rm - k, 0).sum(axis=1).astype(np.float64)
            # Overlap Q_NX(k): in map top-k AND source rank <= k
            qnx = (rs <= k).mean(axis=1).astype(np.float64)

            M = np.where(excl_row, n_ref - 1, n_ref).astype(np.float64)
            norm = 0.5 * k * (2.0 * M - 3.0 * k + 1.0)
            T_arr[q0:q1, ki] = 1.0 - exc_u / norm
            C_arr[q0:q1, ki] = 1.0 - exc_v / norm
            Q_arr[q0:q1, ki] = qnx
            R_arr[q0:q1, ki] = (M * qnx - k) / (M - k)

    del Xr, Yr, Qv, Qc, yr_sq
    if device != 'cpu':
        torch.cuda.empty_cache()

    summary: dict[str, Any] = {'n_ref': int(n_ref), 'n_queries': int(nq), 'ks': list(ks_eff)}
    for ki, k in enumerate(ks_eff):
        summary[f'T{k}'] = round(float(T_arr[:, ki].mean()), 4)
        summary[f'C{k}'] = round(float(C_arr[:, ki].mean()), 4)
        summary[f'Qnx{k}'] = round(float(Q_arr[:, ki].mean()), 4)
        summary[f'Rnx{k}'] = round(float(R_arr[:, ki].mean()), 4)
    summary['per_query'] = {
        'ks': np.asarray(ks_eff, dtype=np.int32),
        'T': T_arr.astype(np.float32),
        'C': C_arr.astype(np.float32),
        'Qnx': Q_arr.astype(np.float32),
        'Rnx': R_arr.astype(np.float32),
    }
    return summary


def false_neighbor_excess(
    q_vecs: np.ndarray,
    map_top_k: np.ndarray,
    true_top_k: np.ndarray,
    X_gather: Callable[[np.ndarray], np.ndarray],
    k: int = 15,
) -> dict[str, Any]:
    """False-neighbor source chord-distance excess above each query's exact k-th source neighbor.

    Reference: research/markdowns/0269-distance-aware-neighbor-quality.md.
    For each query i:
      d_k(i) = chord distance to true_top_k[i, k - 1]
      excess(i, j) = max(0, d_src(q_i, map_top_k[i, j]) - d_k(i))
    Returns summary scalars (``excess15_mean``, ``excess15_p95``, ``excess15_edge_p95``,
    ``dist_ratio15``) and per-query arrays.
    """
    Q = _unit_f32(q_vecs).astype(np.float64)
    nq = len(Q)
    m_ids = np.asarray(map_top_k[:, :k], dtype=np.int64)
    t_ids = np.asarray(true_top_k[:, :k], dtype=np.int64)

    # Deduplicate gathered row indices for fast I/O on large memmaps
    all_ids = np.unique(np.concatenate([m_ids.ravel(), t_ids.ravel()]))
    V_all = _unit_f32(X_gather(all_ids)).astype(np.float64)

    m_pos = np.searchsorted(all_ids, m_ids)
    t_pos = np.searchsorted(all_ids, t_ids)

    # Dot products -> chord distance sqrt(max(2 - 2*cos, 0))
    m_cos = np.einsum('nd,nkd->nk', Q, V_all[m_pos])
    t_cos = np.einsum('nd,nkd->nk', Q, V_all[t_pos])
    m_dist = np.sqrt(np.maximum(2.0 - 2.0 * m_cos, 0.0))
    t_dist = np.sqrt(np.maximum(2.0 - 2.0 * t_cos, 0.0))

    d_k = t_dist[:, k - 1:k]  # (nq, 1)
    excess = np.maximum(m_dist - d_k, 0.0)  # (nq, k)
    per_q_mean = excess.mean(axis=1)
    per_q_ratio = m_dist.sum(axis=1) / np.maximum(t_dist.sum(axis=1), 1e-12)
    pooled_ratio = float(m_dist.sum() / max(float(t_dist.sum()), 1e-12))

    return {
        f'excess{k}_mean': round(float(per_q_mean.mean()), 5),
        f'excess{k}_p95': round(float(np.percentile(per_q_mean, 95)), 5),
        f'excess{k}_edge_p95': round(float(np.percentile(excess, 95)), 5),
        f'dist_ratio{k}': round(pooled_ratio, 4),
        'per_query': {
            f'excess{k}_mean': per_q_mean.astype(np.float32),
            f'dist_ratio{k}': per_q_ratio.astype(np.float32),
        },
    }


def global_shepard_spearman(
    X_sample: np.ndarray,
    Y_sample: np.ndarray,
) -> dict[str, float]:
    """Global Shepard correlation: Spearman rho between pairwise source chord distances
    and pairwise map Euclidean distances over ``X_sample`` / ``Y_sample`` (typically 2,048
    stratified points -> 2,096,128 pairs)."""
    X = _unit_f32(X_sample).astype(np.float64)
    Y = np.asarray(Y_sample, dtype=np.float64)
    n = len(X)
    assert len(Y) == n and n >= 4
    iu = np.triu_indices(n, k=1)

    cos = X @ X.T
    d_src = np.sqrt(np.maximum(2.0 - 2.0 * cos[iu], 0.0))

    diff_y = Y[:, None, :] - Y[None, :, :]
    d_map = np.sqrt(np.sum(diff_y * diff_y, axis=2))[iu]

    rho = float(spearmanr(d_src, d_map).statistic)
    # Pearson as companion
    ds = d_src - d_src.mean()
    dm = d_map - d_map.mean()
    pear = float(np.dot(ds, dm) / max(float(np.linalg.norm(ds) * np.linalg.norm(dm)), 1e-12))
    return {
        'n_points': int(n),
        'n_pairs': int(len(d_src)),
        'spearman_global': round(rho, 4),
        'pearson_global': round(pear, 4),
    }


def _heron_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    s = 0.5 * (a + b + c)
    return np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0.0))


def _cayley_menger_volume(d2: np.ndarray) -> np.ndarray:
    """Exact 3-simplex (tetrahedron) volume from pairwise squared edge lengths ``d2`` of shape ``(m, 4, 4)``."""
    m = len(d2)
    M = np.ones((m, 5, 5), dtype=np.float64)
    M[:, 0, 0] = 0.0
    M[:, 1:, 1:] = d2
    det = np.linalg.det(M)
    # 288 * V^2 = det(M)
    return np.sqrt(np.maximum(det / 288.0, 0.0))


def gap_index(
    X_sample: np.ndarray,
    Y_sample: np.ndarray,
    seed: int = 0,
) -> dict[str, float]:
    """Gap Index (Ros, Arleo & Paulovich, 2026; research/markdowns/0208-gap-index.md).

    In 2D: Delaunay triangulation of ``Y_sample``; compares normalized 2D triangle area
    ``A'(t_i)`` against normalized high-D triangle area ``A'(t_hat_i)`` from pairwise chord
    distances via Heron's formula:
      D_i = (A'(t_i) - A'(t_hat_i)) / max(A'(t_i), A'(t_hat_i))
      GI  = sum_i w_i |D_i| / sum_i w_i,   w_i = max(A'(t_i), A'(t_hat_i)).
    In 3D: exact Delaunay tetrahedralization comparing normalized 3D tetrahedron volume
    against normalized high-D 3-simplex volume via the Cayley-Menger determinant.
    """
    X = _unit_f32(X_sample).astype(np.float64)
    Y = np.asarray(Y_sample, dtype=np.float64)
    dim = Y.shape[1]
    assert dim in (2, 3), f'gap_index supports dim 2 or 3, got {dim}'

    # Tiny deterministic jitter only if duplicate positions exist
    _, uniq_idx = np.unique(Y, axis=0, return_index=True)
    if len(uniq_idx) < len(Y):
        rng = np.random.default_rng(seed)
        scale = float(np.std(Y)) * 1e-8 + 1e-12
        Y = Y + rng.standard_normal(Y.shape) * scale

    tri = Delaunay(Y)
    simp = tri.simplices  # (T, dim + 1)

    if dim == 2:
        p0, p1, p2 = Y[simp[:, 0]], Y[simp[:, 1]], Y[simp[:, 2]]
        a_map = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
        x0, x1, x2 = X[simp[:, 0]], X[simp[:, 1]], X[simp[:, 2]]
        d01 = np.sqrt(np.maximum(2.0 - 2.0 * np.sum(x0 * x1, axis=1), 0.0))
        d12 = np.sqrt(np.maximum(2.0 - 2.0 * np.sum(x1 * x2, axis=1), 0.0))
        d20 = np.sqrt(np.maximum(2.0 - 2.0 * np.sum(x2 * x0, axis=1), 0.0))
        a_hi = _heron_area(d01, d12, d20)
    else:
        p0, p1, p2, p3 = Y[simp[:, 0]], Y[simp[:, 1]], Y[simp[:, 2]], Y[simp[:, 3]]
        a_map = np.abs(np.einsum('ij,ij->i', p1 - p0, np.cross(p2 - p0, p3 - p0))) / 6.0
        xs = np.stack([X[simp[:, 0]], X[simp[:, 1]], X[simp[:, 2]], X[simp[:, 3]]], axis=1)  # (T, 4, d)
        # Pairwise squared chord distances: 2 - 2 cos
        cos_m = np.einsum('tid,tjd->tij', xs, xs)
        d2 = np.maximum(2.0 - 2.0 * cos_m, 0.0)
        d2[:, np.arange(4), np.arange(4)] = 0.0
        a_hi = _cayley_menger_volume(d2)

    s_map = float(a_map.sum())
    s_hi = float(a_hi.sum())
    if s_map <= 0 or s_hi <= 0:
        return {'gap_index': float('nan'), 'gap_stretch': float('nan'), 'gap_compress': float('nan'), 'n_simplices': int(len(simp))}
    ap_map = a_map / s_map
    ap_hi = a_hi / s_hi
    w = np.maximum(ap_map, ap_hi)
    valid = w > 0
    ap_map, ap_hi, w = ap_map[valid], ap_hi[valid], w[valid]
    deform = (ap_map - ap_hi) / w
    gi = float(np.sum(w * np.abs(deform)) / np.sum(w))
    gi_stretch = float(np.sum(ap_map * np.maximum(deform, 0.0)))
    gi_compress = float(np.sum(ap_hi * np.maximum(-deform, 0.0)))
    return {
        'gap_index': round(gi, 4),
        'gap_stretch': round(gi_stretch, 4),
        'gap_compress': round(gi_compress, 4),
        'n_simplices': int(len(simp)),
    }


def spatial_clumping_panel(
    coords: np.ndarray,
    W_fine: np.ndarray | None = None,
    c0: np.ndarray | None = None,
    X_gap: np.ndarray | None = None,
    Y_gap: np.ndarray | None = None,
    depths: tuple[int, ...] = (8, 13),
    seed: int = 0,
) -> dict[str, Any]:
    """Spatial clumping panel: quadtree (2D) / octree (3D) occupancy, entropy, Gap Index,
    and within-cell radial ratio ``median(||y_row - y_c0|| / gap_c0)``."""
    Y = np.asarray(coords, dtype=np.float64)
    n, dim = Y.shape
    lo = Y.min(axis=0)
    hi = Y.max(axis=0)
    span = np.maximum(hi - lo, 1e-12)
    # Use a single cube/square bounding box so cells are isotropic
    side = float(span.max()) * (1.0 + 1e-9)

    out: dict[str, Any] = {'n_rows': int(n), 'dim': int(dim)}
    normed = (Y - lo[None, :]) / side  # in [0, 1)

    for d in depths:
        nbins = 1 << int(d)
        grid = np.clip((normed * nbins).astype(np.int64), 0, nbins - 1)
        if dim == 2:
            keys = (grid[:, 0] << int(d)) | grid[:, 1]
        else:
            keys = (grid[:, 0] << (2 * int(d))) | (grid[:, 1] << int(d)) | grid[:, 2]
        _, counts = np.unique(keys, return_counts=True)
        over64 = float(counts[counts > 64].sum() / max(n, 1))
        p = counts.astype(np.float64) / max(n, 1)
        entropy = float(-np.sum(p * np.log2(np.maximum(p, 1e-300))))
        max_bits = float(dim * int(d))
        out[f'depth{d}'] = {
            'over64_share': round(100.0 * over64, 2),
            'cell_entropy_bits': round(entropy, 3),
            'cell_entropy_ratio': round(entropy / max(max_bits, 1.0), 4),
            'occupied_cells': int(len(counts)),
            'max_cell': int(counts.max()),
            'p95_cell': round(float(np.percentile(counts, 95)), 1),
        }

    if W_fine is not None and c0 is not None:
        Wf = np.asarray(W_fine, dtype=np.float64)
        c0_i = np.asarray(c0, dtype=np.int64)
        tree = cKDTree(np.unique(Wf, axis=0))
        gap_all = tree.query(Wf, k=2)[0][:, 1]
        # Compute in chunks to keep RAM modest at 104M rows
        rng = np.random.default_rng(seed)
        if n > 2_000_000:
            sel = np.sort(rng.choice(n, 2_000_000, replace=False))
            dist = np.linalg.norm(Y[sel] - Wf[c0_i[sel]], axis=1)
            gap = gap_all[c0_i[sel]]
        else:
            dist = np.linalg.norm(Y - Wf[c0_i], axis=1)
            gap = gap_all[c0_i]
        ratio = dist / np.maximum(gap, 1e-12)
        out['radial_ratio_median'] = round(float(np.median(ratio)), 4)
        out['radial_ratio_p90'] = round(float(np.percentile(ratio, 90)), 4)
        out['radial_ratio_max'] = round(float(ratio.max()), 4)

    if X_gap is not None and Y_gap is not None:
        out['gap'] = gap_index(X_gap, Y_gap, seed=seed)

    return out


def paired_bootstrap_ci(
    sc_a: np.ndarray | dict[str, np.ndarray],
    sc_b: np.ndarray | dict[str, np.ndarray],
    n_boot: int = 1000,
    seed: int = 0,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Paired bootstrap CI for ``sc_a - sc_b`` over matched queries.

    Accepts either 1D arrays of shape ``(nq,)`` or score dicts (with keys like ``wide``, ``b_at_k``,
    ``b15``, ``r01``, ``wide_t0``, ``r01_t0``). Returns mean delta, 95% CI, 99% CI, and two-sided
    bootstrap p-value.
    """
    from . import KS

    rng = np.random.default_rng(seed)

    def _boot_1d(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
        diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * scale
        if not np.isfinite(diff).all():
            return {'mean_delta': float('nan'), 'ci95': [float('nan'), float('nan')], 'ci99': [float('nan'), float('nan')], 'p_two_sided': float('nan')}
        obs = float(diff.mean())
        boots = diff[idx].mean(axis=1)
        lo95, hi95 = np.percentile(boots, [2.5, 97.5])
        lo99, hi99 = np.percentile(boots, [0.5, 99.5])
        p_pos = float((boots <= 0.0).mean())
        p_neg = float((boots >= 0.0).mean())
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        return {
            'mean_delta': round(obs, 3),
            'ci95': [round(float(lo95), 3), round(float(hi95), 3)],
            'ci99': [round(float(lo99), 3), round(float(hi99), 3)],
            'p_two_sided': round(p_two, 4),
        }

    if isinstance(sc_a, np.ndarray) and isinstance(sc_b, np.ndarray):
        assert len(sc_a) == len(sc_b)
        idx = rng.integers(0, len(sc_a), size=(n_boot, len(sc_a)))
        return _boot_1d(sc_a, sc_b, idx)

    assert isinstance(sc_a, dict) and isinstance(sc_b, dict)
    nq = len(sc_a['b15'])
    assert len(sc_b['b15']) == nq
    idx = rng.integers(0, nq, size=(n_boot, nq))
    out: dict[str, Any] = {'n_queries': int(nq), 'n_boot': int(n_boot), 'seed': int(seed)}
    for i, k in enumerate(KS):
        out[f'wide{k}'] = _boot_1d(sc_a['wide'][:, i], sc_b['wide'][:, i], idx)
    out['B15'] = _boot_1d(sc_a['b15'], sc_b['b15'], idx)
    out['R01'] = _boot_1d(sc_a['r01'], sc_b['r01'], idx)
    if 'b_at_k' in sc_a and 'b_at_k' in sc_b:
        for i, k in enumerate(KS):
            if k == 15:
                continue
            if np.isfinite(sc_a['b_at_k'][:, i]).all() and np.isfinite(sc_b['b_at_k'][:, i]).all():
                out[f'B{k}'] = _boot_1d(sc_a['b_at_k'][:, i], sc_b['b_at_k'][:, i], idx)
    if 'wide_t0' in sc_a and 'wide_t0' in sc_b:
        for i, k in enumerate(KS):
            out[f'wide_t0_{k}'] = _boot_1d(sc_a['wide_t0'][:, i], sc_b['wide_t0'][:, i], idx)
    if 'r01_t0' in sc_a and 'r01_t0' in sc_b:
        out['R01_t0'] = _boot_1d(sc_a['r01_t0'], sc_b['r01_t0'], idx)
    return out
