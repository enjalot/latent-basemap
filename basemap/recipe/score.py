"""The wider score, exact B@k (Q_NX), frozen-T0 denominator, and inductive OOS scoring.

Definitions (n reference rows on the map; own row excluded when a query is in-map):

  truth       the query's ``ntop`` most similar reference rows by inner product of the unit
              vectors, most similar first. Default ``ntop = max(15, n // 1000)``.
  wide@k      the share of the query's k nearest map rows (Euclidean distance in dim 2 or 3)
              that are in its top-0.1% truth set (``ntop_wide = max(15, n // 1000)``), for
              k in (15, 100, 400, 2000, 10000).
  B@k         scale-free exact neighbourhood preservation Q_NX(k): the share of the query's k
              nearest map rows that are in its exact top-k source neighbours (K_truth = k),
              for every k in KS <= true_top.shape[1]. B@15 is identical to B15.
  R0.1%       the share of the query's ``ntop_wide`` nearest map rows in its top-0.1% truth set.
  wide_t0@k   optional frozen-T0 denominator wide@k using ``ntop_t0 = max(15, truth_n // 1000)``
              so base-map queries scored after ``update`` have zero artificial window drift.

Reported numbers are means over queries, times 100.
"""
from __future__ import annotations

import numpy as np

from . import KS


def _writable_f32(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, np.float32)
    return out if out.flags.writeable else out.copy()


def compute_truth(
    X_reader,
    n_total: int,
    q_pos: np.ndarray | None,
    q_vecs: np.ndarray,
    device: str = 'cuda',
    ntop: int | None = None,
    exclude_self: bool = True,
    progress_cb=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact truth sets: each query's ``ntop`` most similar rows over ``0..n_total-1``.

    X_reader(a, b) -> ``(b - a, d)`` float array of rows a..b (unit vectors).
    q_pos: ``(nq,)`` int row number of each query, or ``None`` for inductive out-of-sample
    queries (which automatically disables self-exclusion).
    q_vecs: ``(nq, d)`` float32 query vectors.
    ntop defaults to ``max(15, n_total // 1000)``.
    Returns ``(top_ids int32 (nq, ntop)`` most similar first, ``top_thr float32 (nq,)``).
    One pass over the rows in 524,288-row chunks; float32, TF32 off on CUDA.
    """
    import torch
    nq = len(q_vecs)
    if ntop is None:
        ntop = max(15, n_total // 1000)
    do_excl = exclude_self and (q_pos is not None)
    if do_excl:
        if n_total <= ntop:
            raise ValueError(f'compute_truth requires n_total > ntop (self excluded), got n_total={n_total}, ntop={ntop}')
    else:
        if n_total < ntop:
            raise ValueError(f'compute_truth requires n_total >= ntop (inductive), got n_total={n_total}, ntop={ntop}')
    if device != 'cpu':
        torch.backends.cuda.matmul.allow_tf32 = False
    Qt = torch.from_numpy(_writable_f32(q_vecs)).to(device)
    qp = torch.from_numpy(np.asarray(q_pos, np.int64)).to(device) if do_excl else None
    tv = torch.full((nq, ntop), -9.0, device=device, dtype=torch.float32)
    ti = torch.zeros((nq, ntop), device=device, dtype=torch.int32)
    CH = (1 << 20) if device != 'cpu' else (1 << 19)
    for a in range(0, n_total, CH):
        b = min(n_total, a + CH)
        x = torch.from_numpy(_writable_f32(X_reader(a, b))).to(device)
        ids = torch.arange(a, b, device=device, dtype=torch.int32)
        for q0 in range(0, nq, 256):
            q1 = min(nq, q0 + 256)
            s = Qt[q0:q1] @ x.T
            if qp is not None:
                me = qp[q0:q1] - a
                ok = (me >= 0) & (me < (b - a))
                if ok.any():
                    s[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
            v, i = torch.topk(torch.cat([tv[q0:q1], s], dim=1), ntop, dim=1)
            del s
            old = torch.gather(ti[q0:q1], 1, i.clamp(max=ntop - 1))
            new = ids[(i - ntop).clamp(min=0)]
            ti[q0:q1] = torch.where(i < ntop, old, new)
            tv[q0:q1] = v
            del v, i, old, new
        del x
        if progress_cb is not None:
            progress_cb(b, n_total)
    top_ids = ti.cpu().numpy()
    top_thr = tv[:, -1].cpu().numpy()
    del Qt, tv, ti
    if qp is not None:
        del qp
    if device != 'cpu':
        torch.cuda.empty_cache()
    return top_ids, top_thr


def score_map(
    coords3d: np.ndarray,
    q_pos: np.ndarray | None,
    true_top: np.ndarray,
    device: str = 'cuda',
    q_coords: np.ndarray | None = None,
    truth_n: int | None = None,
) -> dict[str, np.ndarray]:
    """Exact map-neighbour scoring of every query against its truth set.

    coords3d: ``(n, dim)`` float map positions of all reference rows (dim 2 or 3).
    q_pos: ``(nq,)`` int row number of each query (self excluded), or ``None`` for inductive
    out-of-sample queries (requires ``q_coords``; no self-exclusion).
    true_top: ``(nq, ntop_stored)`` int32 truth sets from ``compute_truth`` (most similar first).
    q_coords: optional ``(nq, dim)`` positions to score the queries from instead of their own
    row's position.
    truth_n: optional frozen base population size ``N0``; when provided, also computes
    ``wide_t0`` and ``r01_t0`` against ``ntop_t0 = max(15, truth_n // 1000)``.

    Returns per-query arrays:
      ``wide``     float32 ``(nq, 5)``   wide@k for k in KS against ``ntop_wide``
      ``b_at_k``   float32 ``(nq, 5)``   scale-free exact Q_NX(k) for k in KS (nan if k > ntop_stored)
      ``b15``      float32 ``(nq,)``     B@15 (exact match to ``b_at_k[:, 0]``)
      ``r01``      float32 ``(nq,)``     R0.1% against ``ntop_wide``
      ``top15``    int32   ``(nq, 15)``  the 15 nearest map rows
      ``far_dist`` float32 ``(nq,)``     distance from query to median map position of true top-15
    Plus ``wide_t0`` ``(nq, 5)`` and ``r01_t0`` ``(nq,)`` when ``truth_n`` is given.
    """
    import torch
    n = len(coords3d)
    if q_pos is None and q_coords is None:
        raise ValueError('score_map requires q_pos or q_coords (both were None)')
    do_excl = q_pos is not None
    nq = len(q_pos) if q_pos is not None else len(q_coords)
    ntop_stored = int(true_top.shape[1])
    ntop_wide = min(ntop_stored, max(15, n // 1000))
    ntop_t0 = min(ntop_stored, max(15, int(truth_n) // 1000)) if truth_n is not None else None
    K = max(ntop_wide, ntop_t0 or 0, max(KS))
    if do_excl:
        if n <= K:
            raise ValueError(f'score_map requires n > max(ntop, {max(KS)}) (self excluded), got n={n}, K={K}')
    else:
        if n < K:
            raise ValueError(f'score_map requires n >= max(ntop, {max(KS)}) (inductive), got n={n}, K={K}')

    R = torch.from_numpy(_writable_f32(coords3d)).to(device)
    qp_t = torch.from_numpy(np.asarray(q_pos, np.int64)).to(device) if do_excl else None
    Q = R[qp_t].clone() if q_coords is None else torch.from_numpy(_writable_f32(q_coords)).to(device)

    wide = np.zeros((nq, len(KS)), dtype=np.float32)
    b_at_k = np.full((nq, len(KS)), np.nan, dtype=np.float32)
    b15 = np.zeros(nq, dtype=np.float32)
    r01 = np.zeros(nq, dtype=np.float32)
    wide_t0 = np.zeros((nq, len(KS)), dtype=np.float32) if ntop_t0 is not None else None
    r01_t0 = np.zeros(nq, dtype=np.float32) if ntop_t0 is not None else None
    top15 = np.zeros((nq, 15), dtype=np.int32)

    valid_bk = [(i, k) for i, k in enumerate(KS) if k <= ntop_stored]
    CH = 1 << 20
    for q0 in range(0, nq, 256):
        q1 = min(nq, q0 + 256)
        qb = Q[q0:q1]
        bd = torch.full((len(qb), K), float('inf'), device=device, dtype=torch.float32)
        bi = torch.zeros((len(qb), K), device=device, dtype=torch.int32)
        me = qp_t[q0:q1] if qp_t is not None else None
        for a in range(0, n, CH):
            r = R[a:a + CH]
            d = (qb[:, 0, None] - r[None, :, 0]) ** 2
            for ax in range(1, R.shape[1]):          # 2 or 3 map axes, summed in axis order
                d += (qb[:, ax, None] - r[None, :, ax]) ** 2
            if me is not None:
                j = me - a
                ok = (j >= 0) & (j < len(r))
                if ok.any():
                    d[torch.nonzero(ok)[:, 0], j[ok]] = float('inf')
            v, i = torch.topk(torch.cat([bd, d], dim=1), K, dim=1, largest=False)
            del d
            old = torch.gather(bi, 1, i.clamp(max=K - 1))
            new = (i - K).clamp(min=0).to(torch.int32) + a
            bi = torch.where(i < K, old, new)
            bd = v
            del v, i, old, new
        tb = torch.from_numpy(np.asarray(true_top[q0:q1], np.int32)).to(device)
        tb_wide = tb[:, :ntop_wide]
        tb_t0 = tb[:, :ntop_t0] if ntop_t0 is not None else None
        for j in range(len(qb)):
            hit = torch.isin(bi[j], tb_wide[j])
            c = torch.cumsum(hit.float(), dim=0)
            wide[q0 + j] = [float(c[k - 1]) / k for k in KS]
            r01[q0 + j] = float(c[ntop_wide - 1]) / ntop_wide
            for ki, k in valid_bk:
                b_at_k[q0 + j, ki] = float(torch.isin(bi[j, :k], tb[j, :k]).float().mean())
            b15[q0 + j] = b_at_k[q0 + j, 0]
            if tb_t0 is not None:
                hit0 = torch.isin(bi[j], tb_t0[j])
                c0 = torch.cumsum(hit0.float(), dim=0)
                wide_t0[q0 + j] = [float(c0[k - 1]) / k for k in KS]
                r01_t0[q0 + j] = float(c0[ntop_t0 - 1]) / ntop_t0
        top15[q0:q1] = bi[:, :15].cpu().numpy()
    del R, Q
    if qp_t is not None:
        del qp_t
    if device != 'cpu':
        torch.cuda.empty_cache()

    # Distance of each query from the median map position of its 15 true high-D neighbors
    q_xyz = coords3d[q_pos] if q_coords is None else np.asarray(q_coords)
    t15_coords = coords3d[true_top[:, :15]]  # (nq, 15, dim)
    med_nb = np.median(t15_coords, axis=1)
    far_dist = np.linalg.norm(q_xyz - med_nb, axis=1).astype(np.float32)

    out: dict[str, np.ndarray] = {
        'wide': wide,
        'b_at_k': b_at_k,
        'b15': b15,
        'r01': r01,
        'top15': top15,
        'far_dist': far_dist,
    }
    if wide_t0 is not None and r01_t0 is not None:
        out['wide_t0'] = wide_t0
        out['r01_t0'] = r01_t0
    return out


def summarize(sc: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    """Means over queries (optionally a boolean subset), times 100, rounded to 2 decimals:
    ``wide15`` .. ``wide10000``, ``B15``, ``R01``, plus ``B100`` .. ``B10000`` (when finite),
    ``wide_t0_15`` .. ``wide_t0_10000`` and ``R01_t0`` (when present), and ``n_queries``.
    """
    m = np.ones(len(sc['b15']), bool) if mask is None else np.asarray(mask, bool)
    res: dict[str, float] = {
        'n_queries': int(m.sum()),
        **{f'wide{k}': round(100.0 * float(sc['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
        'B15': round(100.0 * float(sc['b15'][m].mean()), 2),
        'R01': round(100.0 * float(sc['r01'][m].mean()), 2),
    }
    if 'b_at_k' in sc:
        bk = sc['b_at_k'][m]
        for i, k in enumerate(KS):
            if k == 15:
                continue
            col = bk[:, i]
            if np.isfinite(col).all():
                res[f'B{k}'] = round(100.0 * float(col.mean()), 2)
    if 'wide_t0' in sc:
        for i, k in enumerate(KS):
            res[f'wide_t0_{k}'] = round(100.0 * float(sc['wide_t0'][m, i].mean()), 2)
    if 'r01_t0' in sc:
        res['R01_t0'] = round(100.0 * float(sc['r01_t0'][m].mean()), 2)
    return res
