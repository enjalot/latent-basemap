"""The wider score and B15: how much of a query's true neighbourhood its map neighbourhood holds.

Definitions (n rows on the map, a query is one of those rows, its own row is excluded everywhere):

  truth       the query's ``ntop = max(15, n // 1000)`` most similar rows by inner product of the
              unit vectors the map was built from (its true top 0.1%), most similar first.
  wide@k      the share of the query's k nearest map rows (Euclidean distance in 3D) that are in its
              truth set, for k in 15, 100, 400, 2,000, 10,000.
  B15         the share of the query's 15 nearest map rows that are among its 15 most similar rows.
  R0.1%       the share of the query's ``ntop`` nearest map rows that are in its truth set.

Reported numbers are means over queries, times 100. The 104M build used 4,096 query rows.
"""
from __future__ import annotations

import numpy as np

from . import KS


def _writable_f32(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, np.float32)
    return out if out.flags.writeable else out.copy()


def compute_truth(X_reader, n_total: int, q_pos: np.ndarray, q_vecs: np.ndarray, device: str = 'cuda',
                  ntop: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Exact truth sets: each query's ``ntop`` most similar rows over all ``n_total`` rows, own row excluded.

    X_reader(a, b) -> ``(b - a, d)`` float array of rows a..b (unit vectors). q_pos: ``(nq,)`` row
    number of each query. q_vecs: ``(nq, d)`` float32 query vectors. ntop defaults to
    ``max(15, n_total // 1000)``.
    Returns ``(top_ids int32 (nq, ntop)`` most similar first, ``top_thr float32 (nq,)`` the similarity
    of the last one). One pass over the rows in 524,288-row chunks; float32, TF32 off on CUDA.

    Moved from experiments/local_surgery_20261123/surgery_core.py (``compute_truth_gpu``); the truth
    behind every local-surgery table (latent-labs research/campaigns/local-surgery-20261123/report.md).
    """
    import torch
    nq = len(q_pos)
    if ntop is None:
        ntop = max(15, n_total // 1000)
    if n_total <= ntop:
        raise ValueError(f'compute_truth requires n_total > ntop (self excluded), got n_total={n_total}, ntop={ntop}')
    if device != 'cpu':
        torch.backends.cuda.matmul.allow_tf32 = False
    Qt = torch.from_numpy(_writable_f32(q_vecs)).to(device)
    qp = torch.from_numpy(np.asarray(q_pos, np.int64)).to(device)
    tv = torch.full((nq, ntop), -9.0, device=device, dtype=torch.float32)
    ti = torch.zeros((nq, ntop), device=device, dtype=torch.int32)
    CH = 1 << 19  # 524,288 rows per chunk
    for a in range(0, n_total, CH):
        b = min(n_total, a + CH)
        x = torch.from_numpy(_writable_f32(X_reader(a, b))).to(device)
        ids = torch.arange(a, b, device=device, dtype=torch.int32)
        for q0 in range(0, nq, 256):
            q1 = min(nq, q0 + 256)
            s = Qt[q0:q1] @ x.T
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
    top_ids = ti.cpu().numpy()
    top_thr = tv[:, -1].cpu().numpy()
    del Qt, qp, tv, ti
    if device != 'cpu':
        torch.cuda.empty_cache()
    return top_ids, top_thr


def score_map(coords3d: np.ndarray, q_pos: np.ndarray, true_top: np.ndarray, device: str = 'cuda',
              q_coords: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Exact map-neighbour scoring of every query against its truth set (own row excluded).

    coords3d: ``(n, dim)`` float map positions of all rows (dim 2 or 3; the name is historical). q_pos: ``(nq,)`` int row number of each
    query. true_top: ``(nq, ntop)`` int32 truth sets from ``compute_truth`` (most similar first).
    q_coords: optional ``(nq, dim)`` positions to score the queries from instead of their own row's
    position (a query placed through a client lookup path, for example); the query's own row is
    still excluded.
    Returns per-query arrays:
      ``wide``  float32 ``(nq, 5)``  wide@k for k in KS = (15, 100, 400, 2000, 10000)
      ``b15``   float32 ``(nq,)``    B15
      ``r01``   float32 ``(nq,)``    R0.1%
      ``top15`` int32 ``(nq, 15)``   the 15 nearest map rows
      ``far_dist`` float32 ``(nq,)`` distance from the query to the median map position of its 15
                                     most similar rows
    Needs ``n > max(ntop, 10000)``. Distances are float32, accumulated per axis, rows in chunks of
    1,048,576, queries in blocks of 256; ties are broken by ``torch.topk``.

    Moved from experiments/local_surgery_20261123/surgery_core.py (``score_map_gpu``). The same
    definitions were first coded in experiments/ruler_20261109/n1.py ``score`` for the 104M map
    (latent-labs research/campaigns/basemap-ruler-20261109/n1-monet-104m-learning.md); that function
    additionally computes the 1% share and stays in the experiment.
    """
    import torch
    n = len(coords3d)
    nq = len(q_pos)
    K = max(true_top.shape[1], max(KS))
    if n <= K:
        raise ValueError(f'score_map requires n > max(ntop, {max(KS)}) (self excluded), got n={n}, K={K}')
    R = torch.from_numpy(_writable_f32(coords3d)).to(device)
    qp_t = torch.from_numpy(np.asarray(q_pos, np.int64)).to(device)
    Q = R[qp_t].clone() if q_coords is None else torch.from_numpy(_writable_f32(q_coords)).to(device)
    wide = np.zeros((nq, len(KS)), dtype=np.float32)
    b15 = np.zeros(nq, dtype=np.float32)
    r01 = np.zeros(nq, dtype=np.float32)
    top15 = np.zeros((nq, 15), dtype=np.int32)
    ntop = true_top.shape[1]
    CH = 1 << 20
    for q0 in range(0, nq, 256):
        q1 = min(nq, q0 + 256)
        qb = Q[q0:q1]
        bd = torch.full((len(qb), K), float('inf'), device=device, dtype=torch.float32)
        bi = torch.zeros((len(qb), K), device=device, dtype=torch.int32)
        me = qp_t[q0:q1]
        for a in range(0, n, CH):
            r = R[a:a + CH]
            d = (qb[:, 0, None] - r[None, :, 0]) ** 2
            for ax in range(1, R.shape[1]):          # 2 or 3 map axes, summed in axis order
                d += (qb[:, ax, None] - r[None, :, ax]) ** 2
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
        for j in range(len(qb)):
            hit = torch.isin(bi[j], tb[j])
            c = torch.cumsum(hit.float(), dim=0)
            wide[q0 + j] = [float(c[k - 1]) / k for k in KS]
            r01[q0 + j] = float(c[ntop - 1]) / ntop
            b15[q0 + j] = float(torch.isin(bi[j, :15], tb[j, :15]).float().mean())
        top15[q0:q1] = bi[:, :15].cpu().numpy()
    del R, Q, qp_t
    if device != 'cpu':
        torch.cuda.empty_cache()

    # Compute distance of each query from the median map position of its 15 true high-D neighbors
    q_xyz = coords3d[q_pos] if q_coords is None else np.asarray(q_coords)
    t15_coords = coords3d[true_top[:, :15]]  # (nq, 15, dim)
    med_nb = np.median(t15_coords, axis=1)
    far_dist = np.linalg.norm(q_xyz - med_nb, axis=1).astype(np.float32)

    return {'wide': wide, 'b15': b15, 'r01': r01, 'top15': top15, 'far_dist': far_dist}


def summarize(sc: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    """Means over queries (optionally a boolean subset), times 100, rounded to 2 decimals:
    ``wide15`` .. ``wide10000``, ``B15``, ``R01`` and ``n_queries``. Same rounding as the campaign tables
    (experiments/local_surgery_20261123/surgery_core.py ``summarize_scores_by_group``)."""
    m = np.ones(len(sc['b15']), bool) if mask is None else np.asarray(mask, bool)
    return {
        'n_queries': int(m.sum()),
        **{f'wide{k}': round(100.0 * float(sc['wide'][m, i].mean()), 2) for i, k in enumerate(KS)},
        'B15': round(100.0 * float(sc['b15'][m].mean()), 2),
        'R01': round(100.0 * float(sc['r01'][m].mean()), 2),
    }
