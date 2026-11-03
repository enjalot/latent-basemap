"""Original M3 calibration-only co-ranking; stable-ID ties here only."""
import numpy as np


def ranks(distance, ids):
    n = len(ids)
    if distance.shape != (n, n) or len(np.unique(ids)) != n or not np.isfinite(distance).all():
        raise ValueError('Finite square distances and unique fixed IDs required')
    order = np.empty((n, n-1), np.int32)
    rank = np.zeros((n, n), np.int32)
    ties = np.zeros(n, np.int64)
    for q in range(n):
        pos = np.r_[np.arange(q), np.arange(q+1, n)]
        row = pos[np.lexsort((ids[pos], distance[q, pos]))]
        order[q] = row; rank[q, row] = np.arange(1, n)
        ties[q] = np.count_nonzero(np.diff(distance[q, row]) == 0)
    return order, rank, ties


def metrics(source_distances, map_distances, ids, ks=(15, 50, 100, 250, 500)):
    n = len(ids)
    if any(n <= 2*k+1 for k in ks):
        raise ValueError('Original bounded geometry requires supported neighbor counts')
    so, sr, st = ranks(source_distances, ids)
    mo, mr, mt = ranks(map_distances, ids)
    result = np.empty((n, len(ks), 4), np.float64)
    for j, k in enumerate(ks):
        for q in range(n):
            shared = len(np.intersect1d(so[q, :k], mo[q, :k]))
            bad = np.setdiff1d(mo[q, :k], so[q, :k])
            missing = np.setdiff1d(so[q, :k], mo[q, :k])
            qnx = shared/k
            result[q, j] = (qnx, ((n-1)*qnx-k)/(n-1-k),
                1-2*int(np.sum(sr[q, bad]-k))/(k*(2*n-3*k-1)),
                1-2*int(np.sum(mr[q, missing]-k))/(k*(2*n-3*k-1)))
    return dict(per_query=result, ks=np.asarray(ks, np.int64),
        source_tied_adjacent_pairs=st, map_tied_adjacent_pairs=mt,
        mean=result.mean(0), metric_order=['Q_NX', 'R_NX', 'trustworthiness', 'continuity'],
        scope='Stable ascending(distance,ID) on original bounded calibration population only; not fractional full-reference recall.')
