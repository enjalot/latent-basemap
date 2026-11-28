"""Out-of-sample source-k continuity with expected rank penalties across map ties."""
import numpy as np
from scipy.spatial import cKDTree


def rank_penalty(less, equal, k):
    """Average max(rank-k,0) over ranks less+1,...,less+equal."""
    less, equal = np.asarray(less, dtype=np.int64), np.asarray(equal, dtype=np.int64)
    if np.any(equal <= 0):
        raise ValueError('Every source neighbor must occur in its map boundary group')
    low, high = np.maximum(less + 1, k + 1), less + equal
    count = np.maximum(0, high - low + 1)
    return count.astype(np.float64) * (low + high - 2 * k) / (2 * equal)


def continuity(reference, queries, offsets, ids, mass, k=15, workers=4):
    reference, queries = np.asarray(reference, dtype=np.float64), np.asarray(queries, dtype=np.float64)
    n = len(reference)
    if k < 1 or 2 * k > n or len(offsets) != len(queries) + 1:
        raise ValueError('Invalid cross-reference continuity population')
    if not np.isfinite(reference).all() or not np.isfinite(queries).all():
        raise ValueError('Nonfinite map positions')
    counts = np.diff(offsets).astype(np.int64)
    owner = np.repeat(np.arange(len(queries)), counts)
    np.testing.assert_allclose(np.add.reduceat(mass, offsets[:-1].astype(np.int64)), k, atol=1e-12, rtol=0)
    distances = np.linalg.norm(reference[ids] - queries[owner], axis=1)
    epsilon = 8 * np.finfo(np.float64).eps * np.maximum(1, distances)
    tree = cKDTree(reference)
    lower, upper = distances - epsilon, distances + epsilon
    less = tree.query_ball_point(queries[owner], np.maximum(0, lower), return_length=True, workers=workers)
    less[lower < 0] = 0
    inclusive = tree.query_ball_point(queries[owner], upper, return_length=True, workers=workers)
    equal = inclusive - less
    weighted = mass * rank_penalty(less, equal, k)
    penalties = np.add.reduceat(weighted, offsets[:-1].astype(np.int64))
    # There are N reference candidates, with no query-self row. Worst ranks are N-k+1,...,N.
    maximum = k * (2 * n - 3 * k + 1) / 2
    values = 1 - penalties / maximum
    if np.any(values < -1e-12) or np.any(values > 1 + 1e-12):
        raise ValueError('Continuity outside its theoretical range')
    return values, {'source_k': k, 'references': n, 'queries': len(queries),
        'normalization': '1 - sum(source_mass * E[max(map_rank-k,0)]) / (k*(2*N-3*k+1)/2)',
        'tie_policy': 'Uniform expected integer rank within the complete8eps map boundary group',
        'source_edges_with_map_rank_ties': int(np.count_nonzero(equal > 1)),
        'maximum_map_rank_tie_group': int(equal.max()),
        'query_self': 'Evaluation queries are disjoint from reference IDs; no self candidate is removed'}


def exhaustive_witnesses(reference, queries, offsets, ids, mass, values, k=15):
    reference, queries = np.asarray(reference, dtype=np.float64), np.asarray(queries, dtype=np.float64)
    chosen = [q for q in [0, 1, 271, 4999] if q < len(queries)]
    for qi in chosen:
        distance = np.linalg.norm(reference - queries[qi], axis=1)
        total = 0.
        start, end = int(offsets[qi]), int(offsets[qi + 1])
        for index in range(start, end):
            radius = distance[ids[index]]
            epsilon = 8 * np.finfo(np.float64).eps * max(1, radius)
            less = np.count_nonzero(distance <= radius - epsilon)
            equal = np.count_nonzero((distance > radius - epsilon) & (distance <= radius + epsilon))
            # Enumerate ranks independently of the closed-form production arithmetic.
            ranks = np.arange(less + 1, less + equal + 1, dtype=np.float64)
            total += mass[index] * np.maximum(0, ranks - k).mean()
        denominator = sum(rank - k for rank in range(len(reference) - k + 1, len(reference) + 1))
        np.testing.assert_allclose(values[qi], 1 - total / denominator, atol=1e-14, rtol=0)
    return {'status': 'passed', 'query_indices': chosen, 'method': 'All-reference distances and explicit rank enumeration'}
