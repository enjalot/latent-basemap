"""Source-support categories and exact per-truth-edge map-credit accounting."""
import numpy as np
from scipy.spatial import cKDTree
from score_math import map_recall


def categories(nearest, graph, offsets, ids, nref):
    labels = np.empty(len(ids), np.uint8)
    shared = np.empty(len(ids), np.uint8)
    for q in range(len(offsets)-1):
        lo, hi = offsets[q:q+2]
        a, b = nearest[nref+q, :15], nearest[ids[lo:hi], :15]
        same = b[:, 0] == a[0]
        overlap = (b[:, :, None] == a[None, None, :]).any(2).sum(1)
        linked = (graph[a[0], :15][None, :] == b[:, :1]).any(1)
        linked |= (graph[b[:, 0], :15] == a[0]).any(1)
        labels[lo:hi] = np.where(same, 0, np.where(overlap > 0, 1, np.where(linked, 2, 3)))
        shared[lo:hi] = overlap
    return labels, shared


def radius_bins(ratio):
    return np.where(np.isfinite(ratio), np.searchsorted([.5, 1., 2.], ratio, side='right'), 4).astype(np.uint8)


def grouped(values, offsets, mass, labels, groups):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[:, None]
    result = np.zeros((len(offsets)-1, values.shape[1], groups), np.float64)
    for q in range(len(offsets)-1):
        lo, hi = offsets[q:q+2]
        for b in range(values.shape[1]):
            result[q, b] = np.bincount(labels[lo:hi], weights=mass[lo:hi]*values[lo:hi, b]/15, minlength=groups)
    return result


def edge_credit(reference, query, offsets, ids, budgets, witnesses=16):
    reference, query = np.asarray(reference, np.float64), np.asarray(query, np.float64)
    tree = cKDTree(reference)
    distance, _ = tree.query(query, k=budgets, workers=2)
    result = np.empty((len(ids), len(budgets)), np.float64)
    for j, budget in enumerate(budgets):
        cutoff = distance[:, j]
        eps = 8*np.finfo(float).eps*np.maximum(1, cutoff)
        inner, outer = cutoff-eps, cutoff+eps
        inside = tree.query_ball_point(query, np.maximum(0, inner), return_length=True, workers=2)
        inside[inner < 0] = 0
        within = tree.query_ball_point(query, outer, return_length=True, workers=2)
        assert np.all(inside <= budget) and np.all(within >= budget) and np.all(within > inside)
        border = (budget-inside)/(within-inside)
        for q in range(len(query)):
            lo, hi = offsets[q:q+2]
            delta = np.linalg.norm(reference[ids[lo:hi]]-query[q], axis=1)
            result[lo:hi, j] = np.where(delta <= inner[q], 1., np.where(delta <= outer[q], border[q], 0.))
    chosen = np.unique(np.linspace(0, len(query)-1, min(witnesses, len(query))).astype(int))
    maximum = 0.
    for q in chosen:
        distances = np.sqrt(np.sum((reference-query[q])**2, axis=1))
        lo, hi = offsets[q:q+2]
        for j, b in enumerate(budgets):
            cutoff = np.partition(distances, b-1)[b-1]
            eps = 8*np.finfo(float).eps*max(1., cutoff)
            below = int(np.sum(distances <= cutoff-eps)) if cutoff-eps >= 0 else 0
            within = int(np.sum(distances <= cutoff+eps))
            expected = np.array([1. if distances[i] <= cutoff-eps else
                                 (b-below)/(within-below) if distances[i] <= cutoff+eps else 0. for i in ids[lo:hi]])
            maximum = max(maximum, float(np.max(abs(expected-result[lo:hi, j]))))
    assert maximum < 1e-12 and result.min() >= 0 and result.max() <= 1
    return result, {'full_distance_query_witnesses': chosen.tolist(), 'max_per_edge_credit_error': maximum}


def fixture():
    nearest = np.stack([np.arange(15), np.roll(np.arange(15), 1), np.arange(15, 30), np.arange(30, 45), np.arange(15)])
    graph = (np.arange(45)[:, None]+np.arange(1, 16)) % 45
    graph[0] = np.arange(15, 30)
    graph[30] = np.r_[np.arange(31, 45), 1]
    labels, shared = categories(nearest, graph, np.array([0, 4]), np.arange(4), 4)
    np.testing.assert_array_equal(labels, [0, 1, 2, 3])
    for r in range(4):
        assert shared[r] == len(set(nearest[4]) & set(nearest[r]))
    np.testing.assert_array_equal(radius_bins(np.array([0, .49, .5, .99, 1, 1.99, 2, 99, np.nan])), [0, 0, 1, 1, 2, 2, 3, 3, 4])
    rng = np.random.default_rng(202610182510)
    checked = []
    for d in [2, 3]:
        for tied in [False, True]:
            ref = np.zeros((32, d)) if tied else rng.normal(size=(32, d))
            query = np.zeros((2, d)) if tied else rng.normal(size=(2, d))
            ip, ids, mass = np.array([0, 16, 32]), np.r_[np.arange(16), np.arange(8, 24)], np.full(32, 15/16)
            budgets = [1, 3, 15, 25]
            credit, audit = edge_credit(ref, query, ip, ids, budgets, witnesses=2)
            score, _ = map_recall(ref, query, ip, ids, mass, workers=2, budgets=budgets)
            for groups in [4, 5, 16, 25]:
                labels = np.arange(len(ids)) % groups
                sums = grouped(credit, ip, mass, labels, groups)
                np.testing.assert_allclose(sums.sum(2), score, atol=2e-13, rtol=0)
                other = credit[::-1]
                gain = grouped(np.maximum(credit-other, 0), ip, mass, labels, groups)
                loss = grouped(np.maximum(other-credit, 0), ip, mass, labels, groups)
                exact = grouped(credit-other, ip, mass, labels, groups)
                np.testing.assert_allclose(gain-loss, exact, atol=2e-13, rtol=0)
            checked.append({'dimension': d, 'all_map_ties': tied, **audit})
    return {'status': 'passed', 'independent_set_and_graph_categories': True,
            'radius_thresholds_and_missing_distances': True, 'map_score_and_grouped_gain_loss_reconstruction': checked}
