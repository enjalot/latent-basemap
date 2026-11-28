"""Prototype source-only unbalanced cuts from lazy personalized-PageRank sweeps.

The sweep construction follows Andersen/Chung/Lang (2006). This implementation
uses batched power iteration, not their local-push routine or its complexity
guarantees. It is not admitted to a research round until independently qualified.
"""
import numpy as np
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import shortest_path
from experiments.openalex_windows_20261024.joint_adaptive_core import diagnostics


def source_adjacency(neighbors):
    n = len(neighbors)
    np.testing.assert_array_equal(neighbors[:, 0], np.arange(n))
    positive = neighbors[:, 1:16]
    assert positive.shape == (n, 15)
    assert np.all((positive >= 0) & (positive < n))
    assert not np.any(positive == np.arange(n)[:, None])
    a = csr_matrix((np.ones(n*15), (np.repeat(np.arange(n), 15), positive.ravel())), shape=(n, n))
    a = a.maximum(a.T)
    a.data[:] = 1.
    a.sort_indices()
    return a


def graph_seeds(a, count=4):
    degree = np.asarray(a.sum(axis=1)).ravel()
    assert (degree > 0).all()
    selected = [int(np.argmax(degree))]
    nearest = np.full(a.shape[0], np.inf)
    while len(selected) < min(count, a.shape[0]):
        distance = shortest_path(a, directed=False, unweighted=True, indices=selected[-1])
        nearest = np.minimum(nearest, distance)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    return selected


def pagerank(a, seeds, alpha, error_bound=1e-7, maximum_iterations=1000):
    """Column-vector form of p = alpha*s + (1-alpha)*p*(I+D^-1 A)/2."""
    assert 0 < alpha <= 1
    assert a.shape[0] == a.shape[1] and (a-a.T).nnz == 0
    degree = np.asarray(a.sum(axis=1)).ravel()
    assert np.isfinite(a.data).all() and (a.data >= 0).all() and (degree > 0).all()
    seeds = np.asarray(seeds, np.int64)
    assert len(set(seeds)) == len(seeds) and np.all((seeds >= 0) & (seeds < len(degree)))
    start = np.zeros((len(degree), len(seeds)), np.float64)
    start[seeds, np.arange(len(seeds))] = 1.
    value = start.copy()
    def step(x):
        return alpha*start + (1-alpha)*.5*(x+a.T@(x/degree[:, None]))
    for iteration in range(1, maximum_iterations+1):
        newer = step(value)
        delta = np.abs(newer-value).sum(axis=0)
        value = newer
        if np.max(delta) <= alpha*error_bound:
            break
    residual = np.abs(value-step(value)).sum(axis=0)
    assert np.max(residual/alpha) <= error_bound
    np.testing.assert_allclose(value.sum(axis=0), 1., rtol=0, atol=2e-13)
    assert (value >= 0).all()
    return value, dict(iterations=iteration, alpha=alpha, seeds=seeds.tolist(),
        l1_fixed_point_residual=residual.tolist(), l1_error_upper_bound=(residual/alpha).tolist(),
        solver='Batched deterministic power iteration of the lazy walk; no local-push runtime claim.')


def sweep(a, probability):
    """Compute all n-1 degree-normalized sweep conductances in O(E+n log n)."""
    n = a.shape[0]
    degree = np.asarray(a.sum(axis=1)).ravel()
    assert probability.shape == (n,) and np.isfinite(probability).all() and (degree > 0).all()
    order = np.lexsort((np.arange(n), -probability/degree))
    rank = np.empty(n, np.int64); rank[order] = np.arange(n)
    edges = triu(a, k=1, format='coo')
    assert a.diagonal().sum() == 0
    activation = np.maximum(rank[edges.row], rank[edges.col])
    internal = np.cumsum(np.bincount(activation, weights=edges.data, minlength=n))
    volume = np.cumsum(degree[order])
    cut = volume-2*internal
    assert np.min(cut) >= -1e-9
    denominator = np.minimum(volume[:-1], volume[-1]-volume[:-1])
    assert (denominator > 0).all()
    return dict(order=order, cut=cut[:-1], conductance=cut[:-1]/denominator,
                volume=volume[:-1], population=np.arange(1, n))


def choose_split(neighbors, rule):
    """Choose the lowest-conductance candidate passing the existing coverage gate.

    At most16 population-separated prefixes are proposed per seed/alpha sweep.
    Candidates are ordered by conductance, then loading benefit, then fixed IDs.
    Every proposal and gate uses only reference source neighbors.
    """
    n = len(neighbors)
    assert n >= 2*rule['minimum']
    a = source_adjacency(neighbors)
    seeds = graph_seeds(a, rule.get('pagerank_seeds', 4))
    candidates, solvers = [], []
    gap = max(1, int(np.ceil(.02*n)))
    for alpha in rule.get('pagerank_alphas', [.15, .03]):
        vectors, receipt = pagerank(a, seeds, alpha)
        solvers.append(receipt)
        for column, seed in enumerate(seeds):
            s = sweep(a, vectors[:, column]); k = s['population']
            allowed = np.flatnonzero((k >= rule['minimum']) & (n-k >= rule['minimum']))
            ordered = allowed[np.lexsort((k[allowed], -(k[allowed]*(n-k[allowed])), s['conductance'][allowed]))]
            selected = []
            for index in ordered:
                if any(abs(int(k[index])-other) < gap for other in selected):
                    continue
                count = int(k[index]); selected.append(count)
                candidates.append(dict(conductance=float(s['conductance'][index]), cut=float(s['cut'][index]),
                    benefit=count*(n-count), count=count, seed=seed, alpha=alpha, order=s['order']))
                if len(selected) == rule.get('prefixes_per_sweep', 16):
                    break
    candidates.sort(key=lambda c: (c['conductance'], -c['benefit'], c['alpha'], c['seed'], c['count']))
    tried = []
    for c in candidates:
        labels = np.ones(n, np.int32); labels[c['order'][:c['count']]] = 0
        accepted, detail = diagnostics(neighbors, labels, minimum=rule['minimum'],
                                       retention=rule['retention'], tail=rule['tail'])
        entry = {k: v for k, v in c.items() if k != 'order'}
        entry.update(accepted=accepted, coverage=detail)
        tried.append(entry)
        if accepted:
            return labels, dict(accepted=True, selected=entry, attempted=tried,
                candidate_count=len(candidates), seeds=seeds, solvers=solvers,
                source_graph='Unweighted symmetric union of reference-only exact source15.')
    return None, dict(accepted=False, attempted=tried, candidate_count=len(candidates), seeds=seeds,
        solvers=solvers, rejection='No fixed sweep candidate passes the unchanged per-child source-retention, tail, minimum-population and exact-prefix-availability gates.')
