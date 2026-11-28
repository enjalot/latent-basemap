"""Fixed, multiscale, and broad-to-narrow affinities with persistent optimizer state."""
import numpy as np


def schedule(arm):
    assert arm in ('fixed15', 'mix15_90', 'anneal90_15')
    if arm == 'fixed15':
        return [0.]*16
    if arm == 'mix15_90':
        return [.5]*16
    return [1.]+[max(0., 1-block/9) for block in range(15)]


def probabilities(indices, k):
    from scipy.sparse import csr_matrix
    from openTSNE import affinity
    n = len(indices)
    neighbor = indices[:, 1:k+1]
    assert neighbor.shape == (n, k) and not (neighbor == np.arange(n)[:, None]).any()
    rows = np.repeat(np.arange(n), k)
    a = csr_matrix((np.ones(len(rows)), (rows, neighbor.ravel())), shape=(n, n))
    return affinity.PrecomputedAffinities(a+a.T, normalize=True).P


def embed(indices, parent, arm, seed):
    from openTSNE import TSNEEmbedding, affinity
    p15, p90 = probabilities(indices, 15), probabilities(indices, 90)
    z = np.asarray(parent, np.float64)-np.asarray(parent, np.float64).mean(axis=0)
    initial = z/max(z[:, 0].std(), 1e-8)*1e-4
    weights = schedule(arm)
    def get_affinity(weight):
        p = (1-weight)*p15+weight*p90
        assert np.isfinite(p.data).all() and p.data.min() >= 0
        assert abs(float(p.sum())-1) < 1e-12
        assert (p-p.T).nnz == 0
        return affinity.PrecomputedAffinities(p, normalize=False)
    model = TSNEEmbedding(initial, get_affinity(weights[0]), n_jobs=1, random_state=seed,
        dof=.7, negative_gradient_method='fft')
    optimizer = model.optimizer
    model.optimize(250, exaggeration=12, momentum=.5, inplace=True)
    trace = [dict(updates=250, broad_weight=weights[0], exaggeration=12, kl=float(model.kl_divergence))]
    previous = weights[0]
    for block, weight in enumerate(weights[1:]):
        if weight != previous:
            model.affinities = get_affinity(weight)
        model.optimize(50, momentum=.8, inplace=True)
        assert model.optimizer is optimizer
        trace.append(dict(updates=300+50*block, broad_weight=weight, exaggeration=1, kl=float(model.kl_divergence)))
        previous = weight
    result = np.asarray(model, np.float32)
    assert result.shape == parent.shape and np.isfinite(result).all()
    return result, trace


def task(args):
    graph_file, parent_file, arm, seed = args
    from threadpoolctl import threadpool_limits
    import time
    with threadpool_limits(limits=1):
        start = time.monotonic()
        g = np.load(graph_file)
        rows, indices = g['rows'], g['indices']
        parent = np.asarray(np.load(parent_file, mmap_mode='r')[rows], np.float64)
        result, trace = embed(indices, parent, arm, seed)
        return rows, result, time.monotonic()-start, trace
