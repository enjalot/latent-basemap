"""Full heavy-tail local restart using the qualified particle tree backend."""
import numpy as np
import time


def task(args):
    graph_file, parent_file, engine, seed = args
    assert engine == 'tsne15_heavy'
    from threadpoolctl import threadpool_limits
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    with threadpool_limits(limits=1):
        start = time.monotonic()
        g = np.load(graph_file)
        rows, idx = g['rows'], g['indices']
        y = np.asarray(np.load(parent_file, mmap_mode='r')[rows], np.float64)
        assert y.shape[1] == 2
        z = y-y.mean(axis=0)
        n = len(rows)
        neighbor = idx[:, 1:16]
        ii = np.repeat(np.arange(n), 15)
        a = csr_matrix((np.ones(len(ii)), (ii, neighbor.ravel())), shape=(n,n))
        aff = affinity.PrecomputedAffinities(a+a.T, normalize=True)
        initial = z/max(z[:, 0].std(), 1e-8)*1e-4
        model = TSNEEmbedding(initial, aff, n_jobs=1, random_state=seed,
            dof=.7, negative_gradient_method='bh', theta=.5)
        model = model.optimize(250, exaggeration=12, momentum=.5)
        result = np.asarray(model.optimize(750, momentum=.8), np.float32)
        assert result.shape == y.shape and np.isfinite(result).all()
        return rows, result, time.monotonic()-start
