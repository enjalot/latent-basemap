"""Continue an existing local map in teacher units, optionally preserving density."""
import numpy as np
import time


def initial_coordinates(world, transform, training_population, arm):
    assert arm in ('warm', 'density') and training_population > 0
    z = (np.asarray(world, np.float64)-np.asarray(transform['world_center']))/float(transform['scale'])
    z -= z.mean(axis=0)
    factor = np.sqrt(len(z)/training_population) if arm == 'density' else 1.
    return z*factor, factor


def layout(initial, neighbors, seed, updates=250):
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    n = len(initial)
    positive = neighbors[:, 1:16]
    assert positive.shape == (n, 15) and not (positive == np.arange(n)[:, None]).any()
    ii = np.repeat(np.arange(n), 15)
    a = csr_matrix((np.ones(len(ii)), (ii, positive.ravel())), shape=(n, n))
    aff = affinity.PrecomputedAffinities(a+a.T, normalize=True)
    embedding = TSNEEmbedding(initial, aff, n_jobs=1, random_state=seed,
        dof=.7, negative_gradient_method='bh', theta=.5)
    result = np.asarray(embedding.optimize(updates, exaggeration=1., momentum=.8), np.float32)
    assert result.shape == initial.shape and np.isfinite(result).all()
    return result


def task(args):
    graph_file, initial_path, transform, population, arm, seed = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic()
        g = np.load(graph_file)
        rows = g['rows']
        world = np.asarray(np.load(initial_path, mmap_mode='r')[rows], np.float64)
        initial, factor = initial_coordinates(world, transform, population, arm)
        result = layout(initial, g['indices'], seed)
        return rows, result, time.monotonic()-start, dict(density_factor=factor,
            initial_std=initial.std(axis=0).tolist(), training_population=int(population), new_population=len(rows))
