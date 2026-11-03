"""Reference-only local graph filtering and immutable-tile manifold fitting."""
import numpy as np
import time
from experiments.openalex_windows_20261024.joint_bh_core import initial_coordinates, layout


def filter_references(rows, indices, reference_count):
    retained = rows < reference_count
    kept = rows[retained]
    mapping = np.full(len(rows), -1, np.int32)
    mapping[retained] = np.arange(len(kept))
    old = indices[retained]
    valid = retained[old]
    assert (valid.sum(axis=1) >= 16).all()
    positions = np.argsort(~valid, axis=1, kind='stable')[:, :16]
    filtered = mapping[np.take_along_axis(old, positions, axis=1)]
    np.testing.assert_array_equal(filtered[:, 0], np.arange(len(kept)))
    assert (filtered >= 0).all()
    assert not (filtered[:, 1:] == np.arange(len(kept))[:, None]).any()
    assert (np.diff(np.sort(filtered, axis=1), axis=1) > 0).all()
    return kept, filtered


def query_anchors(rows, indices, reference_count):
    retained = rows < reference_count
    near = indices[~retained]
    allowed = retained[near]
    assert (allowed.sum(axis=1) >= 15).all()
    positions = np.argsort(~allowed, axis=1, kind='stable')[:, :15]
    source = rows[np.take_along_axis(near, positions, axis=1)]
    assert (source < reference_count).all()
    return rows[~retained], source


def cold_layout(world, neighbors, seed):
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    n = len(world)
    z = np.asarray(world, np.float64) - np.asarray(world, np.float64).mean(axis=0)
    initial = z / max(z[:, 0].std(), 1e-8) * 1e-4
    ii = np.repeat(np.arange(n), 15)
    a = csr_matrix((np.ones(len(ii)), (ii, neighbors[:, 1:16].ravel())), shape=(n, n))
    aff = affinity.PrecomputedAffinities(a+a.T, normalize=True)
    model = TSNEEmbedding(initial, aff, n_jobs=1, random_state=seed,
        dof=.7, negative_gradient_method='bh', theta=.5)
    model = model.optimize(250, exaggeration=12, momentum=.5)
    value = np.asarray(model.optimize(750, momentum=.8), np.float32)
    assert value.shape == world.shape and np.isfinite(value).all()
    return value


def task(args):
    graph_path, initial_path, transform, population, n, seed, arm = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start = time.monotonic()
        with np.load(graph_path) as g:
            rows, indices = g['rows'], g['indices']
        kept, filtered = filter_references(rows, indices, n)
        world = np.asarray(np.load(initial_path, mmap_mode='r')[kept], np.float64)
        if arm == 'warm250':
            initial, factor = initial_coordinates(world, transform, population, 'density')
            value = layout(initial, filtered, seed)
        else:
            assert arm == 'cold1000'
            value = cold_layout(world, filtered, seed)
            factor = None
        # Query anchors are produced after the reference map has frozen.
        queries, source = query_anchors(rows, indices, n)
        return kept, value, queries, source, time.monotonic()-start, factor
