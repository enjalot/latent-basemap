"""E1 refit2/refit3: one global t-SNE of all centroids (2D or 3D, from the initializer's shape) with the
October cold recipe, on the exact top-15 centroid graph, multi-threaded since it is one run.
seed > 0 adds C1's seeded Gaussian jitter (jitter x the initial x-scale); under BH random_state has no effect."""
import json, sys, time
import numpy as np

if __name__ == '__main__':
    src, dst, jobs, seed, jitter = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    z = np.load(src); world, neighbors = z['w0'], z['g0']; n = len(world)
    c = world - world.mean(axis=0); initial = c / max(c[:, 0].std(), 1e-8) * 1e-4
    if jitter:
        initial = initial + np.random.default_rng(seed).normal(scale=jitter * 1e-4, size=initial.shape)
    ii = np.repeat(np.arange(n), 15)
    a = csr_matrix((np.ones(len(ii)), (ii, neighbors[:, 1:16].ravel())), shape=(n, n))
    aff = affinity.PrecomputedAffinities(a + a.T, normalize=True)
    t = time.monotonic(); c0 = time.process_time()
    model = TSNEEmbedding(initial, aff, n_jobs=jobs, random_state=seed or 42, dof=.7, negative_gradient_method='bh', theta=.5)
    model = model.optimize(250, exaggeration=12, momentum=.5)
    value = np.asarray(model.optimize(750, momentum=.8), np.float32)
    assert value.shape == world.shape and np.isfinite(value).all()
    np.save(dst, value)
    rec = dict(points=n, dims=int(world.shape[1]), seed=seed, jitter=jitter, wall_seconds=time.monotonic() - t, cpu_seconds=time.process_time() - c0, threads=jobs)
    open(dst[:-4] + '.json', 'w').write(json.dumps(rec)); print('refit', rec, flush=True)
