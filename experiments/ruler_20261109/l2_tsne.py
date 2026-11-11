"""Per-tile October cold t-SNE layouts (reference_core.cold_layout) in the October openTSNE env."""
import multiprocessing as mp, sys, time
import numpy as np


def jittered_cold_layout(world, neighbors, seed, jitter):
    """reference_core.cold_layout with seeded Gaussian jitter (jitter x the initial x-scale) on the
    initialization. October's cold layout is deterministic: random_state has no effect under BH."""
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    n = len(world)
    z = np.asarray(world, np.float64) - np.asarray(world, np.float64).mean(axis=0)
    initial = z / max(z[:, 0].std(), 1e-8) * 1e-4
    initial = initial + np.random.default_rng(seed).normal(scale=jitter * 1e-4, size=initial.shape)
    ii = np.repeat(np.arange(n), 15)
    a = csr_matrix((np.ones(len(ii)), (ii, neighbors[:, 1:16].ravel())), shape=(n, n))
    aff = affinity.PrecomputedAffinities(a + a.T, normalize=True)
    model = TSNEEmbedding(initial, aff, n_jobs=1, random_state=seed, dof=.7, negative_gradient_method='bh', theta=.5)
    model = model.optimize(250, exaggeration=12, momentum=.5)
    value = np.asarray(model.optimize(750, momentum=.8), np.float32)
    assert value.shape == world.shape and np.isfinite(value).all()
    return value


def one(args):
    t, world, g, seed, jitter = args
    from threadpoolctl import threadpool_limits
    from experiments.openalex_scale48_20261024.reference_core import cold_layout
    with threadpool_limits(limits=1):
        c = time.process_time()
        v = cold_layout(world, g, seed + t) if jitter == 0 else jittered_cold_layout(world, g, seed + t, jitter)
        return t, v, time.process_time() - c


if __name__ == '__main__':
    src, dst, T, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); jitter = float(sys.argv[5]) if len(sys.argv) > 5 else 0.
    z = np.load(src)
    tasks = sorted([(t, z[f'w{t}'], z[f'g{t}'], seed, jitter) for t in range(T)], key=lambda a: -len(a[1]))
    out = {}; cpu = 0.
    with mp.get_context('spawn').Pool(12) as pool:
        for t, v, c in pool.imap_unordered(one, tasks, chunksize=1):
            out[f'l{t}'] = v; cpu += c
    np.savez(dst, cpu_seconds=cpu, **out)
