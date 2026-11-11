"""C3 refit2: one global 2D t-SNE of the 262K centroids with the October cold recipe, initialized
from the given positions (UC_W2048_D2 projections), multi-threaded (n_jobs) since it is one run."""
import sys, time
import numpy as np

if __name__ == '__main__':
    src, dst, jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    z = np.load(src); world, neighbors = z['w0'], z['g0']; n = len(world)
    c = world - world.mean(axis=0); initial = c / max(c[:, 0].std(), 1e-8) * 1e-4
    ii = np.repeat(np.arange(n), 15)
    a = csr_matrix((np.ones(len(ii)), (ii, neighbors[:, 1:16].ravel())), shape=(n, n))
    aff = affinity.PrecomputedAffinities(a + a.T, normalize=True)
    t = time.monotonic()
    model = TSNEEmbedding(initial, aff, n_jobs=jobs, random_state=42, dof=.7, negative_gradient_method='bh', theta=.5)
    model = model.optimize(250, exaggeration=12, momentum=.5)
    value = np.asarray(model.optimize(750, momentum=.8), np.float32)
    assert np.isfinite(value).all()
    np.save(dst, value); print('refit2', n, round(time.monotonic() - t), 's', flush=True)
