"""Part J, G2 (cuML env): layouts of a level's centroids. fresh: cuML UMAP 3D, n_neighbors 15, min_dist 0.1, cosine, exact
kNN (random_state forces brute force); init: umap-learn from the network positions on the saved exact 15-NN, same settings."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
J = Path('/data2/latent-basemap-research/ruler-20261109/j')


def lease(tag):
    from experiments.ruler_20261109.f5 import wait_gpu_free
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-j-{tag}'); g.acquire(); wait_gpu_free(lease=g); return g


def fresh(s, b, seeds=(0, 1, 2)):
    from cuml.manifold import UMAP
    d = J / s / 'tops'; z = np.load(d / f'input-l{b}.npz'); todo = [k for k in seeds if not (d / f'umap-l{b}-fresh-s{k}.npy').exists()]
    if not todo:
        print('done'); return
    g = lease(f'g2-{s}-{b}'); rec = {}
    try:
        for k in todo:
            t = time.monotonic(); Y = UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', random_state=k, init='spectral').fit_transform(z['V'])
            Y = np.asarray(Y, np.float32); assert np.isfinite(Y).all(); np.save(d / f'umap-l{b}-fresh-s{k}.npy', Y); rec[k] = time.monotonic() - t; print('fresh', s, b, k, round(rec[k]), 's', flush=True)
    finally:
        g.release()
    (d / f'umap-l{b}-fresh.json').write_text(json.dumps(dict(impl='cuML 25.02 UMAP', n_neighbors=15, min_dist=.1, metric='cosine', init='spectral', seconds=rec), indent=1))


def init(s, b, seeds=(0, 1, 2), threads=16):
    import umap, numba
    seeds = [int(x) for x in seeds.split(',')] if isinstance(seeds, str) else seeds
    numba.set_num_threads(int(threads)); d = J / s / 'tops'; z = np.load(d / f'input-l{b}.npz'); rec = {}
    for k in seeds:
        p = d / f'umap-l{b}-init-s{k}.npy'
        if p.exists():
            continue
        t = time.monotonic(); W0 = z['net'].astype(np.float64); W0 = (W0 - W0.mean(0)) / W0.std() * 3  # umap-learn expects a spread of a few units
        Y = umap.UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', init=W0, random_state=k, precomputed_knn=(z['knn'][:, :15], z['dist'][:, :15]), n_jobs=int(threads)).fit_transform(z['V'])
        Y = np.asarray(Y, np.float32); assert np.isfinite(Y).all(); np.save(p, Y); rec[k] = time.monotonic() - t; print('init', s, b, k, round(rec[k]), 's', flush=True)
    (d / f'umap-l{b}-init.json').write_text(json.dumps(dict(impl=f'umap-learn {umap.__version__} (CPU)', n_neighbors=15, min_dist=.1, metric='cosine', init='network positions, standardized', knn='exact 15-NN (j graphs)', seconds=rec), indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
