"""Subprocess worker running inside /data/latent-basemap/cuml_py for fresh cuML 3D UMAP top."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')


def main():
    V_path, out_path, seed, n_neighbors, tag = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    V = np.load(V_path).astype(np.float32)

    from cuml.manifold import UMAP
    from experiments.ruler_20261109.j_umap import lease as j_lease

    g = j_lease(f'surgery-umap-{tag}-s{seed}')
    t0 = time.monotonic()
    try:
        Y = UMAP(n_components=3, n_neighbors=n_neighbors, min_dist=0.1, metric='cosine', random_state=seed, init='spectral').fit_transform(V)
        Y = np.asarray(Y, dtype=np.float64)
        assert np.isfinite(Y).all()
    finally:
        g.release()

    np.save(out_path, Y)
    out_path.with_suffix('.json').write_text(json.dumps({
        'tag': tag, 'seed': seed, 'n_neighbors': n_neighbors, 'n': len(V),
        'wall_s': round(time.monotonic() - t0, 2),
    }, indent=1))
    print(f'cuml umap {tag} s{seed} done in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
