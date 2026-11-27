"""Add a 3D UMAP of each token table to site/vocab.json (same settings as the 2D map)."""
import json, numpy as np, umap
W = '/data2/latent-basemap-research/static-embeddings-20261119'; out = json.load(open(f'{W}/site/vocab.json'))
for tag in out:
    E = np.load(f'{W}/{tag}-vocab.f32.npy'); n = np.linalg.norm(E, axis=1); keep = n > 1e-6 * n.max(); U = E[keep] / n[keep][:, None]; assert len(U) == len(out[tag]['tokens'])
    Y = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, metric='cosine', random_state=0).fit_transform(U); assert np.isfinite(Y).all()
    Y = (Y - (Y.max(0) + Y.min(0)) / 2) / (Y.max(0) - Y.min(0)).max(); np.save(f'{W}/{tag}-vocab-umap3d.f32.npy', Y.astype(np.float32))
    for k, a in zip(('x3', 'y3', 'z3'), Y.T): out[tag][k] = np.round(a, 4).tolist()
    print(tag, Y.shape, flush=True)
json.dump(out, open(f'{W}/site/vocab.json', 'w'), separators=(',', ':'))
