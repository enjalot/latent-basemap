"""2D UMAP of each static model's token table (cosine), with token classes and nearest tokens for the viewer."""
import json, re, numpy as np, umap
W = '/data2/latent-basemap-research/static-embeddings-20261119'; out = {}
def cls(t):
    if t.startswith('##'): return 'word piece'
    if re.fullmatch(r'[0-9][0-9.,]*', t): return 'number'
    if re.fullmatch(r'[a-z]+', t): return 'word'
    return 'symbol or other'
for tag in ('blink-8M', 'potion-base-8M'):
    E = np.load(f'{W}/{tag}-vocab.f32.npy'); toks = json.load(open(f'{W}/{tag}-vocab.json')); n = np.linalg.norm(E, axis=1); keep = n > 1e-6 * n.max(); U = E / np.maximum(n, 1e-12)[:, None]
    Y = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric='cosine', random_state=0).fit_transform(U[keep]); assert np.isfinite(Y).all()
    Y = (Y - Y.min(0)) / (Y.max(0) - Y.min(0)).max(); idx = np.flatnonzero(keep); S = U[keep] @ U[keep].T; np.fill_diagonal(S, -9); nb = np.argsort(-S, axis=1)[:, :6]
    out[tag] = dict(tokens=[toks[i] for i in idx], x=np.round(Y[:, 0], 4).tolist(), y=np.round(Y[:, 1], 4).tolist(), norm=np.round(n[keep] / np.median(n[keep]), 3).tolist(),
                    cls=[cls(toks[i]) for i in idx], nb=nb.tolist(), dropped=int((~keep).sum()), cone=float(np.linalg.norm(U[keep].mean(0))))
    np.save(f'{W}/{tag}-vocab-umap2d.f32.npy', Y.astype(np.float32)); print(tag, len(idx), 'dropped', out[tag]['dropped'], {c: out[tag]['cls'].count(c) for c in set(out[tag]['cls'])}, 'cone', round(out[tag]['cone'], 3), flush=True)
json.dump(out, open(f'{W}/site/vocab.json', 'w'), separators=(',', ':'))
