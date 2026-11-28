"""CPU UMAP (umap-learn) of the 2M fineweb rows in each space: 3D then 2D from one NN-descent graph per space.
Static spaces are mean-centered and renormalized first (cone 0.34-0.36); MiniLM is used as stored (cone 0.16)."""
import glob, json, os, sys, time, numpy as np, umap
from umap.umap_ import nearest_neighbors
W = '/data2/latent-basemap-research/static-embeddings-20261119'; O = f'{W}/umap2m'; N = 2_000_000; J = int(os.environ.get('NUMBA_NUM_THREADS', 14))
def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)
def load(s):
    if s == 'minilm':
        out = np.empty((N, 384), np.float32); a = 0
        for f in sorted(glob.glob('/data/embeddings/fineweb-edu-sample-10BT-chunked-120-all-MiniLM-L6-v2/train/*.npy')):
            x = np.memmap(f, np.float32, 'r').reshape(-1, 384)[:N - a]; out[a:a + len(x)] = x; a += len(x)
            if a >= N: return out
    x = unit(np.load(f'{W}/{s}-2m.f16.npy').astype(np.float32)); return unit(x - x.mean(0))
rp = f'{O}/umap2m.json'; rec = json.load(open(rp)) if os.path.exists(rp) else {}
def note(k, v): rec[k] = v; json.dump(rec, open(rp, 'w'), indent=1); print(k, v, flush=True)
for dim in (3, 2):
    for s in sys.argv[1:]:
        out = f'{O}/{s}-umap{dim}d.f32.npy'
        if os.path.exists(out): continue
        X = load(s); kp = f'{O}/{s}-knn15.npz'
        if not os.path.exists(kp):
            t = time.monotonic(); idx, dist, _ = nearest_neighbors(X, n_neighbors=15, metric='cosine', metric_kwds={}, angular=True, random_state=np.random.RandomState(0), low_memory=True, n_jobs=J, verbose=True)
            np.savez(kp, idx=idx.astype(np.int32), dist=dist.astype(np.float32)); note(f'{s} knn seconds', round(time.monotonic() - t))
        z = np.load(kp); t = time.monotonic()
        Y = umap.UMAP(n_components=dim, n_neighbors=15, min_dist=0.1, metric='cosine', init='pca', precomputed_knn=(z['idx'], z['dist']), n_jobs=J, low_memory=True, verbose=True).fit_transform(X)
        assert Y.shape == (N, dim) and np.isfinite(Y).all(); np.save(out, Y.astype(np.float32)); note(f'{s} umap{dim}d seconds', round(time.monotonic() - t)); del X, Y
print('DONE', flush=True)
