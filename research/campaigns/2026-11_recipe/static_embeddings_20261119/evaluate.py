"""Neighbor agreement between static spaces and MiniLM on the same 2M rows. CPU, exact cosine, 4,096 query rows."""
import glob, json, time, numpy as np
W = '/data2/latent-basemap-research/static-embeddings-20261119'; N = 2_000_000; NQ = 4096; KS = [15, 100, 400, 2000]; KMAX = 2000
def minilm():
    out = np.empty((N, 384), np.float32); a = 0
    for f in sorted(glob.glob('/data/embeddings/fineweb-edu-sample-10BT-chunked-120-all-MiniLM-L6-v2/train/*.npy')):
        x = np.memmap(f, np.float32, 'r').reshape(-1, 384)[:N - a]; out[a:a + len(x)] = x; a += len(x)
        if a >= N: return out
def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)
def spaces():
    yield 'minilm', minilm()
    for t in ('blink-8M', 'potion-base-8M'):
        x = unit(np.load(f'{W}/{t}-2m.f16.npy').astype(np.float32)); yield t, x
        yield t + '+centered', unit(x - x.mean(0))
q = np.sort(np.random.default_rng(20261119).choice(N, NQ, replace=False)); rec = dict(rows=N, queries=NQ, cone={}, agreement={}); top = {}
for name, X in spaces():
    t = time.monotonic(); assert np.isfinite(X).all(); rec['cone'][name] = float(np.linalg.norm(X.mean(0)))
    Q = X[q]; ids = np.empty((NQ, 0), np.int64); val = np.empty((NQ, 0), np.float32)
    for a in range(0, N, 100_000):
        S = Q @ X[a:a + 100_000].T; r = np.arange(NQ); m = (q >= a) & (q < a + 100_000); S[r[m], q[m] - a] = -9  # drop self
        p = np.argpartition(-S, KMAX, axis=1)[:, :KMAX]; ids = np.concatenate([ids, p + a], 1); val = np.concatenate([val, np.take_along_axis(S, p, 1)], 1)
        o = np.argsort(-val, axis=1)[:, :KMAX]; ids = np.take_along_axis(ids, o, 1); val = np.take_along_axis(val, o, 1)
    top[name] = ids; rec.setdefault('sim', {})[name] = dict(k15=float(val[:, 14].mean()), k2000=float(val[:, 1999].mean()), random_pair=float((X[q] * X[np.roll(q, 1)]).sum(1).mean()))
    print(name, 'cone', round(rec['cone'][name], 3), round(time.monotonic() - t), 's', flush=True)
np.savez(f'{W}/top2000.npz', q=q, **{k.replace('+', '_'): v.astype(np.int32) for k, v in top.items()})
def share(a, b, ka, kb): return float(np.mean([len(np.intersect1d(x[:ka], y[:kb])) / ka for x, y in zip(a, b)]) * 100)
pairs = [('minilm', n) for n in top if n != 'minilm'] + [('blink-8M', 'potion-base-8M'), ('blink-8M+centered', 'potion-base-8M+centered')]
for a, b in pairs:
    rec['agreement'][f'{a} | {b}'] = dict(same_k={k: share(top[a], top[b], k, k) for k in KS}, first15_within={k: share(top[a], top[b], 15, k) for k in KS})
    print(a, b, rec['agreement'][f'{a} | {b}'], flush=True)
json.dump(rec, open(f'{W}/evaluate.json', 'w'), indent=1)
