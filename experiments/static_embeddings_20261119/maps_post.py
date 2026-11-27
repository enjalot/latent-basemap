"""Score the 2M CPU UMAPs and export viewer files. CPU only.
Scores (4,096 query rows, exact): share of a space's true k nearest found among the map's k nearest; share of MiniLM's
true 15 found among each map's 15 / 100 / 2,000; share of a point's 15 map neighbors in the same MiniLM topic group."""
import glob, json, re, numpy as np, pyarrow.parquet as pq
from collections import Counter
from sklearn.cluster import MiniBatchKMeans
W = '/data2/latent-basemap-research/static-embeddings-20261119'; O = f'{W}/umap2m'; S = f'{W}/site/docs'; N = 2_000_000; G = 8
T = np.load(f'{W}/top2000.npz'); q = T['q']; truth = {'minilm': T['minilm'], 'blink-8M': T['blink-8M_centered'], 'potion-base-8M': T['potion-base-8M_centered']}
def share(a, b, ka, kb): return float(np.mean([len(np.intersect1d(x[:ka], y[:kb])) / ka for x, y in zip(a, b)]) * 100)
# MiniLM topic groups (spherical k-means, 8 groups) and their distinctive words
X = np.empty((N, 384), np.float32); a = 0
for f in sorted(glob.glob('/data/embeddings/fineweb-edu-sample-10BT-chunked-120-all-MiniLM-L6-v2/train/*.npy')):
    x = np.memmap(f, np.float32, 'r').reshape(-1, 384)[:N - a]; X[a:a + len(x)] = x; a += len(x)
    if a >= N: break
km = MiniBatchKMeans(G, batch_size=65536, n_init=3, random_state=0, max_iter=200).fit(X[np.random.default_rng(0).choice(N, 400_000, replace=False)]); lab = km.predict(X).astype(np.uint8); del X
order = np.argsort(-np.bincount(lab, minlength=G)); lab = np.argsort(order)[lab].astype(np.uint8)  # group 0 = largest
strip = re.compile(r'^\[CLS\]\s*|\s*\[SEP\]$'); texts = []
for c in sorted(glob.glob('/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/*.parquet')):
    texts += pq.read_table(c, columns=['chunk_text'])['chunk_text'].to_pylist()[:N - len(texts)]
    if len(texts) >= N: break
rng = np.random.default_rng(1); samp = np.sort(rng.choice(N, 60_000, replace=False)); word = re.compile(r'[a-z]{4,}')
df = [Counter() for _ in range(G)]; tot = Counter()
for i in samp:
    ws = set(word.findall(texts[i])); df[lab[i]].update(ws); tot.update(ws)
names = []
for g in range(G):
    n_g = int((lab[samp] == g).sum()); sc = {w: (c / n_g) / ((tot[w] - c + 5) / (len(samp) - n_g)) for w, c in df[g].items() if c >= 0.02 * n_g}
    names.append(', '.join(sorted(sc, key=sc.get, reverse=True)[:4]))
rec = dict(rows=N, queries=len(q), groups=[dict(id=g, share=float((lab == g).mean() * 100), words=names[g]) for g in range(G)], maps={}, knn_recall={})
for s in truth:
    z = np.load(f'{O}/{s}-knn15.npz')['idx'][q]; rec['knn_recall'][s] = float(np.mean([len(np.intersect1d(a_[a_ != i][:14], t[:14])) / 14 for a_, t, i in zip(z, truth[s], q)]) * 100)
    for dim in (3, 2):
        Y = np.load(f'{O}/{s}-umap{dim}d.f32.npy'); d2 = ((Y[q][:, None, :] - Y[None, :, :]) ** 2).sum(-1) if False else None
        ids = np.empty((len(q), 2000), np.int64)
        for b in range(0, len(q), 256):
            Q = Y[q[b:b + 256]]; D = (Q ** 2).sum(1)[:, None] - 2 * Q @ Y.T + (Y ** 2).sum(1)[None]; D[np.arange(len(Q)), q[b:b + 256]] = np.inf
            p = np.argpartition(D, 2000, axis=1)[:, :2000]; ids[b:b + 256] = np.take_along_axis(p, np.argsort(np.take_along_axis(D, p, 1), axis=1), 1)
        rec['maps'][f'{s} {dim}D'] = dict(own={k: share(truth[s], ids, k, k) for k in (15, 100, 400, 2000)}, minilm15_within={k: share(truth['minilm'], ids, 15, k) for k in (15, 100, 2000)},
                                         same_group_15=float((lab[ids[:, :15]] == lab[q][:, None]).mean() * 100))
        print(s, dim, rec['maps'][f'{s} {dim}D'], flush=True)
        lo, hi = np.percentile(Y, 0.002, axis=0), np.percentile(Y, 99.998, axis=0); c = (lo + hi) / 2; U = np.clip((Y - c) / (hi - lo).max() + 0.5, 0, 1)
        (U * 65535).astype(np.uint16).tofile(f'{S}/{s}-{dim}d.u16')
rec['same_group_chance'] = float(sum((g['share'] / 100) ** 2 for g in rec['groups']) * 100)
lab.tofile(f'{S}/group.u8'); Ym = np.fromfile(f'{S}/minilm-3d.u16', np.uint16).reshape(N, 3); (Ym >> 8).astype(np.uint8).tofile(f'{S}/minilm-pos.u8')
hs = np.sort(rng.choice(N, 40_000, replace=False)); hs.astype(np.uint32).tofile(f'{S}/hover-rows.u32'); json.dump([strip.sub('', texts[i])[:220] for i in hs], open(f'{S}/hover-text.json', 'w'))
json.dump(rec, open(f'{W}/maps.json', 'w'), indent=1); json.dump(rec, open(f'{S}/maps.json', 'w')); print(json.dumps(rec['groups']), rec['knn_recall'], rec['same_group_chance'], 'DONE', flush=True)
