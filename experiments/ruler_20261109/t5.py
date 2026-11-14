"""Part G, T5: someone else's vectors through T1's client file.

Sets: the MiniLM Common Corpus embeddings (science, government, culture, web, code; Latin, Danish and Cebuano as
far-out cases), every row (all are at most 50K). Exact duplicates of population rows are found with the benchmark's
own digest (BLAKE2b-128 over the stored float32 row bytes) against the T1 population's digests.

Client path (client): reads only g/t1/client-k<b>/ (codes, positions, codebook, index.json) and fetches float16
centroid vectors by byte range (os.pread on vectors.f16, 768 bytes each): pq32 inner-product search over all codes
(faiss IndexPQ rebuilt from the file), shortlist 50, fetch, rerank, keep 15, micro_source10 at the file's positions.
Exact arm (gpu): exact float32 top-15 among the full centroid vectors (not something a client has).

  prep          digests, duplicates, the 2,000 sampled points per set
  gpu           exact top-15 at both counts for every set row; population truth (exact top 15 in the 84.7M population)
                and nearest-centroid cosine for the sampled points
  client <b>    the client path for every set row; bytes read and seconds per 1,000 points
  score <b>     per set and lookup: R1 measures inside the set (sampled points as queries, the set's other rows as
                references, all placed by the same lookup); share of the true 15 population neighbors among the 15
                nearest population points on the map; mean cosine to the nearest centroid
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import t1 as T1

OUT = T1.G / 't5'; NS = 2000; SEED = 20261114
SETS = ('science', 'government', 'culture', 'web', 'code', 'latin', 'danish', 'cebuano')
EMB = '/data/embeddings/common-corpus-{}-chunked-120-all-MiniLM-L6-v2/train/data-00000-of-00001.npy'


def raw(s):
    return np.load(EMB.format(s))


def unit(s):
    x = raw(s).astype(np.float32); n = np.linalg.norm(x, axis=1, keepdims=True); ok = n[:, 0] > 1e-6; return x[ok] / n[ok], np.flatnonzero(ok)


def prep():
    from experiments.ruler_20261109.t1_pop import isin16
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'prep.json').exists():
        print('done'); return
    I = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/identity')
    dig = np.load(I / 'vector-digests.v16.npy', mmap_mode='r'); d2g = np.load(T1.OUT / 'd2-global.i64.npy'); P = T1.pop()
    popd = np.ascontiguousarray(np.asarray(dig[np.sort(d2g[P])])).view(np.uint64).reshape(-1, 2); rec = {}
    for s in SETS:
        x = raw(s); assert x.dtype == np.float32 and x.shape[1] == 384
        h = np.frombuffer(b''.join(hashlib.blake2b(np.ascontiguousarray(r).tobytes(), digest_size=16).digest() for r in x), np.uint64).reshape(-1, 2)
        dup = isin16(h, popd); u, keep = unit(s); rng = np.random.default_rng(SEED + SETS.index(s))
        samp = np.sort(rng.choice(len(u), min(NS, len(u)), replace=False)); np.save(OUT / f'{s}-sample.npy', samp)
        rec[s] = dict(rows=int(len(x)), zero_rows=int(len(x) - len(u)), exact_duplicates_of_population_rows=int(dup.sum()), sampled=int(len(samp)))
        print(s, rec[s], flush=True)
    (OUT / 'prep.json').write_text(json.dumps(rec, indent=1))


def gpu():
    import torch
    from experiments.ruler_20261109 import d2
    if (OUT / 'gpu.json').exists():
        print('done'); return
    U = {s: unit(s)[0] for s in SETS}; Qs = np.concatenate([U[s][np.load(OUT / f'{s}-sample.npy')] for s in SETS]); rec = {}
    g = T1.lease('t5'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for b in T1.BITS:
            Ct = torch.from_numpy(T1.unit_centroids(b)).cuda(); blk = 512 if b == 21 else 4096
            for s in SETS:
                x = torch.from_numpy(U[s]).cuda(); I = []; c1 = []
                for a in range(0, len(x), blk):
                    v, i = torch.topk(x[a:a + blk] @ Ct.T, 15, dim=1); I.append(i.int().cpu().numpy()); c1.append(v[:, 0].cpu().numpy())
                np.save(OUT / f'{s}-top15-exact-k{b}.npy', np.concatenate(I)); np.save(OUT / f'{s}-cos1-k{b}.npy', np.concatenate(c1))
            del Ct; torch.cuda.empty_cache()
        # population truth for the sampled points, one pass in d2 order
        keep = np.zeros(T1.N, bool); keep[T1.pop()] = True; rows = d2.Rows(); Qt = torch.from_numpy(Qs).cuda(); nq = len(Qs)
        tv = torch.full((nq, 15), -9.0, device='cuda'); ti = torch.zeros((nq, 15), dtype=torch.int64, device='cuda')
        for a, xh in T1._prefetch(rows, [(a, min(a + T1.CH, T1.N)) for a in range(0, T1.N, T1.CH)]):
            k = np.flatnonzero(keep[a:a + len(xh)])
            if not len(k):
                continue
            x = torch.from_numpy(xh[k]).cuda(); x /= x.norm(dim=1, keepdim=True); kd = torch.from_numpy(a + k).cuda()
            for q0 in range(0, nq, 2048):
                s_ = Qt[q0:q0 + 2048] @ x.T; v, i = torch.topk(torch.cat([tv[q0:q0 + 2048], s_], 1), 15, dim=1)
                old = torch.gather(ti[q0:q0 + 2048], 1, i.clamp(max=14)); ti[q0:q0 + 2048] = torch.where(i < 15, old, kd[(i - 15).clamp(min=0)]); tv[q0:q0 + 2048] = v; del s_
        np.savez(OUT / 'population-truth.npz', sims=tv.cpu().numpy(), d2=ti.cpu().numpy(), sets=np.repeat(np.arange(len(SETS)), [min(NS, len(U[s])) for s in SETS]))
        rec['gpu_seconds'] = time.monotonic() - t0
    finally:
        g.release()
    (OUT / 'gpu.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


class Client:
    """Everything a client holds: the client file, plus byte-range reads of float16 centroid vectors."""
    def __init__(self, b):
        import faiss
        from scipy.spatial import cKDTree
        d = T1.OUT / f'client-k{b}'; meta = json.loads((d / 'index.json').read_text()); K = meta['centroids']; self.read_file = 0
        codes = np.fromfile(d / 'codes.u8', np.uint8).reshape(K, 32); W = np.fromfile(d / 'positions.f32', np.float32).reshape(K, 3).astype(np.float64)
        cb = np.fromfile(d / 'codebook.f32', np.float32); self.read_file = sum((d / f).stat().st_size for f in ('codes.u8', 'positions.f32', 'codebook.f32', 'index.json'))
        ix = faiss.IndexPQ(384, 32, 8, faiss.METRIC_INNER_PRODUCT); faiss.copy_array_to_vector(cb, ix.pq.centroids); ix.is_trained = True
        faiss.copy_array_to_vector(codes.ravel(), ix.codes); ix.ntotal = K; self.ix = ix; self.W = W; self.tree = cKDTree(np.unique(W, axis=0))
        self.fd = os.open(d / 'vectors.f16', os.O_RDONLY); self.fetched = 0; self.fetches = 0

    def fetch(self, ids):
        out = np.empty((len(ids), 384), np.float32)
        for j, c in enumerate(ids):
            buf = os.pread(self.fd, 768, int(c) * 768); out[j] = np.frombuffer(buf, np.float16); self.fetched += 768; self.fetches += 1
        return out

    def place(self, x):
        from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
        _, S = self.ix.search(x, 50); out = np.empty((len(x), 3)); I15 = np.empty((len(x), 15), np.int64)
        for r in range(len(x)):
            V = self.fetch(S[r]); o = np.argsort(-(V @ x[r]), kind='stable')[:15]; I15[r] = S[r][o]
            loc = S[r][o]; Vl = V[o]; z = (Vl - x[r]).astype(np.float64); gram = (z @ z.T)[TRI[0], TRI[1]].astype(np.float32)[None]
            c0 = self.W[loc[0]]; radius = .45 * self.tree.query(c0, k=2)[0][1]
            out[r] = c0 + radius * source_chart(gram, self.W[loc][None], np.ones((1, 15), bool), .1)[0]
        return out, I15


def client(b):
    import faiss
    b = int(b); faiss.omp_set_num_threads(8); rec = {}
    for s in SETS:
        p = OUT / f'{s}-client-k{b}.npz'
        if p.exists():
            continue
        x, _ = unit(s); cl = Client(b); t = time.monotonic(); Y, I = cl.place(x); dt = time.monotonic() - t
        np.savez(p, pos=Y.astype(np.float32), top15=I.astype(np.int32))
        rec[s] = dict(points=int(len(x)), seconds_per_1000=1000 * dt / len(x), client_file_bytes=cl.read_file, fetched_bytes_per_point=cl.fetched / len(x), preads_per_point=cl.fetches / len(x))
        print('client', b, s, rec[s], flush=True)
    p = OUT / f'client-k{b}.json'; old = json.loads(p.read_text()) if p.exists() else {}; old.update(rec); p.write_text(json.dumps(old, indent=1))


def exact_positions(s, b):
    from experiments.ruler_20261109 import e1 as E1
    from scipy.spatial import cKDTree
    x, _ = unit(s); I = np.load(OUT / f'{s}-top15-exact-k{b}.npy'); W = T1.world(b); V = T1.unit_centroids(b)
    return E1.place_global(I, lambda r: x[r], W, V, cKDTree(np.unique(W, axis=0)))


def score(b):
    from scipy.spatial import cKDTree
    from basemap.ruler import score as S
    b = int(b); out = OUT / f'score-k{b}.json'; rec = json.loads(out.read_text()) if out.exists() else {}
    pt = np.load(OUT / 'population-truth.npz'); lay = np.load(T1.OUT / f'layer-k{b}.f32.npy', mmap_mode='r'); P = T1.pop()
    tree = cKDTree(np.asarray(lay[P], np.float64), balanced_tree=False); off = 0
    for si, s in enumerate(SETS):
        x, _ = unit(s); samp = np.load(OUT / f'{s}-sample.npy'); n_all = len(samp)
        if len(x) - len(samp) < 2000:  # small set (Cebuano): keep 2,000 rows as references so the scorer's 2,000 random references exist
            samp = samp[:len(x) - 2000]
        n = len(samp); rest = np.setdiff1d(np.arange(len(x)), samp)
        truth_pop = pt['d2'][off:off + n]; sims_pop = pt['sims'][off:off + n]; off += n_all
        for lk in ('exact', 'd50'):
            key = f'{s}-{lk}'
            if key in rec:
                continue
            Y = exact_positions(s, b) if lk == 'exact' else np.load(OUT / f'{s}-client-k{b}.npz')['pos'].astype(np.float64)
            # inside the set: sampled points as queries, the other rows as references
            ctx_dir = OUT / 'context' / s; tiers = (len(rest),)
            if not (ctx_dir / f'context-{len(rest)}.npz').exists():
                S.build_context(x[samp], x[rest], rest.astype(np.int64), tiers, ctx_dir, threads=8)
            ctx = dict(np.load(ctx_dir / f'context-{len(rest)}.npz'))
            truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(n, len(rest), np.int64), cutoff=ctx['cutoff'],
                         meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
            res, _ = S.score_map(Y[samp], Y[rest], rest.astype(np.int64), (10**9 + samp).astype(np.int64), truth, ctx, x[samp], x[rest], None, None)
            # against the 100M population
            _, nb = tree.query(Y[samp], k=15, workers=8); nb_d2 = P[nb]
            share = np.mean([len(set(a.tolist()) & set(t.tolist())) / 15 for a, t in zip(nb_d2, truth_pop)])
            c1 = np.load(OUT / f'{s}-cos1-k{b}.npy')
            rec[key] = dict(set=s, lookup=lk, points=int(len(x)), sampled=n, **{k: float(np.nanmean(res[k])) for k in ('B15', 'B2000', 'in_top_0.1%', 'in_top_1%', 'R0.1%', 'R1%')},
                            population_true15_among_map15=float(share), population_nearest_cosine=float(sims_pop[:, 0].mean()), mean_cosine_nearest_centroid=float(c1.mean()))
            print(json.dumps(rec[key]), flush=True); out.write_text(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
