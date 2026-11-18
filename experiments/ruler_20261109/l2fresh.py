"""Part L, L2: one frozen recipe with no network, on embeddings the ruler has never used.

  freeze                     l/l2/recipe.json, before any fresh vector is read
  roles <space>              GPU: 4,096 dev queries + 2,000 lookup-check rows drawn uniformly; population = every other row
                             whose vector is not a query's (exact bytes) and whose cosine to every query is <= 0.999
  truth <space>              GPU: exact top 0.1% ids and the top 1% threshold of every query over the population
  fit <space> <b>            env/emeans, GPU: spherical e-means, 3 epochs, streamed (j.fit's rule), on the population
  search <space>             GPU: exact top 15 at the finest level for every population row; parents (30 nearest coarser
                             centroids) for the chain; the queries' and check rows' lookup (pq32 shortlist 50, f16 rerank;
                             pq64 if pq32 finds < 80% of the exact 15 on the check rows)
  top <space>                cuML env, GPU: the frozen top (cuML UMAP of the 2^15 centroids, seed 0)
  place <space>              pinned env, CPU: chain 2^18 against 2^15, finest against 2^18, every row by micro_source10
  score <space> <map>        GPU: wider score, shares at 0.1% / 1%, B15 (per language on the multilingual space)
  netref <space>             pinned env, GPU: the network-topped reference (T2's recipe on 6M population rows)
  yard <space>               L1's yardstick on a 4M sample of the space
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'l' / 'l2'
E = Path('/data/embeddings')
SPACES = {
    'fineweb-jina': dict(dir=E / 'fineweb-edu-sample-10BT-chunked-500-jina-v5-nano' / 'train', glob='*.npy', dim=768),
    'jina30m': dict(dir=E / 'jina30m-multilingual-v1' / 'train', glob='*.npy', dim=768),
    'wiki-minilm': dict(dir=E / 'wikipedia-en-chunked-120-all-MiniLM-L6-v2' / 'train', glob='*.npy', dim=384),
    'laion': dict(h5=E / 'laion2b-en-clip768v2-sisap' / 'laion2B-en-clip768v2-n=30M.h5', key='emb', dim=768),
}
KS = (15, 100, 400, 2000, 10000); NQ = 4096; NCHECK = 2000; SEED = 20261118


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sd(s):
    p = OUT / s; p.mkdir(parents=True, exist_ok=True); return p


def lease(tag):
    from experiments.ruler_20261109.t2 import lease as Lz
    return Lz(f'l2-{tag}')


# ---------------------------------------------------------------- the frozen recipe
def freeze():
    p = OUT / 'recipe.json'
    if p.exists():
        print('frozen', json.loads(p.read_text())['frozen_utc']); return
    OUT.mkdir(parents=True, exist_ok=True)
    rec = dict(frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), read_before_freezing='row counts, dimensions and dtypes only (l/l0-spaces.json); no vector',
        levels=dict(method='spherical e-means (faiss.contrib.e_means), 3 epochs, streamed in 65,536-row blocks (j.fit / H2 rule)', coarse=[15, 18],
                    finest='2^round(log2(population / 40)); fitted in parts if a flat fit does not fit the GPU'),
        top=dict(rule="L1's named top if it needs no trained network; otherwise cuML UMAP of the 2^15 centroids, seed 0",
                 as_frozen='cuML 25.02 UMAP of the 2^15 centroids: 3D, 15 neighbors, min_dist 0.1, cosine, spectral init, random_state 0 (exact kNN). Frozen 2026-11-18 after L1 scored its MiniLM tops (B1): no network-free top passes L1, because none reaches the share-at-1% line on MiniLM (needs >= 21.45, best 19.7; the pass needs both spaces), so L1 names no network-free top and the fallback is used. umap-fresh-s0 scored 97.5 / 89.0 / 76.7 / 57.4 / 32.5 on MiniLM.'),
        chain=dict(parents=15, radius=.45, rule='each finer centroid against its 15 nearest centroids of the next coarser level, micro_source10 (J1)'),
        points='exact float32 top 15 at the finest level for every population row, micro_source10 (radius 0.45)',
        lookup=dict(rule='pq32 shortlist of 50 + float16 rerank; if it finds < 80% of the exact 15 on 2,000 held-out rows, pq64', pq_training='500,000 population rows, seeded'),
        roles=dict(queries=NQ, check_rows=NCHECK, draw='uniform over all rows, numpy default_rng(20261118)', exclusion='every row whose vector bytes equal a query\'s or whose cosine to a query > 0.999 leaves the population; nothing sealed exists or is created'),
        scores=dict(wide=list(KS), shares=['0.1%', '1%'], B15=True, by_language='jina30m only, from the file name of the query row'),
        references=dict(network_chain="the same chain with T2's network (6M population rows, width 2048, 3D, 650,874 updates) at the top, spaces 1 and 2", yardstick="L1's, on a 4M sample"),
        pass_line='within 2 points of the network-topped chain at 15, 100, 400 and 2,000 (where run), and wider score at 15 >= 90', no_tuning=True)
    p.write_text(json.dumps(rec, indent=1)); print(rec)


# ---------------------------------------------------------------- readers
class Space:
    def __init__(self, s):
        c = SPACES[s]; self.s = s; self.dim = c['dim']
        if 'h5' in c:
            import h5py
            self.h5 = h5py.File(c['h5'], 'r')[c['key']]; self.n = self.h5.shape[0]; self.files = None
        else:
            self.files = sorted(c['dir'].glob(c['glob'])); self.arr = [np.load(f, mmap_mode='r') for f in self.files]
            self.start = np.r_[0, np.cumsum([len(a) for a in self.arr])]; self.n = int(self.start[-1])

    def read(self, a, b):
        """Unit float32 rows a..b."""
        if self.files is None:
            x = np.asarray(self.h5[a:b], np.float32)
        else:
            out = []; i = int(np.searchsorted(self.start, a, side='right') - 1)
            while a < b:
                e = min(b, int(self.start[i + 1])); out.append(np.asarray(self.arr[i][a - self.start[i]:e - self.start[i]], np.float32)); a = e; i += 1
            x = np.concatenate(out) if len(out) > 1 else out[0]
        nr = np.linalg.norm(x, axis=1, keepdims=True); return x / np.maximum(nr, 1e-12), nr[:, 0]

    def raw(self, idx):
        idx = np.sort(np.asarray(idx)); return np.concatenate([self.read(int(i), int(i) + 1)[0] for i in idx]) if len(idx) < 50000 else None

    def lang(self, rows):
        if self.s != 'jina30m':
            return None
        names = [f.name.rsplit('-', 1)[0] for f in self.files]; fi = np.searchsorted(self.start, rows, side='right') - 1; return np.array([names[i] for i in fi])


class Pop:
    """The population (rows.npy order) as unit float32."""
    def __init__(self, s):
        self.sp = Space(s); self.rows = np.load(sd(s) / 'rows.npy'); self.n = len(self.rows); self.dim = self.sp.dim
        self.skip = np.load(sd(s) / 'out.npy')                              # sorted rows not in the population

    def read(self, a, b):
        """Population positions a..b: read the covering raw range once and drop the excluded rows."""
        lo, hi = int(self.rows[a]), int(self.rows[b - 1]) + 1; x, _ = self.sp.read(lo, hi); keep = self.rows[a:b] - lo; return x[keep]

    def __getitem__(self, idx):
        idx = np.sort(np.asarray(idx)); out = np.empty((len(idx), self.dim), np.float32)
        for k, p in enumerate(idx):
            out[k] = self.sp.read(int(self.rows[p]), int(self.rows[p]) + 1)[0]
        return out


# ---------------------------------------------------------------- roles (GPU)
def roles(s):
    import torch
    if (sd(s) / 'roles.json').exists():
        print('done'); return
    sp = Space(s); n = sp.n; rng = np.random.default_rng(SEED); draw = rng.choice(n, NQ + NCHECK, replace=False); q = np.sort(draw[:NQ]); chk = np.sort(draw[NQ:])
    Q = np.concatenate([sp.read(int(i), int(i) + 1)[0] for i in q]); C = np.concatenate([sp.read(int(i), int(i) + 1)[0] for i in chk])
    raw = lambda i: np.asarray(sp.h5[int(i)] if sp.files is None else sp.arr[int(np.searchsorted(sp.start, i, side='right') - 1)][int(i - sp.start[np.searchsorted(sp.start, i, side='right') - 1])])
    qd = {hashlib.blake2b(raw(i).tobytes(), digest_size=16).digest() for i in q}
    g = lease(f'roles-{s}'); t0 = time.monotonic(); dup = []; same = []; zero = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Q).cuda(); CH = 1 << 20
        for a in range(0, n, CH):
            x, nr = sp.read(a, min(n, a + CH)); zero += (np.flatnonzero(nr == 0) + a).tolist(); xt = torch.from_numpy(x).cuda()
            for c in range(0, len(xt), 262144):
                m = ((Qt @ xt[c:c + 262144].T) > 0.999).any(0); hit = torch.nonzero(m)[:, 0].cpu().numpy() + a + c; dup += hit.tolist()
            if (a // CH) % 8 == 0:
                log('roles', s, a, n, round(time.monotonic() - t0), 's')
    finally:
        g.release()
    cand = np.array(sorted(set(dup) - set(q.tolist())), np.int64)
    for i in cand:  # exact-bytes duplicates of a query (cosine > 0.999 catches them too; recorded separately)
        if hashlib.blake2b(raw(i).tobytes(), digest_size=16).digest() in qd:
            same.append(int(i))
    out = np.unique(np.r_[q, chk, cand, np.array(zero, np.int64)]).astype(np.int64); keep = np.ones(n, bool); keep[out] = False; rows = np.flatnonzero(keep)
    np.save(sd(s) / 'rows.npy', rows); np.save(sd(s) / 'out.npy', out); np.save(sd(s) / 'queries.npy', q); np.save(sd(s) / 'check.npy', chk)
    np.save(sd(s) / 'queries.f32.npy', Q); np.save(sd(s) / 'check.f32.npy', C)
    rec = dict(space=s, rows_total=int(n), queries=NQ, check_rows=NCHECK, cosine_over_0999=int(len(cand)), exact_bytes_equal=len(same), zero_norm=len(zero),
               population=int(len(rows)), gpu_seconds=time.monotonic() - t0, langs=(dict(zip(*np.unique(sp.lang(q), return_counts=True))) if s == 'jina30m' else None))
    if rec['langs']:
        rec['langs'] = {k: int(v) for k, v in rec['langs'].items()}
    (sd(s) / 'roles.json').write_text(json.dumps(rec, indent=1)); log('roles', rec)


def truth(s):
    import torch
    if (sd(s) / 'true-top.i32.npy').exists():
        print('done'); return
    pop = Pop(s); n = pop.n; ntop = n // 1000; Qt = torch.from_numpy(np.load(sd(s) / 'queries.f32.npy')).cuda(); NB = 1 << 16; CH = 1 << 20
    g = lease(f'truth-{s}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        tv = torch.full((NQ, ntop), -9.0, device='cuda'); ti = torch.zeros((NQ, ntop), dtype=torch.int32, device='cuda'); hist = torch.zeros((NQ, NB), dtype=torch.int64, device='cuda')
        for a in range(0, n, CH):
            x = torch.from_numpy(pop.read(a, min(n, a + CH))).cuda(); ids = torch.arange(a, a + len(x), device='cuda', dtype=torch.int32)
            for q0 in range(0, NQ, 256):
                sm = Qt[q0:q0 + 256] @ x.T; b = ((sm.clamp(-1, 1) + 1) / 2 * (NB - 1)).long(); hist[q0:q0 + 256].scatter_add_(1, b, torch.ones_like(b))
                v, i = torch.topk(torch.cat([tv[q0:q0 + 256], sm], 1), ntop, dim=1); del sm, b
                old = torch.gather(ti[q0:q0 + 256], 1, i.clamp(max=ntop - 1)); new = ids[(i - ntop).clamp(min=0)]
                ti[q0:q0 + 256] = torch.where(i < ntop, old, new); tv[q0:q0 + 256] = v
            if (a // CH) % 8 == 0:
                log('truth', s, a, n, round(time.monotonic() - t0), 's')
        cum = torch.cumsum(hist.flip(1), 1); k1 = n // 100; bb = torch.argmax((cum >= k1).int(), 1); thr1 = 2 * (NB - 1 - bb).float() / (NB - 1) - 1
        np.save(sd(s) / 'true-thr1.npy', thr1.cpu().numpy()); np.save(sd(s) / 'true-top.i32.npy', ti.cpu().numpy())
    finally:
        g.release()
    (sd(s) / 'truth.json').write_text(json.dumps(dict(population=n, ntop=ntop, thr1='histogram, 65,536 bins on [-1,1] (T1 rule)', gpu_seconds=time.monotonic() - t0), indent=1))


# ---------------------------------------------------------------- levels (env/emeans)
def finest(s):
    return int(round(np.log2(len(np.load(sd(s) / 'rows.npy', mmap_mode='r')) / 40)))


def fit(s, b):
    import torch, queue, threading
    from faiss.contrib.e_means import Emeans
    b = int(b); k = 1 << b; d = sd(s) / f'level{b}'; d.mkdir(exist_ok=True)
    if (d / 'centroids.npy').exists():
        print('done'); return
    pop = Pop(s); n = pop.n; BLOCK = 65536; S = SEED + b; rng = np.random.default_rng(S); init = np.sort(rng.choice(n, k, replace=False)); start = pop[init]
    nblk = (n + BLOCK - 1) // BLOCK; rs = np.random.default_rng(S + 7)

    def blocks(order, depth=4):
        q = queue.Queue(depth); end = object()
        def work():
            for j in order:
                a = int(j) * BLOCK; x = pop.read(a, min(n, a + BLOCK)); q.put(x[rs.permutation(len(x))])
            q.put(end)
        threading.Thread(target=work, daemon=True).start()
        while (x := q.get()) is not end:
            yield x
    g = lease(f'fit-{s}-{b}'); t = time.monotonic(); rec = dict(space=s, k=k, rows=n, epochs=3, seed=S, spherical=True, streamed=True)
    try:
        torch.cuda.reset_peak_memory_stats(); em = Emeans(pop.dim, k, nepochs=3, seed=S, spherical=True); em.begin(n, torch.from_numpy(start).cuda()); del start
        B = int(em.recipe['batch_size']); P = 1 << 18
        for e, nrows in enumerate(em.recipe['epoch_rows']):
            fed = 0; inb = 0; buf = []
            for x in blocks(rng.permutation(nblk)):
                buf.append(x)
                while buf and fed < nrows:
                    cur = np.concatenate(buf) if len(buf) > 1 else buf[0]; buf = []
                    take = min(B - inb, nrows - fed, len(cur), P); piece, rest = cur[:take], cur[take:]
                    r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece)).cuda()); inb += take; fed += take
                    if inb == B or fed == nrows:
                        em.update(r); inb = 0
                    if len(rest):
                        buf = [rest]
                if fed >= nrows:
                    break
            em.end_epoch(); log('fit', s, b, 'epoch', e, round(time.monotonic() - t), 's')
        C = em.finalize(); torch.cuda.synchronize(); rec.update(wall_seconds=time.monotonic() - t, peak_bytes=int(torch.cuda.max_memory_allocated()))
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(d / 'centroids.npy', C); (d / 'fit.json').write_text(json.dumps(rec, indent=1)); log('fit', rec)


def fitall(s):
    for b in (15, 18, finest(s)):
        fit(s, b)


def cent(s, b):
    return np.load(sd(s) / f'level{int(b)}' / 'centroids.npy')


# ---------------------------------------------------------------- search (GPU)
def search(s):
    import torch, faiss
    if (sd(s) / 'search.json').exists():
        print('done'); return
    pop = Pop(s); n = pop.n; bf = finest(s); Vf = cent(s, bf); C18 = cent(s, 18); C15 = cent(s, 15); CH = 1 << 20
    g = lease(f'search-{s}'); t0 = time.monotonic(); rec = dict(finest=bf)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ft = torch.from_numpy(Vf).cuda(); blk = max(256, (1 << 30) // len(Vf))
        top = np.lib.format.open_memmap(sd(s) / f'top15-{bf}.i32.npy', 'w+', np.int32, (n, 15))
        for a in range(0, n, CH):
            x = torch.from_numpy(pop.read(a, min(n, a + CH))).cuda()
            top[a:a + len(x)] = torch.cat([torch.topk(x[c:c + blk] @ Ft.T, 15, dim=1).indices.int() for c in range(0, len(x), blk)]).cpu().numpy()
            if (a // CH) % 8 == 0:
                log('search', s, a, n, round(time.monotonic() - t0), 's')
        top.flush(); del top, Ft, x; torch.cuda.empty_cache(); rec['top15_seconds'] = time.monotonic() - t0

        def knn(A, B_, k):  # the right-hand matrix goes to the GPU once per call, not once per 4,096-row chunk
            Bt = torch.from_numpy(np.ascontiguousarray(B_)).cuda()
            out = torch.cat([torch.topk(torch.from_numpy(np.ascontiguousarray(A[c:c + 4096])).cuda() @ Bt.T, k, dim=1).indices for c in range(0, len(A), 4096)]).cpu().numpy()
            del Bt; torch.cuda.empty_cache(); return out
        np.save(sd(s) / 'par-18-15.i32.npy', knn(C18, C15, 30).astype(np.int32)); np.save(sd(s) / f'par-{bf}-18.i32.npy', knn(Vf, C18, 30).astype(np.int32))
        Q = np.load(sd(s) / 'queries.f32.npy'); Ck = np.load(sd(s) / 'check.f32.npy')
        np.save(sd(s) / 'q-exact.i32.npy', knn(Q, Vf, 15).astype(np.int32)); ex_c = knn(Ck, Vf, 15)
        # lookup: pq32 on 500K population rows, shortlist 50 by the decoded centroids, float16 rerank
        rng = np.random.default_rng(SEED + 1); tr = pop[np.sort(rng.choice(n, 500000, replace=False))]; res = {}
        for m in (32, 64):
            ix = faiss.IndexPQ(pop.dim, m, 8, faiss.METRIC_INNER_PRODUCT); faiss.omp_set_num_threads(16); ix.train(tr); Dpq = ix.sa_decode(ix.sa_encode(Vf)).astype(np.float32)
            Vh = Vf.astype(np.float16).astype(np.float32)
            def d50(X):
                S = knn(X, Dpq, 50); sim = np.einsum('bd,bkd->bk', X, Vh[S]); o = np.argsort(-sim, axis=1, kind='stable')[:, :15]; return np.take_along_axis(S, o, 1)
            got = d50(Ck); res[m] = float(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(got, ex_c)])); faiss.write_index(ix, str(sd(s) / f'pq{m}.faiss'))
            np.save(sd(s) / f'q-d50-pq{m}.i32.npy', d50(Q).astype(np.int32))
            if m == 32 and res[32] >= 0.8:
                break
        rec.update(lookup_exact15_found=res, lookup='pq32' if res[32] >= 0.8 else 'pq64', gpu_seconds=time.monotonic() - t0)
    finally:
        g.release()
    (sd(s) / 'search.json').write_text(json.dumps(rec, indent=1)); log('search', rec)


# ---------------------------------------------------------------- top (cuML env) and placement (pinned env)
def top(s):
    from cuml.manifold import UMAP
    p = sd(s) / 'top-15.npy'
    if p.exists():
        print('done'); return
    from experiments.ruler_20261109.j_umap import lease as Lz
    g = Lz(f'l2-top-{s}'); t = time.monotonic()
    try:
        Y = UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', random_state=0, init='spectral').fit_transform(cent(s, 15))
    finally:
        g.release()
    np.save(p, np.asarray(Y, np.float64)); (sd(s) / 'top-15.json').write_text(json.dumps(dict(impl='cuML 25.02 UMAP', seed=0, seconds=time.monotonic() - t), indent=1))


def world(s, topname='top-15'):
    from experiments.ruler_20261109 import j1
    p = sd(s) / f'world-{topname}.npz'
    if p.exists():
        z = np.load(p); return z['W'], {int(k[1:]): z[k] for k in z.files if k.startswith('l')}
    bf = finest(s); lv = {15: np.load(sd(s) / f'{topname}.npy').astype(np.float64)}
    lv[18] = j1.step_place(cent(s, 18), cent(s, 15), lv[15], np.load(sd(s) / 'par-18-15.i32.npy'), .45, 15)
    lv[bf] = j1.step_place(cent(s, bf), cent(s, 18), lv[18], np.load(sd(s) / f'par-{bf}-18.i32.npy'), .45, 15)
    np.savez(p, W=lv[bf], **{f'l{b}': v for b, v in lv.items()}); return lv[bf], lv


def place(s, topname='top-15'):
    from experiments.ruler_20261109 import t3
    p = sd(s) / f'layer-{topname}.f32.npy'
    if p.exists():
        print('done'); return
    t = time.monotonic(); W, _ = world(s, topname); bf = finest(s); pop = Pop(s); I = np.load(sd(s) / f'top15-{bf}.i32.npy', mmap_mode='r')
    R = t3.place_all(I, lambda r: pop.read(int(r[0]), int(r[-1]) + 1), W, cent(s, bf), {}); assert np.isfinite(R).all(); np.save(p, R.astype(np.float32))
    lk = json.loads((sd(s) / 'search.json').read_text())['lookup']; Q = np.load(sd(s) / 'queries.f32.npy')
    from experiments.ruler_20261109 import f1 as F1
    q = t3.place_all(np.load(sd(s) / f'q-d50-{lk}.i32.npy'), lambda r: Q[r], W, F1.f16(cent(s, bf)), {}); np.save(sd(s) / f'query-{topname}.npy', q.astype(np.float32))
    (sd(s) / f'place-{topname}.json').write_text(json.dumps(dict(rows=pop.n, wall_seconds=time.monotonic() - t, threads=t3.THREADS, lookup=lk), indent=1)); log('place', s, topname, time.monotonic() - t)


# ---------------------------------------------------------------- score (GPU)
def score(s, topname='top-15'):
    """wide@k, B15, share at 0.1% (map pass, 8 queries at a time against every row); share at 1% (one vector stream)."""
    import torch
    p = sd(s) / f'score-{topname}.json'
    if p.exists():
        print('done'); return
    true = np.load(sd(s) / 'true-top.i32.npy', mmap_mode='r'); thr1 = np.load(sd(s) / 'true-thr1.npy'); pop = Pop(s); n = pop.n; K = n // 1000; K1 = n // 100
    g = lease(f'score-{s}-{topname}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; R = torch.from_numpy(np.load(sd(s) / f'layer-{topname}.f32.npy')).cuda(); Q = torch.from_numpy(np.load(sd(s) / f'query-{topname}.npy')).cuda()
        wide = np.zeros((NQ, len(KS)), np.float32); r01 = np.zeros(NQ, np.float32); b15 = np.zeros(NQ, np.float32); mthr = torch.zeros(NQ, device='cuda'); B = 8
        for q0 in range(0, NQ, B):
            d = ((Q[q0:q0 + B, None, :] - R[None]) ** 2).sum(-1); v, i = torch.topk(d, K, dim=1, largest=False); mthr[q0:q0 + B] = torch.kthvalue(d, K1, dim=1).values; del d
            tb = torch.from_numpy(np.asarray(true[q0:q0 + B])).cuda()
            for j in range(len(i)):
                hit = torch.isin(i[j], tb[j]); c = torch.cumsum(hit.float(), 0)
                wide[q0 + j] = [float(c[k - 1]) / k for k in KS]; r01[q0 + j] = float(c[-1]) / K; b15[q0 + j] = float(torch.isin(i[j, :15], tb[j, :15]).float().mean())
        Qv = torch.from_numpy(np.load(sd(s) / 'queries.f32.npy')).cuda(); T1 = torch.from_numpy(thr1).cuda(); both = torch.zeros(NQ, dtype=torch.int64, device='cuda'); tc = torch.zeros(NQ, dtype=torch.int64, device='cuda')
        for a in range(0, n, 1 << 20):
            x = torch.from_numpy(pop.read(a, min(n, a + (1 << 20)))).cuda()
            for c in range(0, len(x), 131072):
                tm = (Qv @ x[c:c + 131072].T) >= T1[:, None]; tc += tm.sum(1); r = R[a + c:a + c + len(tm[0])]
                d = (Q[:, None, 0] - r[None, :, 0]) ** 2 + (Q[:, None, 1] - r[None, :, 1]) ** 2 + (Q[:, None, 2] - r[None, :, 2]) ** 2; both += (tm & (d <= mthr[:, None])).sum(1); del d, tm
        r1 = (both.cpu().numpy() / np.maximum(tc.cpu().numpy(), 1)).astype(np.float32); sec = time.monotonic() - t0
    finally:
        g.release()
    np.savez(sd(s) / f'score-{topname}.npz', wide=wide, r01=r01, b15=b15, r1=r1)
    rec = dict(space=s, map=topname, **{f'wide{k}': round(100 * float(wide[:, i].mean()), 2) for i, k in enumerate(KS)}, B15=round(100 * float(b15.mean()), 2), R01=round(100 * float(r01.mean()), 2), R1=round(100 * float(r1.mean()), 2), gpu_seconds=sec)
    lg = Space(s).lang(np.load(sd(s) / 'queries.npy'))
    if lg is not None:
        rec['by_language'] = {l: {**{f'wide{k}': round(100 * float(wide[lg == l, i].mean()), 1) for i, k in enumerate(KS)}, 'B15': round(100 * float(b15[lg == l].mean()), 1), 'R1': round(100 * float(r1[lg == l].mean()), 1), 'queries': int((lg == l).sum())} for l in np.unique(lg)}
    p.write_text(json.dumps(rec, indent=1)); log('score', rec)


# ---------------------------------------------------------------- the network-topped reference (T2's recipe, 6M rows)
def _t2(s):
    from experiments.ruler_20261109 import t2
    d = sd(s) / 'net'; (d / s).mkdir(parents=True, exist_ok=True); p = d / s / 'train6m.f32.npy'
    t2.T2 = d; t2.WIDTH = 2048; t2.tpath = lambda ds: p; t2.DIM[s] = Space(s).dim
    return t2, p


def netref(s):
    """T2's recipe (exact 15-NN fuzzy graph on 6M uniformly drawn population rows; width 2048, 3D, seed 42, 650,874
    updates); the network positions the 2^15 centroids, which top the same chain (top name 'net-15')."""
    t2, p = _t2(s)
    if not p.exists():
        pop = Pop(s); rng = np.random.default_rng(SEED + 6); sel = np.sort(rng.choice(pop.n, 6000000, replace=False)); X = np.lib.format.open_memmap(p, 'w+', np.float32, (6000000, pop.dim))
        for a in range(0, 6000000, 262144):
            lo, hi = int(sel[a]), int(sel[min(a + 262144, 6000000) - 1]) + 1; X[a:a + 262144] = pop.read(lo, hi)[sel[a:a + 262144] - lo]
        X.flush(); del X
    t2.graph(s, 6000000); t2.fit(s, 6000000)
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    fit = sd(s) / 'net' / s / 'fits' / t2.fname(s, 6000000); torch.set_num_threads(8); m = global_checkpoint(fit / 'model-u650874.pt', 'cpu')[0]
    np.save(sd(s) / 'net-15.npy', forward_global(m, np.asarray(cent(s, 15), np.float32)).astype(np.float64))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
