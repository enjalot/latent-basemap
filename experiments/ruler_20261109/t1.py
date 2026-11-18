"""Part G, T1: the 100M MiniLM map (the G6 design at Q1's population).

Row space: D2's 100M rows (the first 33,333,334 fineweb-edu, 33,333,333 RedPajama-V2 and 33,333,333 Pile rows
of the benchmark's ordered vector manifest), indexed 0..N-1 in that order ("d2 index"). Every stage writes in d2
order; the population and the tier permutation are masks and index arrays over it.

  search          GPU, one pass over all 100M: exact float32 top-15 among D2's 2^21 and 2^18 centroids, the
                  top-1 cosine, and F5's network position of every row. Zero rows get id -1.
  population      CPU: the benchmark's eligibility closure recomputed (t1_pop.py), minus the four plan rules,
                  intersected with D2's rows; tier permutation; manifest.
  ... (later stages appended below)
"""
import json, os, queue, sys, threading, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
G = ROOT / 'g'; OUT = G / 't1'
F5 = ROOT / 'f' / 'f5'
OVER = Path('/data/latent-basemap/ruler-20261109-overflow/d')
CENT = {21: OVER / 'd2-k2097152/centroids.npy', 18: OVER / 'd2-k262144/centroids.npy'}
N = 100000000; D = 384; CH = 1 << 20
MODEL = F5 / 'fit-minilm-A2000000-w2048-d3-s42/model-u650874.pt'
QNET = F5 / 'fit-minilm-A2000000-w2048-d3-s42/query.npy'
# Second build (T2's MiniLM N6 beat N2): T1_BUILD=n6 re-places the same population from the saved neighbor ids with N6.
# Its folder links the first build's network-independent inputs (population, tiers, neighbor ids, truth, query shortlists).
BUILD = os.environ.get('T1_BUILD', '')
if BUILD == 'n6':
    _F = G / 't2/minilm/fits/minilm-n6000000-w2048-d3-s42'; MODEL = _F / 'model-u650874.pt'; QNET = _F / 'query.npy'; OUT = G / 't1-n6'
    LINK = ('population-d2.u32.npy', 'tiers-d2.u32.npy', 'd2-global.i64.npy', 'dev-inside-d2.npy', 'top15-k21.i32.npy', 'top15-k18.i32.npy', 'cos1-k21.f16.npy', 'cos1-k18.f16.npy',
            'mass-k21.npy', 'mass-k18.npy', 'q-top15-exact-k21.npy', 'q-top15-exact-k18.npy', 'q-top50-pq32-k21.npy', 'q-top50-pq32-k18.npy', 'pq32.faiss', 'context', 'population.json', 'masses.json')
    OUT.mkdir(parents=True, exist_ok=True)
    for _n in LINK:
        if not (OUT / _n).exists():
            os.symlink(G / 't1' / _n, OUT / _n)


def lease(tag):
    from experiments.ruler_20261109.f5 import wait_gpu_free
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-t1-{tag}'); g.acquire(); wait_gpu_free(lease=g); return g


def unit_centroids(b):
    C = np.load(CENT[b]).astype(np.float32); n = np.linalg.norm(C, axis=1, keepdims=True); assert (n > 0).all(); return C / n


def _prefetch(rows, tasks, depth=3):
    q = queue.Queue(depth); done = object()
    def work():
        for a, b in tasks:
            q.put((a, rows.read(a, b)))
        q.put(done)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not done:
        yield x


def search(limit=None):
    """Exact top-15 at both centroid counts and the network position of every d2 row."""
    import torch
    from experiments.ruler_20261109 import d2
    from basemap.coarse.models import global_checkpoint, forward_global
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'search.json').exists():
        print('done'); return
    nrun = int(limit) if limit else N
    rows = d2.Rows(); zero = np.load(d2.OUT / 'd2-zero-rows.npy')
    mode = 'r+' if (OUT / 'top15-k21.i32.npy').exists() else 'w+'
    ids = {b: np.lib.format.open_memmap(OUT / f'top15-k{b}.i32.npy', mode=mode, dtype=np.int32, shape=(N, 15)) for b in (21, 18)}
    cos = {b: np.lib.format.open_memmap(OUT / f'cos1-k{b}.f16.npy', mode=mode, dtype=np.float16, shape=(N,)) for b in (21, 18)}
    pos = np.lib.format.open_memmap(OUT / 'network.f32.npy', mode=mode, dtype=np.float32, shape=(N, 3))
    prog = OUT / 'search-progress.json'; start = json.loads(prog.read_text())['next'] if prog.exists() and mode == 'r+' else 0
    tasks = [(a, min(a + CH, nrun)) for a in range(start, nrun, CH)]
    C = {b: unit_centroids(b) for b in (21, 18)}
    g = lease('search'); t0 = time.monotonic(); rec = dict(precision='float32 (allow_tf32=False)', chunks=len(tasks), start=start); chunk_s = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        Ct = {b: torch.from_numpy(C[b]).cuda() for b in C}; net, meta = global_checkpoint(MODEL, 'cuda'); assert meta['width'] == 2048 and meta['dimension'] == 3
        blk = {21: 512, 18: 4096}  # 512 x 2^21 x 4 B and 4096 x 2^18 x 4 B = 4.3 GB score blocks
        for a, xh in _prefetch(rows, tasks):
            tc = time.monotonic(); b_ = a + len(xh)
            x = torch.from_numpy(xh).cuda(); n = x.norm(dim=1, keepdim=True); ok = n[:, 0] > 1e-6; x = x / n.clamp(min=1e-12)
            for b in (21, 18):
                I = torch.empty((len(x), 15), dtype=torch.int32, device='cuda'); v1 = torch.empty(len(x), device='cuda')
                for c in range(0, len(x), blk[b]):
                    v, i = torch.topk(x[c:c + blk[b]] @ Ct[b].T, 15, dim=1); I[c:c + blk[b]] = i.int(); v1[c:c + blk[b]] = v[:, 0]
                I[~ok] = -1; v1[~ok] = 0
                ids[b][a:b_] = I.cpu().numpy(); cos[b][a:b_] = v1.cpu().numpy().astype(np.float16)
            xc = x.cpu().numpy(); okc = ok.cpu().numpy()
            p = np.zeros((len(xc), 3), np.float32); p[okc] = np.concatenate([forward_global(net, xc[okc][c:c + 131072]) for c in range(0, int(okc.sum()), 131072)])
            pos[a:b_] = p
            torch.cuda.synchronize(); chunk_s.append(time.monotonic() - tc)
            assert int((~okc).sum()) == int(((zero >= a) & (zero < b_)).sum())
            if len(chunk_s) % 5 == 0 or len(chunk_s) <= 3:
                for m in list(ids.values()) + list(cos.values()) + [pos]:
                    m.flush()
                prog.write_text(json.dumps(dict(next=b_)))
                el = time.monotonic() - t0; print('t1 search', b_, f'{el:.0f}s', f'chunk {chunk_s[-1]:.1f}s', f'forecast {el / (b_ - start) * (nrun - start) / 3600:.2f} h', flush=True)
        rec.update(wall_seconds=time.monotonic() - t0, chunk_seconds_median=float(np.median(chunk_s)), rows=nrun)
    finally:
        g.release()
    for m in list(ids.values()) + list(cos.values()) + [pos]:
        m.flush()
    prog.write_text(json.dumps(dict(next=nrun)))
    if nrun == N:
        (OUT / 'search.json').write_text(json.dumps(rec, indent=1))
    print('search', rec, flush=True)


# ---------------------------------------------------------------- after search and population
BITS = (21, 18)


def pop():
    return np.load(OUT / 'population-d2.u32.npy')


def tiers():
    return np.load(OUT / 'tiers-d2.u32.npy')


def tier_sizes():
    return (1000000, 4000000, 8000000, 32000000, int(len(tiers())))


def masses():
    """Assignment (top-1 of the exact search) of the population, masses, and the largest centroid's members."""
    P = pop(); rec = {}
    for b in BITS:
        ids = np.load(OUT / f'top15-k{b}.i32.npy', mmap_mode='r'); cos = np.load(OUT / f'cos1-k{b}.f16.npy', mmap_mode='r'); K = 1 << b
        lab = np.empty(len(P), np.int64); c1 = np.empty(len(P), np.float32)
        for a in range(0, len(P), 1 << 22):
            p = P[a:a + (1 << 22)]; lab[a:a + len(p)] = ids[p, 0]; c1[a:a + len(p)] = cos[p]
        assert (lab >= 0).all()
        mass = np.bincount(lab, minlength=K); np.save(OUT / f'mass-k{b}.npy', mass); occ = mass[mass > 0]; big = int(np.argmax(mass))
        np.save(OUT / f'largest-k{b}-members-d2.u32.npy', P[lab == big])
        g = lambda x: float((2 * np.arange(1, len(x) + 1) - len(x) - 1) @ np.sort(x.astype(float)) / (len(x) * x.sum()))
        rec[str(b)] = dict(centroids=K, population=int(len(P)), empty=int((mass == 0).sum()), median=float(np.median(occ)), mean=float(occ.mean()), p1=float(np.quantile(occ, .01)),
                           p99=float(np.quantile(occ, .99)), max=int(occ.max()), largest_centroid=big, gini=g(occ), mean_cosine_to_nearest=float(c1.mean()),
                           source=str(CENT[b]))
        print(b, rec[str(b)], flush=True)
    (OUT / 'masses.json').write_text(json.dumps(rec, indent=1))


def net_cpu(X):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    torch.set_num_threads(8); net = global_checkpoint(MODEL, 'cpu')[0]
    return np.concatenate([forward_global(net, X[a:a + 65536]) for a in range(0, len(X), 65536)])


def netpos():
    """The network position of every d2 row (GPU), for a build whose network is not the search pass's."""
    import torch
    from experiments.ruler_20261109 import d2
    from basemap.coarse.models import global_checkpoint, forward_global
    if (OUT / 'netpos.json').exists():
        print('done'); return
    rows = d2.Rows(); pos = np.lib.format.open_memmap(OUT / 'network.f32.npy', mode='w+', dtype=np.float32, shape=(N, 3)); g = lease('netpos'); t0 = time.monotonic()
    try:
        net, _ = global_checkpoint(MODEL, 'cuda')
        for a, xh in _prefetch(rows, [(a, min(a + CH, N)) for a in range(0, N, CH)]):
            n = np.linalg.norm(xh, axis=1); ok = n > 1e-6; x = xh[ok] / n[ok, None]; p = np.zeros((len(xh), 3), np.float32)
            p[ok] = np.concatenate([forward_global(net, x[c:c + 131072]) for c in range(0, len(x), 131072)]); pos[a:a + len(xh)] = p
    finally:
        g.release()
    pos.flush(); (OUT / 'netpos.json').write_text(json.dumps(dict(model=str(MODEL), seconds=time.monotonic() - t0), indent=1))


def world(b):
    p = OUT / f'world-k{b}.npy'
    if not p.exists():
        np.save(p, net_cpu(unit_centroids(b)).astype(np.float64))
    return np.load(p)


_P = {}


def _place(ab):
    """micro_source10 (E1.place_global) for the population rows in d2 rows [a, b); returns positions and the chart offsets."""
    from threadpoolctl import threadpool_limits
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    a, b = ab; keep = _P['keep'][a:b]; loc_all = np.asarray(_P['ids'][a:b]); x = _P['rows'].read(a, b)
    sel = np.flatnonzero(keep); pos = np.full((b - a, 3), np.nan, np.float32); off = np.full((b - a, 3), np.nan, np.float16)
    W, D, tree = _P['W'], _P['D'], _P['tree']
    with threadpool_limits(limits=1):
        for c in range(0, len(sel), 4096):
            s = sel[c:c + 4096]; loc = loc_all[s]; v = x[s] / np.linalg.norm(x[s], axis=1, keepdims=True)
            center = W[loc[:, 0]]; radius = .45 * tree.query(center, k=2)[0][:, 1]
            z = D[loc].astype(np.float64) - v[:, None, :].astype(np.float64)
            gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
            o = source_chart(gram, W[loc], np.ones((len(loc), 15), bool), .1)
            pos[s] = center + radius[:, None] * o; off[s] = o
    return a, pos, off


def place(b, procs=12):
    """Exact references at build time: the population placed against its exact 15 nearest centroids at net positions."""
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import d2
    b = int(b); done = OUT / f'place-k{b}.json'
    if done.exists():
        print('done'); return
    keep = np.zeros(N, bool); keep[pop()] = True; W = world(b)
    _P.update(keep=keep, ids=np.load(OUT / f'top15-k{b}.i32.npy', mmap_mode='r'), rows=d2.Rows(), W=W, D=unit_centroids(b), tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(OUT / f'layer-k{b}.f32.npy', mode='w+', dtype=np.float32, shape=(N, 3))
    off = np.lib.format.open_memmap(OUT / f'offset-k{b}.f16.npy', mode='w+', dtype=np.float16, shape=(N, 3))
    tasks = [(a, min(a + 262144, N)) for a in range(0, N, 262144)]; t = time.monotonic(); c0 = time.process_time(); k = 0
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p, o in pool.imap_unordered(_place, tasks):
            lay[a:a + len(p)] = p; off[a:a + len(p)] = o; k += 1
            if k % 40 == 0:
                print('place', b, k, len(tasks), round(time.monotonic() - t), 's', flush=True)
    lay.flush(); off.flush(); assert np.isfinite(np.load(OUT / f'layer-k{b}.f32.npy', mmap_mode='r')[pop()[::997]]).all()
    done.write_text(json.dumps(dict(k=b, wall_seconds=time.monotonic() - t, procs=int(procs), rule='micro_source10, exact float32 centroid vectors, radius .45 x nearest-centroid gap',
                                    offsets='source_chart output (position = center + radius * offset), float16', network=str(MODEL)), indent=1))


def queries():
    """Dev queries: exact top-15 and pq32 shortlist of 50 at both counts (GPU); pq32 fitted on 500K population rows; d50; placement."""
    import faiss
    from experiments.ruler_20261109 import c_layer as CL, e1 as E1, f1 as F1, f5 as F5, d2
    from experiments.ruler_20261109 import l1_lookup as L
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; Qv = F5.Q(); rec = {}
    pqp = OUT / 'pq32.faiss'
    if not pqp.exists():
        rows = d2.Rows(); s = np.sort(np.random.default_rng(20261114).choice(pop(), 500000, replace=False)); x = np.concatenate([rows.read(int(i), int(i) + 1) for i in s])
        x /= np.linalg.norm(x, axis=1, keepdims=True); faiss.omp_set_num_threads(8); ix = faiss.IndexPQ(D, 32, 8, faiss.METRIC_INNER_PRODUCT); ix.train(x); faiss.write_index(ix, str(pqp))
    ix = faiss.read_index(str(pqp))
    for b in BITS:
        V = unit_centroids(b); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32)
        if not (OUT / f'q-top15-exact-k{b}.npy').exists():
            g = lease(f'queries-{b}')
            try:
                np.save(OUT / f'q-top15-exact-k{b}.npy', CL.topk(lambda s: Qv[s], len(Qv), V, k=15)); np.save(OUT / f'q-top50-pq32-k{b}.npy', CL.topk(lambda s: Qv[s], len(Qv), Dpq, k=50))
            finally:
                g.release()
        W = world(b); Vx = F1.f16(V); L.queries = lambda: Qv
        ex = np.load(OUT / f'q-top15-exact-k{b}.npy'); Iq = F1.rerank(np.load(OUT / f'q-top50-pq32-k{b}.npy'), lambda s: Qv[s], Vx, len(Qv))
        np.save(OUT / f'query-exact-k{b}.npy', E1.place_all(ex, W, V, True).astype(np.float32)); np.save(OUT / f'query-d50-k{b}.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
        rec[str(b)] = dict(top15_overlap_d50_exact=float(np.mean([len(set(a) & set(c)) for a, c in zip(Iq, ex)]) / 15))
    (OUT / 'queries.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def client():
    """The client file per count: pq32 codes, float32 positions, the codebook; float16 vectors as a separate range-readable file."""
    import faiss
    ix = faiss.read_index(str(OUT / 'pq32.faiss')); rec = {}
    for b in BITS:
        d = OUT / f'client-k{b}'; d.mkdir(exist_ok=True); V = unit_centroids(b)
        codes = ix.sa_encode(V); assert codes.shape == (len(V), 32); codes.tofile(d / 'codes.u8')
        world(b).astype(np.float32).tofile(d / 'positions.f32')
        cb = faiss.vector_to_array(ix.pq.centroids).astype(np.float32); cb.tofile(d / 'codebook.f32')
        V.astype(np.float16).tofile(d / 'vectors.f16')
        meta = dict(centroids=len(V), dim=D, pq=dict(M=32, nbits=8, metric='inner product', codebook_shape=[32, 256, D // 32]), positions='float32 x 3, row = centroid id',
                    vectors='float16 x 384 per centroid, row-major; byte range of centroid i = [i*768, (i+1)*768)', network=str(MODEL), placement='micro_source10 radius .45, d50 lookup')
        (d / 'index.json').write_text(json.dumps(meta, indent=1))
        rec[str(b)] = {f.name: f.stat().st_size for f in d.iterdir()}; rec[str(b)]['client_file_bytes'] = sum(v for k, v in rec[str(b)].items() if k != 'vectors.f16')
        rec[str(b)]['per_query_fetch_bytes'] = 50 * D * 2
    (OUT / 'client.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


# ---------------------------------------------------------------- truth and scoring
NBINS = 65536


def truth():
    """Exact query truth in the population at every tier, one GPU pass in d2 order (ranks select each tier)."""
    import torch
    from experiments.ruler_20261109 import f5 as F5, d2
    if (OUT / 'truth-stream.npz').exists():
        print('done'); return
    T = tiers(); NT = tier_sizes(); rank = np.full(N, np.iinfo(np.uint32).max, np.uint32); rank[T] = np.arange(len(T), dtype=np.uint32)
    rng = np.random.default_rng(0); rnd = [np.sort(rng.choice(n, 2000, replace=False)) for n in NT]
    isr = np.zeros((len(NT), len(T)), bool)
    for j, r in enumerate(rnd):
        isr[j, r] = True
    Qv = F5.Q(); nq = len(Qv); rows = d2.Rows(); keep = rank != np.iinfo(np.uint32).max
    tasks = [(a, min(a + CH, N)) for a in range(0, N, CH)]
    g = lease('truth'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Qv).cuda()
        st = []
        for n in NT:
            ntop = max(1, int(n * 0.001))
            st.append(dict(n=n, ntop=ntop, top_v=torch.full((nq, 32), -9.0, device='cuda'), top_i=torch.zeros((nq, 32), dtype=torch.int64, device='cuda'),
                           thr=torch.full((nq, ntop), -9.0, device='cuda'), hist=torch.zeros((nq, NBINS), dtype=torch.int32, device='cuda'),
                           rsum=torch.zeros(nq, dtype=torch.float64, device='cuda')))
        for a, xh in _prefetch(rows, tasks):
            b = a + len(xh); k = keep[a:b]
            if not k.any():
                continue
            r = rank[a:b][k].astype(np.int64); x = torch.from_numpy(xh[k]).cuda(); x /= x.norm(dim=1, keepdim=True); rt = torch.from_numpy(r).cuda()
            for j, s_ in enumerate(st):
                cm = rt < s_['n']
                if not bool(cm.any()):
                    continue
                cols = torch.nonzero(cm)[:, 0]; xr = x[cols]; rr = rt[cols]
                rc = torch.from_numpy(np.flatnonzero(isr[j, r[cols.cpu().numpy()]])).cuda()
                for q0 in range(0, nq, 256):
                    q1 = q0 + 256; s = Qt[q0:q1] @ xr.T
                    v, i = torch.topk(torch.cat([s_['top_v'][q0:q1], s], 1), 32, dim=1)
                    old = torch.gather(s_['top_i'][q0:q1], 1, i.clamp(max=31)); new = rr[(i - 32).clamp(min=0)]
                    s_['top_i'][q0:q1] = torch.where(i < 32, old, new); s_['top_v'][q0:q1] = v
                    s_['thr'][q0:q1] = torch.topk(torch.cat([s_['thr'][q0:q1], s], 1), s_['ntop'], dim=1).values
                    bins = ((s.clamp(-1, 1 - 1e-7) + 1) * (NBINS / 2)).long(); s_['hist'][q0:q1].scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.int32)); del bins
                    if len(rc):
                        s_['rsum'][q0:q1] += s[:, rc].double().sum(1)
                    del s
            if (a // CH) % 10 == 0:
                print('truth', b, round(time.monotonic() - t0), 's', flush=True)
        save = {}
        for s_ in st:
            n = s_['n']; save.update({f'top_v_{n}': s_['top_v'].cpu().numpy(), f'top_i_{n}': s_['top_i'].cpu().numpy(), f'thr01_{n}': s_['thr'][:, -1].cpu().numpy(),
                                      f'hist_{n}': s_['hist'].cpu().numpy(), f'rand_{n}': (s_['rsum'] / 2000).cpu().numpy(), f'random_ranks_{n}': rnd[NT.index(n)]})
        np.savez(OUT / 'truth-stream.npz', tiers=np.array(NT), **save); gpu_s = time.monotonic() - t0
    finally:
        g.release()
    (OUT / 'truth.json').write_text(json.dumps(dict(tiers=list(NT), gpu_seconds=gpu_s, precision='float32'), indent=1)); print('truth', gpu_s, flush=True)


def context():
    from basemap.ruler import score as S
    z = np.load(OUT / 'truth-stream.npz'); T = tiers(); d2g = np.load(OUT / 'd2-global.i64.npy', mmap_mode='r'); (OUT / 'context').mkdir(exist_ok=True)
    for n in [int(x) for x in z['tiers']]:
        p = OUT / 'context' / f'context-{n}.npz'
        if p.exists():
            continue
        ti_ = z[f'top_i_{n}']; tv = z[f'top_v_{n}']; hist = z[f'hist_{n}'].astype(np.int64); nq = len(hist); cum = np.cumsum(hist[:, ::-1], 1)
        thr = np.empty((nq, 3), np.float32); thr[:, 0] = z[f'thr01_{n}']
        for j, f in ((1, .01), (2, .1)):
            k = int(n * f); bb = np.argmax(cum >= k, axis=1); thr[:, j] = 1 - (bb + 1) * (2 / NBINS)
        gid = np.asarray(d2g)[T[ti_.ravel()]].reshape(ti_.shape)  # global row ids of the truth candidates
        tru = dict(offsets=[0], ids=[], weights=[]); cut = np.empty(nq, np.float32)
        for i in range(nq):
            a, w, c = S.mass_truth_from_sims(tv[i], gid[i]); tru['ids'].append(a); tru['weights'].append(w); tru['offsets'].append(tru['offsets'][-1] + len(a)); cut[i] = c
        np.savez_compressed(p, top_sim=tv, top_idx=ti_, thr=thr, rand=z[f'rand_{n}'], truth_offsets=np.array(tru['offsets'], np.int64), truth_ids=np.concatenate(tru['ids']),
                            truth_weights=np.concatenate(tru['weights']), cutoff=cut, note=np.array('top_idx = tier positions; thr[:,0] exact top 0.1%; thr[:,1:] 65,536-bin histogram lower edges'))
        print('context', n, flush=True)


class Vecs:
    """Unit population vectors by tier position."""
    def __init__(self):
        from experiments.ruler_20261109 import d2
        self.T = tiers(); self.rows = d2.Rows()
    def __getitem__(self, idx):
        idx = np.asarray(idx).ravel(); d = self.T[idx].astype(np.int64); o = np.argsort(d); ds = d[o]; out = np.empty((len(d), D), np.float32)
        st = self.rows.starts; part = np.searchsorted(st, ds, 'right') - 1
        for p in np.unique(part):
            s0, m = self.rows.parts[p]; sel = np.flatnonzero(part == p); out[o[sel]] = m[ds[sel] - s0]
        return out / np.linalg.norm(out, axis=1, keepdims=True)


MAPS = ('network', 'exact-k21', 'd50-k21', 'exact-k18', 'd50-k18')
EXTRA_MAPS = ('sq8-k18', 'f16-k18')  # Q13


def map_coords(m):
    from experiments.ruler_20261109 import f5 as F5
    if m == 'network':
        return np.load(QNET), np.load(OUT / 'network.f32.npy', mmap_mode='r')
    x, b = m.split('-k'); return np.load(OUT / f'query-{x}-k{b}.npy'), np.load(OUT / f'layer-k{b}.f32.npy', mmap_mode='r')


def score(m, n=None):
    from basemap.ruler import score as S
    from experiments.ruler_20261109 import f5 as F5
    T = tiers(); d2g = np.load(OUT / 'd2-global.i64.npy', mmap_mode='r'); qm, rfull = map_coords(m)
    qi = np.load('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5/dev_queries.source_rows.i64.npy').astype(np.int64)
    for n in ([int(n)] if n else tier_sizes()):
        target = OUT / 'per-query' / m / f'{n}.npz'
        if target.exists():
            continue
        t = time.monotonic(); ctx = dict(np.load(OUT / 'context' / f'context-{n}.npz')); sel = np.sort(T[:n]); rm = np.empty((n, 3), np.float64)
        for a in range(0, n, 1 << 22):  # tier position order, read in d2 order
            p = T[a:min(a + (1 << 22), n)]; o = np.argsort(p); v = np.asarray(rfull[p[o]], np.float64); rm[a + o] = v
        ids = np.asarray(d2g)[T[:n]]
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
        assert np.isfinite(rm).all()
        res, I = S.score_map(np.asarray(qm, np.float64), rm, ids, qi, truth, ctx, F5.Q(), Vecs(), None, None); del rm
        res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
        print('scored', m, n, {k: round(float(np.nanmean(res[k])), 4) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)


def q13():
    """Queue Q13: at 2^18, a client file holding 8-bit (sq8, fitted on the 500K pq32 training sample) or float16 centroid
    vectors, so a query finds its 15 nearest directly with no fetch. References stay exact; queries placed with the decoded vectors."""
    import faiss
    from experiments.ruler_20261109 import e1 as E1, f5 as F5, d2
    from experiments.ruler_20261109 import l1_lookup as L
    b = 18; V = unit_centroids(b); W = world(b); Qv = F5.Q(); L.queries = lambda: Qv; rec = {}
    rows = d2.Rows(); s = np.sort(np.random.default_rng(20261114).choice(pop(), 500000, replace=False)); x = np.concatenate([rows.read(int(i), int(i) + 1) for i in s]); x /= np.linalg.norm(x, axis=1, keepdims=True)
    sq = faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT); sq.train(x)
    ex = np.load(OUT / f'q-top15-exact-k{b}.npy')
    for name, Dv in (('sq8', sq.sa_decode(sq.sa_encode(V)).astype(np.float32)), ('f16', V.astype(np.float16).astype(np.float32))):
        S = Qv @ Dv.T; I = np.argsort(-S, axis=1, kind='stable')[:, :15]
        np.save(OUT / f'query-{name}-k{b}.npy', E1.place_all(I, W, Dv, True).astype(np.float32))
        rec[name] = dict(file_bytes=int(len(V) * (D if name == 'sq8' else 2 * D) + len(V) * 12 + (2 * D * 4 if name == 'sq8' else 0)), per_query_fetch_bytes=0,
                         top15_overlap_with_exact=float(np.mean([len(set(a) & set(c)) for a, c in zip(I, ex)]) / 15))
        print(name, rec[name], flush=True)
    (OUT / 'q13.json').write_text(json.dumps(rec, indent=1))


def q14():
    """Queue Q14: Q8's EVoC cores over T1's 2^18 centroids with population masses (three seeds); true 15 shares at 84.7M."""
    import evoc as E
    from sklearn.metrics import adjusted_rand_score as ARI
    C = unit_centroids(18); mass = np.load(OUT / 'mass-k18.npy').astype(float); live = np.flatnonzero(mass > 0); T = tiers(); n = len(T)
    ctx = np.load(OUT / 'context' / f'context-{n}.npz'); ids = np.load(OUT / 'top15-k18.i32.npy', mmap_mode='r')
    t15 = np.asarray(ids[np.sort(T[ctx['top_idx'][:, :15].ravel()])][:, 0]); o = np.argsort(np.argsort(T[ctx['top_idx'][:, :15].ravel()])); t15 = t15[o].reshape(-1, 15)
    qc = np.load(OUT / 'q-top15-exact-k18.npy')[:, 0]
    copies = np.clip(np.round(mass[live] / np.median(mass[live])), 1, 8).astype(int); owner = np.repeat(live, copies)
    rng = np.random.default_rng(0); X = C[owner] + rng.normal(0, 1e-3, (len(owner), C.shape[1])).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    runs = []
    for seed in (0, 1, 2):
        t = time.monotonic(); m = E.EVoC(random_state=seed); m.fit(X); secs = time.monotonic() - t; layers = []
        for Lc in m.cluster_layers_:
            lab = np.full(len(C), -1, np.int64); order = np.lexsort((Lc, owner)); oo, ll = owner[order], np.asarray(Lc)[order]; first = np.r_[0, np.flatnonzero(np.diff(oo)) + 1]
            for a, b in zip(first, np.r_[first[1:], len(oo)]):
                v, cnt = np.unique(ll[a:b], return_counts=True); lab[oo[a]] = v[np.argmax(cnt)]
            layers.append(lab)
        runs.append(dict(seconds=secs, layers=layers)); print('q14 seed', seed, [int(L.max() + 1) for L in layers], round(secs), 's', flush=True)
    out = []
    for li in range(min(len(r['layers']) for r in runs)):
        Ls = [r['layers'][li] for r in runs]; row = dict(layer=li, clusters=[int(L.max() + 1) for L in Ls], noise_mass_share=[float(mass[L < 0].sum() / mass.sum()) for L in Ls])
        row['seed_ari_centroids_live'] = [float(ARI(Ls[a][live], Ls[b][live])) for a, b in ((0, 1), (0, 2), (1, 2))]
        both = lambda a, b: live[(Ls[a][live] >= 0) & (Ls[b][live] >= 0)]
        row['seed_ari_cores_in_both'] = [float(ARI(Ls[a][both(a, b)], Ls[b][both(a, b)])) for a, b in ((0, 1), (0, 2), (1, 2))]
        L = Ls[0]; core = L >= 0
        S = np.zeros((int(L.max()) + 1, C.shape[1])); np.add.at(S, L[core], C[core] * mass[core, None]); S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)
        L2 = L.copy(); nz = np.flatnonzero(~core); L2[nz] = np.concatenate([np.argmax(C[nz[a:a + 65536]] @ S.T, axis=1) for a in range(0, len(nz), 65536)])
        row['true15_share_noise_to_nearest_core'] = float((L2[t15] == L2[qc][:, None]).mean()); row['queries_on_core_centroids'] = float((L[qc] >= 0).mean())
        out.append(row); print('q14', json.dumps(row), flush=True)
    (OUT / 'q14.json').write_text(json.dumps(dict(points_given_to_evoc=int(len(X)), copies_rule='round(mass / median mass), 1..8, jitter 1e-3', seconds=[r['seconds'] for r in runs], layers=out), indent=1))


def giant(b=21, n=20):
    """What the largest centroid holds: n sampled member chunks (text from the aligned chunk parquet shard)."""
    import pyarrow.parquet as pq
    from experiments.ruler_20261109 import d2
    m = np.load(OUT / f'largest-k{b}-members-d2.u32.npy'); rows = d2.Rows(); rng = np.random.default_rng(1); pick = np.sort(rng.choice(m, min(n, len(m)), replace=False)); out = []
    x = np.concatenate([rows.read(int(i), int(i) + 1) for i in pick]); xn = x / np.linalg.norm(x, axis=1, keepdims=True); cid = json.loads((OUT / 'largest-q1.json').read_text())['centroid'] if (OUT / 'largest-q1.json').exists() and b == 21 else int(np.load(OUT / f'mass-k{b}.npy').argmax()); C = unit_centroids(b)[cid]
    for i, v in zip(pick, xn):
        p = int(np.searchsorted(rows.starts, i, 'right') - 1); s0, mm = rows.parts[p]; fn = Path(mm.filename); local = int(i - s0)
        pf = Path(str(fn.parent).replace('/data/embeddings/', '/data/chunks/').replace('-all-MiniLM-L6-v2', '')) / (fn.stem + '.parquet')
        t = pq.ParquetFile(pf); assert t.metadata.num_rows == len(np.memmap(fn, dtype=np.float32, mode='r')) // D, (pf, t.metadata.num_rows)
        tab = t.read_row_group(0).to_pandas() if t.num_row_groups == 1 else None
        if tab is None:
            off = 0
            for g in range(t.num_row_groups):
                nr = t.metadata.row_group(g).num_rows
                if local < off + nr:
                    tab = t.read_row_group(g).to_pandas(); local -= off; break
                off += nr
        col = next(c for c in tab.columns if c in ('chunk_text', 'text', 'chunk'))
        out.append(dict(d2_row=int(i), shard=fn.name, cosine_to_centroid=float(v @ C), text=str(tab[col].iloc[local])[:400]))
    (OUT / f'largest-k{b}.json').write_text(json.dumps(dict(members=int(len(m)), sample=out), indent=1, ensure_ascii=False)); print(json.dumps(out[:5], indent=1, ensure_ascii=False))


def grid_occupancy(Y, cap=74, gmax=4096):
    """Q7's leaf rule (smallest uniform grid whose mean occupied leaf <= cap) by bisection on the grid size."""
    lo_, hi_ = Y.min(0), Y.max(0); span = np.maximum(hi_ - lo_, 1e-9)
    def at(G):
        c = np.minimum(((Y - lo_) / span * G).astype(np.int64), G - 1); key = (c[:, 0] * G + c[:, 1]) * G + c[:, 2]
        u, inv, n = np.unique(key, return_inverse=True, return_counts=True); return len(Y) / len(u), n[inv], n
    lo, hi = 1, gmax
    while lo < hi:
        mid = (lo + hi) // 2
        if at(mid)[0] <= cap:
            hi = mid
        else:
            lo = mid + 1
    mean, occ, cnt = at(lo)
    return dict(grid=int(lo), mean_occupied_leaf=float(mean), share_in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()), leaves=int(len(cnt)))


def occupancy():
    """Q7's leaf measures on the full map (each centroid count, and the network alone), and inside 20 containers of a
    150-container e-means over the 2^18 centroids (weighted by mass; a row's container is its nearest 2^18 centroid's)."""
    import faiss
    P = pop(); rec = {}
    maps = {'network': np.load(OUT / 'network.f32.npy', mmap_mode='r'), 'layer-k21': np.load(OUT / 'layer-k21.f32.npy', mmap_mode='r'), 'layer-k18': np.load(OUT / 'layer-k18.f32.npy', mmap_mode='r')}
    sub = np.sort(np.random.default_rng(3).choice(P, 20000000, replace=False))  # 20M population rows for the full-map grid (bisection over 84.7M is heavy)
    for k, Y in maps.items():
        rec[f'full-{k}'] = grid_occupancy(np.asarray(Y[sub], np.float64)); rec[f'full-{k}']['rows'] = int(len(sub)); print(k, rec[f'full-{k}'], flush=True)
    V = unit_centroids(18); mass = np.load(OUT / 'mass-k18.npy').astype(np.float32)
    km = faiss.Kmeans(D, 150, niter=25, spherical=True, seed=20261114); km.train(V, weights=mass); _, c150 = km.index.search(V, 1); c150 = c150[:, 0]
    lab = np.empty(len(P), np.int32); ids = np.load(OUT / 'top15-k18.i32.npy', mmap_mode='r')
    for a in range(0, len(P), 1 << 22):
        lab[a:a + (1 << 22)] = c150[ids[P[a:a + (1 << 22)], 0]]
    sz = np.bincount(lab, minlength=150); pick = np.argsort(sz)[np.linspace(0, 149, 20).round().astype(int)]
    rec['containers'] = dict(sizes_all=dict(median=float(np.median(sz)), min=int(sz.min()), max=int(sz.max())), picked={int(c): int(sz[c]) for c in pick})
    for k, Y in maps.items():
        rows = []
        for c in pick:
            m = P[lab == c]; r = grid_occupancy(np.asarray(Y[m], np.float64)); r['members'] = int(len(m)); rows.append(r)
        rec[f'containers-{k}'] = dict(share_in_leaves_over_300=float(np.mean([r['share_in_leaves_over_300'] for r in rows])), largest_leaf_max=int(max(r['largest_leaf'] for r in rows)),
                                      largest_leaf_median=float(np.median([r['largest_leaf'] for r in rows])), per_container=rows)
        print(k, {kk: v for kk, v in rec[f'containers-{k}'].items() if kk != 'per_container'}, flush=True)
    (OUT / 'occupancy.json').write_text(json.dumps(rec, indent=1))


def report():
    """Tables with the inside / outside query groups, paired intervals, the pass line and the 2^18 / 2^21 decision."""
    inside = np.load(OUT / 'dev-inside-d2.npy'); groups = dict(all=np.ones(len(inside), bool), outside=~inside, inside=inside)
    keys = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%'); rng = np.random.default_rng(20261114); out = dict(tables={}, paired={})
    for n in tier_sizes():
        z = {m: np.load(OUT / 'per-query' / m / f'{n}.npz') for m in MAPS if (OUT / 'per-query' / m / f'{n}.npz').exists()}
        for g, sel in groups.items():
            out['tables'][f'{n}-{g}'] = {m: {k: 100 * float(np.nanmean(v[k][sel])) for k in keys} for m, v in z.items()}
        if len(z) < len(MAPS):
            continue
        sel = groups['outside']; ix = rng.integers(0, int(sel.sum()), size=(2000, int(sel.sum())))
        def pair(a, b, k):
            d = 100 * (z[a][k][sel] - z[b][k][sel]); return [float(d.mean()), *map(float, np.quantile(d[ix].mean(1), [.025, .975]))]
        for b in BITS:
            net = z['network']['in_top_0.1%'][sel]; ex = z[f'exact-k{b}']['in_top_0.1%'][sel]; dd = z[f'd50-k{b}']['in_top_0.1%'][sel]
            kept = (dd[ix].mean(1) - net[ix].mean(1)) / (ex[ix].mean(1) - net[ix].mean(1))
            out['paired'][f'{n}-k{b}'] = dict(d50_minus_network={k: pair(f'd50-k{b}', 'network', k) for k in keys}, exact_minus_network={k: pair(f'exact-k{b}', 'network', k) for k in keys},
                                              d50_share_of_exact_gain_top01=[float((dd.mean() - net.mean()) / (ex.mean() - net.mean())), *map(float, np.quantile(kept, [.025, .975]))])
        out['paired'][f'{n}-k18_minus_k21'] = {x: {k: pair(f'{x}-k18', f'{x}-k21', k) for k in keys} for x in ('d50', 'exact')}
    full = str(tier_sizes()[-1])
    if f'{full}-k21' in out['paired']:
        out['pass'] = {f'k{b}': dict(interval_above_zero=out['paired'][f'{full}-k{b}']['d50_minus_network']['in_top_0.1%'][1] > 0,
                                     keeps_95_of_exact_gain=out['paired'][f'{full}-k{b}']['d50_share_of_exact_gain_top01'][0] >= .95) for b in BITS}
    for f in ('client.json', 'masses.json', 'queries.json', 'occupancy.json', 'population.json'):
        if (OUT / f).exists():
            out[f.split('.')[0]] = {k: v for k, v in json.loads((OUT / f).read_text()).items() if k != 'inputs'}
    (OUT / 'report.json').write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k in ('pass',)}, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
