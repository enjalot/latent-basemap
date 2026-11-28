"""Part H, H3: more centroids on the 84.7M MiniLM map (the N6 working build, g/t1-n6).

  flat-22    2^22 e-means centroids on D2's 100M rows (3 epochs, spherical). Fitted in parts (H2's rule: 1,024 coarse
             cells, centroids in proportion to rows, e-means inside each cell) when a flat fit does not fit the GPU; a
             flat probe (begin + one piece) decides.
  nested-22  16 children under each of D2's 2^18 centroids, fitted on that parent's rows among the 100M (rows whose
             exact nearest 2^18 centroid it is; k = min(16, rows // 10), none under 20 rows, where the parent stands
             for itself); spherical k-means (faiss, 20 iterations, seed 20261115). A point's 15 nearest are searched
             exactly among the children of its 8 (nested8) or 32 (nested32) nearest parents.

  coarse / fit_parts / probe     env/emeans, GPU
  search     pinned env, GPU: population rows only, one pass in d2 order: exact float32 top-15 at 2^22, exact top-32
             parents at 2^18, and the nested top-15 for 8 and 32 parents
  children   pinned env, CPU (faiss k-means per parent) after the parent assignment of all 100M rows (T1's top15-k18)
  world / place / queries / score / occupancy / client / report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'h' / 'h3'; T1D = ROOT / 'g' / 't1-n6'
N = 100000000; D = 384; K22 = 1 << 22; K18 = 1 << 18; SEED = 20261115
CENT18 = Path('/data/latent-basemap/ruler-20261109-overflow/d/d2-k262144/centroids.npy')


def rows():
    from experiments.ruler_20261109 import d2
    return d2.Rows()


def _lease(tag):
    from experiments.ruler_20261109.t2 import lease
    return lease(f'h3-{tag}')


def unit(C):
    C = np.asarray(C, np.float32); return C / np.linalg.norm(C, axis=1, keepdims=True)


# ---------------------------------------------------------------- flat-22
def probe():
    """Does a flat 2^22 x 384 e-means state fit the GPU? begin + one accumulate piece."""
    import torch
    from faiss.contrib.e_means import Emeans
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / 'probe.json'
    if p.exists():
        print(p.read_text()); return
    R = rows(); g = _lease('probe'); rec = dict(k=K22, dim=D)
    try:
        start = unit(R.read(0, K22)); start[~np.isfinite(start).all(1)] = 1 / np.sqrt(D)
        try:
            torch.cuda.reset_peak_memory_stats(); em = Emeans(D, K22, nepochs=3, seed=SEED, spherical=True); em.begin(N, torch.from_numpy(start).cuda())
            r = em.accumulate(torch.from_numpy(unit(R.read(K22, K22 + (1 << 16)))).cuda()); torch.cuda.synchronize()
            rec.update(fits=True, peak_bytes=int(torch.cuda.max_memory_allocated()), batch_size=int(em.recipe['batch_size']))
        except torch.cuda.OutOfMemoryError as e:
            rec.update(fits=False, error=str(e)[:300])
    finally:
        g.release()
    p.write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def coarse():
    """1,024 coarse cells (e-means on 2M population rows), every non-zero d2 row's cell."""
    import torch
    from faiss.contrib.e_means import Emeans
    p = OUT / 'coarse'; p.mkdir(parents=True, exist_ok=True)
    if (p / 'labels.npy').exists():
        print('done'); return
    R = rows(); P = np.load(T1D / 'population-d2.u32.npy'); s = np.sort(np.random.default_rng(SEED).choice(P, 2000000, replace=False))
    X = np.concatenate([R.read(int(a), int(a) + 1) for a in s]); X = unit(X); g = _lease('coarse'); t = time.monotonic()
    try:
        em = Emeans(D, 1024, nepochs=3, seed=SEED, spherical=True); C, _ = em.train(torch.from_numpy(X).cuda()); C = C.float(); C = C / C.norm(dim=1, keepdim=True)
        lab = np.full(N, -1, np.int32); torch.backends.cuda.matmul.allow_tf32 = False
        for a in range(0, N, 1 << 20):
            x = torch.from_numpy(R.read(a, min(a + (1 << 20), N))).cuda(); n = x.norm(dim=1); ok = n > 1e-6; x = x / n.clamp(min=1e-12)[:, None]
            l = torch.cat([(x[b:b + 65536] @ C.T).argmax(1) for b in range(0, len(x), 65536)]).int(); l[~ok] = -1; lab[a:a + len(x)] = l.cpu().numpy()
        Cn = C.cpu().numpy()
    finally:
        g.release()
    np.save(p / 'centroids.npy', Cn); np.save(p / 'labels.npy', lab); sz = np.bincount(lab[lab >= 0], minlength=1024)
    (p / 'coarse.json').write_text(json.dumps(dict(cells=1024, fit_rows='2M population rows (seed 20261115)', seconds=time.monotonic() - t, zero_rows=int((lab < 0).sum()), size_min=int(sz.min()), size_max=int(sz.max())), indent=1))


def fit_parts(epochs=3, groups=10):
    """2^22 in parts, H2's rule, from grouped sequential passes over the 100M rows (float16 group buffers)."""
    import torch
    from faiss.contrib.e_means import Emeans
    from experiments.ruler_20261109.h2 import _alloc
    out = OUT / 'flat22'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'centroids.npy').exists():
        print('done'); return
    lab = np.load(OUT / 'coarse' / 'labels.npy'); sz = np.bincount(lab[lab >= 0], minlength=1024); kc = _alloc(sz, K22)
    cum = np.cumsum(sz); grp = np.minimum((cum - 1) * int(groups) // cum[-1], int(groups) - 1); R = rows(); C = [None] * 1024; g = _lease('parts'); t = time.monotonic()
    try:
        for G in range(int(groups)):
            cells = np.flatnonzero(grp == G); want = np.isin(lab, cells); buf = {int(j): [] for j in cells}; tg = time.monotonic()
            for a in range(0, N, 1 << 21):
                b = min(a + (1 << 21), N); m = want[a:b]
                if not m.any():
                    continue
                x = R.read(a, b)[m]; l = lab[a:b][m]; o = np.argsort(l, kind='stable'); l = l[o]; x = unit(x[o]).astype(np.float16); cut = np.r_[0, np.flatnonzero(np.diff(l)) + 1, len(l)]
                for u, v in zip(cut[:-1], cut[1:]):
                    buf[int(l[u])].append(x[u:v])
            print('parts group', G, len(cells), 'read', round(time.monotonic() - tg), 's', flush=True)
            for j in cells:
                X = unit(np.concatenate(buf.pop(int(j)))); k = int(kc[j])
                if k >= len(X):
                    C[j] = X[:k]; continue
                em = Emeans(D, k, nepochs=int(epochs), seed=SEED + int(j), spherical=True); cj, _ = em.train(torch.from_numpy(X).cuda()); C[j] = cj.float().cpu().numpy()
            print('parts group', G, 'fitted', round(time.monotonic() - t), 's', flush=True)
    finally:
        g.release()
    V = unit(np.concatenate(C)); assert len(V) == K22 and np.isfinite(V).all(); np.save(out / 'centroids.npy', V)
    (out / 'fit.json').write_text(json.dumps(dict(k=K22, rows='D2 100M (non-zero)', epochs=int(epochs), method='in parts: 1,024 coarse cells, largest-remainder allocation, e-means per cell',
                                                  reason='probe.json', wall_seconds=time.monotonic() - t), indent=1))


# ---------------------------------------------------------------- nested-22
def children(procs=16, groups=8):
    """16 children per 2^18 parent from its rows among the 100M (T1's exact top-1 at 2^18)."""
    from multiprocessing import get_context
    out = OUT / 'nested'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'children.npy').exists():
        print('done'); return
    ids = np.load(T1D / 'top15-k18.i32.npy', mmap_mode='r'); lab = np.empty(N, np.int32)
    for a in range(0, N, 1 << 22):
        lab[a:a + (1 << 22)] = ids[a:a + (1 << 22), 0]
    sz = np.bincount(lab[lab >= 0], minlength=K18); kc = np.where(sz < 20, 0, np.minimum(16, sz // 10)); np.save(out / 'parent-rows.npy', sz)
    cum = np.cumsum(sz); grp = np.minimum((cum - 1) * int(groups) // cum[-1], int(groups) - 1); R = rows(); P18 = unit(np.load(CENT18)); res = {}; t = time.monotonic()
    with get_context('fork').Pool(int(procs)) as pool:
        for G in range(int(groups)):
            par = np.flatnonzero(grp == G); want = np.zeros(K18, bool); want[par] = True; buf = {int(j): [] for j in par}; tg = time.monotonic()
            for a in range(0, N, 1 << 21):
                b = min(a + (1 << 21), N); l = lab[a:b]; m = (l >= 0) & want[np.maximum(l, 0)]
                x = R.read(a, b)[m]; l = l[m]; o = np.argsort(l, kind='stable'); l = l[o]; x = unit(x[o]).astype(np.float16); cut = np.r_[0, np.flatnonzero(np.diff(l)) + 1, len(l)]
                for u, v in zip(cut[:-1], cut[1:]):
                    buf[int(l[u])].append(x[u:v])
            jobs = [(int(j), np.concatenate(buf.pop(int(j))) if buf[int(j)] else np.zeros((0, D), np.float16), int(kc[j])) for j in par]
            for j, cj in pool.imap_unordered(_kmeans, jobs, chunksize=64):
                res[j] = cj
            del jobs; print('children group', G, len(par), round(time.monotonic() - tg), 's', flush=True)
    off = np.zeros(K18 + 1, np.int64); parts = []
    for j in range(K18):
        cj = res.get(j)
        if cj is None or len(cj) == 0:
            cj = P18[j:j + 1]  # the parent stands for itself
        parts.append(cj); off[j + 1] = off[j] + len(cj)
    Cc = unit(np.concatenate(parts)); np.save(out / 'children.npy', Cc); np.save(out / 'offsets.npy', off)
    (out / 'children.json').write_text(json.dumps(dict(children=int(len(Cc)), parents=K18, rule='k = min(16, rows // 10); none under 20 rows (the parent stands for itself); faiss spherical k-means, 20 iterations, seed 20261115',
                                                       parents_without_children=int((kc == 0).sum()), seconds=time.monotonic() - t), indent=1))


def _kmeans(job):
    import faiss
    j, X, k = job
    if k == 0 or len(X) == 0:
        return j, None
    X = unit(X.astype(np.float32))
    if k >= len(X):
        return j, X[:k]
    faiss.omp_set_num_threads(1); km = faiss.Kmeans(D, k, niter=20, spherical=True, seed=SEED, verbose=False, min_points_per_centroid=1, max_points_per_centroid=1 << 30); km.train(X)
    return j, unit(km.centroids)


def padded_children():
    """[K18, 16, D] child vectors (zero pad) and global child ids (-1 pad)."""
    Cc = np.load(OUT / 'nested' / 'children.npy'); off = np.load(OUT / 'nested' / 'offsets.npy'); cnt = np.diff(off)
    gid = np.full((K18, 16), -1, np.int64); slot = np.arange(16)[None, :]; ok = slot < cnt[:, None]; gid[ok] = (off[:-1, None] + slot)[ok]
    pad = np.zeros((K18, 16, D), np.float32); pad[ok] = Cc[gid[ok]]; return pad, gid


# ---------------------------------------------------------------- search (population rows only)
MAPS = ('flat22', 'nested8', 'nested32')


def search():
    import torch
    from experiments.ruler_20261109 import t1
    if (OUT / 'search.json').exists():
        print('done'); return
    P = np.load(T1D / 'population-d2.u32.npy').astype(np.int64); keep = np.zeros(N, bool); keep[P] = True; R = rows()
    mode = 'r+' if (OUT / 'top15-flat22.i32.npy').exists() else 'w+'
    out = {m: np.lib.format.open_memmap(OUT / f'top15-{m}.i32.npy', mode=mode, dtype=np.int32, shape=(N, 15)) for m in MAPS}
    par = np.lib.format.open_memmap(OUT / 'top32-k18.i32.npy', mode=mode, dtype=np.int32, shape=(N, 32))
    prog = OUT / 'search-progress.json'; start = json.loads(prog.read_text())['next'] if prog.exists() and mode == 'r+' else 0
    V22 = np.load(OUT / 'flat22' / 'centroids.npy'); V18 = unit(np.load(CENT18)); pad, gid = padded_children(); CH = 1 << 20
    tasks = [(a, min(a + CH, N)) for a in range(start, N, CH)]; g = _lease('search'); t0 = time.monotonic(); cs = []
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; V22t = torch.from_numpy(V22).cuda(); V18t = torch.from_numpy(V18).cuda(); padt = torch.from_numpy(pad).cuda(); gidt = torch.from_numpy(gid).cuda(); del pad
        for a, xh in t1._prefetch(R, tasks):
            tc = time.monotonic(); b = a + len(xh); sel = np.flatnonzero(keep[a:b])
            if not len(sel):
                continue
            x = torch.from_numpy(xh[sel]).cuda(); x /= x.norm(dim=1, keepdim=True); n = len(x)
            res = {m: torch.empty((n, 15), dtype=torch.int32, device='cuda') for m in MAPS}; P32 = torch.empty((n, 32), dtype=torch.int64, device='cuda')
            for r in range(0, n, 256):  # 256 x 4.2M x 4 B = 4.3 GB
                res['flat22'][r:r + 256] = torch.topk(x[r:r + 256] @ V22t.T, 15, dim=1).indices.int()
            for r in range(0, n, 4096):
                P32[r:r + 4096] = torch.topk(x[r:r + 4096] @ V18t.T, 32, dim=1).indices
            for npar, m in ((8, 'nested8'), (32, 'nested32')):
                for r in range(0, n, 2048):  # 2048 x 512 x 384 x 4 B = 1.6 GB
                    pp = P32[r:r + 2048, :npar]; cv = padt[pp].reshape(len(pp), npar * 16, D); ci = gidt[pp].reshape(len(pp), npar * 16)
                    s = torch.bmm(cv, x[r:r + 2048, :, None])[:, :, 0]; s[ci < 0] = -9; i = torch.topk(s, 15, dim=1).indices; res[m][r:r + 2048] = torch.gather(ci, 1, i).int()
            for m in MAPS:
                v = np.full((b - a, 15), -1, np.int32); v[sel] = res[m].cpu().numpy(); out[m][a:b] = v
            v = np.full((b - a, 32), -1, np.int32); v[sel] = P32.int().cpu().numpy(); par[a:b] = v
            torch.cuda.synchronize(); cs.append(time.monotonic() - tc)
            if len(cs) % 5 == 0 or len(cs) <= 3:
                for mm in list(out.values()) + [par]:
                    mm.flush()
                prog.write_text(json.dumps(dict(next=b))); el = time.monotonic() - t0
                print('h3 search', b, f'{el:.0f}s', f'chunk {cs[-1]:.1f}s', f'forecast {el / (b - start) * (N - start) / 3600:.2f} h', flush=True)
    finally:
        g.release()
    for mm in list(out.values()) + [par]:
        mm.flush()
    prog.write_text(json.dumps(dict(next=N))); (OUT / 'search.json').write_text(json.dumps(dict(wall_seconds=time.monotonic() - t0, precision='float32 (allow_tf32=False)', chunk_median=float(np.median(cs))), indent=1))


# ---------------------------------------------------------------- positions, placement, queries, scores
def vectors(m):
    return np.load(OUT / 'flat22' / 'centroids.npy') if m == 'flat22' else np.load(OUT / 'nested' / 'children.npy')


def world(m):
    from experiments.ruler_20261109 import t1
    key = 'flat22' if m == 'flat22' else 'nested'; p = OUT / f'world-{key}.npy'
    if not p.exists():
        np.save(p, t1.net_cpu(vectors(m)).astype(np.float64))
    return np.load(p)


def place(m, procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import t1
    done = OUT / f'place-{m}.json'
    if done.exists():
        print('done'); return
    keep = np.zeros(N, bool); keep[t1.pop()] = True; W = world(m)
    t1._P.update(keep=keep, ids=np.load(OUT / f'top15-{m}.i32.npy', mmap_mode='r'), rows=rows(), W=W, D=unit(vectors(m)), tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(OUT / f'layer-{m}.f32.npy', mode='w+', dtype=np.float32, shape=(N, 3)); t = time.monotonic()
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p, o in pool.imap_unordered(t1._place, [(a, min(a + 262144, N)) for a in range(0, N, 262144)]):
            lay[a:a + len(p)] = p
    lay.flush(); done.write_text(json.dumps(dict(map=m, wall_seconds=time.monotonic() - t, procs=int(procs), network=str(t1.MODEL)), indent=1))


def queries():
    """Exact placement, and the client path: flat22 d50 (pq32 shortlist of 50 + float16 rerank); nested: parents through T1's
    2^18 d50 lookup (top 8 / 32 of the reranked shortlist of 50), then exact float16 children of those parents."""
    import faiss
    from experiments.ruler_20261109 import e1 as E1, f1 as F1, f5 as F5, c_layer as CL, t1
    from experiments.ruler_20261109 import l1_lookup as L
    Qv = F5.Q(); L.queries = lambda: Qv; os.environ['RULER_TOPK_DEVICE'] = 'cuda'; rec = {}
    V22 = vectors('flat22'); ix = faiss.read_index(str(T1D / 'pq32.faiss'))
    if not (OUT / 'q-top50-pq32-flat22.npy').exists():
        g = _lease('queries')
        try:
            np.save(OUT / 'q-top15-exact-flat22.npy', CL.topk(lambda s: Qv[s], len(Qv), V22, k=15)); np.save(OUT / 'q-top50-pq32-flat22.npy', CL.topk(lambda s: Qv[s], len(Qv), ix.sa_decode(ix.sa_encode(V22)).astype(np.float32), k=50))
            np.save(OUT / 'q-top32-exact-k18.npy', CL.topk(lambda s: Qv[s], len(Qv), unit(np.load(CENT18)), k=32))
        finally:
            g.release()
    W = world('flat22'); Vx = F1.f16(V22); ex = np.load(OUT / 'q-top15-exact-flat22.npy'); Iq = F1.rerank(np.load(OUT / 'q-top50-pq32-flat22.npy'), lambda s: Qv[s], Vx, len(Qv))
    np.save(OUT / 'query-exact-flat22.npy', E1.place_all(ex, W, unit(V22), True).astype(np.float32)); np.save(OUT / 'query-d50-flat22.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
    rec['flat22'] = dict(top15_overlap_d50_exact=float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15))
    pad, gid = padded_children(); Wn = world('nested'); Cc = vectors('nested'); Ccx = F1.f16(Cc); V18x = F1.f16(unit(np.load(CENT18)))
    S50 = np.load(T1D / 'q-top50-pq32-k18.npy'); sim = np.einsum('bd,bkd->bk', Qv, V18x[S50]); short = np.take_along_axis(S50, np.argsort(-sim, axis=1, kind='stable'), 1)
    Pex = np.load(OUT / 'q-top32-exact-k18.npy')
    for npar in (8, 32):
        for tag, parents, Cv in (('exact', Pex[:, :npar], Cc), ('client', short[:, :npar], Ccx)):
            ci = gid[parents].reshape(len(Qv), -1); s = np.einsum('qd,qkd->qk', Qv, Cv[np.maximum(ci, 0)]); s[ci < 0] = -9; I = np.take_along_axis(ci, np.argsort(-s, axis=1, kind='stable')[:, :15], 1)
            np.save(OUT / f'query-{tag}-nested{npar}.npy', E1.place_all(I, Wn, Cv, True).astype(np.float32)); np.save(OUT / f'q-top15-{tag}-nested{npar}.npy', I)
        a, b = np.load(OUT / f'q-top15-exact-nested{npar}.npy'), np.load(OUT / f'q-top15-client-nested{npar}.npy'); rec[f'nested{npar}'] = dict(top15_overlap_client_exact=float(np.mean([len(set(x) & set(y)) for x, y in zip(a, b)]) / 15))
    (OUT / 'queries.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def score(m, n=None):
    """Maps: exact-flat22, d50-flat22, exact-nested{8,32}, client-nested{8,32}; T1's instrument (N6 build)."""
    from experiments.ruler_20261109 import t1
    x, mm = m.split('-'); q = np.load(OUT / f'query-{x}-{mm}.npy'); lay = np.load(OUT / f'layer-{mm}.f32.npy', mmap_mode='r')
    old = t1.map_coords; t1.map_coords = lambda name: (q, lay) if name == m else old(name); t1OUT = t1.OUT
    t1.OUT = OUT; (OUT / 'per-query').mkdir(exist_ok=True)
    for f in ('tiers-d2.u32.npy', 'd2-global.i64.npy', 'context', 'dev-inside-d2.npy', 'population-d2.u32.npy'):
        if not (OUT / f).exists():
            os.symlink(T1D / f, OUT / f)
    for n_ in ([int(n)] if n else (8000000, 32000000, t1.tier_sizes()[-1])):
        t1.score(m, n_)
    t1.OUT = t1OUT


def occupancy():
    from experiments.ruler_20261109 import t1
    P = np.load(T1D / 'population-d2.u32.npy'); sub = np.sort(np.random.default_rng(3).choice(P, 20000000, replace=False)); rec = {}
    for mm in MAPS:
        Y = np.load(OUT / f'layer-{mm}.f32.npy', mmap_mode='r'); rec[mm] = t1.grid_occupancy(np.asarray(Y[sub], np.float64)); print(mm, rec[mm], flush=True)
    (OUT / 'occupancy.json').write_text(json.dumps(rec, indent=1))


def client():
    import faiss
    ix = faiss.read_index(str(T1D / 'pq32.faiss')); V22 = vectors('flat22'); cnt = np.diff(np.load(OUT / 'nested' / 'offsets.npy'))
    rec = dict(flat22=dict(codes_bytes=int(K22 * 32), positions_bytes=int(K22 * 12), codebook_bytes=int(ix.pq.centroids.size() * 4), per_query_fetch_bytes=50 * D * 2))
    rec['flat22']['client_file_bytes'] = rec['flat22']['codes_bytes'] + rec['flat22']['positions_bytes'] + rec['flat22']['codebook_bytes']
    t18 = json.loads((T1D / 'client.json').read_text())['18']
    for npar in (8, 32):
        rec[f'nested{npar}'] = dict(client_file_bytes=t18['client_file_bytes'], parent_fetch_bytes=50 * D * 2, mean_children_fetched=float(np.mean(cnt) * npar),
                                    children_fetch_bytes_float16_and_positions=float(np.mean(cnt) * npar * (D * 2 + 12)), children_fetch_bytes_pq32_and_positions=float(np.mean(cnt) * npar * (32 + 12)))
    (OUT / 'client.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
