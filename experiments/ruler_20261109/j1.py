"""Part J, J1: centroids placed against centroids.

A chain names levels fine to coarse (c21-18-15-12). The coarsest level's centroids take the network's positions (or a fitted
layout, G2, or another network, G3/G5); each finer centroid is placed against its K nearest centroids of the next coarser
level by micro_source10 (center = nearest parent's position, radius = r x that parent's nearest-neighbor gap). Points are
then placed against the finest level from saved neighbor ids, as now. Flat maps are a chain of one level.

Map names: flat<b> | c<b1>-<b2>[-..] with options after '@', joined by '+': r0.3, r0.6 (radius), K30 (parents),
top=<tag> (the coarsest level's positions from j/<space>/tops/<tag>.npy). Level 99 (MiniLM only) is I2's nested level: H3's
4.16M children of the 2^18 parents, with points and queries against the children of their 8 nearest parents (I2's saved
nested8 ids and client lookup, read in place); c99-18-.. places the children against the 2^18 chain.

  shortlists          GPU: pq64 shortlists of 50 for MONET's dev queries at levels 18 and 20 (I1's codes); pq32 at 4M levels 15, 12
  ref4m <space>       GPU: exact top-15 of the 4M references at levels 15 and 12
  truth monet4m       GPU: exact top-0.1% / 1% thresholds at 4M (as I3)
  cell <space> <map>  CPU: chain world, query positions, reference layer (full size: j/<s>/maps/<map>/; 4M: T3's cell format)
  wide <space> <map>  CPU: the wider score at 15 .. 10,000
  table <space> <map> CPU: the ruler's table (full size: T1 / H2 at the whole population; 4M: T3.score, labels on OpenAlex)
  sep <space> <map>   CPU: I3's separation at 15 and 400 (full size)
  leafshare <space> <map>  CPU: share of a query's 15 nearest map rows in its own Q9 centroid leaf (I3's leaves)
  levels <space> <map>     CPU: per-level error: each level's positions scored as points against that level's own neighbors
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import j as J  # noqa: E402

ROOT = J.ROOT; G = ROOT / 'g'; H2D = ROOT / 'h' / 'h2'; I3W = ROOT / 'i' / 'i3w'
KS = (15, 100, 400, 2000, 10000)
FULL = ('minilm', 'monet')


def md(s, m):
    p = J.sd(s) / 'maps' / m; p.mkdir(parents=True, exist_ok=True); return p


def parse(m):
    base, _, opt = m.partition('@'); o = dict(r=.45, K=15, top=None, net=None)
    for x in filter(None, opt.split('+')):
        if x.startswith('r'):
            o['r'] = float(x[1:])
        elif x.startswith('K'):
            o['K'] = int(x[1:])
        elif x.startswith('top='):
            o['top'] = x[4:]
        elif x.startswith('net='):
            o['net'] = x[4:]
        else:
            raise ValueError(x)
    if base == 'network':
        return (), o
    chain = (int(base[4:]),) if base.startswith('flat') else tuple(int(v) for v in base[1:].split('-'))
    return chain, o


# ---------------------------------------------------------------- positions
def net(s, X):
    X = np.asarray(X, np.float32)
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        return t1.net_cpu(X).astype(np.float64)
    if s == 'monet':
        from experiments.ruler_20261109 import h2 as H2
        return H2.net_cpu(X).astype(np.float64)
    if s == 'openalex4m':
        from experiments.ruler_20261109 import c_layer as CL
        return CL.project('UC_W2048_D3', X).astype(np.float64)
    if s == 'monet4m':
        from experiments.ruler_20261109 import e3 as E3
        return E3.project('UC_W2048_D3', X).astype(np.float64)
    from experiments.ruler_20261109 import f5 as F5
    return F5.project(X).astype(np.float64)


NETS = {'g3': J.J / 't2' / 'minilm' / 'fits' / 'minilm-n6000000-w4096-d3-s42', 'g5': J.J / 'g5' / 'minilm' / 'fits' / 'minilm-n262144-w2048-d3-s42'}


def netmodel(tag):
    return next(NETS[tag].glob('model-u*.pt'))


def net_other(tag, X):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    torch.set_num_threads(8); m = global_checkpoint(netmodel(tag), 'cpu')[0]; X = np.asarray(X, np.float32)
    return np.concatenate([forward_global(m, X[a:a + 65536]) for a in range(0, len(X), 65536)]).astype(np.float64)


def networld(s, b, tag=None):
    """The network's positions of level b's centroids (saved builds' worlds where they exist); tag = another network (G3, G5)."""
    if tag is not None:
        p = J.sd(s) / 'worlds' / f'net{tag}-l{b}.npy'; p.parent.mkdir(exist_ok=True)
        if not p.exists():
            np.save(p, net_other(tag, J.centroids(s, b)))
        return np.load(p)
    if s == 'minilm' and b in (18, 21):
        return np.load(G / 't1-n6' / f'world-k{b}.npy')
    if s == 'monet' and b in (18, 20):
        return np.load(H2D / f'world-k{b}.npy')
    if s.endswith('4m') and b == 18:
        from experiments.ruler_20261109 import t3
        return t3.space(s[:-2])['W']
    p = J.sd(s) / 'worlds' / f'net-l{b}.npy'; p.parent.mkdir(exist_ok=True)
    if not p.exists():
        np.save(p, net(s, J.centroids(s, b)))
    return np.load(p)


def step_place(Vf, Vc, Wc, par, r, K):
    """Fine centroids against their K nearest coarse centroids (T3's generalized micro_source10)."""
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import t3
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=16):
        return t3.place(np.ascontiguousarray(par[:, :K]), Vf, Wc, Vc, cKDTree(np.unique(Wc, axis=0)), K=K, rfrac=r)


def world(s, m):
    """Positions of the finest level's centroids for map m (cached), and every level's positions along the chain."""
    chain, o = parse(m); p = J.sd(s) / 'worlds' / f'{m}.npz'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        z = np.load(p); return z['W'], {int(k[1:]): z[k] for k in z.files if k.startswith('l')}
    top = chain[-1]; W = networld(s, top, o['net']) if o['top'] is None else np.load(J.sd(s) / 'tops' / f"{o['top']}.npy").astype(np.float64)
    lv = {top: W}
    for f, c in zip(chain[-2::-1], chain[:0:-1]):
        par = J.parents(s, f, c); W = step_place(J.centroids(s, f), J.centroids(s, c), W, par, o['r'], o['K']); lv[f] = W
    assert np.isfinite(W).all()
    np.savez(p, W=W, **{f'l{b}': v for b, v in lv.items()}); return W, lv


# ---------------------------------------------------------------- queries (d50; MONET pq64-d50)
def qids(s, b):
    from experiments.ruler_20261109 import f1 as F1
    if s == 'minilm' and b == 99:
        return np.load(ROOT / 'i' / 'i2' / 'q-top15-client-nested8.npy')
    if s == 'minilm':
        from experiments.ruler_20261109 import f5 as F5
        Qv = F5.Q(); return F1.rerank(np.load(G / 't1-n6' / f'q-top50-pq32-k{b}.npy'), lambda x: Qv[x], F1.f16(J.centroids(s, b)), len(Qv))
    if s == 'monet':
        from experiments.ruler_20261109 import h2 as H2
        Qv = H2.queries_v(); return F1.rerank(np.load(J.sd(s) / f'q-top50-pq64-k{b}.npy'), lambda x: Qv[x], F1.f16(J.centroids(s, b)), len(Qv))
    from experiments.ruler_20261109 import t3
    sp = t3.space(s[:-2])
    if b == 18:
        return t3.rerank(sp['S50'], sp['Q'], F1.f16(sp['V']))
    return t3.rerank(np.load(J.sd(s) / f'q-top50-pq32-l{b}.npy'), sp['Q'], F1.f16(J.centroids(s, b)))


def shortlists():
    """GPU: shortlists of 50 by I1's pq64 codes (MONET levels 18, 20) and each 4M space's pq32 at level 15."""
    import faiss
    from experiments.ruler_20261109 import c_layer as CL, t3
    from experiments.ruler_20261109 import h2 as H2
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; jobs = []
    ix = faiss.read_index(str(ROOT / 'i' / 'i1' / 'pq64.faiss')); Qv = H2.queries_v()
    for b in (18, 20):
        jobs.append((J.sd('monet') / f'q-top50-pq64-k{b}.npy', Qv, ix, J.centroids('monet', b)))
    for ds in ('openalex4m', 'monet4m', 'minilm4m'):
        ix4 = _pq4m(ds); sp = t3.space(ds[:-2])
        for b in (15, 12):
            jobs.append((J.sd(ds) / f'q-top50-pq32-l{b}.npy', sp['Q'], ix4, J.centroids(ds, b)))
    jobs = [x for x in jobs if not x[0].exists()]
    if not jobs:
        print('done'); return
    g = J.lease('pq')
    try:
        for p, Q, ix_, V in jobs:
            Dpq = ix_.sa_decode(ix_.sa_encode(V)).astype(np.float32); np.save(p, CL.topk(lambda x: Q[x], len(Q), Dpq, k=50)); print('pq shortlist', p, flush=True)
    finally:
        g.release()


def _pq4m(ds):
    """The pq32 codebook each 4M cell's d50 used (F1's for OpenAlex, C2's for MONET, F5's for MiniLM)."""
    if ds == 'openalex4m':
        from experiments.ruler_20261109 import l1_lookup as L
        return L.lookup('pq32').index()
    if ds == 'monet4m':
        from experiments.ruler_20261109 import h2 as H2
        return H2.pq()
    from experiments.ruler_20261109 import f5 as F5
    return F5.pq32()


# ---------------------------------------------------------------- cells
_P = {}


def _place_full(ab):
    s = _P['s']
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        a, p, _ = t1._place(ab)
    else:
        from experiments.ruler_20261109 import h2 as H2
        a, p, _ = H2._place(ab)
    return a, p


def cell(s, m):
    chain, o = parse(m); b = chain[0] if chain else None; out = md(s, m)
    if (out / 'cell.json').exists():
        print('done', s, m); return
    t = time.monotonic(); rec = dict(space=s, map=m, chain=list(chain), **{k: v for k, v in o.items()})
    from experiments.ruler_20261109 import t3, f1 as F1
    if not chain:  # the network alone
        if s.endswith('4m'):
            network(s); return
        if o['net'] is None:
            if s == 'minilm':
                from experiments.ruler_20261109 import t1
                q, lay = np.load(t1.QNET), G / 't1-n6' / 'network.f32.npy'
            else:
                q, lay = np.load(H2D / 'query-network.npy'), H2D / 'network.f32.npy'
        else:
            d = J.sd(s) / f"net-{o['net']}"; q, lay = np.load(d / 'query.npy'), d / 'network.f32.npy'
        np.save(out / 'query.npy', np.asarray(q, np.float32)); rec.update(layer=str(lay), seconds=time.monotonic() - t); (out / 'cell.json').write_text(json.dumps(rec, indent=1)); return
    W, lv = world(s, m)
    if s in FULL:
        from scipy.spatial import cKDTree
        from multiprocessing import get_context
        Iq = qids(s, b); V = J.centroids(s, b)
        if s == 'minilm':
            from experiments.ruler_20261109 import t1, d2, f5 as F5
            Qv = F5.Q(); N = t1.N; keep = np.zeros(N, bool); keep[t1.pop()] = True
            ids = np.load(ROOT / 'i' / 'i2' / 'top15-nested8.i32.npy' if b == 99 else G / 't1-n6' / f'top15-k{b}.i32.npy', mmap_mode='r')
            t1._P.update(keep=keep, ids=ids, rows=d2.Rows(), W=W, D=V, tree=cKDTree(np.unique(W, axis=0)))
        else:
            from experiments.ruler_20261109 import h2 as H2
            Qv = H2.queries_v(); N = H2.NTOT
            ids = np.load(H2D / f'top15-k{b}.i32.npy', mmap_mode='r')
            H2._P.update(ids=ids, pop=H2.Pop(), W=W, D=V, tree=cKDTree(np.unique(W, axis=0)))
        # flat maps read T1's / H2's layers in place; only the query positions are written
        q = t3.place_all(Iq, lambda x: Qv[x], W, F1.f16(V), {}); assert np.isfinite(q).all(); np.save(out / 'query.npy', q.astype(np.float32))
        if m.startswith('flat') and o['net'] is None and o['top'] is None and o['r'] == .45:
            rec['layer'] = str(G / 't1-n6' / f'layer-k{b}.f32.npy') if s == 'minilm' else str(H2D / f'layer-k{b}.f32.npy')
            rec['world_matches_build'] = bool(np.allclose(W, networld(s, b)))
        else:
            _P['s'] = s; lay = np.lib.format.open_memmap(out / 'layer.f32.npy', mode='w+', dtype=np.float32, shape=(N, 3))
            tasks = [(a, min(a + 262144, N)) for a in range(0, N, 262144)]; k = 0
            with get_context('fork').Pool(12) as pool:
                for a, p in pool.imap_unordered(_place_full, tasks):
                    lay[a:a + len(p)] = p; k += 1
                    if k % 80 == 0:
                        print('place', s, m, k, len(tasks), round(time.monotonic() - t), 's', flush=True)
            lay.flush(); del lay; rec['layer'] = str(out / 'layer.f32.npy')
        rec['top15_overlap_d50_exact'] = None
    else:
        sp = t3.space(s[:-2]); Vx = F1.f16(J.centroids(s, b))
        if b == 18:
            I15 = sp['I15']
        else:
            I15 = np.load(J.sd(s) / f'top15-ref-l{b}.npy', mmap_mode='r')
        V = J.centroids(s, b); Iq = qids(s, b)
        ref = t3.place_all(I15, sp['R'], W, V, {}); q = t3.place_all(Iq, lambda x: sp['Q'][x], W, Vx, {})
        assert np.isfinite(ref).all() and np.isfinite(q).all(); np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q.astype(np.float32))
    rec['seconds'] = time.monotonic() - t; (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('cell', rec, flush=True)


def ref4m(s):
    """GPU: exact top-15 of the 4M references among levels 15 and 12 (for the flat-15 reference)."""
    from experiments.ruler_20261109 import c_layer as CL, t3
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; todo = [b for b in (15, 12) if not (J.sd(s) / f'top15-ref-l{b}.npy').exists()]
    if not todo:
        print('done'); return
    sp = t3.space(s[:-2]); g = J.lease(f'ref4m-{s}')
    try:
        for b in todo:
            V = J.centroids(s, b); np.save(J.sd(s) / f'top15-ref-l{b}.npy', CL.topk(lambda x: J.unit(sp['R'](x)), 4000000, V, k=15))
    finally:
        g.release()


def coords(s, m):
    """(query positions, reference positions in population order) as float64."""
    out = md(s, m); q = np.load(out / 'query.npy').astype(np.float64)
    if s in FULL:
        rec = json.loads((out / 'cell.json').read_text()); r = np.load(rec['layer'], mmap_mode='r')
        if s == 'minilm':
            from experiments.ruler_20261109 import t1
            return q, np.asarray(r[t1.pop()], np.float64)
        return q, np.asarray(r, np.float64)
    if m == 'network':
        from experiments.ruler_20261109 import t3
        nq, nr = t3.space(s[:-2])['net']; return np.asarray(nq[:4096], np.float64), np.asarray(nr[:4000000], np.float64)
    return q, np.load(out / 'reference.npy').astype(np.float64)


# ---------------------------------------------------------------- the wider score
def space(s):
    from experiments.ruler_20261109 import i3w
    i3w.OUT = J.J / 'i3w'; i3w.OUT.mkdir(exist_ok=True)
    for name, f in (('minilm', 'true400.npy'), ('monet', 'true400.npy'), ('openalex4m', 'thr.npy'), ('minilm4m', 'thr.npy')):  # read in place
        (i3w.OUT / name).mkdir(exist_ok=True)
        if not (i3w.OUT / name / f).exists():
            os.symlink(I3W / name / f, i3w.OUT / name / f)
    return i3w, i3w.Space(s)


def truth(s='monet4m'):
    i3w, _ = space(s); i3w.truth(s)


def knn(s, m, k=max(KS)):
    from scipy.spatial import cKDTree
    p = md(s, m) / f'knn{k}.i32.npy'
    if p.exists():
        return np.load(p)
    q, r = coords(s, m); t = time.monotonic(); tree = cKDTree(r, leafsize=32, balanced_tree=False); del r
    I = np.empty((len(q), k), np.int32)
    for a in range(0, len(q), 512):
        I[a:a + 512] = tree.query(q[a:a + 512], k=k, workers=8)[1]
    np.save(p, I); print('knn', s, m, k, round(time.monotonic() - t), 's', flush=True); return I


def wide(s, m):
    p = md(s, m) / 'wide.npz'
    if p.exists():
        print('done'); return
    _, sp = space(s); I = knn(s, m); thr = sp.thr; nq = len(sp.Qv); t = time.monotonic(); K = max(KS); hit01 = np.zeros((nq, K), bool); hit1 = np.zeros((nq, K), bool)
    Qv = np.asarray(sp.Qv, np.float32); B = 16
    for q0 in range(0, nq, B):
        idx = I[q0:q0 + B]; V = sp.vec(idx.ravel()).reshape(len(idx), K, -1); sim = np.einsum('qkd,qd->qk', V, Qv[q0:q0 + B]); del V
        hit01[q0:q0 + B] = sim >= thr[q0:q0 + B, 0, None]; hit1[q0:q0 + B] = sim >= thr[q0:q0 + B, 1, None]
    out = {}
    for k in KS:
        out[f'top01_k{k}'] = hit01[:, :k].mean(1); out[f'top1_k{k}'] = hit1[:, :k].mean(1)
    np.savez(p, outside=sp.outside, **out); o = sp.outside
    print('wide', s, m, {k: round(100 * float(out[f'top01_k{k}'][o].mean()), 1) for k in KS}, {k: round(100 * float(out[f'top1_k{k}'][o].mean()), 1) for k in KS}, round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- the ruler's table
def table(s, m):
    target = md(s, m) / 'table.npz'
    if target.exists():
        print('done'); return
    from basemap.ruler import score as S
    t = time.monotonic(); q, _ = coords(s, m)
    if s == 'minilm':
        from experiments.ruler_20261109 import t1, f5 as F5
        T = t1.tiers(); n = len(T); d2g = np.load(t1.OUT / 'd2-global.i64.npy', mmap_mode='r'); ctx = dict(np.load(t1.OUT / 'context' / f'context-{n}.npz'))
        rfull = np.load(json.loads((md(s, m) / 'cell.json').read_text())['layer'], mmap_mode='r'); rm = np.empty((n, 3), np.float64)
        for a in range(0, n, 1 << 22):
            p = T[a:a + (1 << 22)]; o = np.argsort(p); rm[a + o] = np.asarray(rfull[p[o]], np.float64)
        qi = np.load('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v5/dev_queries.source_rows.i64.npy').astype(np.int64)
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
        res, I = S.score_map(q, rm, np.asarray(d2g)[T], qi, truth, ctx, F5.Q(), t1.Vecs(), None, None)
    elif s == 'monet':
        from experiments.ruler_20261109 import h2 as H2, r1
        n = H2.NTOT; ctx = dict(np.load(H2D / 'context' / f'context-{n}.npz')); qi = r1.queries('monet')[1]; _, rm = coords(s, m)
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
        res, I = S.score_map(q, rm, H2.refids(), qi, truth, ctx, H2.queries_v(), H2.Pop(), None, None)
    else:
        from experiments.ruler_20261109 import t3
        t3.OUT = J.J / 't3'; ds = s[:-2]; d = t3.OUT / ds / m; d.mkdir(parents=True, exist_ok=True)
        for f in ('query.npy', 'reference.npy'):
            if not (d / f).exists():
                os.symlink(md(s, m) / f, d / f)
        t3.score(ds, m); z = dict(np.load(t3.OUT / ds / 'per-query' / f'{m}.npz')); np.savez_compressed(target, **z); print('table', s, m, round(time.monotonic() - t), 's'); return
    res['top15'] = I[:, :15].astype(np.int32); np.savez_compressed(target, **res)
    print('table', s, m, {k: round(float(np.nanmean(res[k])), 4) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)


def network(s):
    """The network alone as a map (no layer), for the 4M spaces: T3's network coordinates."""
    out = md(s, 'network')
    if not (out / 'cell.json').exists():
        from experiments.ruler_20261109 import t3
        nq, nr = t3.space(s[:-2])['net']; np.save(out / 'query.npy', np.asarray(nq[:4096], np.float32)); np.save(out / 'reference.npy', np.asarray(nr[:4000000], np.float32))
        (out / 'cell.json').write_text(json.dumps(dict(space=s, map='network')))


# ---------------------------------------------------------------- separation and leaves (full size)
def sep(s, m):
    p = md(s, m) / 'sep.json'
    if p.exists():
        print('done'); return
    from experiments.ruler_20261109 import i3w
    _, sp = space(s); d = i3w.q10dir(s); lab = np.load(d / 'labels.npy', mmap_mode='r'); qc = np.load(d / 'stream.npz')['query_centroids'][:, 0]; o = sp.outside
    I = knn(s, m)[:, :400]; T400 = np.load(I3W / s / 'true400.npy'); Il = np.asarray(lab[I.ravel()]).reshape(I.shape); Tl = np.asarray(lab[T400.ravel()]).reshape(T400.shape); rec = {}
    for C in (150, 2048):
        part = np.load(d / f'leiden-k{C}-s0.npy'); cq = part[qc][:, None]
        rec[str(C)] = dict(map15=100 * float((part[Il[:, :15]] == cq)[o].mean()), map400=100 * float((part[Il] == cq)[o].mean()),
                           true15=100 * float((part[Tl[:, :15]] == cq)[o].mean()), true400=100 * float((part[Tl] == cq)[o].mean()))
    p.write_text(json.dumps(rec, indent=1)); print('sep', s, m, rec, flush=True)


def leafshare(s, m):
    """Share of a query's 15 nearest map rows in the query's own Q9 centroid leaf (I3's labels at the finest level of 21 / 20)."""
    p = md(s, m) / 'leafshare.json'
    if p.exists():
        print('done'); return
    chain, _ = parse(m)
    if chain and chain[0] != {'minilm': 21, 'monet': 20}[s]:
        p.write_text(json.dumps(dict(skipped='leaves are defined on the finest level 21 / 20'))); return
    _, sp = space(s); lab = np.load(I3W / s / 'leaves-centroid.npy'); qleaf = _qleaf(s, lab); I = knn(s, m)[:, :15]; o = sp.outside & (qleaf >= 0)
    rec = dict(map15_same_leaf=100 * float((lab[I] == qleaf[:, None])[o].mean()), true15_same_leaf=100 * float((lab[sp.t15] == qleaf[:, None])[o].mean()))
    p.write_text(json.dumps(rec, indent=1)); print('leafshare', s, m, rec, flush=True)


def _qleaf(s, lab):
    """A query's leaf: the leaf holding most of the rows assigned to its exact nearest centroid (leaves are position-free)."""
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        ids = np.load(G / 't1' / 'top15-k21.i32.npy', mmap_mode='r'); P = t1.pop(); top1 = np.concatenate([np.asarray(ids[P[a:a + (1 << 22)], 0]) for a in range(0, len(P), 1 << 22)])
        qtop = np.load(G / 't1-n6' / 'q-top15-exact-k21.npy')[:, 0]; K = 1 << 21
    else:
        ids = np.load(H2D / 'top15-k20.i32.npy', mmap_mode='r'); top1 = np.concatenate([np.asarray(ids[a:a + (1 << 22), 0]) for a in range(0, len(ids), 1 << 22)])
        qtop = np.load(H2D / 'q-top15-exact-k20.npy')[:, 0]; K = 1 << 20
    key = top1.astype(np.int64) * (int(lab.max()) + 1) + lab; u, c = np.unique(key, return_counts=True); cen = u // (int(lab.max()) + 1); lf = u % (int(lab.max()) + 1)
    best = np.full(K, -1, np.int64); o = np.lexsort((-c, cen)); first = np.r_[True, np.diff(cen[o]) != 0]; best[cen[o][first]] = lf[o][first]
    return best[qtop]


# ---------------------------------------------------------------- per-level error
def levels(s, m, nq=4096):
    """Each level's centroids scored as points: sampled level-b centroids as queries, the share of their k nearest level-b
    positions in their true top 0.1% / 1% among level b (exact cosine), at k = 15, 100, 400 (and 2,000 where 0.1% allows)."""
    p = md(s, m) / 'levels.json'
    if p.exists():
        print('done'); return
    from scipy.spatial import cKDTree
    _, lv = world(s, m); rec = {}
    for b, W in sorted(lv.items()):
        V = J.centroids(s, b); n = len(V); rng = np.random.default_rng(b); qs = np.sort(rng.choice(n, min(nq, n), replace=False)); ks = [k for k in (15, 100, 400, 2000) if k < n // 4]
        _, I = cKDTree(W).query(W[qs], k=max(ks) + 1, workers=16); I = I[:, 1:]; n01 = max(int(n * .001), 15); n1 = int(n * .01)
        t01 = np.empty(len(qs)); t1_ = np.empty(len(qs)); si = np.empty(I.shape, np.float32)
        for a in range(0, len(qs), 256):  # 256 x 2M x 4 B = 2 GB per block
            sims = V[qs[a:a + 256]] @ V.T; sims[np.arange(len(sims)), qs[a:a + 256]] = -9
            t01[a:a + 256] = np.partition(sims, -n01, axis=1)[:, -n01]; t1_[a:a + 256] = np.partition(sims, -n1, axis=1)[:, -n1]; si[a:a + 256] = np.take_along_axis(sims, I[a:a + 256], 1)
        rec[str(b)] = {f'top01_k{k}': 100 * float((si[:, :k] >= t01[:, None]).mean()) for k in ks} | {f'top1_k{k}': 100 * float((si[:, :k] >= t1_[:, None]).mean()) for k in ks} | dict(centroids=n, top01_rows=n01)
    p.write_text(json.dumps(rec, indent=1)); print('levels', s, m, rec, flush=True)


# ---------------------------------------------------------------- report
FINE = {'minilm': 'flat21', 'monet': 'flat20', 'openalex4m': 'flat18', 'monet4m': 'flat18', 'minilm4m': 'flat18'}
COARSE = {'minilm': 'flat18', 'monet': 'flat18', 'openalex4m': 'flat15', 'monet4m': 'flat15', 'minilm4m': 'flat15'}
TKEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')


def _pair(a, b, o):
    d = 100 * (a - b)[o]; d = d[~np.isnan(d)]; m = float(d.mean()); se = float(d.std(ddof=1) / np.sqrt(len(d))); return [m, m - 1.96 * se, m + 1.96 * se]


def report():
    rep = {}
    for s in ('openalex4m', 'monet4m', 'minilm4m', 'minilm', 'monet'):
        d = J.sd(s) / 'maps'; R = rep[s] = dict(maps={}, pass_={})
        if not d.exists():
            continue
        W = {m.name: np.load(m / 'wide.npz') for m in sorted(d.iterdir()) if (m / 'wide.npz').exists()}
        T = {m.name: np.load(m / 'table.npz') for m in sorted(d.iterdir()) if (m / 'table.npz').exists()}
        emb = None
        if s == 'openalex4m' and T:
            from experiments.ruler_20261109 import l0_score as L0
            emb = L0.embedding(4000000)['vote_topic']
        for m, w in W.items():
            o = w['outside']; r = {f'top01_k{k}': 100 * float(w[f'top01_k{k}'][o].mean()) for k in KS} | {f'top1_k{k}': 100 * float(w[f'top1_k{k}'][o].mean()) for k in KS}
            if m in T:
                r.update({k: 100 * float(np.nanmean(T[m][k])) for k in TKEYS if k in T[m].files})
                if emb is not None and 'vote_topic' in T[m].files:
                    z = T[m]['vote_topic']; ok = ~(np.isnan(z) | np.isnan(emb)); r['topic_retention'] = 100 * float(z[ok].mean() / emb[ok].mean()); r['vote_topic'] = 100 * float(np.nanmean(z))
            for f in ('sep', 'leafshare', 'levels'):
                if (d / m / f'{f}.json').exists():
                    r[f] = json.loads((d / m / f'{f}.json').read_text())
            R['maps'][m] = r
        fi, co = FINE[s], COARSE[s]
        if fi in W and co in W:
            o = W[fi]['outside']
            for m in W:
                if not m.startswith('c'):
                    continue
                x = W[m]; pr = dict(k15_vs_fine=_pair(x['top01_k15'], W[fi]['top01_k15'], o), k100_vs_coarse=_pair(x['top01_k100'], W[co]['top01_k100'], o),
                                    k400_vs_coarse=_pair(x['top01_k400'], W[co]['top01_k400'], o), k2000_vs_fine=_pair(x['top01_k2000'], W[fi]['top01_k2000'], o),
                                    k2000_vs_coarse=_pair(x['top01_k2000'], W[co]['top01_k2000'], o))
                if m in T and fi in T:
                    pr['B15_vs_fine'] = _pair(T[m]['B15'], T[fi]['B15'], np.ones(len(T[m]['B15']), bool))
                pr['passes'] = bool(pr['k15_vs_fine'][0] >= -1.5 and pr.get('B15_vs_fine', [0])[0] >= -1.5 and pr['k100_vs_coarse'][0] >= -5 and pr['k400_vs_coarse'][0] >= -5
                                    and pr['k2000_vs_fine'][0] >= 0 and pr['k2000_vs_coarse'][0] >= 0)
                R['pass_'][m] = pr
    (J.J / 'j1-report.json').write_text(json.dumps(rep, indent=1))
    for s, R in rep.items():
        for m, pr in R['pass_'].items():
            print(s, m, 'PASS' if pr['passes'] else 'fail', {k: round(v[0], 2) for k, v in pr.items() if k != 'passes'})


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
