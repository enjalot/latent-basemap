"""Part G, T3: recovering broad recall. One change at a time against the G6 design, at 4M references.

Spaces and their G6 design (262K e-means centroids at net positions, exact references, d50 queries):
  openalex  D1 emeans-5 k262144 at E1 net3 positions; L0 instrument (benchmark proj_8m, dev queries, labels)
  monet     E3 k262144 at e3-net3 positions; R1 instrument (universality clean references, dev queries)
  minilm    F5 emeans-k262144 at F5 network positions; F5 instrument (roles-v5 proj_4m, dev_queries)
Variants (each against base = K15, radius .45, nearest center, no blend):
  K30, K50        centroids per point (references: exact top-50; queries: the d50 shortlist reranked, top K kept)
  r0.3/r0.6/r0.8  radius as a fraction of the nearest centroid's gap
  c3, c5          center = similarity-weighted mean of the nearest 3 / 5 centroids' positions
  b0.25, b0.5     the base placement moved 25% / 50% toward the point's own network position
micro_source10 generalized to K anchors: same ridge chart, weights 1/(rank+1) over all K.

  deep <ds>       GPU: exact top-50 centroids for the 4M references (and the queries, for the overlap check)
  cell <ds> <v>   CPU placement; writes g/t3/<ds>/<v>/{query,reference}.npy
  score <ds> <v>  R1 measures at 4M, labels for OpenAlex, global leaf occupancy
"""
import json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'g' / 't3'; N = 4000000; THREADS = int(os.environ.get('RULER_THREADS', '10'))
VARIANTS = ('base', 'K30', 'K50', 'r0.3', 'r0.6', 'r0.8', 'c3', 'c5', 'b0.25', 'b0.5')


def space(ds):
    """V (live centroids, float32), W (positions), reference vectors fn, query vectors, exact top-15 refs, d50 shortlist (pq32 top 50)."""
    E = ROOT / 'e'
    if ds == 'openalex':
        from experiments.ruler_20261109 import e1 as E1, l1_lookup as L
        V, _ = E1.centroids(262144); W = np.load(E / 'e1-net3-k262144/centroid-world.npy'); Qv = L.queries()
        Rf = L.unit; I15 = np.load(E / 'e2/exact15-centroids-reference-4000000.npy', mmap_mode='r'); S50 = np.load(ROOT / 'f/f1/short200-query-pq32.npy')[:, :50]
        net = (np.load(E / 'net-UC_W2048_D3/query.npy'), np.load(E / 'net-UC_W2048_D3/reference.npy', mmap_mode='r'))
    elif ds == 'monet':
        from experiments.ruler_20261109 import e3 as E3
        V, _ = E3.live(262144); W = np.load(E / 'e3-net3-k262144-exact/centroid-world.npy'); Qv = E3.queries(); Rf = E3.refs()
        I15 = np.load(E3.d(262144) / 'top15-exact-reference.npy', mmap_mode='r'); S50 = np.load(ROOT / 'f/f2/short200-query-pq32.npy')[:, :50]
        c = Path('/data2/latent-basemap-research/coarse-20261109/coordinates/monet/UC_W2048_D3'); net = (np.load(c / 'query.npy')[:4096], np.load(c / 'reference.npy', mmap_mode='r'))
    else:
        from experiments.ruler_20261109 import f5 as F5
        d = F5.F5 / 'emeans-k262144'; V = np.load(d / 'live.npz')['vectors']; W = np.load(d / 'world.npy'); Qv = F5.Q(); Rm = F5.R(); Rf = lambda s: np.asarray(Rm[np.asarray(s)], np.float32)
        I15 = np.load(d / 'top15-exact-reference.npy', mmap_mode='r'); S50 = np.load(d / 'top50-pq32short-query.npy')
        f = F5.F5 / 'fit-minilm-A2000000-w2048-d3-s42'; net = (np.load(f / 'query.npy'), np.load(f / 'reference.npy', mmap_mode='r'))
    return dict(V=np.asarray(V, np.float32), W=np.asarray(W, np.float64), Q=np.asarray(Qv, np.float32), R=Rf, I15=I15, S50=S50, net=net)


def deep(ds):
    from experiments.ruler_20261109 import c_layer as CL
    from experiments.ruler_20261109.t2 import lease
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True)
    if (d / 'top50-exact-reference.npy').exists():
        print('done'); return
    s = space(ds); os.environ['RULER_TOPK_DEVICE'] = 'cuda'; g = lease(f't3-deep-{ds}'); t = time.monotonic()
    try:
        I = CL.topk(lambda x: s['R'](x), N, s['V'], k=50, log=f't3 deep {ds}'); Iq = CL.topk(lambda x: s['Q'][x], len(s['Q']), s['V'], k=50)
    finally:
        g.release()
    assert np.array_equal(I[:20000, :15], np.asarray(s['I15'][:20000])) or float((I[:20000, :15] == np.asarray(s['I15'][:20000])).mean()) > .999
    np.save(d / 'top50-exact-reference.npy', I); np.save(d / 'top50-exact-query.npy', Iq)
    (d / 'deep.json').write_text(json.dumps(dict(gpu_seconds=time.monotonic() - t, top15_agreement_first20k=float((I[:20000, :15] == np.asarray(s['I15'][:20000])).mean())), indent=1))


def chart(gram, target, K, ridge_fraction=.1):
    """source_micro_core.source_chart for K anchors (first anchor = nearest), all anchors valid."""
    n = len(gram); rows = np.arange(n); first = 0
    gf = gram[:, :, first]; gff = gram[:, first, first]
    hessian = gram - gf[:, :, None] - gf[:, None, :] + gff[:, None, None]; cross_query = gff[:, None] - gf
    weights = np.broadcast_to(1 / (np.arange(K)[None, :] + 1), (n, K)).copy(); weights /= weights.sum(1, keepdims=True); root = np.sqrt(weights)
    system = hessian * root[:, :, None] * root[:, None, :]; trace = np.trace(system, axis1=1, axis2=2).clip(0)
    jitter = 1e-6 * np.maximum(np.trace(gram, axis1=1, axis2=2) / K, 1e-12); ridge = np.maximum(ridge_fraction * trace / max(K - 1, 1), jitter)
    system[:, np.arange(K), np.arange(K)] += ridge[:, None]
    relative = target - target[rows, first, None]
    coefficient = np.linalg.solve(system, root[:, :, None] * relative)
    direction = (coefficient * (root * cross_query)[:, :, None]).sum(1); scale2 = (weights * (relative * relative).sum(axis=2)).sum(1)
    return direction / np.sqrt(np.maximum(scale2, 1e-24) + (direction * direction).sum(axis=1))[:, None]


def place(I, x, W, D, tree, K=15, rfrac=.45, center=1):
    out = np.empty((len(I), W.shape[1]))
    for a in range(0, len(I), 2048):
        loc = np.asarray(I[a:a + 2048])[:, :K]; v = x[a:a + 2048]
        c0 = W[loc[:, 0]]; radius = rfrac * tree.query(c0, k=2)[0][:, 1]
        if center == 1:
            cen = c0
        else:
            sim = np.einsum('bd,bkd->bk', v, D[loc[:, :center]]).clip(1e-6); cen = (sim[:, :, None] * W[loc[:, :center]]).sum(1) / sim.sum(1, keepdims=True)
        z = D[loc].astype(np.float64) - v[:, None, :].astype(np.float64); gram = np.einsum('bid,bjd->bij', z, z, optimize=False)
        if K == 15:  # bitwise the G6 chart
            from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
            o = source_chart(gram[:, TRI[0], TRI[1]].astype(np.float32), W[loc], np.ones((len(loc), 15), bool), .1)
        else:
            o = chart(gram.astype(np.float32).astype(np.float64), W[loc], K)
        out[a:a + len(loc)] = cen + radius[:, None] * o
    return out


_G = {}


def _blk(ab):
    from threadpoolctl import threadpool_limits
    a, b = ab
    with threadpool_limits(limits=1):
        x = _G['vec'](np.arange(a, b)); return a, place(_G['I'][a:b], x, _G['W'], _G['D'], _G['tree'], **_G['kw'])


def place_all(I, vec, W, D, kw):
    from scipy.spatial import cKDTree
    _G.update(I=I, vec=vec, W=W, D=D, tree=cKDTree(np.unique(W, axis=0)), kw=kw); n = len(I); out = np.empty((n, W.shape[1]))
    with get_context('fork').Pool(THREADS) as pool:
        for a, v in pool.imap_unordered(_blk, [(a, min(a + 65536, n)) for a in range(0, n, 65536)]):
            out[a:a + len(v)] = v
    return out


def kw_of(v):
    if v == 'base' or v.startswith('b0'):
        return {}
    if v.startswith('K'):
        return dict(K=int(v[1:]))
    if v.startswith('r'):
        return dict(rfrac=float(v[1:]))
    if v.startswith('c'):
        return dict(center=int(v[1:]))
    return {}


def cell(ds, v):
    from experiments.ruler_20261109 import f1 as F1
    out = OUT / ds / v; out.mkdir(parents=True, exist_ok=True)
    if (out / 'cell.json').exists():
        print('done', ds, v); return
    s = space(ds); t = time.monotonic(); rec = dict(dataset=ds, variant=v)
    if v.startswith('b0'):
        base = OUT / ds / 'base'; f = float(v[1:]); nq, nr = s['net']
        q = np.load(base / 'query.npy'); r = np.load(base / 'reference.npy', mmap_mode='r')
        np.save(out / 'query.npy', (q + f * (np.asarray(nq[:len(q)], np.float64) - q)).astype(np.float32))
        dst = np.lib.format.open_memmap(out / 'reference.npy', mode='w+', dtype=np.float32, shape=(N, 3))
        for a in range(0, N, 1 << 20):
            rr = np.asarray(r[a:a + (1 << 20)], np.float64); dst[a:a + len(rr)] = rr + f * (np.asarray(nr[a:a + len(rr)], np.float64) - rr)
        dst.flush(); rec['network_bytes_for_client'] = 'the network checkpoint (see report)'
    else:
        kw = kw_of(v); K = kw.get('K', 15); Vx = F1.f16(s['V'])
        Ir = s['I15'] if K == 15 else np.load(OUT / ds / 'top50-exact-reference.npy', mmap_mode='r')
        Iq50 = rerank(s['S50'], s['Q'], Vx)
        ref = place_all(Ir, s['R'], s['W'], s['V'], kw); q = place_all(Iq50, lambda x: s['Q'][x], s['W'], Vx, kw)
        assert np.isfinite(ref).all() and np.isfinite(q).all()
        np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q.astype(np.float32))
    rec['seconds'] = time.monotonic() - t; (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('cell', rec, flush=True)


def rerank(S, Q, Vx):
    """Full shortlist of 50 reordered by exact inner product (K <= 50 keeps a prefix)."""
    sim = np.einsum('bd,bkd->bk', Q, Vx[S]); o = np.argsort(-sim, axis=1, kind='stable'); return np.take_along_axis(S, o, 1)


def leaf_occupancy(Y, cap=74):
    from experiments.ruler_20261109.q7 import leaves
    G, occ, cnt = leaves(np.asarray(Y, np.float64), cap=cap, gmax=512); return dict(grid=int(G), share_in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()))


def score(ds, v):
    from basemap.ruler import score as S
    target = OUT / ds / 'per-query' / f'{v}.npz'
    if target.exists():
        print('done'); return
    t = time.monotonic(); d = OUT / ds / v; qm = np.load(d / 'query.npy').astype(np.float64); rm = np.load(d / 'reference.npy').astype(np.float64)
    if ds == 'openalex':
        from experiments.ruler_20261109 import l0_score as L0
        qids, rids, ctx, truth, ql, rl = L0.setup(N)
        res, I = S.score_map(qm, rm, rids, qids, truth, ctx, np.load(L0.L0 / 'queries.f32.npy'), L0.Units(N), ql, rl)
    elif ds == 'monet':
        from experiments.ruler_20261109 import r1
        Qv, qi, _, _ = r1.queries('monet'); ids = np.asarray(r1.reference_ids('monet'))[:N].astype(np.int64); ctx = dict(np.load(r1.OUT / 'context/monet/context-4000000.npz'))
        R = np.load(r1.NEXT / 'shared/monet-reference/scratch/canonical.npy', mmap_mode='r')
        res, I = S.score_map(qm, rm, ids, qi, r1.truth_for('monet', N, ctx), ctx, Qv, R, {}, {})
    else:
        from experiments.ruler_20261109 import f5 as F5
        ids = np.load(F5.F5 / 'ref4m.ids.npy'); qi = np.load(F5.F5 / 'queries.ids.npy'); ctx = dict(np.load(F5.F5 / 'context/context-4000000.npz'))
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), N, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
        res, I = S.score_map(qm, rm, ids, qi, truth, ctx, F5.Q(), F5.R(), None, None)
    res['top15'] = I[:, :15].astype(np.int32); occ = leaf_occupancy(rm)
    target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res); (OUT / ds / 'per-query' / f'{v}.occupancy.json').write_text(json.dumps(occ))
    print('scored', ds, v, {k: round(float(np.nanmean(res[k])), 4) for k in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%', 'vote_topic') if k in res}, occ, round(time.monotonic() - t), 's', flush=True)


def network_scores(ds):
    """The network alone at 4M on the same instrument (the R1% line)."""
    target = OUT / ds / 'per-query' / 'network.npz'
    if not target.exists():
        s = space(ds); d = OUT / ds / 'network'; d.mkdir(parents=True, exist_ok=True)
        if not (d / 'reference.npy').exists():
            np.save(d / 'query.npy', np.asarray(s['net'][0][:4096], np.float32)); np.save(d / 'reference.npy', np.asarray(s['net'][1][:N], np.float32))
        score(ds, 'network')
    return np.load(target)


def report():
    KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%'); rng = np.random.default_rng(20261114); rep = {}
    for ds in ('openalex', 'monet', 'minilm'):
        net = network_scores(ds); base = np.load(OUT / ds / 'per-query' / 'base.npz'); emb = None
        if ds == 'openalex':
            from experiments.ruler_20261109 import l0_score as L0
            emb = L0.embedding(N)['vote_topic']
        rows = {'network': {k: 100 * float(np.nanmean(net[k])) for k in KEYS}}
        for v in ('network',) + VARIANTS:
            p = OUT / ds / 'per-query' / f'{v}.npz'
            if not p.exists():
                continue
            z = np.load(p); r = {k: 100 * float(np.nanmean(z[k])) for k in KEYS}
            if emb is not None:
                ok = ~(np.isnan(z['vote_topic']) | np.isnan(emb)); r['topic_retention'] = 100 * float(z['vote_topic'][ok].mean() / emb[ok].mean())
            o = OUT / ds / 'per-query' / f'{v}.occupancy.json'
            if o.exists():
                r['occupancy'] = json.loads(o.read_text())
            for k, lab in (('R1%', 'R1_minus_network'), ('in_top_0.1%', 'top01_minus_base')):
                ref = net if lab == 'R1_minus_network' else base; d = 100 * (z[k] - ref[k]); d = d[~np.isnan(d)]; ix = rng.integers(0, len(d), size=(2000, len(d)))
                r[lab] = [float(d.mean()), *map(float, np.quantile(d[ix].mean(1), [.025, .975]))]
            rows[v] = r
        rep[ds] = rows
    passing = [v for v in VARIANTS if v != 'base' and all(v in rep[ds] and rep[ds][v]['R1_minus_network'][0] >= -1 and rep[ds][v]['top01_minus_base'][0] >= -1 for ds in rep)]
    rep['passing'] = passing; (OUT / 'report.json').write_text(json.dumps(rep, indent=1)); print('passing', passing)
    for ds in ('openalex', 'monet', 'minilm'):
        for v, r in rep[ds].items():
            print(ds, v, {k: round(r[k], 1) for k in ('in_top_0.1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, r.get('R1_minus_network'), r.get('occupancy', {}).get('share_in_leaves_over_300'))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
