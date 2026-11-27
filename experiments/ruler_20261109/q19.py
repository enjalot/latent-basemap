"""Part I queue, Q19: OpenAlex at the largest allowed population, centroids sized by the rule, topic retention and I3's wider score.

Population: Q3's OpenAlex rows (proj_8m + universality clean references + F3's free training rows, less protected and held
rows) with store rows below R1's MIN_ROW (2,260,008: predecessor reserves and the 255K panel) removed: 4 rows, so 18,273,675.
Queries: R1's 4,096 OpenAlex dev queries (none is in the population). Labels: field / subfield / topic from the metadata.
Centroids: T2's 2^20 e-means on 6M training rows (17.4 references per centroid, inside the 15-40 rule); no new fit.
Network: T2's OpenAlex N6 (width 2048, 3D). References placed with micro_source10 against their exact 15 nearest at the
network's centroid positions. Queries: exact, and d50 (pq32 fitted on 500K population rows, T1's rule).
Scores: R1's instrument (labels included) and I3's wider score (k = 15, 100, 400, 2,000).

  search      GPU: exact top 15 at 2^20, network positions, query truth (top 32, exact top 0.1%, histogram, random mean)
  context / labels / queries / place / score <map> / wide <map> / report   CPU
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'q19'; OUT.mkdir(parents=True, exist_ok=True); T2O = ROOT / 'g' / 't2' / 'openalex'
STORE = '/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy'
CENT = T2O / 'emeans-k1048576-n6000000' / 'centroids.npy'; FIT = T2O / 'fits' / 'openalex-n6000000-w2048-d3-s42'; MODEL = FIT / 'model-u650874.pt'
MIN_ROW = 2260008; NBINS = 65536; D = 768; KS = (15, 100, 400, 2000)
KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')


def rows():
    p = OUT / 'rows.i64.npy'
    if not p.exists():
        from experiments.ruler_20261109 import q3
        r = q3.openalex_rows(); r = r[r >= MIN_ROW]; np.save(p, r)
    return np.load(p)


def unit(x):
    x = np.asarray(x, np.float32); return x / np.linalg.norm(x, axis=1, keepdims=True)


def get(R, a, b):
    s = np.load(STORE, mmap_mode='r'); return unit(s[R[a:b]])


def vecs(R, idx):
    idx = np.asarray(idx).ravel(); o = np.argsort(idx); out = np.empty((len(idx), D), np.float32); s = np.load(STORE, mmap_mode='r'); out[o] = s[R[idx[o]]]; return unit(out)


def queries():
    from experiments.ruler_20261109 import r1
    Qv, qi, qrows, _ = r1.queries('openalex'); return np.asarray(Qv, np.float32), np.asarray(qrows, np.int64)


def V():
    return unit(np.load(CENT))


def _lease(tag):
    from experiments.ruler_20261109.t2 import lease
    return lease(f'q19-{tag}')


def search():
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    if (OUT / 'search.json').exists():
        print('done'); return
    R = rows(); n = len(R); Qv, qrows = queries(); assert not np.isin(qrows, R).any(); nq = len(Qv); ntop = max(1, int(n * .001))
    rnd = np.sort(np.random.default_rng(0).choice(n, 2000, replace=False)); isr = np.zeros(n, bool); isr[rnd] = True
    top = np.lib.format.open_memmap(OUT / 'top15-k20.i32.npy', mode='w+', dtype=np.int32, shape=(n, 15)); net = np.lib.format.open_memmap(OUT / 'network.f32.npy', mode='w+', dtype=np.float32, shape=(n, 3))
    Vc = V(); CH = 1 << 20; g = _lease('search'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Vt = torch.from_numpy(Vc).cuda(); Qt = torch.from_numpy(Qv).cuda(); model, _ = global_checkpoint(MODEL, 'cuda')
        tv = torch.full((nq, 32), -9.0, device='cuda'); ti = torch.zeros((nq, 32), dtype=torch.int64, device='cuda'); thr = torch.full((nq, ntop), -9.0, device='cuda')
        hist = torch.zeros((nq, NBINS), dtype=torch.int32, device='cuda'); rsum = torch.zeros(nq, dtype=torch.float64, device='cuda')
        for a in range(0, n, CH):
            b = min(a + CH, n); xh = get(R, a, b); x = torch.from_numpy(xh).cuda()
            top[a:b] = torch.cat([torch.topk(x[r:r + 1024] @ Vt.T, 15, dim=1).indices for r in range(0, len(x), 1024)]).int().cpu().numpy()  # 1024 x 1M x 4 B = 4.3 GB
            net[a:b] = np.concatenate([forward_global(model, xh[r:r + 131072]) for r in range(0, len(xh), 131072)])
            rr = torch.arange(a, b, device='cuda'); rc = torch.from_numpy(np.flatnonzero(isr[a:b])).cuda()
            for q0 in range(0, nq, 256):
                q1 = q0 + 256; s = Qt[q0:q1] @ x.T
                v, i = torch.topk(torch.cat([tv[q0:q1], s], 1), 32, dim=1); old = torch.gather(ti[q0:q1], 1, i.clamp(max=31)); ti[q0:q1] = torch.where(i < 32, old, rr[(i - 32).clamp(min=0)]); tv[q0:q1] = v
                thr[q0:q1] = torch.topk(torch.cat([thr[q0:q1], s], 1), ntop, dim=1).values
                bins = ((s.clamp(-1, 1 - 1e-7) + 1) * (NBINS / 2)).long(); hist[q0:q1].scatter_add_(1, bins, torch.ones_like(bins, dtype=torch.int32)); del bins
                if len(rc):
                    rsum[q0:q1] += s[:, rc].double().sum(1)
                del s
            el = time.monotonic() - t0; print('q19 search', b, n, f'{el:.0f}s', f'forecast {el / b * n / 3600:.2f} h', flush=True)
        np.savez(OUT / 'truth-stream.npz', n=n, top_v=tv.cpu().numpy(), top_i=ti.cpu().numpy(), thr01=thr[:, -1].cpu().numpy(), hist=hist.cpu().numpy(), rand=(rsum / 2000).cpu().numpy(), random_ranks=rnd)
        qnet = forward_global(model, Qv); np.save(OUT / 'query-network.npy', np.asarray(qnet, np.float32)); gs = time.monotonic() - t0
    finally:
        g.release()
    top.flush(); net.flush(); (OUT / 'search.json').write_text(json.dumps(dict(population=int(n), gpu_seconds=gs, centroids=str(CENT), model=str(MODEL), removed_below_min_row=4), indent=1))


def context():
    from basemap.ruler import score as S
    p = OUT / 'context.npz'
    if p.exists():
        print('done'); return
    z = np.load(OUT / 'truth-stream.npz'); n = int(z['n']); R = rows(); hist = z['hist'].astype(np.int64); nq = len(hist); cum = np.cumsum(hist[:, ::-1], 1)
    thr = np.empty((nq, 3), np.float32); thr[:, 0] = z['thr01']
    for j, f in ((1, .01), (2, .1)):
        k = int(n * f); bb = np.argmax(cum >= k, axis=1); thr[:, j] = 1 - (bb + 1) * (2 / NBINS)
    tv, ti_ = z['top_v'], z['top_i']; gid = R[ti_.ravel()].reshape(ti_.shape); tru = dict(offsets=[0], ids=[], weights=[]); cut = np.empty(nq, np.float32)
    for i in range(nq):
        a, w, c = S.mass_truth_from_sims(tv[i], gid[i]); tru['ids'].append(a); tru['weights'].append(w); tru['offsets'].append(tru['offsets'][-1] + len(a)); cut[i] = c
    np.savez_compressed(p, top_sim=tv, top_idx=ti_, thr=thr, rand=z['rand'], truth_offsets=np.array(tru['offsets'], np.int64), truth_ids=np.concatenate(tru['ids']),
                        truth_weights=np.concatenate(tru['weights']), cutoff=cut)


def labels():
    """field / subfield / topic codes for the population and the queries (R1's metadata reader)."""
    import glob, pyarrow.parquet as pq
    from basemap.ruler import score as S
    from experiments.ruler_20261109 import r1
    p = OUT / 'labels.npz'
    if p.exists():
        print('done'); return
    R = rows(); _, qrows = queries(); want = np.unique(np.r_[R, qrows]); assert want.min() >= MIN_ROW
    code = {lv: {} for lv in S.LEVELS}; lab = {lv: np.full(len(want), -1, np.int32) for lv in S.LEVELS}
    for f in sorted(glob.glob(r1.META)):
        t = pq.read_table(f, columns=['store_row', *S.LEVELS], filters=[('store_row', '>=', MIN_ROW)]); r = t.column('store_row').to_numpy().astype(np.int64)
        pos = np.searchsorted(want, r); pos[pos >= len(want)] = 0; hit = want[pos] == r
        for lv in S.LEVELS:
            col = t.column(lv).take(np.flatnonzero(hit)).to_pylist(); d = code[lv]; lab[lv][pos[hit]] = [(-1 if v is None else d.setdefault(v, len(d))) for v in col]
    rp = np.searchsorted(want, R); qp = np.searchsorted(want, qrows)
    np.savez(p, **{f'r_{lv}': lab[lv][rp] for lv in S.LEVELS}, **{f'q_{lv}': lab[lv][qp] for lv in S.LEVELS})
    print('labels', {lv: float((lab[lv][rp] >= 0).mean()) for lv in S.LEVELS}, flush=True)


def world():
    p = OUT / 'world-k20.npy'
    if not p.exists():
        import torch
        from basemap.coarse.models import global_checkpoint, forward_global
        torch.set_num_threads(8); net, _ = global_checkpoint(MODEL, 'cpu'); Vc = V()
        np.save(p, np.concatenate([forward_global(net, Vc[a:a + 65536]) for a in range(0, len(Vc), 65536)]).astype(np.float64))
    return np.load(p)


def queries_place():
    import faiss
    from experiments.ruler_20261109 import c_layer as CL, e1 as E1, f1 as F1, l1_lookup as L
    if (OUT / 'query-d50.npy').exists():
        print('done'); return
    R = rows(); Qv, _ = queries(); L.queries = lambda: Qv; Vc = V(); W = world(); os.environ['RULER_TOPK_DEVICE'] = 'cpu'
    pqp = OUT / 'pq32.faiss'
    if not pqp.exists():
        faiss.omp_set_num_threads(16); ix = faiss.IndexPQ(D, 32, 8, faiss.METRIC_INNER_PRODUCT); s = np.sort(np.random.default_rng(20261116).choice(len(R), 500000, replace=False)); ix.train(vecs(R, s)); faiss.write_index(ix, str(pqp))
    ix = faiss.read_index(str(pqp)); ex = CL.topk(lambda s: Qv[s], len(Qv), Vc, k=15); S50 = CL.topk(lambda s: Qv[s], len(Qv), ix.sa_decode(ix.sa_encode(Vc)).astype(np.float32), k=50)
    Vx = F1.f16(Vc); Iq = F1.rerank(S50, lambda s: Qv[s], Vx, len(Qv))
    np.save(OUT / 'query-exact.npy', E1.place_all(ex, W, Vc, True).astype(np.float32)); np.save(OUT / 'query-d50.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
    (OUT / 'queries.json').write_text(json.dumps(dict(d50_exact15_found=float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15)), indent=1))


_P = {}


def _place(ab):
    from threadpoolctl import threadpool_limits
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    a, b = ab; loc_all = np.asarray(_P['ids'][a:b]); x = get(_P['R'], a, b); W, Dv, tree = _P['W'], _P['D'], _P['tree']; pos = np.empty((b - a, 3), np.float32)
    with threadpool_limits(limits=1):
        for c in range(0, b - a, 4096):
            loc = loc_all[c:c + 4096]; v = x[c:c + 4096]; center = W[loc[:, 0]]; radius = .45 * tree.query(center, k=2)[0][:, 1]
            z = Dv[loc].astype(np.float64) - v[:, None, :].astype(np.float64); gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
            pos[c:c + 4096] = center + radius[:, None] * source_chart(gram, W[loc], np.ones((len(loc), 15), bool), .1)
    return a, pos


def place(procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    if (OUT / 'place.json').exists():
        print('done'); return
    R = rows(); n = len(R); W = world(); _P.update(R=R, ids=np.load(OUT / 'top15-k20.i32.npy', mmap_mode='r'), W=W, D=V(), tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(OUT / 'layer-k20.f32.npy', mode='w+', dtype=np.float32, shape=(n, 3)); t = time.monotonic()
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p in pool.imap_unordered(_place, [(a, min(a + 262144, n)) for a in range(0, n, 262144)]):
            lay[a:a + len(p)] = p
    lay.flush(); (OUT / 'place.json').write_text(json.dumps(dict(rows=int(n), wall_seconds=time.monotonic() - t, procs=int(procs)), indent=1))


def coords(m):
    if m == 'network':
        return np.load(OUT / 'query-network.npy'), np.load(OUT / 'network.f32.npy', mmap_mode='r')
    return np.load(OUT / f'query-{m.split("-")[0]}.npy'), np.load(OUT / 'layer-k20.f32.npy', mmap_mode='r')


class _Vecs:
    def __init__(self, R):
        self.R = R
    def __getitem__(self, idx):
        return vecs(self.R, idx)


def score(m):
    from basemap.ruler import score as S
    target = OUT / 'per-query' / m / 'full.npz'
    if target.exists():
        print('done'); return
    t = time.monotonic(); R = rows(); n = len(R); ctx = dict(np.load(OUT / 'context.npz')); Qv, qrows = queries(); qm, rf = coords(m); rm = np.asarray(rf, np.float64)
    z = np.load(OUT / 'labels.npz'); ql = {lv: z[f'q_{lv}'] for lv in S.LEVELS}; rl = {lv: z[f'r_{lv}'] for lv in S.LEVELS}
    truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qrows), n, np.int64), cutoff=ctx['cutoff'],
                 meta=dict(metric='cosine', tie_policy='gpu-fp32 stream, exact equality, fractional boundary mass', k=15))
    res, I = S.score_map(np.asarray(qm, np.float64), rm, R, qrows, truth, ctx, Qv, _Vecs(R), ql, rl); del rm
    res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
    print('scored', m, n, {k: round(float(np.nanmean(res[k])), 4) for k in res if not k.startswith('top15') and np.asarray(res[k]).ndim == 1 and np.asarray(res[k]).dtype.kind == 'f'}, round(time.monotonic() - t), 's', flush=True)


def wide(m):
    from scipy.spatial import cKDTree
    p = OUT / f'wide-{m}.npz'
    if p.exists():
        print('done'); return
    t = time.monotonic(); R = rows(); Qv, _ = queries(); thr = np.load(OUT / 'context.npz')['thr'][:, :2]; qm, rf = coords(m)
    tree = cKDTree(np.asarray(rf, np.float64), leafsize=32, balanced_tree=False); _, I = tree.query(np.asarray(qm, np.float64), k=max(KS), workers=16); del tree
    h01 = np.zeros(I.shape, bool); h1 = np.zeros(I.shape, bool)
    for q0 in range(0, len(Qv), 64):
        idx = I[q0:q0 + 64]; Vb = vecs(R, idx.ravel()).reshape(len(idx), idx.shape[1], -1); sim = np.einsum('qkd,qd->qk', Vb, Qv[q0:q0 + 64])
        h01[q0:q0 + 64] = sim >= thr[q0:q0 + 64, 0, None]; h1[q0:q0 + 64] = sim >= thr[q0:q0 + 64, 1, None]
    out = {f'top01_k{k}': h01[:, :k].mean(1) for k in KS}; out.update({f'top1_k{k}': h1[:, :k].mean(1) for k in KS}); np.savez(p, outside=np.ones(len(Qv), bool), **out)
    print('wide', m, {k: round(100 * float(out[f'top01_k{k}'].mean()), 1) for k in KS}, {k: round(100 * float(out[f'top1_k{k}'].mean()), 1) for k in KS}, round(time.monotonic() - t), 's', flush=True)


def report():
    rec = dict(search=json.loads((OUT / 'search.json').read_text()), queries=json.loads((OUT / 'queries.json').read_text()), maps={})
    for m in ('network', 'exact', 'd50'):
        f = OUT / 'per-query' / m / 'full.npz'
        if f.exists():
            z = np.load(f); rec['maps'][m] = {k: 100 * float(np.nanmean(z[k])) for k in z.files if k != 'top15' and z[k].ndim == 1 and z[k].dtype.kind == 'f'}
        w = OUT / f'wide-{m}.npz'
        if w.exists():
            z = np.load(w); rec['maps'].setdefault(m, {}).update({k: 100 * float(z[k].mean()) for k in z.files if k != 'outside'})
    (OUT / 'report.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1)[:4000])


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
