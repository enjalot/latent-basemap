"""P3 containers: Leiden inside the index (Q10's Leiden with F4's balance rule, I4's nested level 2).

  stream <space> <idx>           any env (numpy): nodes = the index's partition centroids, mass = partition sizes, 15-NN
                                 graph among the unit centroids, the queries' partitions, each query's true 15 by
                                 partition and its true top 0.1% counted per partition (Q10's stream, from Lance's
                                 own assignment)
  leiden <space> <idx>           cuGraph env (igraph + leidenalg, CPU): q10.leiden at ~150, seeds 0 and 1
  sub <space> <idx> <p2dir>      cuGraph env: nested Leiden (~2,048 overall) over the fine centroids of P2's arm inside
                                 each container (fine-centroid graph: 15-NN among the fine centroids of the partition's
                                 8 nearest partitions; mass = rows whose nearest fine centroid it is)
  compare <space> <idx> <p2dir>  any env: share of a query's true 15 in its container / sub-container, size spread,
                                 seed agreement (row-weighted adjusted Rand), against the existing containers
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from common import OUT, Cost, log, sd, space, unit, MONET  # noqa: E402


def cdir(s, idx):
    return sd('p3', s, idx)


def knn_unit(C, k, blk=4096):
    G = np.empty((len(C), k), np.int64); S = np.empty((len(C), k), np.float32)
    for a in range(0, len(C), blk):
        sm = C[a:a + blk] @ C.T; sm[np.arange(len(sm)), np.arange(a, a + len(sm))] = -9; I = np.argpartition(-sm, k, axis=1)[:, :k]
        v = np.take_along_axis(sm, I, 1); o = np.argsort(-v, axis=1); G[a:a + blk] = np.take_along_axis(I, o, 1); S[a:a + blk] = np.take_along_axis(v, o, 1)
    return G, S


def query_parts(s, idx, A):
    d = OUT / 'idx' / s / idx; sp = space(s)
    if s in ('wiki', 'laion'):
        return np.load(d / 'near15-query.u16.npy')[:, :2].astype(np.int64)
    qr = sp.query_rows(); return np.c_[A[qr], np.load(d / 'near15-vec.u16.npy', mmap_mode='r')[qr, 1].astype(np.int64)]


def stream(s, idx):
    d = OUT / 'idx' / s / idx; out = cdir(s, idx); sp = space(s); c = Cost(f'p3-stream-{s}-{idx}')
    C = unit(np.load(d / 'centroids.f32.npy')); A = np.load(d / 'assign.i32.npy'); P = len(C); T = sp.truth(); K = T.shape[1]
    G, S = knn_unit(C, 15); mass = np.bincount(A[A >= 0], minlength=P); qc = query_parts(s, idx, A)
    t15 = A[np.asarray(T[:, :15])]; counts = np.zeros((len(T), P), np.int32)
    for i in range(len(T)):
        counts[i] = np.bincount(A[np.asarray(T[i])], minlength=P)
    np.save(out / 'centroids.npy', C); np.savez(out / 'stream.npz', true15_centroid=t15, query_centroids=qc, graph=G, graph_sim=S, mass=mass, ntop=K, counts=counts)
    (out / 'stream.json').write_text(json.dumps(dict(nodes=P, empty=int((mass == 0).sum()), **c.done()), indent=1)); log('stream', s, idx, P)


def leiden(s, idx):
    from experiments.ruler_20261109 import q10
    q10.OUT = OUT / 'p3' / s; q10.TARGETS = (150,); q10.SEEDS = (0, 1); c = Cost(f'p3-leiden-{s}-{idx}')
    q10.leiden(idx); (cdir(s, idx) / 'leiden-cost.json').write_text(json.dumps(c.done(), indent=1))


def fine_graph(s, idx, p2):
    """15-NN among fine centroids, candidates = fine centroids of the owning partition's 8 nearest partitions."""
    d2 = OUT / 'p2' / s / p2; FS = np.load(d2 / 'fine.f32.npy'); fo = np.load(d2 / 'fine-offsets.i64.npy'); C = unit(np.load(OUT / 'idx' / s / idx / 'centroids.f32.npy'))
    pn, _ = knn_unit(C, 7); P = len(C); G = np.zeros((len(FS), 15), np.int64); S = np.zeros((len(FS), 15), np.float32)
    for p in range(P):
        f = np.arange(fo[p], fo[p + 1])
        if not len(f):
            continue
        cand = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in np.r_[p, pn[p]]]); sm = FS[f] @ FS[cand].T; sm[cand[None, :] == f[:, None]] = -9
        k = min(15, len(cand) - 1); I = np.argsort(-sm, axis=1)[:, :k]; G[f, :k] = cand[I]; S[f, :k] = np.take_along_axis(sm, I, 1)
        if k < 15:
            G[f, k:] = G[f, :1]; S[f, k:] = -1
    return FS, G, S


def sub(s, idx, p2):
    import igraph as ig, leidenalg as la
    from experiments.ruler_20261109.f4 import balance
    out = cdir(s, idx); p = out / f'sub-{p2}.npy'
    if p.exists():
        print('done'); return
    c = Cost(f'p3-sub-{s}-{idx}'); FS, G, Wt = fine_graph(s, idx, p2); d2 = OUT / 'p2' / s / p2; fo = np.load(d2 / 'fine-offsets.i64.npy')
    near = np.load(d2 / 'N1x-near15.i32.npy', mmap_mode='r'); lab = np.asarray(near[:, 0]); mass = np.bincount(lab[lab >= 0], minlength=len(FS)).astype(float)
    L0 = np.load(out / 'leiden-k150-s0.npy'); part = np.repeat(np.arange(len(fo) - 1), np.diff(fo)); L1 = L0[part]      # each fine centroid in its partition's container
    k = len(FS); res = np.full(k, -1, np.int64); nxt = 0; tot = mass[mass > 0].sum(); per = []
    for cc in np.unique(L1[L1 >= 0]):
        idxs = np.flatnonzero((L1 == cc) & (mass > 0)); loc = np.full(k, -1, np.int64); loc[idxs] = np.arange(len(idxs)); T = max(1, int(round(2048 * mass[idxs].sum() / tot)))
        if T == 1 or len(idxs) < 4:
            res[idxs] = nxt; nxt += 1; per.append(T); continue
        e = np.c_[np.repeat(np.arange(len(idxs)), 15), loc[G[idxs].ravel()]]; w = Wt[idxs].ravel(); ok = (e[:, 1] >= 0) & (w > 0); e, w = e[ok], w[ok]
        a_, b_ = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1]); key = a_ * len(idxs) + b_; u, inv = np.unique(key, return_inverse=True); wu = np.zeros(len(u)); np.maximum.at(wu, inv, w)
        gr = ig.Graph(n=len(idxs), edges=np.c_[u // len(idxs), u % len(idxs)].tolist()); m_ = mass[idxs]; sizes = m_ / m_.mean(); Cc = FS[idxs]

        def cmeans(L, n):
            Sx = np.zeros((n, FS.shape[1])); np.add.at(Sx, L, Cc * m_[:, None]); return Sx / np.maximum(np.linalg.norm(Sx, axis=1, keepdims=True), 1e-12)

        def csplit(m, parts):
            Xs = Cc[m]; wt = m_[m]; rng = np.random.default_rng(1); Kc = Xs[rng.choice(len(m), parts, replace=False, p=wt / wt.sum())].copy()
            for _ in range(25):
                asg = (Xs @ Kc.T).argmax(1); Sx = np.zeros_like(Kc); np.add.at(Sx, asg, Xs * wt[:, None]); nr = np.linalg.norm(Sx, axis=1); lv = nr > 0; Kc[lv] = Sx[lv] / nr[lv, None]
            return (Xs @ Kc.T).argmax(1)
        nearf = lambda mv, M: (Cc[mv] @ M.T).argmax(1); runs = {}

        def run(gm):
            if gm not in runs:
                q = la.find_partition(gr, la.CPMVertexPartition, weights=wu.tolist(), node_sizes=sizes.tolist(), resolution_parameter=float(gm), seed=1, n_iterations=-1)
                lb = np.unique(np.asarray(q.membership), return_inverse=True)[1]; runs[gm] = balance(lb, m_, nearf, cmeans, csplit)
            return runs[gm]
        for gm in np.logspace(-3, 0, 7):
            run(float(gm))
        for _ in range(10):
            ks = sorted((v[1]['k'], g_) for g_, v in runs.items()); best = min(ks, key=lambda kr: abs(np.log(kr[0] / T)))
            if abs(np.log(best[0] / T)) < np.log(1.15):
                break
            lo = max([kr for kr in ks if kr[0] < T], default=None); hi = min([kr for kr in ks if kr[0] > T], default=None)
            run(float(np.sqrt(lo[1] * hi[1])) if lo and hi else (best[1] * 10 if best[0] < T else best[1] / 10))
        bl, info = min(runs.values(), key=lambda v: abs(np.log(v[1]['k'] / T))); res[idxs] = nxt + bl; nxt += int(bl.max()) + 1; per.append(T)
    np.save(p, res); (out / f'sub-{p2}.json').write_text(json.dumps(dict(fine=k, sub=int(nxt), **c.done()), indent=1)); log('sub', s, idx, nxt)


def ari(a, b):
    """Adjusted Rand index between two labelings of the same rows."""
    from collections import Counter
    n = len(a); ab = Counter(zip(a.tolist(), b.tolist())); c2 = lambda x: x * (x - 1) / 2
    sij = sum(c2(v) for v in ab.values()); sa = sum(c2(v) for v in np.bincount(a)); sb = sum(c2(v) for v in np.bincount(b)); e = sa * sb / c2(n)
    return float((sij - e) / (.5 * (sa + sb) - e))


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def compare(s, idx, p2):
    out = cdir(s, idx); sp = space(s); T15 = np.asarray(sp.truth()[:, :15]); A = np.load(OUT / 'idx' / s / idx / 'assign.i32.npy'); qp = query_parts(s, idx, A)[:, 0]
    d2 = OUT / 'p2' / s / p2; lab = np.asarray(np.load(d2 / 'N1x-near15.i32.npy', mmap_mode='r')[:, 0])
    res = {}
    def row_stats(name, rowlab, qlab):
        cnt = np.bincount(rowlab[rowlab >= 0]); cnt = cnt[cnt > 0]
        res[name] = dict(groups=int(len(cnt)), median=float(np.median(cnt)), largest=int(cnt.max()), smallest=int(cnt.min()), gini=gini(cnt), true15_same=100 * float((rowlab[T15] == qlab[:, None]).mean()))
    for sd_ in (0, 1):
        L = np.load(out / f'leiden-k150-s{sd_}.npy'); row_stats(f'leiden150-s{sd_}', L[A], L[qp])
    L0, L1 = np.load(out / 'leiden-k150-s0.npy'), np.load(out / 'leiden-k150-s1.npy'); rng = np.random.default_rng(3); smp = rng.choice(sp.n, 2000000, replace=False)
    res['seed_agreement_ari_rows'] = ari(L0[A[smp]], L1[A[smp]])
    if (out / f'sub-{p2}.npy').exists():
        Sb = np.load(out / f'sub-{p2}.npy'); fo = np.load(d2 / 'fine-offsets.i64.npy')
        if s in ('wiki', 'laion'):
            qf = None
        qlab = Sb[lab[sp.query_rows()]] if s != 'wiki' else None
        if qlab is None:   # wiki queries: the sub-container of the query's nearest fine centroid among its 8 nearest partitions' fine centroids
            FS = np.load(d2 / 'fine.f32.npy'); qn = np.load(OUT / 'idx' / s / idx / 'near15-query.u16.npy').astype(np.int64); Q = sp.queries(); qlab = np.empty(len(Q), np.int64)
            for i in range(len(Q)):
                cols = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in qn[i, :8]]); qlab[i] = Sb[cols[np.argmax(FS[cols] @ Q[i])]]
        row_stats(f'sub-{p2}', Sb[lab], qlab)
    if s == 'monet':
        for nm in ('labels-l1', 'labels-l2'):
            L = np.load(MONET / f'{nm}.i32.npy'); row_stats(f'M1 {nm}', L, L[sp.query_rows()])
    (out / f'compare-{p2}.json').write_text(json.dumps(res, indent=1)); log('compare', json.dumps(res, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
