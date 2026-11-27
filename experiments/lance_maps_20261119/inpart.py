"""P2: e-means as a further level inside the index's partitions (Lance env; rows read from the Lance table with take()).

  run <space> <idx> <top> [seed]    pass 1 + pass 2 for the arms N1, N1x, N2 (outputs OUT/p2/<s>/<idx>.<top>.s<seed>/)
  g1 <space> <idx> <top>            October env: G1, our global fine level chained under the index centroids

Pass 1, partition by partition (the index's own row lists; one Lance take per batch of partitions; 12 or 8 forked workers):
  fine e-means inside the partition (spherical, 3 epochs, one centroid per 64 rows; faiss NumpyEmeans), mid e-means (one
  per 1,024 rows, N2), each fine centroid placed among its 15 nearest partition centroids (micro_source10, radius 0.45 x
  its nearest partition's gap on the top), and N1's rows placed among the 15 nearest fine centroids of their own partition
  (radius from the gap among that partition's fine centroids: the only gap a single visit knows). One pass.
Between passes (no vectors): N2's mids placed among their 15 nearest partition centroids, then N2's fine centroids among
  their 15 nearest mids of their partition's 8 nearest partitions; global position trees.
Pass 2, partition by partition again: each row's 15 nearest fine centroids across its 8 nearest partitions (from the
  saved 15-nearest-partition ids, near15-vec), then the row placed with N1x's and with N2's fine positions (global gaps).
"""
import json, os, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from common import OUT, Cost, log, sd, space, unit, SEED  # noqa: E402

FINE_ROWS = int(os.environ.get('LM_FINE_ROWS', '64')); MID_ROWS = 1024; K = 15; RAD = .45; NEAR_PARTS = 8
_G = {}


def _init(cfg):
    """Worker initializer (spawned workers: no Lance state crosses a fork): arrays from files, trees rebuilt."""
    from scipy.spatial import cKDTree
    try:
        import faiss
        faiss.omp_set_num_threads(1)          # one core per worker (faiss's OpenMP pool otherwise starts RULER_THREADS threads)
    except ImportError:
        pass
    _G.update(seed=cfg['seed'])
    C = np.load(cfg['C']); W = np.load(cfg['W']).astype(np.float64); _G.update(C=C, cn=(C ** 2).sum(1), W=W, tree=cKDTree(np.unique(W, axis=0)))
    if 'FS' in cfg:
        WF = np.load(cfg['Wx']); W2 = np.load(cfg['W2'])
        _G.update(FS=np.load(cfg['FS']), fo=np.load(cfg['fo']), near=np.load(cfg['near'], mmap_mode='r'), Wx=WF, tx=cKDTree(np.unique(WF, axis=0)), W2=W2, t2=cKDTree(np.unique(W2, axis=0)))


def emeans(X, k, seed):
    from faiss.contrib.e_means import NumpyEmeans
    if k <= 1 or len(X) <= k:
        C = X.mean(0, keepdims=True) if k <= 1 else X.copy(); return unit(C)
    em = NumpyEmeans(X.shape[1], k, nepochs=3, seed=seed, spherical=True); C, _ = em.train(np.ascontiguousarray(X, np.float32)); return unit(np.asarray(C, np.float32))


def place(I, x, W, D, tree):
    """micro_source10 (t3.place) with K = min(15, anchors); one anchor -> the anchor's position."""
    from experiments.ruler_20261109 import t3
    k = I.shape[1]
    if k == 1:
        return W[I[:, 0]].astype(np.float64)
    return t3.place(I, x, W, D, tree, K=k, rfrac=RAD)


def l2near(X, C, k, cn=None):
    """k nearest rows of C to each row of X by squared L2 (Lance's rule for cosine: unit vector against the centroid)."""
    cn = (C ** 2).sum(1) if cn is None else cn; k = min(k, len(C)); s = 2 * X @ C.T - cn[None]
    I = np.argpartition(-s, k - 1, axis=1)[:, :k] if k < len(C) else np.tile(np.arange(len(C)), (len(X), 1))
    o = np.argsort(-np.take_along_axis(s, I, 1), axis=1, kind='stable'); return np.take_along_axis(I, o, 1)


def _pass1(job):
    from threadpoolctl import threadpool_limits
    from scipy.spatial import cKDTree
    p, rows, X = job; seed = _G['seed'] * 100003 + p
    with threadpool_limits(limits=1):
        X = unit(X); n = len(X); F = emeans(X, max(1, int(round(n / FINE_ROWS))), seed); Mi = emeans(X, max(1, int(round(n / MID_ROWS))), seed + 7)
        Ip = l2near(F, _G['C'], K, _G['cn']); Wf = place(Ip, F, _G['W'], _G['C'], _G['tree'])
        if len(F) > 1:
            Ir = l2near(X, F, K); Wr = place(Ir, X, Wf, F, cKDTree(np.unique(Wf, axis=0)) if len(np.unique(Wf, axis=0)) > 1 else _G['tree'])
        else:
            Wr = np.repeat(Wf, n, 0)
    return p, rows, F, Wf, Mi, Wr.astype(np.float32)


def _topk_masked(X, nb, FS, fo):
    """Each row's K nearest fine centroids among the fine centroids of its own candidate partitions nb (rows x 8)."""
    U = np.unique(nb); cols = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in U]); owner = np.repeat(np.arange(len(U)), [fo[u + 1] - fo[u] for u in U])
    s = X @ FS[cols].T; allowed = np.zeros((len(X), len(U)), bool); np.put_along_axis(allowed, np.searchsorted(U, nb), True, 1); s[~allowed[:, owner]] = -9
    k = min(K, s.shape[1]); J = np.argpartition(-s, k - 1, axis=1)[:, :k] if k < s.shape[1] else np.tile(np.arange(s.shape[1]), (len(s), 1))
    J = np.take_along_axis(J, np.argsort(-np.take_along_axis(s, J, 1), axis=1, kind='stable'), 1); I = cols[J]
    return I if k == K else np.concatenate([I, np.repeat(I[:, :1], K - k, 1)], 1)


def _pass2(job):
    """Rows grouped by their second-nearest partition, so each group's candidate union (and the dense product) stays small."""
    from threadpoolctl import threadpool_limits
    p, rows, X = job; FS = _G['FS']; fo = _G['fo']; near = _G['near']
    with threadpool_limits(limits=1):
        X = unit(X); nb = np.asarray(near[rows])[:, :NEAR_PARTS].astype(np.int64); I = np.empty((len(X), K), np.int64)   # 8 nearest partitions
        miss = ~(nb == p).any(1); nb[miss, -1] = p      # always include the row's own (Lance) partition: its 8 nearest may all be empty
        key = nb[:, 1] if NEAR_PARTS > 1 else nb[:, 0]
        for g in np.unique(key):
            m = np.flatnonzero(key == g)
            for a in range(0, len(m), 4096):
                mm = m[a:a + 4096]; I[mm] = _topk_masked(X[mm], nb[mm], FS, fo)
        Rx = place(I, X, _G['Wx'], FS, _G['tx']); R2 = place(I, X, _G['W2'], FS, _G['t2'])
    return p, rows, I.astype(np.int32), Rx.astype(np.float32), R2.astype(np.float32)


def bimap(pool, fn, it, depth):
    """pool.imap with at most `depth` tasks in flight (imap_unordered drains the generator eagerly: N3's slower workers let
    the whole table queue up in memory and the unit was OOM-killed at its 60 GB cap)."""
    from collections import deque
    pend = deque()
    for item in it:
        pend.append(pool.apply_async(fn, (item,)))
        while len(pend) >= depth:
            yield pend.popleft().get()
    while pend:
        yield pend.popleft().get()


def batches(ds, sp, assign, inv, P, per=64):
    """(partition, rows, float16 vectors) for every partition, read with one Lance take per `per` partitions."""
    live = np.flatnonzero(assign >= 0); order = live[np.argsort(assign[live], kind='stable')]; st = np.r_[0, np.cumsum(np.bincount(assign[live], minlength=P))]
    for a in range(0, P, per):
        b = min(P, a + per); rows = order[st[a]:st[b]]; ph = inv[rows]; o = np.argsort(ph); tb = ds.take(ph[o], columns=['vector', 'row'])
        got = tb['row'].to_numpy(); assert np.array_equal(got, rows[o]), 'take returned other rows'
        X = np.empty((len(rows), sp.dim), np.float16); X[o] = np.asarray(tb['vector'].combine_chunks().flatten().to_numpy(zero_copy_only=False)).reshape(-1, sp.dim)
        for p in range(a, b):
            lo, hi = st[p] - st[a], st[p + 1] - st[a]
            if hi > lo:
                yield p, rows[lo:hi], X[lo:hi]


def run(s, idx, top, seed=0, table=None):
    """table: a hard-link clone name (e.g. 'grow' for the growth half); rows not in it stay NaN in the layers."""
    import lance
    from scipy.spatial import cKDTree
    seed = int(seed); ftag = '' if FINE_ROWS == 64 else f'.f{FINE_ROWS}'; out = sd('p2', s, f'{idx}.{top}{ftag}.s{seed}'); d = OUT / 'idx' / s / idx
    if (out / 'done.json').exists():
        print('done'); return
    tname = f'{s}-{table}' if table else s
    sp = space(s); A = np.load(d / 'assign.i32.npy'); C = np.load(d / 'centroids.f32.npy'); P = len(C); W = np.load(d / f'top-{top}.npy').astype(np.float64)
    order = lance.dataset(str(OUT / 'tables' / f'{tname}.lance')).to_table(columns=['row'])['row'].to_numpy(); n = sp.n; nt = len(order)
    inv = np.full(n, -1, np.int64); inv[order] = np.arange(nt); assert (A[order] >= 0).all() and (A >= 0).sum() == nt
    T = int(os.environ.get('RULER_THREADS', '8')); cfg = dict(seed=seed, C=str(d / 'centroids.f32.npy'), W=str(d / f'top-{top}.npy')); _init(cfg)
    rec = dict(space=s, idx=idx, top=top, seed=seed, table=tname, partitions=P, rows=nt, fine_rows=FINE_ROWS, mid_rows=MID_ROWS, workers=T)
    # ---- pass 1
    c1 = Cost(f'p2-pass1-{s}-{idx}'); pool = get_context('spawn').Pool(T, _init, (cfg,), maxtasksperchild=16); ds = lance.dataset(str(OUT / 'tables' / f'{tname}.lance'))
    Fs = [None] * P; Wfs = [None] * P; Ms = [None] * P; R1 = np.lib.format.open_memmap(out / 'N1-layer.f32.npy', 'w+', np.float32, (n, 3)); R1[:] = np.nan; seen = 0
    for p, rows, F, Wf, Mi, Wr in bimap(pool, _pass1, batches(ds, sp, A, inv, P), 3 * T):
        Fs[p] = F; Wfs[p] = Wf; Ms[p] = Mi; R1[rows] = Wr; seen += len(rows)
        if p % 512 == 0:
            log('pass1', s, p, P, seen, round(time.monotonic() - c1.t0), 's')
    pool.close(); pool.join(); assert seen == nt and all(f is not None or not (A == p_).any() for p_, f in enumerate(Fs)); R1.flush(); del R1
    for p_ in range(P):                                    # empty partitions (MONET's default index has 162): no fine centroids
        if Fs[p_] is None:
            Fs[p_] = np.zeros((0, sp.dim), np.float32); Wfs[p_] = np.zeros((0, 3)); Ms[p_] = np.zeros((0, sp.dim), np.float32)
    fo = np.r_[0, np.cumsum([len(f) for f in Fs])]; FS = np.concatenate(Fs).astype(np.float32); WF = np.concatenate(Wfs); MS = np.concatenate(Ms).astype(np.float32)
    mo = np.r_[0, np.cumsum([len(m) for m in Ms])]; np.save(out / 'fine.f32.npy', FS); np.save(out / 'fine-offsets.i64.npy', fo); np.save(out / 'fine-pos-N1.f64.npy', WF)
    np.save(out / 'mid.f32.npy', MS); np.save(out / 'mid-offsets.i64.npy', mo); rec['pass1'] = c1.done(passes=1); rec.update(fine=len(FS), mid=len(MS))
    log('pass1 done', rec['pass1'])
    # ---- between passes: N2's levels (no vectors read)
    cb = Cost(f'p2-between-{s}-{idx}')
    Wm = place(l2near(MS, C, K), MS, W, C, _G['tree']); pn = l2near(C, C, NEAR_PARTS + 1)             # each partition's 8 nearest (self first)
    W2 = np.empty((len(FS), 3)); tm = cKDTree(np.unique(Wm, axis=0))
    for p in range(P):
        nb = pn[p][:NEAR_PARTS]; mc = np.concatenate([np.arange(mo[u], mo[u + 1]) for u in nb]); f = np.arange(fo[p], fo[p + 1])
        if len(f) and len(mc):
            I = mc[l2near(FS[f], MS[mc], K)]; W2[f] = place(I, FS[f], Wm, MS, tm)
        elif len(f):
            W2[f] = WF[f]
    np.save(out / 'mid-pos-N2.f64.npy', Wm); np.save(out / 'fine-pos-N2.f64.npy', W2); rec['between'] = cb.done(passes=0)
    # ---- pass 2 (N1x and N2 rows)
    c2 = Cost(f'p2-pass2-{s}-{idx}'); near = np.load(d / 'near15-vec.u16.npy', mmap_mode='r')
    np.save(out / 'fine-offsets.i64.npy', fo)
    cfg2 = dict(cfg, FS=str(out / 'fine.f32.npy'), fo=str(out / 'fine-offsets.i64.npy'), near=str(d / 'near15-vec.u16.npy'), Wx=str(out / 'fine-pos-N1.f64.npy'), W2=str(out / 'fine-pos-N2.f64.npy'))
    _init(cfg2); pool = get_context('spawn').Pool(T, _init, (cfg2,), maxtasksperchild=16); ds = lance.dataset(str(OUT / 'tables' / f'{tname}.lance'))
    Rx = np.lib.format.open_memmap(out / 'N1x-layer.f32.npy', 'w+', np.float32, (n, 3)); R2 = np.lib.format.open_memmap(out / 'N2-layer.f32.npy', 'w+', np.float32, (n, 3)); Rx[:] = np.nan; R2[:] = np.nan
    Ix = np.lib.format.open_memmap(out / 'N1x-near15.i32.npy', 'w+', np.int32, (n, K)); Ix[:] = -1; seen = 0
    for p, rows, I, rx, r2 in bimap(pool, _pass2, batches(ds, sp, A, inv, P), 3 * T):
        Ix[rows] = I; Rx[rows] = rx; R2[rows] = r2; seen += len(rows)
        if p % 512 == 0:
            log('pass2', s, p, P, seen, round(time.monotonic() - c2.t0), 's')
    pool.close(); pool.join(); assert seen == nt
    for m in (Rx, R2, Ix):
        m.flush()
    del Rx, R2, Ix; rec['pass2'] = c2.done(passes=1)
    for arm in ('N1', 'N1x', 'N2'):
        L = np.load(out / f'{arm}-layer.f32.npy', mmap_mode='r'); assert np.isfinite(L[order[::997]]).all()
    # queries (wiki, outside the table): the same rules from the query vector and its exact nearest partitions
    if s in ('wiki', 'laion'):
        Q = sp.queries(); qn = np.load(d / 'near15-query.u16.npy').astype(np.int64)
        q1 = np.empty((len(Q), 3)); qx = np.empty((len(Q), 3)); q2 = np.empty((len(Q), 3))
        for i in range(len(Q)):
            p = next(u for u in qn[i] if fo[u + 1] > fo[u]); f = np.arange(fo[p], fo[p + 1]); I = f[l2near(Q[i:i + 1], FS[f], K)]   # nearest non-empty partition
            q1[i] = place(I, Q[i:i + 1], WF, FS, cKDTree(np.unique(WF[f], axis=0)) if len(f) > 1 else _G['tree'])[0]
            cols = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in qn[i, :NEAR_PARTS]]); I = cols[l2near(Q[i:i + 1], FS[cols], K)]
            qx[i] = place(I, Q[i:i + 1], WF, FS, _G['tx'])[0]; q2[i] = place(I, Q[i:i + 1], W2, FS, _G['t2'])[0]
        for arm, q in (('N1', q1), ('N1x', qx), ('N2', q2)):
            np.save(out / f'{arm}-query.f32.npy', q.astype(np.float32))
    rec['bytes'] = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    (out / 'done.json').write_text(json.dumps(rec, indent=1)); log('p2 done', json.dumps(rec)[:2000])
    for arm in ('N1', 'N1x', 'N2'):
        m = sd('maps', s, f'{idx}.{top}{ftag}.{arm}.s{seed}'); (m / 'layer.path').write_text(str(out / f'{arm}-layer.f32.npy'))
        if s in ('wiki', 'laion'):
            os.symlink(out / f'{arm}-query.f32.npy', m / 'query.f32.npy') if not (m / 'query.f32.npy').exists() else None


def g1(s, idx, top):
    """Our global fine level (wiki: L2's e-means 2^20; MONET: M1's 2^18), each fine centroid placed among its 15 nearest
    index centroids, rows against their saved exact 15 nearest fine centroids (no new pass over the vectors except
    placement, which reads each row once)."""
    from experiments.ruler_20261109 import t3
    from scipy.spatial import cKDTree
    from common import WIKI, MONET
    m = sd('maps', s, f'{idx}.{top}.G1'); d = OUT / 'idx' / s / idx
    if (m / 'place.json').exists():
        print('done'); return
    sp = space(s); c = Cost(f'g1-{s}-{idx}-{top}'); C = np.load(d / 'centroids.f32.npy'); W = np.load(d / f'top-{top}.npy').astype(np.float64)
    if s in ('wiki', 'laion'):
        V = np.load(WIKI / 'level20' / 'centroids.npy').astype(np.float32); I = np.load(WIKI / 'top15-20.i32.npy', mmap_mode='r')
    else:
        V = np.load(MONET / 'levels' / '18' / 'centroids.npy').astype(np.float32); I = np.load(MONET / 'top15-18.i32.npy', mmap_mode='r')
    Ip = np.concatenate([l2near(V[a:a + 8192], C, K) for a in range(0, len(V), 8192)]); WV = place(Ip, V, W, C, cKDTree(np.unique(W, axis=0))); np.save(m / 'fine-pos.f64.npy', WV)
    R = t3.place_all(I, lambda r: unit(sp.take(np.arange(int(r[0]), int(r[-1]) + 1))), WV, V, {}); assert R.shape == (sp.n, 3) and np.isfinite(R).all(); np.save(m / 'layer.f32.npy', R.astype(np.float32))
    if s in ('wiki', 'laion'):
        Q = sp.queries(); Iq = np.concatenate([np.argsort(-(Q[a:a + 256] @ V.T), axis=1)[:, :K] for a in range(0, len(Q), 256)]).astype(np.int32)
        np.save(m / 'query.f32.npy', t3.place_all(Iq, lambda r: Q[r], WV, V, {}).astype(np.float32))
    (m / 'place.json').write_text(json.dumps(dict(space=s, arm='G1', fine=len(V), note='fine level and row ids from the ruler builds (read in place); queries by exact cosine top 15 over the fine level', **c.done(passes=1)), indent=1)); log('g1', s, idx, top)


def grow_place(s, prev, table='grow'):
    """P4 step 3: place the appended rows (in table <s>-<table> but not mapped in p2 dir `prev`) from the existing fine
    centroids and positions, by N1x's and N2's rules; the old rows are copied unchanged. Rows are read from the grown
    table with take(), grouped by their nearest old partition (near15-vec of the half index). One pass over the new rows."""
    import lance
    d0 = OUT / 'p2' / s / prev; out = sd('p2', s, prev + '.grown'); idx = prev.split('.')[0]; d = OUT / 'idx' / s / idx
    if (out / 'done.json').exists():
        print('done'); return
    n3 = '.n3.' in prev; arms = ('N3',) if n3 else ('N1x', 'N2')
    sp = space(s); n = sp.n; c = Cost(f'p4-place-{s}-{prev}'); Lx = np.load(d0 / f'{arms[0]}-layer.f32.npy'); L2 = np.load(d0 / f'{arms[-1]}-layer.f32.npy')
    ds = lance.dataset(str(OUT / 'tables' / f'{s}-{table}.lance')); order = ds.to_table(columns=['row'])['row'].to_numpy(); inv = np.full(n, -1, np.int64); inv[order] = np.arange(len(order))
    new = order[~np.isfinite(Lx[order, 0])]; near = np.load(d / 'near15-vec.u16.npy', mmap_mode='r'); P = len(np.load(d / 'centroids.f32.npy'))
    lab = np.full(n, -1, np.int32); lab[new] = np.asarray(near[new][:, 0]).astype(np.int32)
    cfg = dict(seed=0, C=str(d / 'centroids.f32.npy'), W=str(d / 'top-umap-s0.npy') if (d / 'top-umap-s0.npy').exists() else str(next(d.glob('top-*.npy'))),
               FS=str(d0 / ('level2.f32.npy' if n3 else 'fine.f32.npy')), fo=str(d0 / ('level2-offsets.i64.npy' if n3 else 'fine-offsets.i64.npy')), near=str(d / 'near15-vec.u16.npy'),
               Wx=str(d0 / ('level2-pos.f64.npy' if n3 else 'fine-pos-N1.f64.npy')), W2=str(d0 / ('level2-pos.f64.npy' if n3 else 'fine-pos-N2.f64.npy')))
    T = int(os.environ.get('RULER_THREADS', '8')); pool = get_context('spawn').Pool(T, _init, (cfg,), maxtasksperchild=16); seen = 0; Ix = np.full((n, K), -1, np.int32)
    for p, rows, I, rx, r2 in bimap(pool, _pass2, batches(ds, sp, lab, inv, P), 3 * T):
        Lx[rows] = rx; L2[rows] = r2; Ix[rows] = I; seen += len(rows)
    pool.close(); pool.join(); assert seen == len(new) and np.isfinite(Lx[order]).all() and np.isfinite(L2[order]).all()
    old = np.setdiff1d(order, new); L0 = np.load(d0 / f'{arms[0]}-layer.f32.npy', mmap_mode='r'); moved = int((np.asarray(L0[old]) != Lx[old]).any(1).sum())
    np.save(out / f'{arms[0]}-layer.f32.npy', Lx)
    if not n3:
        np.save(out / 'N2-layer.f32.npy', L2); np.save(out / 'N1x-near15-new.i32.npy', Ix[new]); np.save(out / 'new-rows.i64.npy', new)
    rec = dict(space=s, prev=prev, table=table, old_rows=int(len(old)), new_rows=int(len(new)), old_rows_moved=moved, **c.done(passes=0.5, note='one read of the new rows only'))
    (out / 'done.json').write_text(json.dumps(rec, indent=1)); log('grow_place', rec)
    for arm in arms:
        m = sd('maps', s, f'{prev}.grown.{arm}'); (m / 'layer.path').write_text(str(out / f'{arm}-layer.f32.npy'))
        if s in ('wiki', 'laion'):
            q = d0 / f'{arm}-query.f32.npy'
            if q.exists() and not (m / 'query.f32.npy').exists():
                os.symlink(q, m / 'query.f32.npy')


# ---------------------------------------------------------------- N3: our chain's depth inside the partitions
N3_ROWS = (1280, 160, 40)   # the ruler chain's 2^15 / 2^18 / 2^20 on 42M rows, as rows per centroid


def _pass1_n3(job):
    from threadpoolctl import threadpool_limits
    p, rows, X = job; seed = _G['seed'] * 100003 + p
    with threadpool_limits(limits=1):
        X = unit(X); n = len(X); return p, [emeans(X, max(1, int(round(n / r))), seed + 11 * j) for j, r in enumerate(N3_ROWS)]


def run3(s, idx, top, seed=0, table=None):
    """N3: three levels inside each partition at one per 1,280 / 160 / 40 rows (the working chain's ratios). Level 1 placed
    among its 15 nearest partition centroids, each finer level among its 15 nearest of the level above within the
    partition's 8 nearest partitions, rows as N1x (15 nearest finest across their 8 nearest partitions). Two passes."""
    import lance
    from scipy.spatial import cKDTree
    seed = int(seed); out = sd('p2', s, f'{idx}.{top}.n3.s{seed}'); d = OUT / 'idx' / s / idx
    if (out / 'done.json').exists():
        print('done'); return
    tname = f'{s}-{table}' if table else s
    sp = space(s); A = np.load(d / 'assign.i32.npy'); C = np.load(d / 'centroids.f32.npy'); P = len(C); W = np.load(d / f'top-{top}.npy').astype(np.float64)
    order = lance.dataset(str(OUT / 'tables' / f'{tname}.lance')).to_table(columns=['row'])['row'].to_numpy(); n = sp.n; nt = len(order); inv = np.full(n, -1, np.int64); inv[order] = np.arange(nt)
    T = int(os.environ.get('RULER_THREADS', '8')); cfg = dict(seed=seed, C=str(d / 'centroids.f32.npy'), W=str(d / f'top-{top}.npy')); _init(cfg)
    rec = dict(space=s, idx=idx, top=top, seed=seed, table=tname, partitions=P, rows=nt, levels_rows=N3_ROWS, workers=T)
    c1 = Cost(f'p2-n3-pass1-{s}-{idx}'); pool = get_context('spawn').Pool(T, _init, (cfg,), maxtasksperchild=16); ds = lance.dataset(str(OUT / 'tables' / f'{tname}.lance'))
    Ls = [[np.zeros((0, sp.dim), np.float32)] * P for _ in N3_ROWS]
    for p, lv in bimap(pool, _pass1_n3, batches(ds, sp, A, inv, P), 3 * T):
        for j in range(len(N3_ROWS)):
            Ls[j][p] = lv[j]
    pool.close(); pool.join(); rec['pass1'] = c1.done(passes=1)
    cb = Cost(f'p2-n3-between-{s}-{idx}'); pn = l2near(C, C, NEAR_PARTS + 1); prevW, prevV, prevo = None, None, None; tops = []
    for j in range(len(N3_ROWS)):
        V = np.concatenate(Ls[j]).astype(np.float32); o = np.r_[0, np.cumsum([len(x) for x in Ls[j]])]; Wj = np.empty((len(V), 3))
        if j == 0:
            Wj = place(np.concatenate([l2near(V[a:a + 8192], C, K) for a in range(0, len(V), 8192)]), V, W, C, _G['tree'])
        else:
            tr = cKDTree(np.unique(prevW, axis=0))
            for p in range(P):
                f = np.arange(o[p], o[p + 1])
                if not len(f):
                    continue
                mc = np.concatenate([np.arange(prevo[u], prevo[u + 1]) for u in pn[p][:NEAR_PARTS]])
                Wj[f] = place(mc[l2near(V[f], prevV[mc], K)], V[f], prevW, prevV, tr) if len(mc) else W[p][None].repeat(len(f), 0)
        np.save(out / f'level{j}.f32.npy', V); np.save(out / f'level{j}-offsets.i64.npy', o); np.save(out / f'level{j}-pos.f64.npy', Wj); prevW, prevV, prevo = Wj, V, o
    rec['between'] = cb.done(passes=0); rec['centroids'] = [int(len(np.load(out / f'level{j}.f32.npy', mmap_mode='r'))) for j in range(len(N3_ROWS))]
    jl = len(N3_ROWS) - 1; cfg2 = dict(cfg, FS=str(out / f'level{jl}.f32.npy'), fo=str(out / f'level{jl}-offsets.i64.npy'), near=str(d / 'near15-vec.u16.npy'), Wx=str(out / f'level{jl}-pos.f64.npy'), W2=str(out / f'level{jl}-pos.f64.npy'))
    _init(cfg2); c2 = Cost(f'p2-n3-pass2-{s}-{idx}'); pool = get_context('spawn').Pool(T, _init, (cfg2,), maxtasksperchild=16); ds = lance.dataset(str(OUT / 'tables' / f'{tname}.lance'))
    R = np.lib.format.open_memmap(out / 'N3-layer.f32.npy', 'w+', np.float32, (n, 3)); R[:] = np.nan; seen = 0
    for p, rows, I, rx, r2 in bimap(pool, _pass2, batches(ds, sp, A, inv, P), 3 * T):
        R[rows] = rx; seen += len(rows)
    pool.close(); pool.join(); assert seen == nt; R.flush(); del R; rec['pass2'] = c2.done(passes=1)
    if s in ('wiki', 'laion'):
        Q = sp.queries(); qn = np.load(d / 'near15-query.u16.npy').astype(np.int64); FS = _G['FS']; fo = _G['fo']; q = np.empty((len(Q), 3))
        for i in range(len(Q)):
            cols = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in qn[i, :NEAR_PARTS]]); I = cols[l2near(Q[i:i + 1], FS[cols], K)]; q[i] = place(I, Q[i:i + 1], _G['Wx'], FS, _G['tx'])[0]
        np.save(out / 'N3-query.f32.npy', q.astype(np.float32))
    (out / 'done.json').write_text(json.dumps(rec, indent=1)); log('p2 done n3', json.dumps(rec)[:1500])
    m = sd('maps', s, f'{idx}.{top}.N3.s{seed}'); (m / 'layer.path').write_text(str(out / 'N3-layer.f32.npy'))
    if s in ('wiki', 'laion') and not (m / 'query.f32.npy').exists():
        os.symlink(out / 'N3-query.f32.npy', m / 'query.f32.npy')


def finish_queries(s, idx, top, seed=0, pass1_s=None, pass2_s=None):
    """Recovery after a run whose passes finished but whose query step failed (empty nearest partition): place the
    queries from the saved levels and write done.json; pass timings come from the run's log (given as arguments)."""
    from scipy.spatial import cKDTree
    out = OUT / 'p2' / s / f'{idx}.{top}.s{int(seed)}'; d = OUT / 'idx' / s / idx; sp = space(s)
    FS = np.load(out / 'fine.f32.npy'); fo = np.load(out / 'fine-offsets.i64.npy'); WF = np.load(out / 'fine-pos-N1.f64.npy'); W2 = np.load(out / 'fine-pos-N2.f64.npy')
    C = np.load(d / 'centroids.f32.npy'); W = np.load(d / f'top-{top}.npy').astype(np.float64); tree = cKDTree(np.unique(W, axis=0)); tx = cKDTree(np.unique(WF, axis=0)); t2 = cKDTree(np.unique(W2, axis=0))
    Q = sp.queries(); qn = np.load(d / 'near15-query.u16.npy').astype(np.int64); q1 = np.empty((len(Q), 3)); qx = np.empty((len(Q), 3)); q2 = np.empty((len(Q), 3))
    for i in range(len(Q)):
        p = next(u for u in qn[i] if fo[u + 1] > fo[u]); f = np.arange(fo[p], fo[p + 1]); I = f[l2near(Q[i:i + 1], FS[f], K)]
        q1[i] = place(I, Q[i:i + 1], WF, FS, cKDTree(np.unique(WF[f], axis=0)) if len(f) > 1 else tree)[0]
        cols = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in qn[i, :NEAR_PARTS]]); I = cols[l2near(Q[i:i + 1], FS[cols], K)]
        qx[i] = place(I, Q[i:i + 1], WF, FS, tx)[0]; q2[i] = place(I, Q[i:i + 1], W2, FS, t2)[0]
    for arm, q in (('N1', q1), ('N1x', qx), ('N2', q2)):
        np.save(out / f'{arm}-query.f32.npy', q.astype(np.float32))
        m = sd('maps', s, f'{idx}.{top}.{arm}.s{int(seed)}'); (m / 'layer.path').write_text(str(out / f'{arm}-layer.f32.npy'))
        if not (m / 'query.f32.npy').exists():
            os.symlink(out / f'{arm}-query.f32.npy', m / 'query.f32.npy')
    rec = dict(space=s, idx=idx, top=top, seed=int(seed), fine=len(FS), recovered=True, pass1=dict(wall_s=float(pass1_s) if pass1_s else None, passes=1), pass2=dict(wall_s=float(pass2_s) if pass2_s else None, passes=1),
               note='queries placed by finish_queries after the run failed in its query step (a query whose nearest partition is empty); passes complete; pass timings from the log', bytes=sum(p.stat().st_size for p in out.iterdir() if p.is_file()))
    (out / 'done.json').write_text(json.dumps(rec, indent=1)); log('finish_queries', rec)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
