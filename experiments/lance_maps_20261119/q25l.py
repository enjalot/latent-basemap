"""Q25's Lance arm (plan-q25-finest-centroid-network-20261120, part B), October env (run.sh oct).

Inputs (read only): the G12 recipe's artifacts, p2/<space>/ivfpq_e32k.umap-s0.s0/ (fine centroids one per 64 rows inside the
32,768 e-means partitions, each row's saved 15 nearest fine centroids N1x-near15) and idx/<space>/ivfpq_e32k/.
Fits go through t2 with folders under ruler-20261109/q25/ (one seed, 42).

  prep <s> [half]           unit fine centroids as training rows (half: P4's half-table fine level, for B3)
  graph <s> [half] / fit <s> <updates> [half]
  b1 <s> <updates>          fine centroids positioned by the network; rows from their saved fine ids; queries (Wikipedia)
                            by the N1x rule -> maps/<s>/ivfpq_e32k.q25[-uN].N1x
  nettop <s>                the comparator P2 did not build: N1x with the small-network top (net-c100 on the 32,768
                            partition centroids, P1), fine centroids re-placed among their 15 nearest partitions, same rows
  b4 <s> <updates>          the partition centroids positioned by the same network; rows among their 15 nearest partitions
                            (P1's I1 under this layout) -> maps/<s>/ivfpq_e32k.q25[-uN].I1
  levels <s> <map> <posfile> per-level error of the fine level
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from common import OUT, Cost, log, sd, space, unit  # noqa: E402

Q = Path('/data2/latent-basemap-research/ruler-20261109/q25'); FULLU = 650874
P2 = {s: OUT / 'p2' / s / 'ivfpq_e32k.umap-s0.s0' for s in ('wiki', 'monet')}; IDX = 'ivfpq_e32k'


def ds_of(s, half=False):
    return f'lance-{s}' + ('-half' if half else '')


def _t2(s, half=False):
    from experiments.ruler_20261109 import t2
    ds = ds_of(s, half); tp = Q / ds / 'train.f32.npy'; t2.T2 = Q / 't2'; t2.WIDTH = 2048; t2.tpath = lambda d: tp; t2.DIM[ds] = space(s).dim
    return t2, ds, tp


def qledger(tag, sec, note=''):
    sys.path.insert(0, '/home/enjalot/code/latent-basemap/experiments/ruler_20261109')
    from experiments.ruler_20261109 import q25
    q25.ledger(tag, sec, note)


def prep(s, half=''):
    src = (OUT / 'p2' / s / 'g_half.umap-s0.s0' / 'fine.f32.npy') if half else P2[s] / 'fine.f32.npy'
    _, ds, tp = _t2(s, bool(half)); tp.parent.mkdir(parents=True, exist_ok=True)
    if tp.exists():
        print('done'); return
    V = unit(np.load(src)); assert np.isfinite(V).all(); np.save(tp, V.astype(np.float32)); log('prep', ds, V.shape)


def graph(s, half=''):
    t2, ds, tp = _t2(s, bool(half)); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.graph(ds, N)
    fr = json.loads((t2.T2 / ds / f'graph-n{N}' / 'fuzzy.json').read_text()); qledger(f'graph-{ds}', fr.get('knn_gpu_seconds', 0), f'{N} rows, {fr["edge_count"]} edges, wall {time.monotonic() - t:.0f} s')


def fit(s, updates=FULLU, half=''):
    t2, ds, tp = _t2(s, bool(half)); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.fit(ds, N, updates=int(updates))
    fj = t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates)) / 'fit.json'; el = json.loads(fj.read_text())['elapsed_seconds'] if fj.exists() else time.monotonic() - t
    qledger(f'fit-{ds}-u{updates}', el, f'lease-held (fit.json elapsed); lane wall incl. lease wait {time.monotonic() - t:.0f} s')


def tag(updates):
    return 'q25' if int(updates) == FULLU else f'q25-u{int(updates)}'


def model(s, updates, half=False):
    import torch
    from basemap.coarse.models import global_checkpoint
    t2, ds, tp = _t2(s, half); N = len(np.load(tp, mmap_mode='r')); torch.set_num_threads(12)
    return global_checkpoint(t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates)) / f'model-u{int(updates)}.pt', 'cpu')[0]


def project(m, X):
    from basemap.coarse.models import forward_global
    X = np.asarray(X, np.float32); W = np.concatenate([forward_global(m, X[a:a + 65536]) for a in range(0, len(X), 65536)]).astype(np.float64)
    assert np.isfinite(W).all() and W.std(0).min() > 0; return W


def query_ids(s):
    """Wikipedia queries' 15 nearest fine centroids among their 8 nearest partitions (the N1x rule), cached."""
    p = Q / ds_of(s) / 'query-near15.i32.npy'
    if p.exists():
        return np.load(p)
    FS = np.load(P2[s] / 'fine.f32.npy'); fo = np.load(P2[s] / 'fine-offsets.i64.npy'); qn = np.load(OUT / 'idx' / s / IDX / 'near15-query.u16.npy').astype(np.int64); Qv = space(s).queries()
    I = np.empty((len(Qv), 15), np.int32)
    for i in range(len(Qv)):
        cols = np.concatenate([np.arange(fo[u], fo[u + 1]) for u in qn[i, :8]]); sc = FS[cols] @ Qv[i]; I[i] = cols[np.argsort(-sc)[:15]]
    np.save(p, I); return I


def _layer(s, mname, W, D, I, note, qI=None):
    """Rows placed from saved ids against positions W of anchors D; map dir in the Lance maps folder."""
    from experiments.ruler_20261109 import t3
    sp = space(s); out = sd('maps', s, mname); c = Cost(f'q25-place-{s}-{mname}')
    if (out / 'place.json').exists():
        print('done', mname); return
    R = t3.place_all(I, lambda r: unit(sp.take(np.arange(int(r[0]), int(r[-1]) + 1))), W, D, {}); assert R.shape == (sp.n, 3) and np.isfinite(R).all()
    np.save(out / 'layer.f32.npy', R.astype(np.float32))
    if s in ('wiki', 'laion'):
        Qv = sp.queries(); q = t3.place_all(qI, lambda r: Qv[r], W, D, {}); np.save(out / 'query.f32.npy', q.astype(np.float32))
    (out / 'place.json').write_text(json.dumps(dict(space=s, map=mname, note=note, **c.done(passes=1)), indent=1)); log('placed', s, mname)


class _I32:
    def __init__(self, I):
        self.I = I

    def __len__(self):
        return len(self.I)

    def __getitem__(self, k):
        return np.asarray(self.I[k]).astype(np.int32)


def b1(s, updates=FULLU):
    m = model(s, updates); FS = np.load(P2[s] / 'fine.f32.npy'); W = project(m, FS); d = Q / ds_of(s); np.save(d / f'fine-pos-{tag(updates)}.npy', W)
    I = np.load(P2[s] / 'N1x-near15.i32.npy', mmap_mode='r'); qI = query_ids(s) if s == 'wiki' else None
    _layer(s, f'{IDX}.{tag(updates)}.N1x', W, FS, _I32(I), f'Q25 B1/B2: fine centroids by the network ({updates} updates); rows from saved N1x ids', qI)


def nettop(s):
    """N1x under P1's small-network top: fine centroids placed among their 15 nearest partitions with top-net positions."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import inpart
    from scipy.spatial import cKDTree
    C = np.load(OUT / 'idx' / s / IDX / 'centroids.f32.npy'); Wt = np.load(OUT / 'idx' / s / IDX / 'top-net.npy').astype(np.float64); FS = np.load(P2[s] / 'fine.f32.npy')
    Ip = np.concatenate([inpart.l2near(FS[a:a + 8192], C, 15) for a in range(0, len(FS), 8192)]); W = inpart.place(Ip, FS, Wt, C, cKDTree(np.unique(Wt, axis=0)))
    np.save(Q / ds_of(s) / 'fine-pos-nettop.npy', W); I = np.load(P2[s] / 'N1x-near15.i32.npy', mmap_mode='r'); qI = query_ids(s) if s == 'wiki' else None
    _layer(s, f'{IDX}.net.N1x', W, FS, _I32(I), 'N1x under the small-network top (P1 net-c100 on the partition centroids)', qI)


def b4(s, updates=FULLU):
    """B4: partition centroids by the Q25 network; rows among their 15 nearest partitions (P1's I1)."""
    m = model(s, updates); C = np.load(OUT / 'idx' / s / IDX / 'centroids.f32.npy'); W = project(m, unit(C)); np.save(Q / ds_of(s) / f'part-pos-{tag(updates)}.npy', W)
    I = np.load(OUT / 'idx' / s / IDX / 'near15-vec.u16.npy', mmap_mode='r'); qI = np.load(OUT / 'idx' / s / IDX / 'near15-query.u16.npy').astype(np.int32) if s == 'wiki' else None
    _layer(s, f'{IDX}.{tag(updates)}.I1', W, C, _I32(I), 'Q25 B4: partition centroids positioned by the fine-centroid network', qI)


def levels(s, name, posfile, nq=4096):
    """Per-level error of the fine level: sampled fine centroids as queries; share of their k nearest positions in their true
    top 0.1% / 1% among the fine level (j1.levels' measure)."""
    from scipy.spatial import cKDTree
    p = Q / ds_of(s) / f'levels-{name}.json'
    if p.exists():
        print('done'); return
    V = np.load(P2[s] / 'fine.f32.npy'); W = np.load(posfile); n = len(V); rng = np.random.default_rng(21); qs = np.sort(rng.choice(n, nq, replace=False)); ks = [15, 100, 400]
    _, I = cKDTree(W).query(W[qs], k=max(ks) + 1, workers=12); I = I[:, 1:]; n01 = max(int(n * .001), 15); n1 = int(n * .01); t01 = np.empty(nq); t1 = np.empty(nq); si = np.empty(I.shape, np.float32)
    for a in range(0, nq, 256):
        sm = V[qs[a:a + 256]] @ V.T; sm[np.arange(len(sm)), qs[a:a + 256]] = -9
        t01[a:a + 256] = np.partition(sm, -n01, axis=1)[:, -n01]; t1[a:a + 256] = np.partition(sm, -n1, axis=1)[:, -n1]; si[a:a + 256] = np.take_along_axis(sm, I[a:a + 256], 1)
    rec = {f'top01_k{k}': 100 * float((si[:, :k] >= t01[:, None]).mean()) for k in ks} | {f'top1_k{k}': 100 * float((si[:, :k] >= t1[:, None]).mean()) for k in ks} | dict(centroids=n, positions=str(posfile))
    p.write_text(json.dumps(rec, indent=1)); log('levels', s, name, rec)


# ---------------------------------------------------------------- B3: partitions split by optimize
def b3prep(s):
    """The grown fine level after P4's optimize: the half map's fine centroids, minus those of the partitions optimize split,
    plus e-means fine centroids (one per 64 rows) refitted inside each new child partition over its rows (old and new).
    Writes q25/lance-<s>-grown/train.f32.npy and b3.npz (which centroids are new, which old ones were dropped)."""
    import inpart
    d0, d1 = OUT / 'idx' / s / 'g_half', OUT / 'idx' / s / 'g_opt'; ph = OUT / 'p2' / s / 'g_half.umap-s0.s0'
    C0 = unit(np.load(d0 / 'centroids.f32.npy')); C1 = unit(np.load(d1 / 'centroids.f32.npy')); A1 = np.load(d1 / 'assign.i32.npy')
    sm = C1 @ C0.T; kept = sm.max(1) > 0.99999; old_kept = np.zeros(len(C0), bool); old_kept[sm.argmax(1)[kept]] = True
    gone = np.flatnonzero(~old_kept); new = np.flatnonzero(~kept)
    FS = np.load(ph / 'fine.f32.npy'); fo = np.load(ph / 'fine-offsets.i64.npy'); drop = np.concatenate([np.arange(fo[g], fo[g + 1]) for g in gone])
    sp = space(s); Fn = []; owner = []
    for c in new:
        rows = np.flatnonzero(A1 == c); X = unit(sp.take(rows)); F = inpart.emeans(X, max(1, int(round(len(X) / 64))), 20261120 + int(c)); Fn.append(F); owner.append(np.full(len(F), c))
    Fn = np.concatenate(Fn).astype(np.float32); keepf = np.setdiff1d(np.arange(len(FS)), drop)
    G = np.concatenate([FS[keepf], Fn]).astype(np.float32); _, ds, tp = _t2(s); ds = f'lance-{s}-grown'; tg = Q / ds; tg.mkdir(parents=True, exist_ok=True)
    np.save(tg / 'train.f32.npy', G); np.savez(tg / 'b3.npz', kept_fine=keepf, n_new=len(Fn), new_owner=np.concatenate(owner), gone=gone, new_parts=new, dropped_fine=drop)
    log('b3prep', s, dict(split_partitions=len(gone), new_partitions=len(new), dropped_fine=len(drop), new_fine=len(Fn), grown_fine=len(G)))


def _t2g(s):
    from experiments.ruler_20261109 import t2
    ds = f'lance-{s}-grown'; tp = Q / ds / 'train.f32.npy'; t2.T2 = Q / 't2'; t2.WIDTH = 2048; t2.tpath = lambda d: tp; t2.DIM[ds] = space(s).dim
    return t2, ds, tp


def b3fit(s, updates=100000):
    t2, ds, tp = _t2g(s); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.graph(ds, N); t2.fit(ds, N, updates=int(updates))
    fr = json.loads((t2.T2 / ds / f'graph-n{N}' / 'fuzzy.json').read_text()); el = json.loads((t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates)) / 'fit.json').read_text())['elapsed_seconds']
    qledger(f'b3-{ds}', el + fr.get('knn_gpu_seconds', 0), f'graph + short fit on the grown fine level, lease-held; lane wall {time.monotonic() - t:.0f} s')


def b3eval(s, updates=100000):
    """New fine centroids (inside the split partitions) positioned by the half network, which never saw them, against the
    network refitted on the grown fine level: (1) per-level error of the new centroids as queries against the whole grown
    fine level, under each set of positions; (2) the distance from each new centroid's half-network position to its
    refitted position after aligning the two frames (similarity Procrustes on the kept centroids), in units of the
    median nearest-neighbor gap."""
    from scipy.spatial import cKDTree
    from basemap.coarse.models import global_checkpoint
    import torch
    torch.set_num_threads(12)
    tg = Q / f'lance-{s}-grown'; z = np.load(tg / 'b3.npz'); G = np.load(tg / 'train.f32.npy'); nk = len(z['kept_fine']); new = np.arange(nk, len(G))
    mh = model(s, updates, half=True); t2, ds, tp = _t2g(s); mg = global_checkpoint(t2.T2 / ds / 'fits' / t2.fname(ds, len(G), int(updates)) / f'model-u{int(updates)}.pt', 'cpu')[0]
    Wh = project(mh, G); Wg = project(mg, G); np.save(tg / 'pos-half-net.npy', Wh); np.save(tg / 'pos-refit-net.npy', Wg)
    def proc(A, B):  # similarity transform of A onto B
        ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb; U, S_, Vt = np.linalg.svd(A0.T @ B0); R = U @ Vt; sc = S_.sum() / (A0 ** 2).sum(); return lambda X: (X - ma) @ R * sc + mb
    T = proc(Wh[:nk], Wg[:nk]); gap = np.median(cKDTree(Wg).query(Wg[::37], k=2)[0][:, 1]); dist = np.linalg.norm(T(Wh[new]) - Wg[new], axis=1) / gap
    kept_dist = np.linalg.norm(T(Wh[:nk:37]) - Wg[:nk:37], axis=1) / gap
    rec = dict(space=s, new_fine=len(new), grown_fine=len(G), distance_new_in_gaps=dict(median=float(np.median(dist)), p90=float(np.quantile(dist, .9))),
               distance_kept_in_gaps=dict(median=float(np.median(kept_dist)), p90=float(np.quantile(kept_dist, .9))))
    n01 = max(int(len(G) * .001), 15)
    for name, W in (('half_network', Wh), ('refit_network', Wg)):
        _, I = cKDTree(W).query(W[new], k=101, workers=12); I = I[:, 1:]; si = np.empty(I.shape, np.float32); t01 = np.empty(len(new))
        for a in range(0, len(new), 256):
            sm = G[new[a:a + 256]] @ G.T; sm[np.arange(len(sm)), new[a:a + 256]] = -9; t01[a:a + 256] = np.partition(sm, -n01, axis=1)[:, -n01]; si[a:a + 256] = np.take_along_axis(sm, I[a:a + 256], 1)
        rec[name] = {f'top01_k{k}': 100 * float((si[:, :k] >= t01[:, None]).mean()) for k in (15, 100)}
    (tg / 'b3.json').write_text(json.dumps(rec, indent=1)); log('b3eval', rec)


# ---------------------------------------------------------------- seeds of the partition-level tops (owner, 2026-11-21)
def netseed(s, seed):
    """P1's net-c100 on the 32,768 partition centroids (maps.net: T2's recipe, 100,000 updates, own 15-NN graph, same
    graph files) with another seed; positions -> idx/<s>/ivfpq_e32k/top-net-s<seed>.npy."""
    from experiments.ruler_20261109 import t2
    seed = int(seed); d = OUT / 'idx' / s / IDX; p = d / f'top-net-s{seed}.npy'
    if p.exists():
        print('done'); return
    tp = d / 'netc' / s / 'train.f32.npy'; t2.T2 = d / 'netc'; t2.WIDTH = 2048; t2.tpath = lambda ds: tp; t2.DIM[s] = space(s).dim; n = 32768
    t2.graph(s, n); t = time.monotonic(); t2.fit(s, n, updates=100000, seed=seed)
    fd = d / 'netc' / s / 'fits' / t2.fname(s, n, 100000, seed); el = json.loads((fd / 'fit.json').read_text())['elapsed_seconds']; qledger(f'netc-{s}-s{seed}', el, f'lease-held; lane wall {time.monotonic() - t:.0f} s')
    import torch
    from basemap.coarse.models import global_checkpoint
    torch.set_num_threads(12); m = global_checkpoint(fd / 'model-u100000.pt', 'cpu')[0]; np.save(p, project(m, np.load(tp)))


def topmap(s, top):
    """N1x under a given partition-level top (idx/<s>/ivfpq_e32k/top-<top>.npy): fine centroids placed among their 15
    nearest partitions (the recipe's chain step), rows from their saved fine ids. top=umap-s0 must reproduce P2's layer."""
    import inpart
    from scipy.spatial import cKDTree
    C = np.load(OUT / 'idx' / s / IDX / 'centroids.f32.npy'); Wt = np.load(OUT / 'idx' / s / IDX / f'top-{top}.npy').astype(np.float64); FS = np.load(P2[s] / 'fine.f32.npy')
    Ip = np.concatenate([inpart.l2near(FS[a:a + 8192], C, 15) for a in range(0, len(FS), 8192)]); W = inpart.place(Ip, FS, Wt, C, cKDTree(np.unique(Wt, axis=0)))
    np.save(Q / ds_of(s) / f'fine-pos-{top}.npy', W); I = np.load(P2[s] / 'N1x-near15.i32.npy', mmap_mode='r'); qI = query_ids(s) if s == 'wiki' else None
    _layer(s, f'{IDX}.{top}.N1x', W, FS, _I32(I), f'N1x under the partition top {top}', qI)


def check_umap0(s):
    """Proof of topmap: with the UMAP s0 top it must reproduce P2's N1x layer (positions of the fine level and rows)."""
    a = np.load(Q / ds_of(s) / 'fine-pos-umap-s0.npy'); b = np.load(P2[s] / 'fine-pos-N1.f64.npy'); la = np.load(OUT / 'maps' / s / f'{IDX}.umap-s0.N1x' / 'layer.f32.npy', mmap_mode='r'); lb = np.load(P2[s] / 'N1x-layer.f32.npy', mmap_mode='r')
    r = np.random.default_rng(1).choice(len(la), 200000, replace=False); log('check_umap0', s, 'fine max diff', float(np.abs(a - b).max()), 'rows max diff', float(np.abs(np.asarray(la[np.sort(r)]) - np.asarray(lb[np.sort(r)])).max()))


if __name__ == '__main__':
    if (Q / 'PAUSE').exists():   # owner pause, 2026-11-21: any queued step exits at once so a lane stops after its current step
        sys.exit('PAUSED: ' + str(Q / 'PAUSE'))
    globals()[sys.argv[1]](*sys.argv[2:])
