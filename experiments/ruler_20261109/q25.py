"""Q25: a network trained on the finest centroids, positioning them directly (no chain). Plan:
latent-labs/guides/plan-q25-finest-centroid-network-20261120.md (part A; the Lance arm is lance_maps_20261119/q25l.py).

T2's recipe (width 2048, 3D, seed 42, 650,874 updates; one seed) with the finest level's unit centroids as training rows and
their own exact 15-NN fuzzy graph; the level positioned by the network alone; every row placed from its saved 15 nearest
finest centroids (micro_source10, radius 0.45, j1.cell); queries through the build's lookup (d50 / pq64-d50).
Outputs under ruler-20261109/q25/ only; every other ruler path is read in place.

  prep <space>                 unit float32 training rows (the level's centroids) in q25/<space>/train.f32.npy
  graph <space>                GPU: exact 15-NN among them (t2.graph, blocks of <= 4 GB), fuzzy edges (CPU)
  fit <space> [updates]        GPU: t2.fit
  top <space> [updates]        CPU: the level's positions by the network (q25/<space>/tops/q25[-u..].npy)
  cell <space> [updates]       CPU: j1.cell for 'flat<b>@top=q25..' (rows from the build's saved ids)
  levels <space> [updates]     CPU: per-level error of the finest level (j1.levels)
  score <space> [arms]         GPU: l1.score (wider score, B15, shares 0.1% / 1%) on the Q25 maps
  pilot                        a 262,144-centroid MiniLM slice through graph / fit (2,000 updates) / top, to prove the path
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); Q = ROOT / 'q25'
FINEB = {'minilm': 21, 'monet': 20}; DIM = {'minilm': 384, 'monet': 768}; FULLU = 650874


def log(*a):
    print(time.strftime('%H:%M:%S', time.gmtime()), *a, flush=True)


def sd(s):
    p = Q / s; p.mkdir(parents=True, exist_ok=True); return p


def ledger(tag, sec, note=''):
    p = Q / 'gpu-ledger.md'
    if not p.exists():
        p.write_text('# Q25 GPU ledger\n\nEvery stage under the ruler lease (fail-closed wait, 26 GiB torch cap). Hours = lease-held wall time.\n\n| UTC | stage | GPU h | note |\n| --- | --- | ---: | --- |\n')
    with open(p, 'a') as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} | {tag} | {sec / 3600:.3f} | {note} |\n")


def dsname(s, n=None):
    return f'{s}{FINEB[s]}' if n is None else f'{s}{FINEB[s]}p{n}'


def _t2(s, n=None):
    from experiments.ruler_20261109 import t2
    tp = sd(s) / ('train.f32.npy' if n is None else f'pilot{n}.f32.npy'); ds = dsname(s, n)
    t2.T2 = Q / 't2'; t2.WIDTH = 2048; t2.tpath = lambda d: tp; t2.DIM[ds] = DIM[s]
    return t2, ds, tp


def prep(s):
    from experiments.ruler_20261109 import j as J
    p = sd(s) / 'train.f32.npy'
    if p.exists():
        print('done'); return
    V = J.centroids(s, FINEB[s]).astype(np.float32); assert np.isfinite(V).all() and np.allclose(np.linalg.norm(V[:1000], axis=1), 1, atol=1e-4)
    np.save(p, V); (sd(s) / 'prep.json').write_text(json.dumps(dict(level=FINEB[s], rows=len(V), dim=V.shape[1], source=str(J.level_path(s, FINEB[s]))), indent=1)); log('prep', s, V.shape)


def graph(s, n=None):
    t2, ds, tp = _t2(s, n); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.graph(ds, N); sec = time.monotonic() - t
    fr = json.loads((t2.T2 / ds / f'graph-n{N}' / 'fuzzy.json').read_text()); ledger(f'graph-{ds}', fr.get('knn_gpu_seconds', 0), f'{N} rows, {fr["edge_count"]} edges; wall incl. CPU fuzzy {sec:.0f} s')


def fit(s, updates=FULLU, n=None):
    t2, ds, tp = _t2(s, n); N = len(np.load(tp, mmap_mode='r')); t = time.monotonic(); t2.fit(ds, N, updates=int(updates)); sec = time.monotonic() - t
    d = t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates)); rec = json.loads((d / 'fit.json').read_text()) if (d / 'fit.json').exists() else {}
    ledger(f'fit-{ds}-u{updates}', rec.get('elapsed_seconds', sec), f"lease-held (fit.json elapsed); lane wall incl. lease wait {sec:.0f} s")


def tag_of(updates):
    return 'q25' if int(updates) == FULLU else f'q25-u{int(updates)}'


def top(s, updates=FULLU, n=None):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    t2, ds, tp = _t2(s, n); X = np.load(tp, mmap_mode='r'); N = len(X); d = t2.T2 / ds / 'fits' / t2.fname(ds, N, int(updates))
    p = sd(s) / 'tops' / (f'{tag_of(updates)}.npy' if n is None else f'pilot{n}.npy'); p.parent.mkdir(exist_ok=True)
    torch.set_num_threads(12); m = global_checkpoint(d / f'model-u{int(updates)}.pt', 'cpu')[0]
    W = np.concatenate([forward_global(m, np.asarray(X[a:a + 65536], np.float32)) for a in range(0, N, 65536)]).astype(np.float64)
    assert W.shape == (N, 3) and np.isfinite(W).all() and W.std(0).min() > 0; np.save(p, W); log('top', s, p, W.std(0))


def _patch(s, updates=FULLU):
    from experiments.ruler_20261109 import j1
    W = np.load(sd(s) / 'tops' / f'{tag_of(updates)}.npy'); b = FINEB[s]
    j1.md = lambda s_, m: (lambda p: (p.mkdir(parents=True, exist_ok=True), p)[1])(sd(s_) / 'maps' / m)
    j1.world = lambda s_, m: (W, {b: W})
    return j1, f'flat{b}@top={tag_of(updates)}'


def cell(s, updates=FULLU):
    j1, m = _patch(s, updates); t = time.monotonic(); j1.cell(s, m); log('cell', s, m, time.monotonic() - t)


def levels(s, updates=FULLU):
    j1, m = _patch(s, updates); j1.levels(s, m)


def score(s, arms=None):
    """l1.score with its folders pointed at q25/ (MONET's truth is L1's, linked read-only) and map names as given."""
    from experiments.ruler_20261109 import l1
    l1.OUT = Q; l1.mapname = lambda s_, arm: arm
    if s == 'monet' and not (sd(s) / 'true-top.i32.npy').exists():
        os.symlink(ROOT / 'l' / 'l1' / 'monet' / 'true-top.i32.npy', sd(s) / 'true-top.i32.npy')
    arms = arms or f'flat{FINEB[s]}@top=q25'; t = time.monotonic(); l1.score(s, arms)
    z = np.load(sd(s) / 'scores' / f"{arms.split(',')[0]}.npz"); ledger(f'score-{s}', float(z['gpu_seconds']), f'{arms}; lease-held; lane wall {time.monotonic() - t:.0f} s')


def pilot():
    """Plumbing on a 262,144-centroid slice of MiniLM's 2^21 (not evaluated): graph, a 2,000-update fit, positions."""
    s = 'minilm'; n = 262144; tp = sd(s) / f'pilot{n}.f32.npy'
    if not tp.exists():
        np.save(tp, np.load(sd(s) / 'train.f32.npy', mmap_mode='r')[:n].copy())
    graph(s, n); fit(s, 2000, n); top(s, 2000, n)


# ---------------------------------------------------------------- A5: OpenAlex 18.27M on Q19's build
QO = Q / 'openalex'
Q19 = ROOT / 'i' / 'q19'


def oa_prep():
    """Training rows = Q19's 2^20 centroids (T2's e-means), and a q25/openalex folder holding read-only links to Q19's
    rows, saved top-15 ids, context, labels and pq32 codebook, so q19's own place / queries / score / wide run unchanged
    with Q25's centroid positions as the world."""
    from experiments.ruler_20261109 import q19
    QO.mkdir(parents=True, exist_ok=True)
    for f in ('rows.i64.npy', 'top15-k20.i32.npy', 'context.npz', 'labels.npz', 'pq32.faiss', 'truth-stream.npz', 'search.json'):
        if not (QO / f).exists():
            os.symlink(Q19 / f, QO / f)
    tp = QO / 'train.f32.npy'
    if not tp.exists():
        V = q19.V().astype(np.float32); assert V.shape == (1048576, 768) and np.isfinite(V).all(); np.save(tp, V)
    log('oa_prep', len(np.load(tp, mmap_mode='r')))


def _t2oa():
    from experiments.ruler_20261109 import t2
    ds = 'openalex20'; t2.T2 = Q / 't2'; t2.WIDTH = 2048; t2.tpath = lambda d: QO / 'train.f32.npy'; t2.DIM[ds] = 768
    return t2, ds


def oa_graph():
    t2, ds = _t2oa(); t2.graph(ds, 1048576); fr = json.loads((t2.T2 / ds / 'graph-n1048576' / 'fuzzy.json').read_text()); ledger(f'graph-{ds}', fr.get('knn_gpu_seconds', 0), f'{fr["edge_count"]} edges')


def oa_fit(updates=FULLU):
    t2, ds = _t2oa(); t = time.monotonic(); t2.fit(ds, 1048576, updates=int(updates)); fj = t2.T2 / ds / 'fits' / t2.fname(ds, 1048576, int(updates)) / 'fit.json'
    ledger(f'fit-{ds}-u{updates}', json.loads(fj.read_text())['elapsed_seconds'] if fj.exists() else time.monotonic() - t, f'lease-held; lane wall {time.monotonic() - t:.0f} s')


def oa_run():
    """World = Q25 positions of the 2^20 centroids; then Q19's queries_place (exact and d50), place, score d50, wide d50."""
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    from experiments.ruler_20261109 import q19
    _cap_workers(); t2, ds = _t2oa(); X = np.load(QO / 'train.f32.npy', mmap_mode='r'); m = global_checkpoint(t2.T2 / ds / 'fits' / t2.fname(ds, 1048576) / f'model-u{FULLU}.pt', 'cpu')[0]
    if not (QO / 'world-k20.npy').exists():
        torch.set_num_threads(12); W = np.concatenate([forward_global(m, np.asarray(X[a:a + 65536], np.float32)) for a in range(0, len(X), 65536)]).astype(np.float64)
        assert np.isfinite(W).all() and W.shape == (1048576, 3); np.save(QO / 'world-k20.npy', W)
    q19.OUT = QO; q19.KS = (15, 100, 400, 2000, 10000); t = time.monotonic(); q19.queries_place(); q19.place(); q19.score('d50'); q19.wide('d50'); log('oa_run', time.monotonic() - t)


# ---------------------------------------------------------------- A5b: OpenAlex chain c20-18-15 (Q22), N6 top
QC = Q / 'openalex-chain'
OA18 = ROOT / 'g' / 't2' / 'openalex' / 'emeans-k262144-n6000000' / 'centroids.npy'


def oa_fit15():
    """emeans env, GPU: spherical e-means 2^15 on 2M of T2's 6M OpenAlex training rows (the rows the 2^18 and 2^20 levels
    were fitted on), 5 epochs as T2's levels; q25/openalex-chain/level15.npy."""
    import torch
    from faiss.contrib.e_means import Emeans
    QC.mkdir(parents=True, exist_ok=True); p = QC / 'level15.npy'
    if p.exists():
        print('done'); return
    X = np.load(ROOT / 'g' / 't2' / 'openalex' / 'train6m.f16.npy', mmap_mode='r'); from experiments.ruler_20261109 import t2
    g = t2.lease('q25-oa-fit15'); t = time.monotonic()
    try:
        sel = np.sort(np.random.default_rng(20261121).choice(len(X), 2000000, replace=False))  # 2M of the 6M (6.1 GB float32 on the GPU, under the cap)
        Xt = torch.from_numpy(np.asarray(X[sel], np.float32)).cuda(); Xt /= Xt.norm(dim=1, keepdim=True); em = Emeans(768, 32768, nepochs=5, seed=20261121, spherical=True); C, _ = em.train(Xt); torch.cuda.synchronize(); sec = time.monotonic() - t
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); assert np.isfinite(C).all() and C.shape == (32768, 768); np.save(p, C); ledger('emeans-openalex-2^15', sec, '6M training rows, 5 epochs')


def oa_world():
    """Chain world: N6 positions of the 2^15 centroids; 2^18 among their 15 nearest 2^15; 2^20 among their 15 nearest 2^18
    (j1.step_place, radius 0.45). Parents = exact cosine top 30 (GPU, under the lease)."""
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    from experiments.ruler_20261109 import j1, q19, t2
    p = QC / 'world-k20.npy'
    if p.exists():
        print('done'); return
    unitf = lambda x: (lambda y: y / np.linalg.norm(y, axis=1, keepdims=True))(np.asarray(x, np.float32))
    C15 = np.load(QC / 'level15.npy'); C18 = unitf(np.load(OA18)); C20 = q19.V()
    g = t2.lease('q25-oa-parents'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        def knn(A, B, k):
            Bt = torch.from_numpy(B).cuda(); out = np.concatenate([torch.topk(torch.from_numpy(A[a:a + 4096]).cuda() @ Bt.T, k, dim=1).indices.int().cpu().numpy() for a in range(0, len(A), 4096)]); del Bt; torch.cuda.empty_cache(); return out
        par18 = knn(C18, C15, 30); par20 = knn(C20, C18, 30); sec = time.monotonic() - t
    finally:
        g.release()
    ledger('parents-openalex-chain', sec); np.save(QC / 'par-18-15.i32.npy', par18); np.save(QC / 'par-20-18.i32.npy', par20)
    torch.set_num_threads(12); net, _ = global_checkpoint(q19.MODEL, 'cpu'); W15 = np.concatenate([forward_global(net, C15[a:a + 65536]) for a in range(0, len(C15), 65536)]).astype(np.float64)
    W18 = j1.step_place(C18, C15, W15, par18, .45, 15); W20 = j1.step_place(C20, C18, W18, par20, .45, 15); assert np.isfinite(W20).all() and W20.shape == (1048576, 3)
    np.savez(QC / 'world.npz', l15=W15, l18=W18, l20=W20); np.save(p, W20); log('oa_world', W20.std(0))


def _oa_links(d):
    d.mkdir(parents=True, exist_ok=True)
    for f in ('rows.i64.npy', 'top15-k20.i32.npy', 'context.npz', 'labels.npz', 'pq32.faiss', 'truth-stream.npz', 'search.json'):
        if not (d / f).exists():
            os.symlink(Q19 / f, d / f)


def _cap_workers(n=12):
    """q19.wide queries its cKDTree with workers=16; the sharing rule caps CPU at 12 threads."""
    import scipy.spatial as ss
    if getattr(ss.cKDTree, '_q25cap', False):
        return
    class K(ss.cKDTree):
        _q25cap = True
        def query(self, *a, workers=1, **k):
            return super().query(*a, workers=min(int(workers), n), **k)
    ss.cKDTree = K


def oa_chain_run():
    from experiments.ruler_20261109 import q19
    _cap_workers(); _oa_links(QC); q19.OUT = QC; q19.KS = (15, 100, 400, 2000, 10000); t = time.monotonic(); q19.queries_place(); q19.place(); q19.score('d50'); q19.wide('d50'); log('oa_chain_run', time.monotonic() - t)


def oa_wide_refs():
    """Q19's own maps (flat 2^20 under N6 with d50 queries, and the network alone) at 10,000 too, written beside ours."""
    from experiments.ruler_20261109 import q19
    _cap_workers(); d = Q / 'openalex-q19'; _oa_links(d)
    for f in ('query-d50.npy', 'layer-k20.f32.npy', 'query-network.npy', 'network.f32.npy'):
        if not (d / f).exists():
            os.symlink(Q19 / f, d / f)
    q19.OUT = d; q19.KS = (15, 100, 400, 2000, 10000); q19.wide('d50'); q19.wide('network')


def oa_levels(name, posfile, nq=4096):
    """Per-level error of the 2^20 level under given positions (j1.levels' measure)."""
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import q19
    p = Q / 'openalex' / f'levels-{name}.json'
    if p.exists():
        print('done'); return
    V = q19.V(); W = np.load(posfile); n = len(V); rng = np.random.default_rng(20); qs = np.sort(rng.choice(n, nq, replace=False)); ks = [15, 100, 400, 2000]
    _, I = cKDTree(W).query(W[qs], k=max(ks) + 1, workers=12); I = I[:, 1:]; n01 = int(n * .001); n1 = int(n * .01); t01 = np.empty(nq); t1 = np.empty(nq); si = np.empty(I.shape, np.float32)
    for a in range(0, nq, 256):
        sm = V[qs[a:a + 256]] @ V.T; sm[np.arange(len(sm)), qs[a:a + 256]] = -9
        t01[a:a + 256] = np.partition(sm, -n01, axis=1)[:, -n01]; t1[a:a + 256] = np.partition(sm, -n1, axis=1)[:, -n1]; si[a:a + 256] = np.take_along_axis(sm, I[a:a + 256], 1)
    rec = {f'top01_k{k}': 100 * float((si[:, :k] >= t01[:, None]).mean()) for k in ks} | {f'top1_k{k}': 100 * float((si[:, :k] >= t1[:, None]).mean()) for k in ks} | dict(positions=str(posfile))
    p.write_text(json.dumps(rec, indent=1)); log('oa_levels', name, rec)


if __name__ == '__main__':
    if (Q / 'PAUSE').exists():   # owner pause, 2026-11-21: queued steps exit at once; remove q25/PAUSE to resume
        sys.exit('PAUSED: ' + str(Q / 'PAUSE'))
    globals()[sys.argv[1]](*sys.argv[2:])
