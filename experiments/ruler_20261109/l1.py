"""Part L, L1: the top level and the far range.

Arms are tops for the 2^15 level of the working chain (fine-18-15: MiniLM c21-18-15, MONET c20-18-15; 15 parents, radius
0.45), plus one chain rule:
  net-rows           the working build (N6 / H2's network positions of the 2^15 centroids)
  net-c650 / c100    G5's recipe (T2's, width 2048, 3D, seed 42) trained on the 2^15 centroids and their own 15-NN graph,
                     at 650,874 and 100,000 updates
  umap-fresh-s{k}    G2's cuML layouts (read in place, j/<s>/tops)        umap-net-s{k}  G2's umap-learn from network positions
  umap-netc-s{k}     umap-learn of the 2^15 centroids started from net-c650 (G2's init arm, same settings)
  umap-w50-s{k}, umap-w200-s{k}   cuML fresh layouts with 50 and 200 neighbors (min_dist 0.1, cosine)
  disp               the working chain with the network's own displacement of each child from its nearest parent, rescaled
                     into the parent's ball (the network's order kept inside each parent), at both chain steps
Full-size maps (placement of every row) are built for seed 0 of seeded arms (CPU ceiling); per-level error at levels 15
and 18 for every seed.

  prep                      L0 record
  tops <s>                  cuML env, GPU: umap-w50 / umap-w200, 3 seeds
  netc <s> <updates>        pinned env, GPU: graph + fit (G5's recipe on the 2^15 centroids), positions of the 2^15 centroids
  umapnetc <s>              cuML env (umap-learn, CPU)
  cell <s> <arm>            pinned env, CPU: chain world, every row placed (j1.cell, outputs under l/l1)
  levels <s> <arm>          per-level error at 15 and 18 (j1.levels)
  truth monet               pinned env, GPU: exact top 0.1% of the MONET dev queries over H2's 69.7M (MiniLM: K1's dev truth)
  score <s> <arm,arm,...>   pinned env, GPU: wider score, B15, share at 0.1% (map pass); share at 1% (one vector stream)
  yard <space> <n>          cuML env, GPU: the yardstick (a 3D UMAP of a uniform sample, scored against the sample's own truth)
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); L = ROOT / 'l'; OUT = L / 'l1'
JJ = ROOT / 'j'; KC = ROOT / 'k' / 'confirm' / 'dev'
FINE = {'minilm': 21, 'monet': 20}; KS = (15, 100, 400, 2000, 10000)
NPOP = {'minilm': 84674573, 'monet': 69722800}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def sd(s):
    p = OUT / s; p.mkdir(parents=True, exist_ok=True); return p


def lease(tag):
    from experiments.ruler_20261109.t2 import lease as Lz
    return Lz(f'l1-{tag}')


def prep():
    import shutil
    L.mkdir(exist_ok=True); rec = dict(checked_utc=time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime()),
        free_gib={p: shutil.disk_usage(p).free // 2 ** 30 for p in ('/data', '/data2', '/')}, floors_gib={'/data': 400, '/data2': 300}, ceiling_new_gib=150,
        forecast_gib={'L1 (12 full-size layers: MiniLM 1.2 GB, MONET 0.84 GB each; MONET truth 1.1 GB; tops, yardstick samples read in place, layouts 0.1 GB each)': 14,
                      'L2 (per space: levels and top-15 ids 1-2 GB, layer 0.3-0.5 GB, truth 0.1 GB; a T2 network reference on spaces 1 and 2: 6M training rows 9 GB each)': 35,
                      'L3 (places, names, contact sheets)': 2, 'Q21 (forecast at its start; skip over 60)': 60, 'Q22-Q24': 8},
        outputs_over_1gib=['each MiniLM full-size layer (1.2 GB)', 'MONET truth top-0.1% ids (4,096 x 69,722 int32 = 1.1 GB)', 'L2 per-space top-15 ids and centroid levels', 'L2 network training rows'],
        inputs_read_in_place=['j/<s>/level15, graphs, tops (G2 layouts)', 'g/t1-n6, h/h2 (ids, worlds, populations)', 'k/confirm/dev (MiniLM dev truth)', '/data/embeddings/<fresh spaces> (L2)'])
    (L / 'l0.json').write_text(json.dumps(rec, indent=1)); print(rec)


# ---------------------------------------------------------------- tops
def J():
    from experiments.ruler_20261109 import j
    return j


def topdir(s):
    p = sd(s) / 'tops'; p.mkdir(exist_ok=True); return p


def top_path(s, arm):
    if arm.startswith('umap-fresh-s') or arm.startswith('umap-net-s'):
        k = arm.rsplit('-s', 1)[1]; kind = 'fresh' if 'fresh' in arm else 'init'
        return JJ / s / 'tops' / f'umap-l15-{kind}-s{k}.npy'
    return topdir(s) / f'{arm}.npy'


def tops(s, seeds=(0, 1, 2)):
    from cuml.manifold import UMAP
    from experiments.ruler_20261109.j_umap import lease as Lz
    z = np.load(JJ / s / 'tops' / 'input-l15.npz'); todo = [(nn, k) for nn in (50, 200) for k in seeds if not (topdir(s) / f'umap-w{nn}-s{k}.npy').exists()]
    if not todo:
        print('done'); return
    g = Lz(f'l1-tops-{s}'); rec = {}
    try:
        for nn, k in todo:
            t = time.monotonic(); Y = UMAP(n_components=3, n_neighbors=nn, min_dist=.1, metric='cosine', random_state=k, init='spectral').fit_transform(z['V'])
            Y = np.asarray(Y, np.float64); assert np.isfinite(Y).all(); np.save(topdir(s) / f'umap-w{nn}-s{k}.npy', Y); rec[f'w{nn}-s{k}'] = time.monotonic() - t; log('tops', s, nn, k, rec[f'w{nn}-s{k}'])
    finally:
        g.release()
    (topdir(s) / 'umap-wide.json').write_text(json.dumps(dict(impl='cuML 25.02 UMAP', min_dist=.1, metric='cosine', init='spectral', exact_knn='random_state forces brute force (G2)', seconds=rec), indent=1))


def _t2netc(s):
    from experiments.ruler_20261109 import t2
    d = sd(s) / 'netc'; (d / s).mkdir(parents=True, exist_ok=True); p = d / s / 'train.f32.npy'
    if not p.exists():
        np.save(p, J().centroids(s, 15))
    t2.T2 = d; t2.WIDTH = 2048; t2.tpath = lambda ds: p; t2.DIM.setdefault('monet', 768)
    return t2


def netc(s, updates):
    """G5's recipe on the 2^15 centroids: their own exact 15-NN fuzzy graph; T2's fit at `updates`; then the positions of
    the 2^15 centroids by the fitted network (the top)."""
    updates = int(updates); arm = 'net-c650' if updates == 650874 else f'net-c{updates // 1000}'
    if top_path(s, arm).exists():
        print('done'); return
    t2 = _t2netc(s); n = 32768; t2.graph(s, n); t2.fit(s, n, updates=updates)
    fit = sd(s) / 'netc' / s / 'fits' / t2.fname(s, n, updates); model = fit / f'model-u{updates}.pt'
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    torch.set_num_threads(8); m = global_checkpoint(model, 'cpu')[0]; Y = forward_global(m, np.asarray(J().centroids(s, 15), np.float32)).astype(np.float64)
    assert np.isfinite(Y).all(); np.save(top_path(s, arm), Y); log('netc', s, updates, json.loads((fit / 'fit.json').read_text())['fit_seconds'])


def umapnetc(s, seeds='0,1,2', threads=16):
    import umap, numba
    numba.set_num_threads(int(threads)); z = np.load(JJ / s / 'tops' / 'input-l15.npz'); W0 = np.load(top_path(s, 'net-c650')); rec = {}
    for k in [int(x) for x in str(seeds).split(',')]:
        p = top_path(s, f'umap-netc-s{k}')
        if p.exists():
            continue
        t = time.monotonic(); Z = (W0 - W0.mean(0)) / W0.std() * 3
        Y = umap.UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', init=Z, random_state=k, precomputed_knn=(z['knn'][:, :15], z['dist'][:, :15]), n_jobs=int(threads)).fit_transform(z['V'])
        Y = np.asarray(Y, np.float64); assert np.isfinite(Y).all(); np.save(p, Y); rec[k] = time.monotonic() - t; log('umapnetc', s, k, rec[k])
    (topdir(s) / 'umap-netc.json').write_text(json.dumps(dict(impl=f'umap-learn {umap.__version__} (CPU)', init='net-c650 positions, standardized x3', knn="J's exact 15-NN", seconds=rec), indent=1))


# ---------------------------------------------------------------- chain worlds (positions of every level)
def disp_step(Vf, Vc, Wc, Nf, Nc, par, r=.45):
    """Each child at its nearest parent's position plus the network's displacement of the child from that parent, scaled
    so the parent's network nearest-neighbor gap maps to its radius (r x its gap in the chain), clipped to the ball."""
    from scipy.spatial import cKDTree
    p0 = par[:, 0]; gapW = cKDTree(np.unique(Wc, axis=0)).query(Wc[p0], k=2)[0][:, 1]; gapN = cKDTree(np.unique(Nc, axis=0)).query(Nc[p0], k=2)[0][:, 1]
    d = (Nf - Nc[p0]) / np.maximum(gapN, 1e-12)[:, None]; nr = np.linalg.norm(d, axis=1, keepdims=True); d = np.where(nr > 1, d / nr, d)
    return Wc[p0] + r * gapW[:, None] * d


def chain_world(s, arm):
    """(finest positions, {level: positions}) for an arm, cached in l/l1/<s>/worlds/<arm>.npz."""
    from experiments.ruler_20261109 import j1
    p = sd(s) / 'worlds' / f'{arm}.npz'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        z = np.load(p); return z['W'], {int(k[1:]): z[k] for k in z.files if k.startswith('l')}
    j = J(); fine = FINE[s]; chain = (fine, 18, 15)
    if arm == 'net-rows':
        z = np.load(JJ / s / 'worlds' / f'c{fine}-18-15.npz'); return z['W'], {int(k[1:]): z[k] for k in z.files if k.startswith('l')}
    if arm == 'disp':
        lv = {15: j1.networld(s, 15)}
        for f, c in ((18, 15), (fine, 18)):
            lv[f] = disp_step(j.centroids(s, f), j.centroids(s, c), lv[c], j1.networld(s, f), j1.networld(s, c), j.parents(s, f, c))
    else:
        lv = {15: np.load(top_path(s, arm)).astype(np.float64)}
        for f, c in ((18, 15), (fine, 18)):
            lv[f] = j1.step_place(j.centroids(s, f), j.centroids(s, c), lv[c], j.parents(s, f, c), .45, 15)
    W = lv[fine]; assert np.isfinite(W).all(); np.savez(p, W=W, **{f'l{b}': v for b, v in lv.items()}); return W, lv


def _patch_j1():
    from experiments.ruler_20261109 import j1
    j1.md = lambda s, m: (lambda p: (p.mkdir(parents=True, exist_ok=True), p)[1])(sd(s) / 'maps' / m)
    j1.world = lambda s, m: chain_world(s, j1.parse(m)[1]['top'])
    return j1


def mapname(s, arm):
    if arm in ('flat', 'network'):  # pass-line references, not chains
        return f'ref={arm}'
    return f'c{FINE[s]}-18-15@top={arm}'


def cell(s, arm):
    """Chain world for the arm, then j1.cell: every population row placed against its exact 15 nearest finest centroids
    (saved ids) with the arm's finest positions, and the dev queries through the build's lookup (d50 / pq64-d50)."""
    j1 = _patch_j1()
    ref = {'flat': f'flat{FINE[s]}', 'network': 'network'}  # references for the pass line (J1's maps, read in place, no chain)
    if arm in ref:
        out = j1.md(s, mapname(s, arm))
        if not (out / 'cell.json').exists():
            src = JJ / s / 'maps' / ref[arm]; np.save(out / 'query.npy', np.load(src / 'query.npy'))
            (out / 'cell.json').write_text(json.dumps(dict(space=s, map=mapname(s, arm), layer=json.loads((src / 'cell.json').read_text())['layer'], note=f'{ref[arm]} (Part J), read in place; a reference, not a chain'), indent=1))
        return
    chain_world(s, arm)
    g2 = {'net-rows': f'c{FINE[s]}-18-15', 'umap-fresh-s0': f'c{FINE[s]}-18-15@top=umap-l15-fresh-s0', 'umap-net-s0': f'c{FINE[s]}-18-15@top=umap-l15-init-s0'}
    if arm in g2:  # the working build and G2's seed-0 maps (the same chain step): read their layers in place
        out = j1.md(s, mapname(s, arm))
        if not (out / 'cell.json').exists():
            src = JJ / s / 'maps' / g2[arm]; np.save(out / 'query.npy', np.load(src / 'query.npy'))
            (out / 'cell.json').write_text(json.dumps(dict(space=s, map=mapname(s, arm), layer=str(src / 'layer.f32.npy'), note=f'{g2[arm]} (Part J), read in place'), indent=1))
        return
    j1.cell(s, mapname(s, arm))


def levels(s, arm):
    j1 = _patch_j1(); out = j1.md(s, mapname(s, arm)); p = out / 'levels.json'
    if p.exists():
        print('done'); return
    W, lv = chain_world(s, arm); j = J(); rec = {}
    from scipy.spatial import cKDTree
    for b in (15, 18):
        V = j.centroids(s, b); Wb = lv[b]; n = len(V); rng = np.random.default_rng(b); qs = np.sort(rng.choice(n, min(4096, n), replace=False)); ks = [k for k in (15, 100, 400, 2000) if k < n // 4]
        _, I = cKDTree(Wb).query(Wb[qs], k=max(ks) + 1, workers=16); I = I[:, 1:]; n01 = max(int(n * .001), 15); n1 = int(n * .01)
        t01 = np.empty(len(qs)); t1_ = np.empty(len(qs)); si = np.empty(I.shape, np.float32)
        for a in range(0, len(qs), 256):
            sims = V[qs[a:a + 256]] @ V.T; sims[np.arange(len(sims)), qs[a:a + 256]] = -9
            t01[a:a + 256] = np.partition(sims, -n01, axis=1)[:, -n01]; t1_[a:a + 256] = np.partition(sims, -n1, axis=1)[:, -n1]; si[a:a + 256] = np.take_along_axis(sims, I[a:a + 256], 1)
        rec[str(b)] = {f'top01_k{k}': 100 * float((si[:, :k] >= t01[:, None]).mean()) for k in ks} | {f'top1_k{k}': 100 * float((si[:, :k] >= t1_[:, None]).mean()) for k in ks} | dict(centroids=n)
    p.write_text(json.dumps(rec, indent=1)); log('levels', s, arm, rec)


# ---------------------------------------------------------------- truth and scores (GPU)
def truth(s):
    """MONET: exact top 0.1% (69,722 rows) of H2's 4,096 dev queries over H2's population, by descending cosine (one float32
    GPU pass, confirm.py's method). MiniLM uses K1's dev truth (k/confirm/dev/true-top.i32.npy) in place."""
    import torch
    assert s == 'monet'; p = sd(s) / 'true-top.i32.npy'
    if p.exists():
        print('done'); return
    from experiments.ruler_20261109 import h2 as H2
    pop = H2.Pop(); n = NPOP[s]; ntop = n // 1000; Qv = np.ascontiguousarray(H2.queries_v(), np.float32); nq = len(Qv); CH = 1 << 20
    g = lease('truth-monet'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Qv).cuda(); Qt /= Qt.norm(dim=1, keepdim=True)
        tv = torch.full((nq, ntop), -9.0, device='cuda'); ti = torch.zeros((nq, ntop), dtype=torch.int32, device='cuda')
        for a in range(0, n, CH):
            x = torch.from_numpy(np.asarray(pop.read(a, min(a + CH, n)), np.float32)).cuda(); x /= x.norm(dim=1, keepdim=True); ids = torch.arange(a, a + len(x), device='cuda', dtype=torch.int32)
            for q0 in range(0, nq, 256):
                sm = Qt[q0:q0 + 256] @ x.T; v, i = torch.topk(torch.cat([tv[q0:q0 + 256], sm], 1), ntop, dim=1); del sm
                old = torch.gather(ti[q0:q0 + 256], 1, i.clamp(max=ntop - 1)); new = ids[(i - ntop).clamp(min=0)]
                ti[q0:q0 + 256] = torch.where(i < ntop, old, new); tv[q0:q0 + 256] = v
            if (a // CH) % 8 == 0:
                log('truth', s, a + len(x), round(time.monotonic() - t0), 's')
        np.save(sd(s) / 'true-thr.npy', tv[:, -1].cpu().numpy()); np.save(p, ti.cpu().numpy())
    finally:
        g.release()
    (sd(s) / 'truth.json').write_text(json.dumps(dict(queries=nq, population=n, ntop=ntop, gpu_seconds=time.monotonic() - t0), indent=1))


def truth_of(s):
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        thr1 = np.load(t1.OUT / 'context' / f'context-{NPOP[s]}.npz')['thr'][:, 1]
        return np.load(KC / 'true-top.i32.npy', mmap_mode='r'), thr1.astype(np.float32), ~np.load(KC / 'inside.npy')
    from experiments.ruler_20261109 import h2 as H2
    thr1 = np.load(H2.OUT / 'context' / f'context-{NPOP[s]}.npz')['thr'][:, 1]
    return np.load(sd(s) / 'true-top.i32.npy', mmap_mode='r'), thr1.astype(np.float32), np.ones(4096, bool)


def layer_of(s, arm):
    """Population positions of every row for an arm (population order), float32."""
    j1 = _patch_j1(); rec = json.loads((j1.md(s, mapname(s, arm)) / 'cell.json').read_text()); r = np.load(rec['layer'], mmap_mode='r')
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        return np.ascontiguousarray(r[t1.pop()], np.float32)
    return np.ascontiguousarray(r, np.float32)


def score(s, arms):
    """Per arm, per query: wide@k (share of the k nearest map rows in the true top 0.1%), B15, share at 0.1% (true top 0.1%
    within the map's nearest 0.1%); then share at 1% (true top 1%, by T1's / H2's histogram threshold, within the map's
    nearest 1%, the 1%-th map distance found exactly per query) from one stream over the population's vectors."""
    import torch
    arms = [a for a in arms.split(',') if not (sd(s) / 'scores' / f'{a}.npz').exists()]
    if not arms:
        print('done'); return
    (sd(s) / 'scores').mkdir(exist_ok=True); j1 = _patch_j1(); true, thr1, outside = truth_of(s); n = NPOP[s]; K = n // 1000; K1 = n // 100; nq = len(thr1)
    g = lease(f'score-{s}'); t0 = time.monotonic(); res = {}
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for arm in arms:
            R = torch.from_numpy(layer_of(s, arm)).cuda(); Q = torch.from_numpy(np.load(j1.md(s, mapname(s, arm)) / 'query.npy').astype(np.float32)).cuda()
            wide = np.zeros((nq, len(KS)), np.float32); r01 = np.zeros(nq, np.float32); b15 = np.zeros(nq, np.float32); mthr = np.zeros(nq, np.float32); B = 8
            for q0 in range(0, nq, B):
                d = ((Q[q0:q0 + B, None, :] - R[None]) ** 2).sum(-1)                       # 8 x n distances, about 2.7 GB at n = 84.7M
                v, i = torch.topk(d, K, dim=1, largest=False); mthr[q0:q0 + B] = torch.kthvalue(d, K1, dim=1).values.cpu().numpy(); del d
                tb = torch.from_numpy(np.asarray(true[q0:q0 + B])).cuda()
                for jx in range(len(i)):
                    hit = torch.isin(i[jx], tb[jx]); c = torch.cumsum(hit.float(), 0)
                    wide[q0 + jx] = [float(c[k - 1]) / k for k in KS]; r01[q0 + jx] = float(c[-1]) / K; b15[q0 + jx] = float(torch.isin(i[jx, :15], tb[jx, :15]).float().mean())
            res[arm] = dict(wide=wide, r01=r01, b15=b15, mthr=mthr); del R; torch.cuda.empty_cache(); log('score map', s, arm, round(time.monotonic() - t0), 's', {k: round(100 * float(wide[outside, i].mean()), 1) for i, k in enumerate(KS)})
        # share at 1%: one pass over the vectors, all arms at once
        Rs = {a: torch.from_numpy(layer_of(s, a)).cuda() for a in arms}; Qs = {a: torch.from_numpy(np.load(j1.md(s, mapname(s, a)) / 'query.npy').astype(np.float32)).cuda() for a in arms}
        Mt = {a: torch.from_numpy(res[a]['mthr']).cuda() for a in arms}; T1t = torch.from_numpy(thr1).cuda(); both = {a: torch.zeros(nq, dtype=torch.int64, device='cuda') for a in arms}
        tcount = torch.zeros(nq, dtype=torch.int64, device='cuda'); Qv = torch.from_numpy(query_vectors(s)).cuda()
        for a0, x, pidx in vectors(s):
            xs = torch.from_numpy(x).cuda().float(); xs /= xs.norm(dim=1, keepdim=True); pid = torch.from_numpy(pidx).cuda()
            for c in range(0, len(xs), 131072):
                sm = Qv @ xs[c:c + 131072].T; tm = sm >= T1t[:, None]; del sm; tcount += tm.sum(1)
                for a in arms:
                    r = Rs[a][pid[c:c + 131072]]; q = Qs[a]; d = (q[:, None, 0] - r[None, :, 0]) ** 2 + (q[:, None, 1] - r[None, :, 1]) ** 2 + (q[:, None, 2] - r[None, :, 2]) ** 2
                    both[a] += (tm & (d <= Mt[a][:, None])).sum(1); del d
            if (a0 // (1 << 20)) % 16 == 0:
                log('score 1%', s, a0, round(time.monotonic() - t0), 's')
        tc = tcount.cpu().numpy()
        for a in arms:
            res[a]['r1'] = (both[a].cpu().numpy() / np.maximum(tc, 1)).astype(np.float32); res[a]['true1_count'] = tc
        del Rs, Qs, Qv; torch.cuda.empty_cache()
    finally:
        g.release()
    for a in arms:
        np.savez(sd(s) / 'scores' / f'{a}.npz', outside=outside, gpu_seconds=time.monotonic() - t0, **res[a])
    log('score', s, arms, round(time.monotonic() - t0), 's')


def query_vectors(s):
    if s == 'minilm':
        from experiments.ruler_20261109 import f5 as F5
        Q = np.asarray(F5.Q(), np.float32)
    else:
        from experiments.ruler_20261109 import h2 as H2
        Q = np.asarray(H2.queries_v(), np.float32)
    return Q / np.linalg.norm(Q, axis=1, keepdims=True)


def vectors(s):
    """(start, vectors, population positions) over the whole population."""
    if s == 'minilm':
        from experiments.ruler_20261109 import t1, d2
        pop = t1.pop(); pidx = np.full(t1.N, -1, np.int64); pidx[pop] = np.arange(len(pop)); rows = d2.Rows(); CH = 1 << 20
        for a, xh in t1._prefetch(rows, [(a, min(a + CH, t1.N)) for a in range(0, t1.N, CH)]):
            k = pidx[a:a + len(xh)]; m = k >= 0
            if m.any():
                yield a, np.ascontiguousarray(xh[m]), k[m]
    else:
        from experiments.ruler_20261109 import h2 as H2
        pop = H2.Pop(); n = NPOP[s]; CH = 1 << 20
        for a in range(0, n, CH):
            b = min(n, a + CH); yield a, np.ascontiguousarray(pop.read(a, b)), np.arange(a, b)


# ---------------------------------------------------------------- the yardstick
def yard_sample(space, n):
    """A uniform sample of n population rows (positions), the sample's unit vectors, and positions at the working build and
    the network. OpenAlex: T3's 4M references (its 4M cell), J1's 4M chain c18-15 standing in for a working build."""
    n = int(n); rng = np.random.default_rng(20261118 + n)
    if space.startswith('fresh-'):  # L2: a fresh space's population; the recipe's layer and (spaces 1, 2) the network-topped chain
        from experiments.ruler_20261109 import l2fresh as L2
        f = space[6:]; pop = L2.Pop(f); sel = np.sort(rng.choice(pop.n, min(n, pop.n), replace=False)); X = np.empty((len(sel), pop.dim), np.float32)
        for a in range(0, len(sel), 1 << 20):
            ss = sel[a:a + (1 << 20)]; lo, hi = int(ss[0]), int(ss[-1]) + 1; X[a:a + len(ss)] = pop.read(lo, hi)[ss - lo]
        pos = dict(recipe=np.load(L2.sd(f) / 'layer-top-15.f32.npy', mmap_mode='r')[sel])
        if (L2.sd(f) / 'layer-net-15.f32.npy').exists():
            pos['network-chain'] = np.load(L2.sd(f) / 'layer-net-15.f32.npy', mmap_mode='r')[sel]
        NPOP[space] = pop.n; return sel, X, {k: np.asarray(v, np.float32) for k, v in pos.items()}
    if space == 'openalex':
        from experiments.ruler_20261109 import t3
        sp = t3.space('openalex'); X = np.asarray(sp['R'](np.arange(4000000)), np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
        work = np.load(JJ / 'openalex4m' / 'maps' / 'c18-15' / 'reference.npy'); netp = np.asarray(sp['net'][1][:4000000], np.float32)
        return np.arange(4000000), X, dict(working=work, network=netp)
    sel = np.sort(rng.choice(NPOP[space], n, replace=False)); X = np.empty((n, 384 if space == 'minilm' else 768), np.float32)
    if space == 'minilm':
        from experiments.ruler_20261109 import t1, d2
        P = t1.pop(); rows = d2.Rows(); g = P[sel]
        for a in range(0, n, 1 << 20):
            gg = g[a:a + (1 << 20)]; lo, hi = int(gg[0]), int(gg[-1]) + 1
            X[a:a + len(gg)] = rows.read(lo, hi)[gg - lo] if hi - lo < 50_000_000 else np.concatenate([rows.read(int(x), int(x) + 1) for x in gg])
        lay = np.load(JJ / 'minilm' / 'maps' / 'c21-18-15' / 'layer.f32.npy', mmap_mode='r'); netl = np.load(ROOT / 'g' / 't1-n6' / 'network.f32.npy', mmap_mode='r')
        work = np.asarray(lay[g], np.float32); netp = np.asarray(netl[g], np.float32)
    else:
        from experiments.ruler_20261109 import h2 as H2
        pop = H2.Pop()
        for a in range(0, n, 65536):
            X[a:a + 65536] = np.asarray(pop[sel[a:a + 65536]] if hasattr(pop, '__getitem__') else np.concatenate([pop.read(int(x), int(x) + 1) for x in sel[a:a + 65536]]), np.float32)
        work = np.asarray(np.load(JJ / 'monet' / 'maps' / 'c20-18-15' / 'layer.f32.npy', mmap_mode='r')[sel], np.float32)
        netp = np.asarray(np.load(H2.OUT / 'network.f32.npy', mmap_mode='r')[sel], np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True); return sel, X, dict(working=work, network=netp)


def yard(space, n, seeds='0,1'):
    """cuML env (no torch): cuML UMAP (3D, 15 neighbors, min_dist 0.1, cosine) of a uniform sample, two runs; saves the
    sample's positions at its UMAP, the working build and the network (positions.npz). Scored by yardscore."""
    from cuml.manifold import UMAP
    n = int(n); d = OUT / 'yard' / f'{space}-{n}'; d.mkdir(parents=True, exist_ok=True)
    if (d / 'positions.npz').exists():
        print('done'); return
    t0 = time.monotonic(); sel, X, pos = yard_sample(space, n); N = len(sel); rec = dict(space=space, rows=N, seconds={})
    from experiments.ruler_20261109.j_umap import lease as Lz
    g = Lz(f'l1-yard-{space}-{n}')
    try:
        for k in [int(x) for x in str(seeds).split(',')]:
            # cuML takes the seed only with brute-force kNN; at 8M that is too slow (and MONET's does not fit), so 8M runs
            # twice unseeded with nn_descent (rec['knn'] says which)
            kw = dict(random_state=k) if N < 8000000 else dict(build_algo='nn_descent'); rec['knn'] = 'brute force, seeded' if N < 8000000 else 'nn_descent, unseeded (two runs), data on host'
            part = d / f'umap-s{k}.partial.npy'
            if part.exists():  # a seed finished by an earlier run that failed on a later seed
                pos[f'umap-s{k}'] = np.load(part); rec['seconds'][f'umap-s{k}'] = 'earlier run'; continue
            t = time.monotonic(); um = UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', init='spectral', **kw)
            Y = um.fit_transform(X, data_on_host=True) if N >= 8000000 else um.fit_transform(X)
            pos[f'umap-s{k}'] = np.asarray(Y, np.float32); np.save(part, pos[f'umap-s{k}']); rec['seconds'][f'umap-s{k}'] = time.monotonic() - t; log('yard umap', space, n, k, rec['seconds'][f'umap-s{k}'])
            del um, Y; import gc, cupy; gc.collect(); cupy.get_default_memory_pool().free_all_blocks()  # seed 1 of MONET 4M ran out of memory without this
    finally:
        g.release()
    np.save(d / 'sel.npy', sel); np.savez(d / 'positions.npz', **{k: np.asarray(v, np.float32) for k, v in pos.items()})
    rec['seconds']['total'] = time.monotonic() - t0; (d / 'layout.json').write_text(json.dumps(rec, indent=1))


def yardscore(space, n):
    """Pinned env: the sample scored against its own exact truth (4,096 sampled rows as queries, own row excluded) at each
    saved position set: the wider score at plain k and at k scaled to the sample (the same share of the collection as k at
    full size), the shares at 0.1% and 1%, and B15."""
    import torch
    n = int(n); d = OUT / 'yard' / f'{space}-{n}'
    if (d / 'yard.json').exists():
        print('done'); return
    t0 = time.monotonic(); sel, X, _ = yard_sample(space, n); N = len(sel); assert np.array_equal(sel, np.load(d / 'sel.npy'))
    pos = dict(np.load(d / 'positions.npz')); full = NPOP.get(space, 18273675)  # fresh spaces: set by yard_sample
    rng = np.random.default_rng(7); q = np.sort(rng.choice(N, 4096, replace=False)); K = N // 1000; K1 = N // 100
    rec = dict(space=space, rows=N, full_size=full, layout=json.loads((d / 'layout.json').read_text()))
    g = lease(f'yard-{space}-{n}')
    try:
        # the sample is held in float16 on the GPU (unit rows rounded once) and upcast per 1M-row chunk for float32 products
        torch.backends.cuda.matmul.allow_tf32 = False; Xt = torch.from_numpy(X.astype(np.float16)).cuda(); del X; qt = torch.from_numpy(q).cuda(); Qt = Xt[qt].float()
        sims_all = lambda Qb: torch.cat([Qb @ Xt[c:c + (1 << 20)].float().T for c in range(0, N, 1 << 20)], 1)
        tv = torch.full((4096, K), -9.0, device='cuda'); ti = torch.zeros((4096, K), dtype=torch.int64, device='cuda'); thr1 = torch.zeros(4096, device='cuda')
        for q0 in range(0, 4096, 64):
            s_ = sims_all(Qt[q0:q0 + 64]); s_[torch.arange(len(s_)), qt[q0:q0 + 64]] = -9
            v, i = torch.topk(s_, K, dim=1); tv[q0:q0 + 64] = v; ti[q0:q0 + 64] = i; thr1[q0:q0 + 64] = torch.kthvalue(-s_, K1, dim=1).values.neg(); del s_
        scaled = [max(1, int(round(k * N / full))) for k in KS]; rec['k_scaled'] = scaled; rec['maps'] = {}
        for name, P in pos.items():
            R = torch.from_numpy(np.ascontiguousarray(P, np.float32)).cuda(); out = dict(plain=np.zeros(len(KS)), scaled=np.zeros(len(KS)), r01=0.0, r1=0.0, b15=0.0)
            for q0 in range(0, 4096, 64):
                qq = qt[q0:q0 + 64]; dd = ((R[qq, None, :] - R[None]) ** 2).sum(-1); dd[torch.arange(len(dd)), qq] = float('inf')
                v, i = torch.topk(dd, max(K, max(KS)), dim=1, largest=False); m1 = torch.kthvalue(dd, K1, dim=1).values
                sims = sims_all(Qt[q0:q0 + 64]); sims[torch.arange(len(sims)), qq] = -9
                in1 = (sims >= thr1[q0:q0 + 64, None]) & (dd <= m1[:, None]); del dd
                hit = torch.gather(sims, 1, i) >= tv[q0:q0 + 64, -1:]; c = torch.cumsum(hit.float(), 1); del sims
                out['plain'] += np.array([float(c[:, k - 1].sum()) / k for k in KS]); out['scaled'] += np.array([float(c[:, k - 1].sum()) / k for k in scaled])
                out['r01'] += float(c[:, K - 1].sum()) / K; out['r1'] += float(in1.sum()) / K1
                out['b15'] += sum(float(torch.isin(i[j, :15], ti[q0 + j, :15]).float().mean()) for j in range(len(i)))
            rec['maps'][name] = {'plain': [round(100 * x / 4096, 2) for x in out['plain']], 'scaled': [round(100 * x / 4096, 2) for x in out['scaled']],
                                 'r01': round(100 * out['r01'] / 4096, 2), 'r1': round(100 * out['r1'] / 4096, 2), 'b15': round(100 * out['b15'] / 4096, 2)}
            log('yard', space, n, name, rec['maps'][name]); del R
    finally:
        g.release()
    rec['score_seconds'] = time.monotonic() - t0; (d / 'yard.json').write_text(json.dumps(rec, indent=1))

if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
