"""Part I, I3: evenness at full size, with a measure of separation.

Builds: MiniLM 84.7M at 2^21 (g/t1-n6) and MONET 69.7M at 2^20 (h/h2). Outputs under i/i3/<build>/; every input that
already exists (centroids, base positions, masses, knn, H1's md0.5 arm and its layers) is linked, not copied.

Arms: refine-200 with min_dist 0.1, 0.25, 0.5 (seed 42; Q17 put three seeds within 0.27 points, so one seed is read
against that spread), and blend-0.5 (half way from base to refine-0.5 after a similarity transform).

Separation (containers: Q10's Leiden seed 0 at about 150 and about 2,048 over one centroid per 500 rows):
  query   share of a query's 15 nearest map points (the ruler's top 15 at full size) in the query's own container
          (its nearest Q10 centroid's), beside the share of its true 15 there (Q10's stream)
  rows    the same for 20,000 population rows (seeded): their 15 nearest map points among the population, and their
          true 15 (exact cosine over the population, self excluded)

  setup <b>              links and MONET's 16-NN among the 2^20 centroids (GPU)
  refine <b> <md>        cuML env (umap-learn 0.5.12)
  blend <b>
  place <b> <arm>        micro_source10 from the saved ids at the arm's positions; queries exact and d50
  score <b> <arm>        the instrument at full size, d50 and exact queries
  occupancy <b> <arm>    Q7's leaf rule on 20M rows and inside 20 containers
  truth <b>              GPU: true 15 of the 20,000 sample rows
  separation <b> <map>   map = network | base | <arm>
  pictures <b>
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'i3'; T1D = ROOT / 'g' / 't1-n6'; H2D = ROOT / 'h' / 'h2'; H1F = ROOT / 'h' / 'h1' / 'full'
BUILDS = {'minilm': 'minilm-k21', 'monet': 'monet-k20'}
A5 = 'refine-200-md0.5-s42'
ARMS = ('refine-200-md0.1-s42', 'refine-200-md0.25-s42', A5, f'blend-0.5-{A5}')
KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')
NS = 20000


def bd(b, arm=None):
    p = OUT / BUILDS[b] if arm is None else OUT / BUILDS[b] / arm; p.mkdir(parents=True, exist_ok=True); return p


def _link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(src, dst)


def _lease(tag):
    from experiments.ruler_20261109.t2 import lease
    return lease(f'i3-{tag}')


# ---------------------------------------------------------------- inputs
def setup(b):
    d = bd(b)
    if b == 'minilm':
        for f in ('centroids.npy', 'base-world.npy', 'mass.npy', 'knn.npz'):
            _link(H1F / 'minilm-k21' / f, d / f)
        _link(H1F / 'minilm-k21' / A5, d / A5)
        return
    from experiments.ruler_20261109 import h2 as H2
    _link(H2.cdir('20') / 'centroids.npy', d / 'centroids.npy'); H2.world('20'); _link(H2D / 'world-k20.npy', d / 'base-world.npy'); _link(H2D / 'mass-k20.npy', d / 'mass.npy')
    p = d / 'knn.npz'
    if p.exists():
        return
    import torch
    V = H2.unit_c('20'); n = len(V); g = _lease('knn-monet'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Vt = torch.from_numpy(V).cuda(); I = np.empty((n, 16), np.int64); S = np.empty((n, 16), np.float32); blk = max(256, (1 << 30) // n)
        for a in range(0, n, blk):
            s = Vt[a:a + blk] @ Vt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = 2.0
            v, i = torch.topk(s, 16, dim=1); I[a:a + len(s)] = i.cpu().numpy(); S[a:a + len(s)] = v.cpu().numpy(); del s
        gs = time.monotonic() - t
    finally:
        g.release()
    S[:, 0] = 1.0; np.savez(p, I=I, D=np.clip(1 - S, 0, 2).astype(np.float32)); (d / 'knn.json').write_text(json.dumps(dict(n=n, gpu_seconds=gs))); print('knn monet-k20', round(gs), 's', flush=True)


def _h1():
    os.environ['H1_OUT'] = str(OUT)
    from experiments.ruler_20261109 import h1
    h1.OUT = OUT; return h1


def refine(b, md):
    _h1().refine(BUILDS[b], 200, float(md), 42)


def blend(b):
    _h1().blend(BUILDS[b], 0.5, A5)


def world(b, arm):
    return np.load(bd(b) / 'base-world.npy') if arm == 'base' else np.load(bd(b, arm) / 'world.npy')


# ---------------------------------------------------------------- placement and scores
def place(b, arm, procs=12):
    out = bd(b, arm); done = out / 'place.json'
    if done.exists():
        print('done'); return
    if b == 'minilm':
        from experiments.ruler_20261109 import h1full
        h1full.FULL = OUT; h1full.ds = lambda _b: BUILDS['minilm']; h1full.place(21, arm, procs); return
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import h2 as H2, e1 as E1, f1 as F1
    W = world(b, arm); assert np.isfinite(W).all(); V = H2.unit_c('20')
    H2._P.update(ids=np.load(H2D / 'top15-k20.i32.npy', mmap_mode='r'), pop=H2.Pop(), W=W, D=V, tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(out / 'layer.f32.npy', mode='w+', dtype=np.float32, shape=(H2.NTOT, 3)); t = time.monotonic()
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p, o in pool.imap_unordered(H2._place, [(a, min(a + 262144, H2.NTOT)) for a in range(0, H2.NTOT, 262144)]):
            lay[a:a + len(p)] = p
    lay.flush(); del lay
    from experiments.ruler_20261109 import l1_lookup as L
    Qv = H2.queries_v(); L.queries = lambda: Qv; Vx = F1.f16(V); ex = np.load(H2D / 'q-top15-exact-k20.npy'); Iq = F1.rerank(np.load(H2D / 'q-top50-pq32-k20.npy'), lambda s: Qv[s], Vx, len(Qv))
    np.save(out / 'query-exact.npy', E1.place_all(ex, W, V, True).astype(np.float32)); np.save(out / 'query-d50.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
    done.write_text(json.dumps(dict(arm=arm, wall_seconds=time.monotonic() - t, procs=int(procs), rule='micro_source10 from H2 saved top-15 ids at the arm positions'), indent=1))


def score(b, arm):
    out = bd(b, arm)
    if b == 'minilm':
        from experiments.ruler_20261109 import t1
        lay = np.load(out / 'layer.f32.npy', mmap_mode='r'); maps = {f'{x}-k21': np.load(out / f'query-{x}.npy') for x in ('d50', 'exact')}
        t1.map_coords = lambda m: (maps[m], lay); t1.OUT = out
        for f in ('tiers-d2.u32.npy', 'd2-global.i64.npy', 'context', 'dev-inside-d2.npy', 'population-d2.u32.npy'):
            _link(T1D / f, out / f)
        for m in maps:
            t1.score(m, t1.tier_sizes()[-1])
        return
    from experiments.ruler_20261109 import h2 as H2
    for f in ('context', 'tier-perm.u32.npy'):
        _link(H2D / f, out / f)
    lay = np.load(out / 'layer.f32.npy', mmap_mode='r'); maps = {f'{x}-k20': np.load(out / f'query-{x}.npy') for x in ('d50', 'exact')}
    H2.map_coords = lambda m: (maps[m], lay); H2.OUT = out
    for m in maps:
        H2.score(m, H2.NTOT)


def perquery(b, m, q='d50'):
    """The full-size per-query file of map m (network | base | arm) with query group q."""
    if b == 'minilm':
        n = 84674573
        if m == 'network':
            return T1D / 'per-query' / 'network' / f'{n}.npz'
        if m == 'base':
            return T1D / 'per-query' / f'{q}-k21' / f'{n}.npz'
        return bd(b, m) / 'per-query' / f'{q}-k21' / f'{n}.npz'
    n = 69722800
    if m == 'network':
        return H2D / 'per-query' / 'network' / f'{n}.npz'
    if m == 'base':
        return H2D / 'per-query' / f'{q}-k20' / f'{n}.npz'
    return bd(b, m) / 'per-query' / f'{q}-k20' / f'{n}.npz'


def layer(b, m):
    if m == 'network':
        return np.load((T1D if b == 'minilm' else H2D) / 'network.f32.npy', mmap_mode='r')
    if m == 'base':
        return np.load(T1D / 'layer-k21.f32.npy' if b == 'minilm' else H2D / 'layer-k20.f32.npy', mmap_mode='r')
    return np.load(bd(b, m) / 'layer.f32.npy', mmap_mode='r')


def pop_index(b):
    """Map rows of each population index (MiniLM: d2 index; MONET: role position)."""
    if b == 'minilm':
        return np.load(T1D / 'population-d2.u32.npy').astype(np.int64)
    return None


# ---------------------------------------------------------------- occupancy
def _containers150(b):
    """Each population row's 150-level container (T1's / H2's rule: k-means over the 2^18 centroids by mass); the 20 picked."""
    if b == 'minilm':
        p = OUT / 'minilm-c150.u8.npy'
        if not p.exists():
            import faiss
            from experiments.ruler_20261109 import t1
            V = t1.unit_centroids(18); mass = np.load(T1D / 'mass-k18.npy').astype(np.float32); P = t1.pop()
            km = faiss.Kmeans(t1.D, 150, niter=25, spherical=True, seed=20261114); km.train(V, weights=mass); _, c150 = km.index.search(V, 1); c150 = c150[:, 0]
            ids = np.load(T1D / 'top15-k18.i32.npy', mmap_mode='r'); lab = np.empty(len(P), np.uint8)
            for a in range(0, len(P), 1 << 22):
                lab[a:a + (1 << 22)] = c150[np.asarray(ids[P[a:a + (1 << 22)], 0])]
            np.save(p, lab)
        lab = np.load(p)
    else:
        lab = np.load(H2D / 'containers150.u8.npy')
    sz = np.bincount(lab, minlength=150); return lab, np.argsort(sz)[np.linspace(0, 149, 20).round().astype(int)]


def occupancy(b, m):
    from experiments.ruler_20261109.t1 import grid_occupancy
    p = OUT / BUILDS[b] / 'occupancy' / f'{m}.json'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        return
    Y = layer(b, m); P = pop_index(b); n = 84674573 if b == 'minilm' else 69722800; lab, pick = _containers150(b)
    rows = (lambda r: P[r]) if P is not None else (lambda r: r)
    sub = np.sort(np.random.default_rng(3).choice(n, 20000000, replace=False)); t = time.monotonic()
    rec = dict(full=grid_occupancy(np.asarray(Y[rows(sub)], np.float64)), rows=int(len(sub))); per = []
    for c in pick:
        r = grid_occupancy(np.asarray(Y[rows(np.flatnonzero(lab == c))], np.float64)); r['members'] = int((lab == c).sum()); per.append(r)
    rec['containers'] = dict(share_in_leaves_over_300=float(np.mean([r['share_in_leaves_over_300'] for r in per])), largest_leaf_median=float(np.median([r['largest_leaf'] for r in per])), per_container=per)
    p.write_text(json.dumps(rec, indent=1)); print('occupancy', b, m, rec['full'], rec['containers']['share_in_leaves_over_300'], round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- separation
def q10dir(b):
    return ROOT / 'g' / 'q10' / 'minilm' if b == 'minilm' else H2D / 'q10' / 'monet'


def parts(b):
    d = q10dir(b); return {T: np.load(d / f'leiden-k{T}-s0.npy') for T in (150, 2048)}


def sample(b):
    n = 84674573 if b == 'minilm' else 69722800; return np.sort(np.random.default_rng(20261116).choice(n, NS, replace=False))


def truth(b):
    """True 15 (cosine, self excluded) of the sample rows among the population; GPU, one pass."""
    import torch
    p = OUT / BUILDS[b] / 'sample-true15.npy'
    if p.exists():
        print('done'); return
    s = sample(b); g = _lease(f'truth-{b}'); t = time.monotonic()
    if b == 'minilm':
        from experiments.ruler_20261109 import q10
        n, get, _, _ = q10.population('minilm')
    else:
        from experiments.ruler_20261109 import h2 as H2
        pop = H2.Pop(); n = H2.NTOT

        def get(a, c):
            x = pop.read(a, c).astype(np.float32); return x / np.linalg.norm(x, axis=1, keepdims=True)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; X = None
        Qs = torch.from_numpy(np.concatenate([get(int(i), int(i) + 1) for i in s]).astype(np.float32)).cuda()
        bv = torch.full((NS, 16), -9.0, device='cuda'); bi = torch.zeros((NS, 16), dtype=torch.int64, device='cuda'); CH = 1 << 20
        for a in range(0, n, CH):
            x = torch.from_numpy(get(a, min(a + CH, n))).cuda()
            for q0 in range(0, NS, 2048):  # 2048 x 1M x 4 B = 8.6 GB -> 1024
                for q1 in (q0, q0 + 1024):
                    if q1 >= NS:
                        continue
                    sc = Qs[q1:q1 + 1024] @ x.T; v, i = torch.topk(torch.cat([bv[q1:q1 + 1024], sc], 1), 16, dim=1); old = torch.gather(bi[q1:q1 + 1024], 1, i.clamp(max=15))
                    bi[q1:q1 + 1024] = torch.where(i < 16, old, a + (i - 16)); bv[q1:q1 + 1024] = v; del sc
            if (a // CH) % 10 == 0:
                print('i3 truth', b, a, n, round(time.monotonic() - t), 's', flush=True)
        I = bi.cpu().numpy()
    finally:
        g.release()
    out = np.empty((NS, 15), np.int64)
    for r in range(NS):
        row = I[r][I[r] != s[r]]; out[r] = row[:15]
    np.save(p, out); print('truth', b, round(time.monotonic() - t), 's', flush=True)


def separation(b, m):
    from scipy.spatial import cKDTree
    p = OUT / BUILDS[b] / 'separation' / f'{m}.json'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        return
    t = time.monotonic(); d = q10dir(b); lab = np.load(d / 'labels.npy', mmap_mode='r'); z = np.load(d / 'stream.npz'); P = pop_index(b); rec = {}
    # queries: the ruler's top 15 at full size (rows of the score's reference order) -> population index
    zq = np.load(perquery(b, m)); I = zq['top15'].astype(np.int64)
    if b == 'minilm':
        from experiments.ruler_20261109 import t1
        T = t1.tiers(); I = np.searchsorted(P, T[I])
    qcent = z['query_centroids'][:, 0]; t15c = z['true15_centroid']; Ilab = np.asarray(lab[I.ravel()]).reshape(I.shape)
    # rows: map 15-NN among the population
    s = sample(b); Y = layer(b, m); n = len(s)
    Yp = np.asarray(Y[P], np.float64) if P is not None else np.asarray(Y, np.float64)
    tree = cKDTree(Yp); _, J = tree.query(Yp[s], k=16, workers=8); del tree, Yp
    J = np.stack([row[row != r][:15] if (row == r).any() else row[:15] for row, r in zip(J, s)])
    Tr = np.load(OUT / BUILDS[b] / 'sample-true15.npy'); sl = np.asarray(lab[s])
    Jl = np.asarray(lab[J.ravel()]).reshape(J.shape); Tl = np.asarray(lab[Tr.ravel()]).reshape(Tr.shape)
    for k, part in parts(b).items():
        cq = part[qcent]
        rec[str(k)] = dict(query_map=100 * float((part[Ilab] == cq[:, None]).mean()), query_true=100 * float((part[t15c] == cq[:, None]).mean()),
                           rows_map=100 * float((part[Jl] == part[sl][:, None]).mean()), rows_true=100 * float((part[Tl] == part[sl][:, None]).mean()))
    rec['seconds'] = time.monotonic() - t; p.write_text(json.dumps(rec, indent=1)); print('separation', b, m, rec, flush=True)


# ---------------------------------------------------------------- pictures
def pictures(b):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    out = OUT / 'pictures'; out.mkdir(exist_ok=True); P = pop_index(b); n = 84674573 if b == 'minilm' else 69722800
    sm = np.sort(np.random.default_rng(7).choice(n, 2000000, replace=False)); lab, pick = _containers150(b); lab = lab[sm]
    for m in ('base',) + ARMS:
        f1, f2 = out / f'density-{b}-{m}.png', out / f'containers-{b}-{m}.png'
        if f1.exists() and f2.exists():
            continue
        try:
            Y = layer(b, m)
        except FileNotFoundError:
            continue
        Y = np.asarray(Y[P[sm]] if P is not None else Y[sm], np.float64)
        fig, ax = plt.subplots(1, 3, figsize=(18, 6), dpi=110)
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
            ax[k].hexbin(Y[:, i], Y[:, j], gridsize=300, bins='log', cmap='magma', mincnt=1); ax[k].set_title(f'axes {i}-{j}'); ax[k].set_aspect('equal'); ax[k].set_xticks([]); ax[k].set_yticks([])
        fig.suptitle(f'{b} full size, {BUILDS[b]}, {m}: log density of a 2M-row sample'); fig.tight_layout(); fig.savefig(f1); plt.close(fig)
        fig, a = plt.subplots(figsize=(9, 9), dpi=110); a.scatter(Y[::4, 0], Y[::4, 1], s=.05, c='#cccccc', lw=0); cm = plt.get_cmap('tab20')
        for q, c in enumerate(pick):
            mm = lab == c; a.scatter(Y[mm, 0], Y[mm, 1], s=.3, color=cm(q), lw=0)
        a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.set_title(f'{b}, {m}: 20 of 150 containers (axes 0-1)'); fig.tight_layout(); fig.savefig(f2); plt.close(fig)
    print('pictures', b, flush=True)


# ---------------------------------------------------------------- report
def pairs(a, b_):
    za, zb = np.load(a), np.load(b_); out = {}
    for k in KEYS:
        d = (za[k] - zb[k]) * 100; d = d[np.isfinite(d)]; m = float(d.mean()); s = float(d.std(ddof=1) / np.sqrt(len(d))); out[k] = [m, m - 1.96 * s, m + 1.96 * s]
    return out


def report():
    rec = {}
    for b in BUILDS:
        r = rec[b] = {}
        sb = json.loads((OUT / BUILDS[b] / 'separation' / 'base.json').read_text())
        for m in ('network', 'base') + ARMS:
            e = r[m] = {}
            f = perquery(b, m)
            if f.exists():
                z = np.load(f); e['scores'] = {k: 100 * float(np.nanmean(z[k])) for k in KEYS}
                if m not in ('network', 'base'):
                    e['vs_base'] = pairs(f, perquery(b, 'base'))
            for kind in ('occupancy', 'separation'):
                q = OUT / BUILDS[b] / kind / f'{m}.json'
                if q.exists():
                    e[kind] = json.loads(q.read_text()); e[kind].pop('per_container', None)
                    if kind == 'occupancy':
                        e[kind]['containers'].pop('per_container', None)
            if m not in ('network', 'base') and 'vs_base' in e and 'occupancy' in e and 'separation' in e:
                sep_loss = {f'{k}:{w}': e['separation'][k][w] - sb[k][w] for k in ('150', '2048') for w in ('query_map', 'rows_map')}
                e['separation_vs_base'] = sep_loss
                e['passes'] = bool(e['occupancy']['full']['share_in_leaves_over_300'] < .20 and all(abs(e['vs_base'][k][0]) <= 1 for k in ('in_top_0.1%', 'B15', 'R1%', 'R0.1%'))
                                   and min(sep_loss.values()) >= -2)
    (OUT / 'report.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1)[:6000])


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
