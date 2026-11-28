"""Part H, H1 at full size: an H1 arm applied to the 84.7M MiniLM working build (g/t1-n6) at 2^21 and 2^18.

Folder h/h1/full/minilm-k<b>/ holds what h1's arm stages read (centroids.npy, base-world.npy, mass.npy = population
masses, knn.npz), so h1.refine / h1.eq / h1.blend / h1.mass_* run unchanged with ds = 'minilm-k<b>' and h1.OUT set here.

  prep <b>            pinned env: centroids, base positions (the N6 network's), population masses
  knn <b>             pinned env, GPU: exact 16-NN among the centroids (score blocks <= 4 GB)
  (arm stages)        h1 with H1_OUT=h/h1/full
  place <b> <arm>     re-place the population from T1's saved neighbor ids at the arm's positions (micro_source10); queries
                      exact and d50 at the same positions
  score <b> <arm>     T1's instrument (N6 build) at every tier, both query groups
  occupancy <b> <arm> Q7's leaf rule on a 20M sample and inside T1's 20 containers
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
FULL = ROOT / 'h' / 'h1' / 'full'; T1D = ROOT / 'g' / 't1-n6'


def ds(b):
    return f'minilm-k{int(b)}'


def fd(b, arm=None):
    p = FULL / ds(b) if arm is None else FULL / ds(b) / arm; p.mkdir(parents=True, exist_ok=True); return p


def prep(b):
    from experiments.ruler_20261109 import t1
    b = int(b); d = fd(b)
    if not (d / 'centroids.npy').exists():
        np.save(d / 'centroids.npy', t1.unit_centroids(b))
    if not (d / 'base-world.npy').exists():
        np.save(d / 'base-world.npy', np.load(T1D / f'world-k{b}.npy'))
    if not (d / 'mass.npy').exists():
        np.save(d / 'mass.npy', np.load(T1D / f'mass-k{b}.npy'))


def knn(b):
    from experiments.ruler_20261109 import h1
    h1.OUT = FULL; prep(b)
    import torch
    from experiments.ruler_20261109.t2 import lease
    p = fd(b) / 'knn.npz'
    if p.exists():
        print('done'); return
    V = np.load(fd(b) / 'centroids.npy'); n = len(V); g = lease(f'h1full-knn-{b}'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Vt = torch.from_numpy(V).cuda(); I = np.empty((n, 16), np.int64); S = np.empty((n, 16), np.float32); blk = max(256, (1 << 30) // n)
        for a in range(0, n, blk):
            s = Vt[a:a + blk] @ Vt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = 2.0
            v, i = torch.topk(s, 16, dim=1); I[a:a + len(s)] = i.cpu().numpy(); S[a:a + len(s)] = v.cpu().numpy(); del s
    finally:
        g.release()
    S[:, 0] = 1.0; np.savez(p, I=I, D=np.clip(1 - S, 0, 2).astype(np.float32)); print('knn', b, n, round(time.monotonic() - t), 's', flush=True)


def place(b, arm, procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import t1, e1 as E1, f1 as F1, f5 as F5
    from experiments.ruler_20261109 import l1_lookup as L
    from experiments.ruler_20261109 import d2
    b = int(b); out = fd(b, arm); done = out / 'place.json'
    if done.exists():
        print('done'); return
    W = np.load(out / 'world.npy') if arm != 'base' else np.load(fd(b) / 'base-world.npy'); assert np.isfinite(W).all(); V = t1.unit_centroids(b)
    keep = np.zeros(t1.N, bool); keep[t1.pop()] = True; t1._P.update(keep=keep, ids=np.load(T1D / f'top15-k{b}.i32.npy', mmap_mode='r'), rows=d2.Rows(), W=W, D=V, tree=cKDTree(np.unique(W, axis=0)))
    lay = np.lib.format.open_memmap(out / 'layer.f32.npy', mode='w+', dtype=np.float32, shape=(t1.N, 3)); t = time.monotonic()
    with get_context('fork').Pool(int(procs)) as pool:
        for a, p, o in pool.imap_unordered(t1._place, [(a, min(a + 262144, t1.N)) for a in range(0, t1.N, 262144)]):
            lay[a:a + len(p)] = p
    lay.flush(); del lay
    Qv = F5.Q(); L.queries = lambda: Qv; Vx = F1.f16(V)
    ex = np.load(T1D / f'q-top15-exact-k{b}.npy'); Iq = F1.rerank(np.load(T1D / f'q-top50-pq32-k{b}.npy'), lambda s: Qv[s], Vx, len(Qv))
    np.save(out / 'query-exact.npy', E1.place_all(ex, W, V, True).astype(np.float32)); np.save(out / 'query-d50.npy', E1.place_all(Iq, W, Vx, True).astype(np.float32))
    done.write_text(json.dumps(dict(arm=arm, k=b, wall_seconds=time.monotonic() - t, rule='micro_source10 from T1 saved top-15 ids; the saved offsets depend on positions, so the chart is recomputed'), indent=1))


def score(b, arm):
    from experiments.ruler_20261109 import t1
    b = int(b); out = fd(b, arm); lay = np.load(out / 'layer.f32.npy', mmap_mode='r'); maps = {f'{x}-k{b}': np.load(out / f'query-{x}.npy') for x in ('exact', 'd50')}
    t1.map_coords = lambda m: (maps[m], lay); t1.OUT = out
    for f in ('tiers-d2.u32.npy', 'd2-global.i64.npy', 'context', 'dev-inside-d2.npy', 'population-d2.u32.npy'):
        if not (out / f).exists():
            os.symlink(T1D / f, out / f)
    for m in maps:
        t1.score(m)


def occupancy(b, arm):
    import faiss
    from experiments.ruler_20261109 import t1
    b = int(b); out = fd(b, arm); p = out / 'occupancy.json'
    if p.exists():
        return
    P = t1.pop(); Y = np.load(out / 'layer.f32.npy', mmap_mode='r'); sub = np.sort(np.random.default_rng(3).choice(P, 20000000, replace=False))
    rec = dict(full=t1.grid_occupancy(np.asarray(Y[sub], np.float64)))
    V = t1.unit_centroids(18); mass = np.load(T1D / 'mass-k18.npy').astype(np.float32)
    km = faiss.Kmeans(t1.D, 150, niter=25, spherical=True, seed=20261114); km.train(V, weights=mass); _, c150 = km.index.search(V, 1); c150 = c150[:, 0]
    lab = np.empty(len(P), np.int32); ids = np.load(T1D / 'top15-k18.i32.npy', mmap_mode='r')
    for a in range(0, len(P), 1 << 22):
        lab[a:a + (1 << 22)] = c150[ids[P[a:a + (1 << 22)], 0]]
    sz = np.bincount(lab, minlength=150); pick = np.argsort(sz)[np.linspace(0, 149, 20).round().astype(int)]; rows = []
    for c in pick:
        r = t1.grid_occupancy(np.asarray(Y[P[lab == c]], np.float64)); rows.append(r)
    rec['containers'] = dict(share_in_leaves_over_300=float(np.mean([r['share_in_leaves_over_300'] for r in rows])), largest_leaf_median=float(np.median([r['largest_leaf'] for r in rows])))
    p.write_text(json.dumps(rec, indent=1)); print(arm, b, rec, flush=True)




def q17():
    """Queue Q17: three refinement seeds of the arm at 2^21 on the 84.7M map: scores (outside queries) and axis agreement
    between seeds (Spearman per axis on 500K population rows, after a similarity transform of one seed's centroids onto the other's)."""
    from scipy.stats import spearmanr
    from experiments.ruler_20261109 import t1, h1
    b = 21; arms = [f'refine-200-md0.5-s{s}' for s in (42, 43, 44)]; o = ~np.load(T1D / 'dev-inside-d2.npy'); n = t1.tier_sizes()[-1]
    P = t1.pop(); sm = np.sort(np.random.default_rng(5).choice(P, 500000, replace=False)); rec = dict(scores={}, agreement={})
    for a in arms:
        z = np.load(fd(b, a) / 'per-query' / f'd50-k{b}' / f'{n}.npz'); rec['scores'][a] = {k: 100 * float(np.nanmean(z[k][o])) for k in ('in_top_0.1%', 'B15', 'B2000', 'R0.1%', 'R1%')}
        rec['scores'][a]['occupancy'] = json.loads((fd(b, a) / 'occupancy.json').read_text())['full']['share_in_leaves_over_300']
    for i in range(3):
        for j in range(i + 1, 3):
            A, B = arms[i], arms[j]; T = h1.similarity(np.load(fd(b, A) / 'world.npy'), np.load(fd(b, B) / 'world.npy'))
            YA = T(np.asarray(np.load(fd(b, A) / 'layer.f32.npy', mmap_mode='r')[sm], np.float64)); YB = np.asarray(np.load(fd(b, B) / 'layer.f32.npy', mmap_mode='r')[sm], np.float64)
            rec['agreement'][f'{A}|{B}'] = [float(spearmanr(YA[:, k], YB[:, k]).correlation) for k in range(3)]
    base = np.asarray(np.load(T1D / 'layer-k21.f32.npy', mmap_mode='r')[sm], np.float64); Ta = h1.similarity(np.load(fd(b, arms[0]) / 'world.npy'), np.load(fd(b) / 'base-world.npy'))
    rec['agreement_with_base_s42'] = [float(spearmanr(Ta(np.asarray(np.load(fd(b, arms[0]) / 'layer.f32.npy', mmap_mode='r')[sm], np.float64))[:, k], base[:, k]).correlation) for k in range(3)]
    (FULL / 'q17.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


def pictures(b=21, arm='refine-200-md0.5-s42'):
    """Static images for base and the arm at 84.7M: three axis-aligned projections of a 2M-row sample as log density, and
    one projection with 20 containers (T1's 150-level containers, the same 20 as occupancy) colored."""
    import faiss, matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from experiments.ruler_20261109 import t1
    b = int(b); out = FULL / 'pictures'; out.mkdir(exist_ok=True); P = t1.pop(); sm = np.sort(np.random.default_rng(7).choice(P, 2000000, replace=False))
    V = t1.unit_centroids(18); mass = np.load(T1D / 'mass-k18.npy').astype(np.float32)
    km = faiss.Kmeans(t1.D, 150, niter=25, spherical=True, seed=20261114); km.train(V, weights=mass); _, c150 = km.index.search(V, 1); c150 = c150[:, 0]
    ids = np.load(T1D / 'top15-k18.i32.npy', mmap_mode='r'); lab = c150[np.asarray(ids[sm, 0])]
    sz = np.bincount(c150[np.asarray(ids[P[::50], 0])], minlength=150); pick = np.argsort(sz)[np.linspace(0, 149, 20).round().astype(int)]
    for name in ('base', arm):
        Y = np.asarray(np.load(fd(b, name) / 'layer.f32.npy', mmap_mode='r')[sm], np.float64)
        fig, ax = plt.subplots(1, 3, figsize=(18, 6), dpi=110)
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
            ax[k].hexbin(Y[:, i], Y[:, j], gridsize=300, bins='log', cmap='magma', mincnt=1); ax[k].set_title(f'axes {i}-{j}'); ax[k].set_aspect('equal'); ax[k].set_xticks([]); ax[k].set_yticks([])
        fig.suptitle(f'84.7M MiniLM map, 2^{b} centroids, {name}: log density of a 2M-row sample'); fig.tight_layout(); fig.savefig(out / f'density-k{b}-{name}.png'); plt.close(fig)
        fig, a = plt.subplots(figsize=(9, 9), dpi=110); a.scatter(Y[::4, 0], Y[::4, 1], s=.05, c='#cccccc', lw=0)
        cm = plt.get_cmap('tab20')
        for q, c in enumerate(pick):
            m = lab == c; a.scatter(Y[m, 0], Y[m, 1], s=.3, color=cm(q), lw=0)
        a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); a.set_title(f'2^{b}, {name}: 20 of 150 containers (axes 0-1)'); fig.tight_layout(); fig.savefig(out / f'containers-k{b}-{name}.png'); plt.close(fig)
    print('pictures', sorted(p.name for p in out.iterdir()))

if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
