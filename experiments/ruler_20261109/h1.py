"""Part H, H1: evening out the map. Only centroid positions change; every point is still placed by micro_source10 against
its 15 nearest centroids (radius .45 x the nearest-centroid gap at the new positions), from the saved neighbor ids.

Development at 4M references on T3's three cells (OpenAlex, MONET, MiniLM; 262K centroids; exact references, d50 queries).
Masses are each centroid's count of nearest references among the 4M.

Arms (positions for the same centroids):
  base               the network positions (T3's base cell)
  refine-E-mdM-sS    umap-learn (cuML env, CPU) started at the network positions, centroids only, exact 15-NN graph among
                     centroids (cosine), E epochs, min_dist M, random_state S
  mass-sS            refine-200 on copies: each centroid repeated round(mass / median mass) times, 1..8 (Q14's rule),
                     jitter 1e-3, exact 15-NN among copies; a centroid's position is the mean of its copies'
  eq-D               k-d equalization of the base positions: split mass-weighted centroids at the mass median along the
                     widest axis of the cell's positions, to depth D; the target box is halved along the same axis, so the
                     2^D target boxes have equal volume; linear inside each cell (monotone along each split)
  <arm>+eq-D         equalization applied to that arm's positions
  blend-F-<arm>      base + F x (arm aligned to base by a similarity transform - base)

  knn <ds>            pinned env, GPU: exact 16-NN among the centroids (self first)
  refine <ds> <E> <md> <seed>   cuML env, CPU
  mass_knn <ds> <s>   pinned env, GPU: the copies and their exact 16-NN
  mass_copies <ds> <s>  cuML env, CPU: the refinement of the copies
  eq <ds> <D> [arm]   pinned env, CPU
  blend <ds> <F> <arm>
  cell <ds> <arm>     pinned env, CPU: references and queries placed; writes h/h1/<ds>/<arm>/{world,reference,query}.npy
  score <ds> <arm>    T3's scorer (R1 measures at 4M, OpenAlex labels, whole-map occupancy) + containers + agreement
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = Path(os.environ.get('H1_OUT', str(ROOT / 'h' / 'h1'))); T3 = ROOT / 'g' / 't3'; N = 4000000
SPACES = ('openalex', 'monet', 'minilm')


def d(ds, arm=None):
    p = OUT / ds if arm is None else OUT / ds / arm; p.mkdir(parents=True, exist_ok=True); return p


# ---------------------------------------------------------------- inputs (pinned env)
def space(ds):
    from experiments.ruler_20261109 import t3
    return t3.space(ds)


def mass(ds):
    p = d(ds) / 'mass.npy'
    if not p.exists():
        s = space(ds); I = np.asarray(s['I15'][:, 0]); np.save(p, np.bincount(I, minlength=len(s['V'])))
    return np.load(p)


def base_world(ds):
    p = d(ds) / 'base-world.npy'
    if not p.exists():
        np.save(p, space(ds)['W'])
    return np.load(p)


def knn(ds):
    """Exact 16-NN among the centroids (self in column 0), cosine distance."""
    import torch
    from experiments.ruler_20261109.t2 import lease
    p = d(ds) / 'knn.npz'
    if p.exists():
        print('done'); return
    V = space(ds)['V'].astype(np.float32); base_world(ds); mass(ds); export_centroids(ds); n = len(V); g = lease(f'h1-knn-{ds}'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Vt = torch.from_numpy(V).cuda(); I = np.empty((n, 16), np.int64); S = np.empty((n, 16), np.float32)
        blk = max(256, (1 << 30) // n)
        for a in range(0, n, blk):
            s = Vt[a:a + blk] @ Vt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = 2.0  # self first
            v, i = torch.topk(s, 16, dim=1); I[a:a + len(s)] = i.cpu().numpy(); S[a:a + len(s)] = v.cpu().numpy(); del s
    finally:
        g.release()
    S[:, 0] = 1.0; np.savez(p, I=I, D=np.clip(1 - S, 0, 2).astype(np.float32)); print('knn', ds, n, time.monotonic() - t, flush=True)


# ---------------------------------------------------------------- arms
def _umap(X, knn_, init, E, md, seed):
    import umap
    u = umap.UMAP(n_components=3, n_neighbors=knn_[0].shape[1], min_dist=float(md), metric='cosine', init=init.astype(np.float32), n_epochs=int(E),
                  precomputed_knn=(knn_[0], knn_[1], None), random_state=int(seed), n_jobs=1, low_memory=True)
    return np.asarray(u.fit_transform(X), np.float64), umap.__version__


def refine(ds, E, md, seed, tag=None):
    name = tag or f'refine-{int(E)}-md{float(md)}-s{int(seed)}'; out = d(ds, name)
    if (out / 'world.npy').exists():
        print('done', ds, name); return
    z = np.load(d(ds) / 'knn.npz'); X = np.load(d(ds) / 'centroids.npy')
    W0 = np.load(d(ds) / 'base-world.npy'); t = time.monotonic(); c0 = time.process_time()
    Y, ver = _umap(X, (z['I'], z['D']), W0, E, md, seed)
    np.save(out / 'world.npy', Y); (out / 'arm.json').write_text(json.dumps(dict(arm=name, epochs=int(E), min_dist=float(md), seed=int(seed), umap=ver, seconds=time.monotonic() - t,
                                                                               cpu_seconds=time.process_time() - c0, graph='exact 15-NN among centroids, cosine'), indent=1))
    print('refine', ds, name, round(time.monotonic() - t), 's', flush=True)


def mass_knn(ds, seed=42):
    """Pinned env, GPU: the copies (each centroid repeated round(mass / median mass) times, 1..8, jitter 1e-3) and their exact 16-NN."""
    import torch
    from experiments.ruler_20261109.t2 import lease
    p = d(ds) / f'mass-knn-s{int(seed)}.npz'
    if p.exists():
        print('done'); return
    V = space(ds)['V'].astype(np.float32); m = mass(ds).astype(float)
    med = np.median(m[m > 0]); copies = np.clip(np.round(m / med), 1, 8).astype(int); owner = np.repeat(np.arange(len(V)), copies)
    rng = np.random.default_rng(int(seed)); X = V[owner] + rng.normal(0, 1e-3, (len(owner), V.shape[1])).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    n = len(X); t = time.monotonic(); g = lease(f'h1-mass-{ds}')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Xt = torch.from_numpy(X).cuda(); I = np.empty((n, 16), np.int64); S = np.empty((n, 16), np.float32); blk = max(256, (1 << 30) // n)
        for a in range(0, n, blk):
            s = Xt[a:a + blk] @ Xt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = 2.0
            v, i = torch.topk(s, 16, dim=1); I[a:a + len(s)] = i.cpu().numpy(); S[a:a + len(s)] = v.cpu().numpy(); del s
    finally:
        g.release()
    S[:, 0] = 1.0; np.savez(p, X=X, owner=owner, copies=copies, I=I, D=np.clip(1 - S, 0, 2).astype(np.float32)); print('mass knn', ds, n, round(time.monotonic() - t), 's', flush=True)


def mass_copies(ds, seed=42):
    """cuML env, CPU: refine-200 on the copies; a centroid's position is the mean of its copies' positions."""
    name = f'mass-s{int(seed)}'; out = d(ds, name)
    if (out / 'world.npy').exists():
        print('done', ds, name); return
    z = np.load(d(ds) / f'mass-knn-s{int(seed)}.npz'); owner = z['owner']; copies = z['copies']; W0 = np.load(d(ds) / 'base-world.npy'); n = len(owner)
    rng = np.random.default_rng(int(seed)); t = time.monotonic(); init = W0[owner] + rng.normal(0, 1e-4 * np.ptp(W0, 0).mean(), (n, 3))
    Y, ver = _umap(z['X'], (z['I'], z['D']), init, 200, .1, seed)
    Wm = np.zeros((len(W0), 3)); np.add.at(Wm, owner, Y); Wm /= copies[:, None]
    np.save(out / 'world.npy', Wm); (out / 'arm.json').write_text(json.dumps(dict(arm=name, copies_rule='round(mass / median mass), 1..8, jitter 1e-3', points=int(n), epochs=200, min_dist=.1,
                                                                               seed=int(seed), umap=ver, seconds=time.monotonic() - t), indent=1))
    print('mass', ds, n, round(time.monotonic() - t), 's', flush=True)


def equalize(W, m, depth):
    """k-d equalization: mass-median splits along the widest axis to `depth`; target boxes halve along the same axis."""
    W = np.asarray(W, np.float64); w = np.asarray(m, np.float64) + 1e-3; lo0, hi0 = W.min(0), W.max(0); pad = 1e-9 * (hi0 - lo0 + 1)
    out = np.empty_like(W); stack = [(np.arange(len(W)), lo0 - pad, hi0 + pad, lo0.copy(), hi0.copy(), 0)]
    while stack:
        idx, lo, hi, tlo, thi, k = stack.pop()
        if k == depth or len(idx) < 2:
            out[idx] = tlo + (W[idx] - lo) / (hi - lo) * (thi - tlo); continue
        P = W[idx]; ax = int(np.argmax(P.max(0) - P.min(0))); o = np.argsort(P[:, ax], kind='stable'); cw = np.cumsum(w[idx][o])
        j = int(np.searchsorted(cw, cw[-1] / 2)); j = min(max(j, 0), len(o) - 2)
        cut = .5 * (P[o[j], ax] + P[o[j + 1], ax]); L, R = idx[o[:j + 1]], idx[o[j + 1:]]
        mid = .5 * (tlo[ax] + thi[ax])
        hiL = hi.copy(); hiL[ax] = cut; loR = lo.copy(); loR[ax] = cut; thiL = thi.copy(); thiL[ax] = mid; tloR = tlo.copy(); tloR[ax] = mid
        stack.append((L, lo, hiL, tlo, thiL, k + 1)); stack.append((R, loR, hi, tloR, thi, k + 1))
    return out


def arm_world(ds, arm):
    if arm == 'base':
        return np.load(d(ds) / 'base-world.npy')
    return np.load(d(ds, arm) / 'world.npy')


def eq(ds, D, arm='base'):
    name = f'eq-{int(D)}' if arm == 'base' else f'{arm}+eq-{int(D)}'; out = d(ds, name)
    if (out / 'world.npy').exists():
        print('done', ds, name); return
    t = time.monotonic(); W = equalize(arm_world(ds, arm), np.load(d(ds) / 'mass.npy'), int(D)); np.save(out / 'world.npy', W)
    (out / 'arm.json').write_text(json.dumps(dict(arm=name, depth=int(D), source=arm, seconds=time.monotonic() - t), indent=1)); print('eq', ds, name, flush=True)


def similarity(A, B):
    """The similarity transform (scale, rotation, translation) taking A onto B in least squares; returns a function."""
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb; U, S, Vt = np.linalg.svd(a.T @ b); Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1; Rm = U @ Vt
    s = S.sum() / (a * a).sum(); return lambda X: (np.asarray(X, np.float64) - ma) @ Rm * s + mb


def blend(ds, F, arm):
    name = f'blend-{float(F)}-{arm}'; out = d(ds, name)
    if (out / 'world.npy').exists():
        print('done'); return
    W0 = arm_world(ds, 'base'); A = arm_world(ds, arm); T = similarity(A, W0); np.save(out / 'world.npy', W0 + float(F) * (T(A) - W0))
    (out / 'arm.json').write_text(json.dumps(dict(arm=name, fraction=float(F), toward=arm, alignment='similarity transform of the arm onto base (centroids)'), indent=1))


# ---------------------------------------------------------------- placement and scores (pinned env)
def cell(ds, arm):
    from experiments.ruler_20261109 import t3, f1 as F1
    out = d(ds, arm)
    if (out / 'cell.json').exists():
        print('done', ds, arm); return
    s = space(ds); W = arm_world(ds, arm).astype(np.float64); assert W.shape == s['W'].shape and np.isfinite(W).all(); t = time.monotonic()
    Vx = F1.f16(s['V']); Iq = t3.rerank(s['S50'], s['Q'], Vx)
    ref = t3.place_all(s['I15'], s['R'], W, s['V'], {}); q = t3.place_all(Iq, lambda x: s['Q'][x], W, Vx, {})
    assert np.isfinite(ref).all() and np.isfinite(q).all()
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q.astype(np.float32))
    (out / 'cell.json').write_text(json.dumps(dict(dataset=ds, arm=arm, seconds=time.monotonic() - t, rule='micro_source10, exact references, d50 queries'), indent=1)); print('cell', ds, arm, round(time.monotonic() - t), 's', flush=True)


def containers(ds):
    """150 containers: mass-weighted spherical k-means over the centroids (T1's rule); 20 picked across sizes."""
    p = d(ds) / 'containers.npz'
    if not p.exists():
        import faiss
        s = space(ds); V = s['V']; m = mass(ds).astype(np.float32)
        km = faiss.Kmeans(V.shape[1], 150, niter=25, spherical=True, seed=20261114); km.train(V, weights=m); _, c = km.index.search(V, 1); c = c[:, 0]
        lab = c[np.asarray(s['I15'][:, 0])]; sz = np.bincount(lab, minlength=150); pick = np.argsort(sz)[np.linspace(0, 149, 20).round().astype(int)]
        np.savez(p, centroid_container=c, ref_container=lab, pick=pick, sizes=sz)
    return np.load(p)


def score(ds, arm):
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    from experiments.ruler_20261109 import t3
    from experiments.ruler_20261109.q7 import leaves
    if arm == 'base' and not (d(ds, 'base') / 'reference.npy').exists():
        for f in ('reference.npy', 'query.npy'):
            os.symlink(T3 / ds / 'base' / f, d(ds, 'base') / f)
        (d(ds, 'base') / 'cell.json').write_text(json.dumps(dict(linked=str(T3 / ds / 'base'))))
    t3.OUT = OUT; t = time.monotonic()
    if arm == 'base' and not (d(ds) / 'per-query' / 'base.npz').exists():
        d(ds).joinpath('per-query').mkdir(exist_ok=True)
        for f in ('base.npz', 'base.occupancy.json'):
            os.symlink(T3 / ds / 'per-query' / f, d(ds) / 'per-query' / f)
    t3.score(ds, arm)
    ex = d(ds) / 'per-query' / f'{arm}.extra.json'
    if ex.exists():
        return
    R = np.load(d(ds, arm) / 'reference.npy', mmap_mode='r'); Q = np.load(d(ds, arm) / 'query.npy').astype(np.float64)
    c = containers(ds); rows = []
    for k in c['pick']:
        mm = np.flatnonzero(c['ref_container'] == k); G, occ, cnt = leaves(np.asarray(R[mm], np.float64), cap=74, gmax=512)
        rows.append(dict(container=int(k), members=int(len(mm)), share_in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()), grid=int(G)))
    rec = dict(containers=dict(share_in_leaves_over_300=float(np.mean([r['share_in_leaves_over_300'] for r in rows])), largest_leaf_median=float(np.median([r['largest_leaf'] for r in rows])),
                               largest_leaf_max=int(max(r['largest_leaf'] for r in rows)), per_container=rows))
    if arm != 'base':
        B = np.load(d(ds, 'base') / 'reference.npy', mmap_mode='r'); Bq = np.load(d(ds, 'base') / 'query.npy').astype(np.float64)
        sm = np.sort(np.random.default_rng(1).choice(N, 200000, replace=False)); Rs = np.asarray(R[sm], np.float64); Bs = np.asarray(B[sm], np.float64)
        rec['axis_agreement_spearman'] = [float(spearmanr(Bs[:, j], Rs[:, j]).correlation) for j in range(3)]
        Tw = similarity(arm_world(ds, arm), arm_world(ds, 'base')); r15 = cKDTree(np.asarray(B, np.float64)).query(Bq, k=15, workers=8)[0][:, -1]; ok = r15 > 0
        ratio = np.linalg.norm(Tw(Q) - Bq, axis=1)[ok] / r15[ok]
        rec['query_displacement_in_base_radii'] = dict(median=float(np.median(ratio)), p90=float(np.quantile(ratio, .9)), within_1=float((ratio <= 1).mean()), within_10=float((ratio <= 10).mean()),
                                                       zero_radius=int((~ok).sum()), alignment='similarity transform of arm centroids onto base centroids')
    ex.write_text(json.dumps(rec, indent=1)); print('extra', ds, arm, rec['containers']['share_in_leaves_over_300'], rec.get('axis_agreement_spearman'), rec.get('query_displacement_in_base_radii', {}).get('median'), round(time.monotonic() - t), 's', flush=True)


def seed_agreement(ds, a, b):
    from scipy.stats import spearmanr
    A = np.load(d(ds, a) / 'reference.npy', mmap_mode='r'); B = np.load(d(ds, b) / 'reference.npy', mmap_mode='r')
    sm = np.sort(np.random.default_rng(1).choice(N, 200000, replace=False)); T = similarity(arm_world(ds, a), arm_world(ds, b)); As = T(np.asarray(A[sm], np.float64)); Bs = np.asarray(B[sm], np.float64)
    return [float(spearmanr(As[:, j], Bs[:, j]).correlation) for j in range(3)]


KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')


def report():
    rng = np.random.default_rng(20261115); rep = {}
    for ds in SPACES:
        pq = d(ds) / 'per-query'
        if not (pq / 'base.npz').exists():
            continue
        base = np.load(pq / 'base.npz'); emb = None
        if ds == 'openalex':
            from experiments.ruler_20261109 import l0_score as L0
            emb = L0.embedding(N)['vote_topic']
        rows = {}
        for p in sorted(pq.glob('*.npz')):
            arm = p.stem; z = np.load(p); r = {k: 100 * float(np.nanmean(z[k])) for k in KEYS}
            if emb is not None:
                ok = ~(np.isnan(z['vote_topic']) | np.isnan(emb)); r['topic_retention'] = 100 * float(z['vote_topic'][ok].mean() / emb[ok].mean())
            o = pq / f'{arm}.occupancy.json'
            if o.exists():
                r['occupancy'] = json.loads(o.read_text())
            e = pq / f'{arm}.extra.json'
            if e.exists():
                x = json.loads(e.read_text()); x['containers'].pop('per_container', None); r.update(x)
            r['minus_base'] = {}
            for k in KEYS + (('vote_topic',) if emb is not None else ()):
                dd = 100 * (z[k] - base[k]); dd = dd[~np.isnan(dd)]; ix = rng.integers(0, len(dd), size=(1000, len(dd)))
                r['minus_base'][k] = [float(dd.mean()), *map(float, np.quantile(dd[ix].mean(1), [.025, .975]))]
            rows[arm] = r
        rep[ds] = rows
    arms = sorted(set.intersection(*[set(v) for v in rep.values()])) if rep else []
    def passes(ds, a):
        r = rep[ds][a]; return r['occupancy']['share_in_leaves_over_300'] < .2 and all(r['minus_base'][k][0] >= -1 for k in ('in_top_0.1%', 'B15', 'R1%'))
    rep['passing'] = [a for a in arms if a != 'base' and all(passes(ds, a) for ds in SPACES if ds in rep)]
    (OUT / 'report.json').write_text(json.dumps(rep, indent=1)); print('passing', rep['passing'])
    for ds in SPACES:
        for a, r in rep.get(ds, {}).items():
            print(f"{ds:8s} {a:28s} occ {100 * r['occupancy']['share_in_leaves_over_300']:5.1f} cont {100 * r.get('containers', {}).get('share_in_leaves_over_300', np.nan):5.1f} "
                  + ' '.join(f"{k} {r['minus_base'][k][0]:+.1f}" for k in ('in_top_0.1%', 'B15', 'B2000', 'R0.1%', 'R1%')) + (f" topic {r['topic_retention']:.1f}" if 'topic_retention' in r else ''))


def export_centroids(ds):
    """Unit centroid vectors for the cuML-env stages (which cannot import the pinned env's space loaders)."""
    p = d(ds) / 'centroids.npy'
    if not p.exists():
        np.save(p, space(ds)['V'].astype(np.float32))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
