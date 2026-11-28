"""Part I, I4: a three-level world from the centroid file alone, at full size (for hunt-lab; builds nothing for the prototypes).

Builds: MONET 69.7M at 2^20 (h/h2) and MiniLM 84.7M at 2^21 (g/t1-n6). Containers come from Q10's centroids (one per
500 rows) and graph (15-NN among them, similarity-weighted), read in place.

  level 1   Q10's Leiden containers at about 150 (seed 0)
  level 2   inside each level-1 container, Leiden CPM over its own Q10 centroids (the subgraph of Q10's graph), target
            round(2048 x the container's share of mass) sub-containers (at least 1), F4's balance rule; scored with Q10's
            measures against Q10's flat 2,048
  interiors 20 level-2 containers across sizes (by rows). Members: population rows whose Q10 centroid is in the container.
            New items: 1,000 held-out members (10% if fewer than 10,000), never used to fit anything.
              a  global base layer (H2's / T1's exact placement)
              b  global refined layer (I3's arm at the build's count; refine-200-md0.5 unless I3 names another)
              c  refine-200-md0.5 on the container's layer centroids alone (the layer centroids owning its members, 16-NN
                 among them, init = base positions); members and new items placed by micro_source10 against their 15
                 nearest of those centroids
              d  (5 of the 20) T4's server arm: the kept members refined (umap-learn, 16-NN, 200 epochs, min_dist 0.1, init
                 = arm a), new items by micro_source10 against their 15 nearest kept members
  leaves    Q9's centroid leaves (member's nearest container centroid, split > 150, merge < 20) and the uniform grid,
            on each interior
  measures  members: share of a sampled member's 15 nearest map members among its true 15 (B15); new items: B15 and top
            0.1% among the kept members; members in leaves over 300 and the largest leaf (Q7); leaf sizes and same-leaf
            shares; bytes to open a container; seconds to refine one container's centroids

  level2 <b>      env/cugraph
  members <b>     pinned env: picks, members, vectors (one pass)
  interiors <b>   cuML env (umap-learn)
  score <b>       pinned env
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'i4'; T1D = ROOT / 'g' / 't1-n6'; H2D = ROOT / 'h' / 'h2'; I3 = ROOT / 'i' / 'i3'
SEED = 20261116; NPICK = 20; NSERVER = 5
CFG = {'monet': dict(q10=H2D / 'q10' / 'monet', n=69722800, D=768, count='20', bits=None),
       'minilm': dict(q10=ROOT / 'g' / 'q10' / 'minilm', n=84674573, D=384, count=None, bits=21)}


def od(b):
    p = OUT / b; p.mkdir(parents=True, exist_ok=True); return p


def unit(X):
    X = np.asarray(X, np.float32); return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- level 2
def level2(b):
    import igraph as ig, leidenalg as la
    from experiments.ruler_20261109.f4 import balance
    from experiments.ruler_20261109.q10 import score_partition
    p = od(b) / 'level2.npy'
    if p.exists():
        print('done'); return
    d = CFG[b]['q10']; z = dict(np.load(d / 'stream.npz')); C = np.load(d / 'centroids.npy'); k = len(C); mass = z['mass'].astype(float); L1 = np.load(d / 'leiden-k150-s0.npy')
    G, Wt = z['graph'], z['graph_sim'].astype(float); out = np.full(k, -1, np.int64); nxt = 0; t = time.monotonic(); per = []
    for c in np.unique(L1[L1 >= 0]):
        idx = np.flatnonzero((L1 == c) & (mass > 0)); loc = np.full(k, -1, np.int64); loc[idx] = np.arange(len(idx)); T = max(1, int(round(2048 * mass[idx].sum() / mass[mass > 0].sum())))
        if T == 1 or len(idx) < 4:
            out[idx] = nxt; nxt += 1; per.append(dict(container=int(c), target=T, k=1)); continue
        e = np.c_[np.repeat(np.arange(len(idx)), 15), loc[G[idx].ravel()]]; w = Wt[idx].ravel(); ok = e[:, 1] >= 0; e, w = e[ok], w[ok]
        a_, b_ = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1]); key = a_ * len(idx) + b_; u, inv = np.unique(key, return_inverse=True); wu = np.zeros(len(u)); np.maximum.at(wu, inv, w)
        gr = ig.Graph(n=len(idx), edges=np.c_[u // len(idx), u % len(idx)].tolist()); m_ = mass[idx]; sizes = m_ / m_.mean(); Cc = C[idx]

        def cmeans(L, n):
            S = np.zeros((n, C.shape[1])); np.add.at(S, L, Cc * m_[:, None]); return S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)

        def csplit(m, parts):
            Xs = Cc[m]; wt = m_[m]; rng = np.random.default_rng(1); K = Xs[rng.choice(len(m), parts, replace=False, p=wt / wt.sum())].copy()
            for _ in range(25):
                asg = (Xs @ K.T).argmax(1); S = np.zeros_like(K); np.add.at(S, asg, Xs * wt[:, None]); nr = np.linalg.norm(S, axis=1); lv = nr > 0; K[lv] = S[lv] / nr[lv, None]
            return (Xs @ K.T).argmax(1)

        near = lambda mv, M: (Cc[mv] @ M.T).argmax(1); runs = {}

        def run(gm):
            if gm not in runs:
                q = la.find_partition(gr, la.CPMVertexPartition, weights=wu.tolist(), node_sizes=sizes.tolist(), resolution_parameter=float(gm), seed=1, n_iterations=-1)
                lab = np.unique(np.asarray(q.membership), return_inverse=True)[1]; bl, info = balance(lab, m_, near, cmeans, csplit); runs[gm] = (bl, info)
            return runs[gm]
        for gm in np.logspace(-3, 0, 7):
            run(float(gm))
        for _ in range(10):
            ks = sorted((v[1]['k'], g_) for g_, v in runs.items()); best = min(ks, key=lambda kr: abs(np.log(kr[0] / T)))
            if abs(np.log(best[0] / T)) < np.log(1.15):
                break
            lo = max([kr for kr in ks if kr[0] < T], default=None); hi = min([kr for kr in ks if kr[0] > T], default=None)
            run(float(np.sqrt(lo[1] * hi[1])) if lo and hi else (best[1] * 10 if best[0] < T else best[1] / 10))
        bl, info = min(runs.values(), key=lambda v: abs(np.log(v[1]['k'] / T))); out[idx] = nxt + bl; nxt += int(bl.max()) + 1; per.append(dict(container=int(c), target=T, k=int(bl.max()) + 1))
    np.save(p, out); flat = np.load(d / 'leiden-k2048-s0.npy')
    rec = dict(nested=score_partition(out, z), flat2048=score_partition(flat, z), level1=score_partition(L1, z), seconds=time.monotonic() - t, sub_k=dict(median=float(np.median([r['k'] for r in per])), max=int(max(r['k'] for r in per))))
    (od(b) / 'level2.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1), flush=True)


# ---------------------------------------------------------------- members of 20 level-2 containers
def lay_ids(b):
    """Each population row's exact top-15 layer centroids (row index = population index for MONET, d2 index for MiniLM)."""
    return np.load(H2D / 'top15-k20.i32.npy', mmap_mode='r') if b == 'monet' else np.load(T1D / 'top15-k21.i32.npy', mmap_mode='r')


def layer_vectors(b):
    if b == 'monet':
        from experiments.ruler_20261109 import h2 as H2
        return H2.unit_c('20')
    from experiments.ruler_20261109 import t1
    return t1.unit_centroids(21)


def base_world(b):
    return np.load(H2D / 'world-k20.npy') if b == 'monet' else np.load(T1D / 'world-k21.npy')


def global_layer(b, kind):
    if kind == 'a':
        return np.load(H2D / 'layer-k20.f32.npy' if b == 'monet' else T1D / 'layer-k21.f32.npy', mmap_mode='r')
    arm = (json.loads((I3 / 'named.json').read_text()).get(b) if (I3 / 'named.json').exists() else None) or 'refine-200-md0.5-s42'
    return np.load(I3 / ('monet-k20' if b == 'monet' else 'minilm-k21') / arm / 'layer.f32.npy', mmap_mode='r')


def members(b):
    p = od(b) / 'members.npz'
    if p.exists():
        print('done'); return
    t = time.monotonic(); d = CFG[b]['q10']; L2 = np.load(od(b) / 'level2.npy'); lab = np.load(d / 'labels.npy'); row2 = L2[lab]
    sz = np.bincount(row2[row2 >= 0]); live = np.flatnonzero(sz > 0); pick = live[np.argsort(sz[live])][np.linspace(0, len(live) - 1, NPICK).round().astype(int)]
    srv = pick[np.linspace(0, NPICK - 1, NSERVER + 2).round().astype(int)[1:-1]]  # 5 across sizes, not the very largest or smallest
    rows = {int(c): np.flatnonzero(row2 == c) for c in pick}; allr = np.sort(np.concatenate(list(rows.values())))
    if b == 'monet':
        from experiments.ruler_20261109 import h2 as H2
        Xall = H2.Pop()[allr]; Xall = unit(Xall)
        mrow = allr
    else:
        from experiments.ruler_20261109 import t1, h3
        from experiments.ruler_20261109.i2 import _gather
        P = t1.pop().astype(np.int64); mrow = P[allr]; Xall = unit(_gather(h3.rows(), mrow))
    out = dict(pick=pick, server=srv, sizes=sz[pick])
    for c, r in rows.items():
        j = np.searchsorted(allr, r); out[f'rows-{c}'] = r; out[f'maprow-{c}'] = mrow[j]; out[f'X-{c}'] = Xall[j].astype(np.float16)
    np.savez(p, **out); print('members', b, [int(x) for x in sz[pick]], round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- interiors
def _top15(X, V):
    return np.concatenate([np.argsort(-(X[a:a + 4096] @ V.T), axis=1)[:, :15] for a in range(0, len(X), 4096)])


def _knn(X, k=16):
    X = np.ascontiguousarray(X, np.float32); I = np.empty((len(X), k), np.int64); S = np.empty((len(X), k), np.float32)
    for a in range(0, len(X), 2048):
        s = X[a:a + 2048] @ X.T; i = np.argpartition(-s, k - 1, axis=1)[:, :k]; v = np.take_along_axis(s, i, 1); o = np.argsort(-v, axis=1, kind='stable')
        I[a:a + 2048] = np.take_along_axis(i, o, 1); S[a:a + 2048] = np.take_along_axis(v, o, 1)
    return I, np.clip(1 - S, 0, 2).astype(np.float32)


def interiors(b):
    import umap
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import e1 as E1
    z = np.load(od(b) / 'members.npz'); V = layer_vectors(b); W0 = base_world(b); ids = lay_ids(b); rec = json.loads((od(b) / 'interiors.json').read_text()) if (od(b) / 'interiors.json').exists() else {}
    GA, GB = global_layer(b, 'a'), global_layer(b, 'b')
    for c in z['pick']:
        c = int(c); p = od(b) / f'interior-{c}.npz'
        if p.exists():
            continue
        t0 = time.monotonic(); X = z[f'X-{c}'].astype(np.float32); X = unit(X); mr = z[f'maprow-{c}']; n = len(X); rng = np.random.default_rng(SEED + c)
        nh = min(1000, max(1, n // 10)); held = np.zeros(n, bool); held[rng.choice(n, nh, replace=False)] = True
        own = np.unique(np.asarray(ids[np.sort(mr)][:, 0])); own = own[own >= 0]; Vk = V[own]
        Ya = np.asarray(GA[np.sort(mr)], np.float64)[np.argsort(np.argsort(mr))]; Yb = np.asarray(GB[np.sort(mr)], np.float64)[np.argsort(np.argsort(mr))]
        res = dict(a=Ya, b=Yb, held=held, own=own)
        if len(own) >= 17:
            kI, kD = _knn(Vk); kI[:, 0] = np.arange(len(own)); tr = time.monotonic()
            u = umap.UMAP(n_components=3, n_neighbors=16, min_dist=0.5, metric='cosine', init=W0[own].astype(np.float32), n_epochs=200, precomputed_knn=(kI, kD, None), random_state=42, n_jobs=8, low_memory=True)
            Wc = np.asarray(u.fit_transform(Vk), np.float64); refine_s = time.monotonic() - tr
            I = _top15(X, Vk); res['c'] = E1.place_global(I, lambda s: X[s], Wc, Vk, cKDTree(np.unique(Wc, axis=0))); res['c_world'] = Wc
        else:
            refine_s = None
        server_s = None
        if c in set(int(x) for x in z['server']):
            keep = np.flatnonzero(~held); Xk = X[keep]; kI, kD = _knn(Xk); tr = time.monotonic()
            u = umap.UMAP(n_components=3, n_neighbors=16, min_dist=0.1, metric='cosine', init=Ya[keep].astype(np.float32), n_epochs=200, precomputed_knn=(kI, kD, None), random_state=42, n_jobs=8, low_memory=True)
            Yk = np.asarray(u.fit_transform(Xk), np.float64); server_s = time.monotonic() - tr
            A = np.c_[Yk, np.ones(len(Yk))]; M, *_ = np.linalg.lstsq(A, Ya[keep], rcond=None); Yk = A @ M  # back to arm a's frame
            hI = _top15(X[held], Xk); Yd = np.empty((n, 3)); Yd[keep] = Yk; Yd[held] = E1.place_global(hI, lambda s: X[held][s], Yk, Xk, cKDTree(np.unique(Yk, axis=0))); res['d'] = Yd
        np.savez(p, **res); rec[str(c)] = dict(members=n, held=int(nh), centroids=int(len(own)), refine_seconds=refine_s, server_refine_seconds=server_s, seconds=time.monotonic() - t0)
        (od(b) / 'interiors.json').write_text(json.dumps(rec, indent=1)); print('interior', b, c, rec[str(c)], flush=True)


# ---------------------------------------------------------------- measures
def score(b):
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import q7 as Q7, q9 as Q9
    z = np.load(od(b) / 'members.npz'); ids = lay_ids(b); rows = []
    for c in z['pick']:
        c = int(c); f = np.load(od(b) / f'interior-{c}.npz'); X = unit(z[f'X-{c}'].astype(np.float32)); held = f['held']; keep = np.flatnonzero(~held); hh = np.flatnonzero(held)
        rng = np.random.default_rng(SEED); sm = np.sort(rng.choice(len(X), min(1000, len(X)), replace=False))
        S = X[sm] @ X.T; S[np.arange(len(sm)), sm] = -9; tm = np.argpartition(-S, 15, axis=1)[:, :15]; del S
        Sh = X[hh] @ X[keep].T; th15 = np.argsort(-Sh, axis=1)[:, :15]; ntop = max(1, int(round(len(keep) * 0.001))); thr = -np.sort(-Sh, axis=1)[:, ntop - 1]
        mr = z[f'maprow-{c}']; leaf = np.asarray(ids[np.sort(mr)][:, 0])[np.argsort(np.argsort(mr))]; cl = Q9.centroid_leaves(X, leaf)
        for arm in ('a', 'b', 'c', 'd'):
            if arm not in f.files:
                continue
            Y = np.asarray(f[arm], np.float64); tree = cKDTree(Y); _, I = tree.query(Y[sm], k=16); I = np.where(I[:, :1] == sm[:, None], I[:, 1:], I[:, :15])
            tk = cKDTree(Y[keep]); _, Ih = tk.query(Y[hh], k=15); sim = np.take_along_axis(Sh, Ih, 1)
            G, occ, cnt = Q7.leaves(Y); gl, _ = Q9.grid_leaves(Y)
            row = dict(container=c, members=int(len(X)), arm=arm, member_B15=float(np.mean([len(set(a) & set(t)) / 15 for a, t in zip(I, tm)])),
                       new_B15=float(np.mean([len(set(a) & set(t)) / 15 for a, t in zip(Ih, th15)])), new_top01=float((sim >= thr[:, None]).mean()),
                       in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()), centroid_leaves=Q9.score_leaves(cl, Y, sm, tm), grid_leaves=Q9.score_leaves(gl, Y, sm, tm))
            rows.append(row); print(b, c, arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)}, flush=True)
    (od(b) / 'score.json').write_text(json.dumps(rows, indent=1))


def client(b):
    """Bytes a client downloads at each step of the world, and to open one level-2 container."""
    D = CFG[b]['D']; d = CFG[b]['q10']; L1 = np.load(d / 'leiden-k150-s0.npy'); L2 = np.load(od(b) / 'level2.npy'); n1 = int(L1.max()) + 1; n2 = int(L2.max()) + 1
    z = np.load(od(b) / 'members.npz'); rec = json.loads((od(b) / 'interiors.json').read_text()); per_c = 32 + 12 + D * 2
    out = dict(step1_level1=dict(containers=n1, bytes=n1 * (D * 2 + 24)), step2_level2_of_one_level1=dict(mean_subcontainers=n2 / n1, bytes=int(n2 / n1 * (D * 2 + 24))),
               step3_open_level2=dict(rule='its layer centroids: pq32 codes (32 B) + positions (12 B) + float16 vectors (2D B)', bytes_per_centroid=per_c,
                                      per_container={c: dict(centroids=r['centroids'], bytes=r['centroids'] * per_c, members=r['members']) for c, r in rec.items()}),
               whole_layer_file_bytes=None)
    cs = [v['bytes'] for v in out['step3_open_level2']['per_container'].values()]; out['step3_open_level2']['median_bytes'] = float(np.median(cs)); out['step3_open_level2']['max_bytes'] = int(max(cs))
    (od(b) / 'client.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)[:3000])


def report():
    rec = {}
    for b in CFG:
        if not (od(b) / 'score.json').exists():
            continue
        rows = json.loads((od(b) / 'score.json').read_text()); r = rec[b] = dict(level2=json.loads((od(b) / 'level2.json').read_text()), client=json.loads((od(b) / 'client.json').read_text()), arms={})
        srv = sorted({x['container'] for x in rows if x['arm'] == 'd'})
        for arm in ('a', 'b', 'c', 'd'):
            for grp, sel in (('all20', None), ('server5', srv)):
                rr = [x for x in rows if x['arm'] == arm and (sel is None or x['container'] in sel)]
                if not rr:
                    continue
                r['arms'][f'{arm}-{grp}'] = {k: 100 * float(np.mean([x[k] for x in rr])) for k in ('member_B15', 'new_B15', 'new_top01', 'in_leaves_over_300')}
                r['arms'][f'{arm}-{grp}'].update(largest_leaf_max=int(max(x['largest_leaf'] for x in rr)), centroid_leaf_same=100 * float(np.mean([x['centroid_leaves']['same'] for x in rr])),
                                                  grid_leaf_same=100 * float(np.mean([x['grid_leaves']['same'] for x in rr])), centroid_leaf_median=float(np.median([x['centroid_leaves']['median'] for x in rr])),
                                                  grid_leaf_median=float(np.median([x['grid_leaves']['median'] for x in rr])), containers=len(rr))
        it = json.loads((od(b) / 'interiors.json').read_text()); r['refine_seconds'] = dict(median=float(np.median([v['refine_seconds'] for v in it.values() if v['refine_seconds']])),
                                                                                           max=float(max(v['refine_seconds'] for v in it.values() if v['refine_seconds'])))
    (OUT / 'report.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({b: v['arms'] for b, v in rec.items()}, indent=1))


# ---------------------------------------------------------------- revised I4 (November 16): no centroid refinement; leaves cut the global positions
def score2(b):
    """Arms a (global base positions) on all 20 and d (T4's server arm) on 5. Members: B_k (map k nearest among members vs true k
    nearest) and top 0.1% share at k = 15, 100, 400; new items (held-out members): the same against the kept members. Leaves on each
    interior: uniform grid (Q7), octree splitting cells over 150, Q9's centroid leaves."""
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import q7 as Q7, q9 as Q9, i3w
    z = np.load(od(b) / 'members.npz'); ids = lay_ids(b); rows = []; KS = (15, 100, 400)
    for c in z['pick']:
        c = int(c); f = np.load(od(b) / f'interior-{c}.npz'); X = unit(z[f'X-{c}'].astype(np.float32)); held = f['held']; keep = np.flatnonzero(~held); hh = np.flatnonzero(held)
        rng = np.random.default_rng(SEED); sm = np.sort(rng.choice(len(X), min(1000, len(X)), replace=False)); n = len(X)
        S = X[sm] @ X.T; S[np.arange(len(sm)), sm] = -9; kmax = min(400, n - 1); tm = np.argsort(-S, axis=1)[:, :kmax]; ntm = max(1, int(round(n * .001))); thm = -np.sort(-S, axis=1)[:, ntm - 1]
        Sh = X[hh] @ X[keep].T; kh = min(400, len(keep)); th = np.argsort(-Sh, axis=1)[:, :kh]; ntop = max(1, int(round(len(keep) * .001))); thr = -np.sort(-Sh, axis=1)[:, ntop - 1]
        mr = z[f'maprow-{c}']; leaf = np.asarray(ids[np.sort(mr)][:, 0])[np.argsort(np.argsort(mr))]
        for arm in ('a', 'd'):
            if arm not in f.files:
                continue
            Y = np.asarray(f[arm], np.float64); tree = cKDTree(Y); _, I = tree.query(Y[sm], k=kmax + 1); I = np.stack([r_[r_ != s_][:kmax] for r_, s_ in zip(I, sm)])
            _, Ih = cKDTree(Y[keep]).query(Y[hh], k=kh); simm = np.take_along_axis(S, I, 1); simh = np.take_along_axis(Sh, Ih, 1)
            row = dict(container=c, members=n, arm=arm)
            for k in KS:
                k_ = min(k, kmax)
                row[f'member_B{k}'] = float(np.mean([len(set(a_[:k_]) & set(t_[:k_])) / k_ for a_, t_ in zip(I, tm)])); row[f'member_top01_k{k}'] = float((simm[:, :k_] >= thm[:, None]).mean())
                row[f'new_B{k}'] = float(np.mean([len(set(a_[:k_]) & set(t_[:k_])) / k_ for a_, t_ in zip(Ih, th)])); row[f'new_top01_k{k}'] = float((simh[:, :k_] >= thr[:, None]).mean())
            tm15 = tm[:, :15]
            gl, _ = Q9.grid_leaves(Y); ol, _, _, _, oinfo = i3w.leaf_octree(Y, Y[:1]); cl = Q9.centroid_leaves(X, leaf)
            for name, lab in (('grid', gl), ('octree', ol), ('centroid', cl)):
                row[f'leaves_{name}'] = Q9.score_leaves(lab, Y, sm, tm15)
            row['octree_depth_max'] = oinfo['depth_max']; G, occ, cnt = Q7.leaves(Y); row['in_leaves_over_300_grid'] = float((occ > 300).mean())
            rows.append(row); print(b, c, arm, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
    (od(b) / 'score2.json').write_text(json.dumps(rows, indent=1))


def report2():
    rec = {}
    for b in CFG:
        p = od(b) / 'score2.json'
        if not p.exists():
            continue
        rows = json.loads(p.read_text()); srv = sorted({x['container'] for x in rows if x['arm'] == 'd'}); r = rec[b] = dict(level2=json.loads((od(b) / 'level2.json').read_text()), client=json.loads((od(b) / 'client.json').read_text()), arms={})
        for arm, grp, sel in (('a', 'all20', None), ('a', 'server5', srv), ('d', 'server5', srv)):
            rr = [x for x in rows if x['arm'] == arm and (sel is None or x['container'] in sel)]
            e = {k: 100 * float(np.mean([x[k] for x in rr])) for k in rr[0] if k.startswith(('member_', 'new_'))}
            for name in ('grid', 'octree', 'centroid'):
                L = [x[f'leaves_{name}'] for x in rr]
                e[f'{name}_same'] = 100 * float(np.mean([l['same'] for l in L])); e[f'{name}_same_or_adjacent'] = 100 * float(np.mean([l['same_or_adjacent'] for l in L]))
                e[f'{name}_median_leaf'] = float(np.median([l['median'] for l in L])); e[f'{name}_largest_max'] = int(max(l['largest'] for l in L)); e[f'{name}_over300'] = 100 * float(np.mean([l['members_in_leaves_over_300'] for l in L]))
                e[f'{name}_leaves_median'] = float(np.median([l['leaves'] for l in L]))
            e['containers'] = len(rr); r['arms'][f'{arm}-{grp}'] = e
    (OUT / 'report2.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({b: v['arms'] for b, v in rec.items()}, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
