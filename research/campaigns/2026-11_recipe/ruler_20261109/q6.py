"""Queue Q6: seeded refinement of interiors at scale.

Containers: F4's 20 e-means 150-level containers per dataset (4M references), and 5 containers of at least 100K members
from the largest allowed population (OpenAlex 18.27M, MONET 19M; e-means 150 centroids from F4), spanning sizes.
Interiors of the same members:
  net3          members' net3 positions, exact lookup (big containers: placed here, exact 15 nearest of the 262K layer)
  fresh         fresh 3D UMAP of the members (cuML, cosine, 15 neighbors, min_dist 0.1, seed 42); F4's for the 4M ones
  refine-E      umap-learn 0.5.12 started at the net3 positions, members only, 15 neighbors, min_dist 0.1, E = 20/50/200
                epochs, on the members' exact 15-NN graph (cuML 25.02 takes no initial embedding: a deviation)
  centroids     refine only the container's centroids (those that are some member's nearest), 200 epochs from their
                net3 positions, then place members and queries with micro_source10 against their 15 nearest of those
                refined centroids (exact cosine); queries are placed after refinement
Queries for refine-E are placed at the similarity-weighted mean of their 15 nearest members' refined coordinates
(umap-learn cannot transform with a precomputed graph and no index); fresh interiors use cuML's transform, as F4. Scores (pinned env): F4's interior scores for queries
(B15, top 0.1%, OpenAlex topic retention), Q7's member score and evenness, and axis agreement (mean Spearman
correlation, axis by axis, between net3 and the interior).

  prep_big <ds>   pinned env, GPU: pick, gather, search, place the 5 big containers
  gpu <ds>        cuML env, GPU: exact 16-NN among members (cupy), fresh UMAP for the big containers
  refine <ds>     cuML env, CPU: the refinements and the centroid variant
  score <ds>      pinned env
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f4 as F4

OUT = F4.ROOT / 'f' / 'q6'; EPOCHS = (20, 50, 200)


def layer(ds):
    if ds == 'openalex':
        V = np.load(F4.ROOT / 'c/d1-emeans-5-k262144/kept.npz')['vectors'].astype(np.float32); W = np.load(F4.ROOT / 'e/e1-net3-k262144/centroid-world.npy')
        rtop = F4.ROOT / 'e/e2/exact15-centroids-reference-4000000.npy'; qtop = F4.ROOT / 'e/e2/exact15-centroids-query.npy'; pos = F4.ROOT / 'e/e2-net3-c'
    else:
        V = np.load(F4.ROOT / 'e/e3-k262144/live.npz')['vectors'].astype(np.float32); W = np.load(F4.ROOT / 'e/e3-net3-k262144-exact/centroid-world.npy')
        rtop = F4.ROOT / 'e/e3-k262144/top15-exact-reference.npy'; qtop = F4.ROOT / 'e/e3-k262144/top15-exact-query.npy'; pos = F4.ROOT / 'e/e3-net3-k262144-exact'
    return V, W.astype(np.float64), rtop, qtop, pos


def containers(ds):
    """name -> dict(X members, I top-15 layer centroids, Y0 net3 positions, Q queries in it, Iq, Yq0)."""
    d = OUT / ds; out = {}
    pick, lab, qlab, n = F4.picked(ds); R = F4.load(ds, 'R'); Q = F4.load(ds, 'Q'); V, W, rtop, qtop, pos = layer(ds)
    Ir = np.load(rtop, mmap_mode='r'); Iq = np.load(qtop); P = np.load(pos / 'reference.npy', mmap_mode='r'); Pq = np.load(pos / 'query.npy')
    for c in pick:
        m = np.flatnonzero(lab == c); qi = np.flatnonzero(qlab == c)
        out[f'4m-c{c}'] = dict(X=R[m], I=np.asarray(Ir[m]), Y0=np.asarray(P[m], np.float64), qi=qi, Q=Q[qi], Iq=Iq[qi], Yq0=Pq[qi].astype(np.float64), members=m)
    for p in sorted(d.glob('big-c*.npz')):
        z = np.load(p); out[p.stem] = dict(X=z['X'].astype(np.float32), I=z['I'], Y0=z['Y0'], qi=z['qi'], Q=Q[z['qi']], Iq=z['Iq'], Yq0=z['Yq0'])
    return out


def prep_big(ds):
    import torch
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import e1 as E1, q3 as Q3, q9 as Q9
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True)
    if list(d.glob('big-c*.npz')):
        return
    n, get, rows = Q3.chunks(ds); C150 = np.load(F4.odir(ds) / 'emeans-k150-s0.npz')['centroids']; V, W, _, _, _ = layer(ds); Q = F4.load(ds, 'Q')
    lab = np.empty(n, np.int32); g = F4.lease(f'q6-big-{ds}'); keep = {}
    try:
        Ct = torch.from_numpy(C150).cuda(); Vt = torch.from_numpy(V).cuda()
        for a in range(0, n, 1 << 20):
            lab[a:a + (1 << 20)] = (torch.from_numpy(get(a, min(a + (1 << 20), n))).cuda() @ Ct.T).argmax(1).int().cpu().numpy()
        sz = np.bincount(lab, minlength=150); cand = np.flatnonzero(sz >= 100000)
        pick = cand[np.argsort(sz[cand])][np.linspace(0, len(cand) - 1, min(5, len(cand))).round().astype(int)] if len(cand) else np.argsort(sz)[-5:]
        qlab = (torch.from_numpy(Q).cuda() @ Ct.T).argmax(1).cpu().numpy()
        for c in pick:
            m = np.flatnonzero(lab == c); X = Q9.member_rows(ds, rows, m); qi = np.flatnonzero(qlab == c)
            I = torch.cat([torch.topk(torch.from_numpy(X[b:b + 4096]).cuda() @ Vt.T, 15, dim=1).indices for b in range(0, len(X), 4096)]).int().cpu().numpy()
            Iq = torch.topk(torch.from_numpy(Q[qi]).cuda() @ Vt.T, 15, dim=1).indices.int().cpu().numpy() if len(qi) else np.zeros((0, 15), np.int32)
            keep[int(c)] = (m, X, I, qi, Iq)
    finally:
        g.release()
    tree = cKDTree(np.unique(W, axis=0)); rec = dict(sizes={int(c): int(sz[c]) for c in pick}, population=int(n))
    for c, (m, X, I, qi, Iq) in keep.items():
        Y0 = np.concatenate([E1.place_global(I[b:b + 65536], lambda s, b=b: X[b + s], W, V, tree) for b in range(0, len(X), 65536)])
        Yq0 = E1.place_global(Iq, lambda s: Q[qi][s], W, V, tree) if len(qi) else np.zeros((0, 3))
        np.savez(d / f'big-c{c}.npz', X=X.astype(np.float16), I=I, Y0=Y0, qi=qi, Iq=Iq, Yq0=Yq0, members=m); print('big', ds, c, len(m), len(qi), flush=True)
    (d / 'big.json').write_text(json.dumps(rec, indent=1))


def gpu(ds):
    import cupy as cp
    from cuml.manifold import UMAP
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True); g = F4.lease(f'q6-gpu-{ds}')
    try:
        for name, c in containers(ds).items():
            p = d / f'knn-{name}.npz'
            if not p.exists():
                X = cp.asarray(c['X']); I = np.empty((len(X), 16), np.int64); S = np.empty((len(X), 16), np.float32)
                for a in range(0, len(X), 1024):  # 1024 x 210K block; negated in place to avoid a second copy
                    s = X[a:a + 1024] @ X.T; s *= -1; i = cp.argpartition(s, 16, axis=1)[:, :16]; v = -cp.take_along_axis(s, i, 1); del s; o = cp.argsort(-v, axis=1)
                    I[a:a + 1024] = cp.asnumpy(cp.take_along_axis(i, o, 1)); S[a:a + 1024] = cp.asnumpy(cp.take_along_axis(v, o, 1))
                cp.get_default_memory_pool().free_all_blocks()
                np.savez(p, I=I, D=np.clip(1 - S, 0, 2)); del X
            if name.startswith('big') and not (d / f'fresh-{name}.npz').exists():
                u = UMAP(n_components=3, n_neighbors=15, min_dist=0.1, metric='cosine', random_state=42, init='spectral'); Y = u.fit_transform(c['X'])
                Yq = u.transform(c['Q']) if len(c['Q']) else np.zeros((0, 3), np.float32); np.savez(d / f'fresh-{name}.npz', ref=np.asarray(Y, np.float32), query=np.asarray(Yq, np.float32))
            print('gpu', ds, name, len(c['X']), flush=True)
    finally:
        g.release()


def knn_place(Qs, X, Y, k=15):
    """A new point in a refined interior: the similarity-weighted mean of its k nearest members' coordinates, as UMAP
    initializes points it transforms (umap-learn cannot transform when given a precomputed graph without an index)."""
    if not len(Qs):
        return np.zeros((0, 3), np.float32)
    S = Qs @ X.T; I = np.argpartition(-S, k, axis=1)[:, :k]; s = np.take_along_axis(S, I, 1); w = np.exp((s - s.max(1, keepdims=True)) / 0.02)
    return (np.einsum('qk,qkd->qd', w, np.asarray(Y)[I]) / w.sum(1, keepdims=True)).astype(np.float32)


def refine(ds):
    import umap
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import e1 as E1
    d = OUT / ds; V, W, _, _, _ = layer(ds); rec = json.loads((d / 'refine.json').read_text()) if (d / 'refine.json').exists() else {}
    for name, c in containers(ds).items():
        z = np.load(d / f'knn-{name}.npz'); knn = (z['I'], z['D'].astype(np.float32))
        for E in EPOCHS:
            p = d / f'refine{E}-{name}.npz'
            if p.exists():
                continue
            t = time.monotonic(); u = umap.UMAP(n_components=3, n_neighbors=16, min_dist=0.1, metric='cosine', init=c['Y0'].astype(np.float32), n_epochs=E, precomputed_knn=(knn[0], knn[1], None), n_jobs=8)
            Y = u.fit_transform(c['X']); Yq = knn_place(c['Q'], c['X'], Y)
            np.savez(p, ref=np.asarray(Y, np.float32), query=np.asarray(Yq, np.float32)); rec[f'{name}-refine{E}'] = time.monotonic() - t
            print('refine', ds, name, E, round(rec[f'{name}-refine{E}']), 's', flush=True); (d / 'refine.json').write_text(json.dumps(rec, indent=1))
        p = d / f'centroids-{name}.npz'
        if not p.exists():
            t = time.monotonic(); K = np.unique(c['I'][:, 0]); Vk = V[K]; Wk = W[K]
            nn = min(15, len(K) - 1); u = umap.UMAP(n_components=3, n_neighbors=nn, min_dist=0.1, metric='cosine', init=Wk.astype(np.float32), n_epochs=200, n_jobs=8)
            Wr = u.fit_transform(Vk).astype(np.float64)
            # members and queries: exact 15 nearest among the container's centroids, then micro_source10 at the refined positions
            top = lambda Xs: np.concatenate([np.argsort(-(Xs[a:a + 8192] @ Vk.T), axis=1)[:, :15] for a in range(0, len(Xs), 8192)]) if len(Xs) else np.zeros((0, 15), np.int64)
            tree = cKDTree(np.unique(Wr, axis=0)); Im = top(c['X']); Iqq = top(c['Q'])
            Y = np.concatenate([E1.place_global(Im[a:a + 65536], lambda s, a=a: c['X'][a + s], Wr, Vk, tree) for a in range(0, len(Im), 65536)])
            Yq = E1.place_global(Iqq, lambda s: c['Q'][s], Wr, Vk, tree) if len(Iqq) else np.zeros((0, 3))
            np.savez(p, ref=Y.astype(np.float32), query=Yq.astype(np.float32), centroids=K, refined=Wr); rec[f'{name}-centroids'] = time.monotonic() - t
            print('centroids', ds, name, len(K), round(rec[f'{name}-centroids']), 's', flush=True); (d / 'refine.json').write_text(json.dumps(rec, indent=1))


def score(ds):
    from collections import Counter
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    from experiments.ruler_20261109 import q7 as Q7
    d = OUT / ds; rng = np.random.default_rng(20261112); rt = qt = None
    if ds == 'openalex':
        z = np.load(F4.ROOT / 'l0/labels.npz'); rt, qt = z['r_topic'][:F4.N], z['q_topic']
    vote = lambda L: Counter(L[L >= 0].tolist()).most_common(1)[0][0] if (L >= 0).any() else -2
    kinds = ['net3', 'fresh'] + [f'refine{E}' for E in EPOCHS] + ['centroids']; rows = []
    for name, c in containers(ds).items():
        X = c['X']; sm = np.sort(rng.choice(len(X), min(1000, len(X)), replace=False))
        S = X[sm] @ X.T; S[np.arange(len(sm)), sm] = -9; tm = np.argpartition(-S, 15, axis=1)[:, :15]; del S
        if len(c['Q']):
            Sq = c['Q'] @ X.T; t15 = np.argsort(-Sq, axis=1)[:, :15]; ntop = max(1, int(round(len(X) * 0.001))); thr = -np.sort(-Sq, axis=1)[:, ntop - 1]
        for k in kinds:
            if k == 'net3':
                Y, Yq = c['Y0'], c['Yq0']
            elif k == 'fresh':
                f = np.load(F4.odir(ds) / 'interiors' / f"umap-c{name.split('-c')[1]}.npz") if name.startswith('4m') else np.load(d / f'fresh-{name}.npz'); Y, Yq = f['ref'], f['query']
            else:
                f = np.load(d / f'{k}-{name}.npz'); Y, Yq = f['ref'], f['query']
            Y = np.asarray(Y, np.float64); Yq = np.asarray(Yq, np.float64); tree = cKDTree(Y)
            _, I = tree.query(Y[sm], k=16); I = np.where(I[:, :1] == sm[:, None], I[:, 1:], I[:, :15])
            G, occ, cnt = Q7.leaves(Y)
            row = dict(container=name, members=int(len(X)), kind=k, member_share15=float(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(I, tm)])),
                       members_in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()),
                       axis_agreement=float(np.mean([spearmanr(c['Y0'][::7, j], Y[::7, j]).correlation for j in range(3)])), q=[])
            if len(c['Q']):
                _, Iq = tree.query(Yq, k=15); sim = np.take_along_axis(Sq, Iq, 1)
                row['q'] = dict(b15=[len(set(a) & set(b)) / 15 for a, b in zip(Iq, t15)], top01=list(map(float, (sim >= thr[:, None]).mean(1))))
                if rt is not None and name.startswith('4m'):
                    L = rt[c['members']]; row['q']['vote'] = [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(Iq, c['qi'])]
                    row['q']['vote_emb'] = [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(t15, c['qi'])]
            rows.append(row)
    summ = {}
    for group in ('4m', 'big'):
        for k in kinds:
            rr = [r for r in rows if r['kind'] == k and r['container'].startswith(group)]
            if not rr:
                continue
            qb = sum([r['q']['b15'] for r in rr if r['q']], []); qt01 = sum([r['q']['top01'] for r in rr if r['q']], [])
            s = dict(containers=len(rr), queries=len(qb), member_share15=100 * float(np.mean([r['member_share15'] for r in rr])), q_B15=100 * float(np.mean(qb)) if qb else None,
                     q_top01=100 * float(np.mean(qt01)) if qt01 else None, members_in_leaves_over_300=100 * float(np.mean([r['members_in_leaves_over_300'] for r in rr])),
                     largest_leaf_max=int(max(r['largest_leaf'] for r in rr)), axis_agreement=float(np.mean([r['axis_agreement'] for r in rr])))
            v = sum([r['q'].get('vote', []) for r in rr if r['q']], []); e = sum([r['q'].get('vote_emb', []) for r in rr if r['q']], [])
            if v:
                v, e = np.array(v), np.array(e); ok = ~np.isnan(v); s['q_topic_retention'] = 100 * float(v[ok].mean() / e[ok].mean())
            summ[f'{group}-{k}'] = s; print(ds, group, k, json.dumps(s), flush=True)
    for r in rows:
        r.pop('q', None)
    (d / 'q6.json').write_text(json.dumps(dict(summary=summ, containers=rows), indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
