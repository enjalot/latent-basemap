"""Part G, T4: an interior that is even and takes new items (for hunt-lab). Q6's containers (20 per dataset at 4M and
the 5 large ones), Q6's member graphs and refined centroids (centroids-<name>.npz: `refined` positions of `centroids`).

Arms (members and new points = the dev queries in the container):
  a-<v>     refined centroids; members and new points placed against their 15 nearest of the container's centroids
            with one T3 setting v (r0.3, r0.6, r0.8, c3, c5; Q6's 'centroids' arm is v = base)
  b-<E>     a-base, then E = 20 / 50 seeded umap epochs on the members (Q6's member graph, init = the placed
            positions); new points still placed against the refined centroids (a-base's query positions)
  c-ms10    Q6's 200-epoch member refinement; a new point by micro_source10 against its 15 nearest members at their
            refined positions (needs member vectors on a server: a reference arm). Q6's own rule (weighted mean of the
            15 nearest members) is refine200 itself.
Scores: q6.score's measures for every arm (member share, query B15 / top 0.1% / OpenAlex topic retention, leaves over
300, largest leaf, axis agreement), then the leaf comparison on the best arm (Q9's centroid leaves against the
uniform grid on that interior).

  build <ds>   CPU
  score <ds>   CPU
  leaves <ds> <arm>
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f4 as F4, q6 as Q6, t3 as T3

OUT = F4.ROOT / 'g' / 't4'; SETTINGS = ('base', 'r0.3', 'r0.6', 'r0.8', 'c3', 'c5'); EPOCHS = (20, 50)


def place(I, X, W, D, v):
    from scipy.spatial import cKDTree
    if not len(I):
        return np.zeros((0, 3))
    kw = T3.kw_of(v); tree = cKDTree(np.unique(W, axis=0))
    return np.concatenate([T3.place(I[a:a + 65536], X[a:a + 65536], W, D, tree, **kw) for a in range(0, len(I), 65536)])


def top15(Xs, Vk):
    if not len(Xs):
        return np.zeros((0, 15), np.int64)
    k = min(15, len(Vk))
    return np.concatenate([np.argsort(-(Xs[a:a + 8192] @ Vk.T), axis=1)[:, :k] for a in range(0, len(Xs), 8192)])


def build(ds):
    import umap
    from threadpoolctl import threadpool_limits
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True); q6d = Q6.OUT / ds; V, W, _, _, _ = Q6.layer(ds); rec = {}
    for name, c in Q6.containers(ds).items():
        z = np.load(q6d / f'centroids-{name}.npz'); K = z['centroids']; Wr = z['refined']; Vk = V[K]
        X = c['X'].astype(np.float32); Q = c['Q'].astype(np.float32); Im = top15(X, Vk); Iq = top15(Q, Vk)
        if Im.shape[1] < 15:
            print('skip (fewer than 15 centroids)', name); continue
        t = time.monotonic()
        with threadpool_limits(limits=8):
            for v in SETTINGS:
                p = d / f'a-{v}-{name}.npz'
                if not p.exists():
                    np.savez(p, ref=place(Im, X, Wr, Vk, v).astype(np.float32), query=place(Iq, Q, Wr, Vk, v).astype(np.float32))
        rec[f'{name}-a'] = time.monotonic() - t
        base = np.load(d / f'a-base-{name}.npz'); kn = np.load(q6d / f'knn-{name}.npz'); knn = (kn['I'], kn['D'].astype(np.float32))
        for E in EPOCHS:
            p = d / f'b-{E}-{name}.npz'
            if not p.exists():
                t = time.monotonic(); u = umap.UMAP(n_components=3, n_neighbors=16, min_dist=0.1, metric='cosine', init=base['ref'].astype(np.float32), n_epochs=E,
                                                     precomputed_knn=(knn[0], knn[1], None), n_jobs=8)
                Y = np.asarray(u.fit_transform(X), np.float64)
                # umap-learn rescales its initial embedding; map the result back to a-base's frame (least-squares affine on members) so
                # new points placed against the refined centroids share the members' frame
                A = np.c_[Y, np.ones(len(Y))]; M, *_ = np.linalg.lstsq(A, base['ref'].astype(np.float64), rcond=None); Y = A @ M
                np.savez(p, ref=Y.astype(np.float32), query=base['query'], affine=M); rec[f'{name}-b{E}'] = time.monotonic() - t
        p = d / f'c-ms10-{name}.npz'
        if not p.exists():
            r = np.load(q6d / f'refine200-{name}.npz'); Y = r['ref'].astype(np.float64)
            Iqm = top15(Q, X); np.savez(p, ref=r['ref'], query=place(Iqm, Q, Y, X, 'base').astype(np.float32))
        print('built', ds, name, len(X), len(Q), flush=True)
    (d / 'build.json').write_text(json.dumps(rec, indent=1))


def kinds():
    return ['fresh', 'net3', 'refine200', 'centroids'] + [f'a-{v}' for v in SETTINGS] + [f'b-{E}' for E in EPOCHS] + ['c-ms10']


def arm_file(ds, k, name):
    p = OUT / ds / f'{k}-{name}.npz'
    return p if p.exists() else Q6.OUT / ds / f'{k}-{name}.npz'


def score(ds):
    """Q6's measures for every arm (same sampled members, same queries)."""
    from collections import Counter
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    from experiments.ruler_20261109 import q7 as Q7
    rng = np.random.default_rng(20261112); rt = qt = None
    if ds == 'openalex':
        z = np.load(F4.ROOT / 'l0/labels.npz'); rt, qt = z['r_topic'][:F4.N], z['q_topic']
    vote = lambda L: Counter(L[L >= 0].tolist()).most_common(1)[0][0] if (L >= 0).any() else -2
    ks = kinds(); rows = []
    for name, c in Q6.containers(ds).items():
        X = c['X'].astype(np.float32); sm = np.sort(rng.choice(len(X), min(1000, len(X)), replace=False))
        S = X[sm] @ X.T; S[np.arange(len(sm)), sm] = -9; tm = np.argpartition(-S, 15, axis=1)[:, :15]; del S
        if len(c['Q']):
            Sq = c['Q'] @ X.T; t15 = np.argsort(-Sq, axis=1)[:, :15]; ntop = max(1, int(round(len(X) * 0.001))); thr = -np.sort(-Sq, axis=1)[:, ntop - 1]
        for k in ks:
            if k == 'net3':
                Y, Yq = c['Y0'], c['Yq0']
            elif k == 'fresh':
                f = np.load(F4.odir(ds) / 'interiors' / f"umap-c{name.split('-c')[1]}.npz") if name.startswith('4m') else np.load(Q6.OUT / ds / f'fresh-{name}.npz'); Y, Yq = f['ref'], f['query']
            else:
                p = arm_file(ds, k, name)
                if not p.exists():
                    continue
                f = np.load(p); Y, Yq = f['ref'], f['query']
            Y = np.asarray(Y, np.float64); Yq = np.asarray(Yq, np.float64); tree = cKDTree(Y)
            _, I = tree.query(Y[sm], k=16); I = np.where(I[:, :1] == sm[:, None], I[:, 1:], I[:, :15])
            G, occ, cnt = Q7.leaves(Y)
            row = dict(container=name, members=int(len(X)), kind=k, member_share15=float(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(I, tm)])),
                       members_in_leaves_over_300=float((occ > 300).mean()), largest_leaf=int(cnt.max()),
                       axis_agreement=float(np.mean([spearmanr(c['Y0'][::7, j], Y[::7, j]).correlation for j in range(3)])), q={})
            if len(c['Q']):
                _, Iq = tree.query(Yq, k=15); sim = np.take_along_axis(Sq, Iq, 1)
                row['q'] = dict(b15=[len(set(a) & set(b)) / 15 for a, b in zip(Iq, t15)], top01=list(map(float, (sim >= thr[:, None]).mean(1))))
                if rt is not None and name.startswith('4m'):
                    L = rt[c['members']]; row['q']['vote'] = [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(Iq, c['qi'])]
                    row['q']['vote_emb'] = [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(t15, c['qi'])]
            rows.append(row)
    summ = {}
    for group in ('4m', 'big'):
        for k in ks:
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
    (OUT / ds / 't4.json').write_text(json.dumps(dict(summary=summ, containers=rows), indent=1))


def leaves(ds, arm):
    """Q9's centroid leaves against the uniform grid on interior `arm`, per container, members as queries."""
    from experiments.ruler_20261109 import q9 as Q9
    V, W, _, _, _ = Q6.layer(ds); rng = np.random.default_rng(20261112); rows = []
    for name, c in Q6.containers(ds).items():
        p = OUT / ds / f'{arm}-{name}.npz'; p = p if p.exists() else Q6.OUT / ds / f'{arm}-{name}.npz'
        Y = np.load(p)['ref'].astype(np.float64); X = c['X'].astype(np.float32)
        sm = np.sort(rng.choice(len(X), min(1000, len(X)), replace=False)); S = X[sm] @ X.T; S[np.arange(len(sm)), sm] = -9; tm = np.argpartition(-S, 15, axis=1)[:, :15]; del S
        cl = Q9.centroid_leaves(X, c['I'][:, 0]); gl, G = Q9.grid_leaves(Y)
        for kind, lab in (('centroid', cl), ('grid', gl)):
            r = Q9.score_leaves(lab, Y, sm, tm); r.update(container=name, kind=kind, members=int(len(X))); rows.append(r)
        print('leaves', ds, name, rows[-2], rows[-1], flush=True)
    out = {}
    for group in ('4m', 'big'):
        for kind in ('centroid', 'grid'):
            rr = [r for r in rows if r['kind'] == kind and r['container'].startswith(group)]
            if rr:
                out[f'{group}-{kind}'] = {k: float(np.mean([r[k] for r in rr])) for k in ('same', 'same_or_adjacent', 'median', 'largest', 'members_in_leaves_over_300', 'leaves')}
    (OUT / ds / f'leaves-{arm}.json').write_text(json.dumps(dict(summary=out, containers=rows), indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
