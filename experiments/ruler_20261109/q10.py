"""Queue Q10: Leiden over centroids at the largest allowed populations, F4's shares and sizes.

Populations: OpenAlex 18.27M and MONET 19M (Q3's rows), MiniLM T1's 84.7M population. Centroids at one per 500
population rows, e-means (5 epochs, spherical) on each space's training rows (OpenAlex/MONET F4's 2M, MiniLM T2's
6M), masses from the population. Leiden over centroids as F4 (leidenalg CPM on the similarity-weighted 15-NN graph
among centroids, masses as node sizes, F4's balance rule) at about 150, 512 and 2,048 containers, two seeds; against
k-means over the same centroids weighted by mass (the client-side e-means analogue).

One GPU pass per dataset keeps, per query, the centroid of each of its true 15 nearest and a dense count of its
true top 0.1% per centroid, so any partition of the centroids is scored afterwards on the CPU:
  true15 share  = mean over queries of the share of its true 15 whose centroid is in the query's container
  top01 share   = sum over centroids in the query's container of its top 0.1% count / the top 0.1% size

  fit <ds>      env/emeans
  stream <ds>   pinned env, GPU
  leiden <ds>   env/cugraph (leidenalg, CPU)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'g' / 'q10'; PER = 500; SEED = 20261112
SEEDS = (0, 1)  # Leiden seeds; the 104M world (n1.containers) runs seed 0 only, for wall time
TARGETS = (150, 512, 2048)


def population(ds):
    """n, get(a, b) -> unit float32 rows, training rows."""
    if ds in ('openalex', 'monet'):
        from experiments.ruler_20261109 import q3 as Q3, f4 as F4
        n, get, _ = Q3.chunks(ds); return n, get, (lambda: F4.load(ds, 'X')), F4.load(ds, 'Q')
    from experiments.ruler_20261109 import t1 as T1, t2 as T2, d2, f5 as F5
    P = T1.pop(); rows = d2.Rows()

    def get(a, b):
        p = P[a:b]; lo, hi = int(p[0]), int(p[-1]) + 1; x = rows.read(lo, hi)[p - lo]; return x / np.linalg.norm(x, axis=1, keepdims=True)
    return len(P), get, (lambda: T2.X('minilm', 6000000)), F5.Q()


def fit(ds):
    import torch
    from faiss.contrib.e_means import Emeans
    from experiments.ruler_20261109.t2 import lease
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True)
    if (d / 'centroids.npy').exists():
        print('done'); return
    n, _, train, _ = population(ds); k = int(round(n / PER)); X = train(); g = lease(f'q10-fit-{ds}')
    try:
        Xt = torch.from_numpy(X).cuda(); del X; t = time.monotonic(); em = Emeans(Xt.shape[1], k, nepochs=5, seed=SEED, spherical=True); C, _ = em.train(Xt); wall = time.monotonic() - t
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(d / 'centroids.npy', C)
    (d / 'fit.json').write_text(json.dumps(dict(dataset=ds, population=n, k=k, training_rows=int(Xt.shape[0]), wall_seconds=wall), indent=1))


def stream(ds):
    import torch
    from experiments.ruler_20261109.t2 import lease
    d = OUT / ds
    if (d / 'stream.npz').exists():
        print('done'); return
    n, get, _, Q = population(ds); C = np.load(d / 'centroids.npy'); k = len(C); ntop = int(round(n * 0.001)); nq = len(Q)
    g = lease(f'q10-stream-{ds}'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ct = torch.from_numpy(C).cuda(); Qt = torch.from_numpy(Q.astype(np.float32)).cuda()
        blk = max(256, (1 << 30) // k); CH = 1 << 20
        if ds == 'minilm':
            from experiments.ruler_20261109 import t1 as T1
            ctx = np.load(T1.OUT / 'context' / f'context-{n}.npz'); thr = torch.from_numpy(ctx['thr'][:, 0].astype(np.float32)).cuda()
            t15 = ctx['top_idx'][:, :15]  # tier positions; their centroids are read in the pass below
        else:  # pass 1: exact top 0.1% threshold and the true 15 (running top ntop values, top 15 indices)
            tv = torch.full((nq, ntop), -9.0, device='cuda'); iv = torch.full((nq, 15), -9.0, device='cuda'); ii = torch.zeros((nq, 15), dtype=torch.int64, device='cuda')
            for a in range(0, n, CH):
                x = torch.from_numpy(get(a, min(a + CH, n))).cuda()
                for q0 in range(0, nq, 512):
                    s = Qt[q0:q0 + 512] @ x.T; tv[q0:q0 + 512] = torch.topk(torch.cat([tv[q0:q0 + 512], s], 1), ntop, dim=1).values
                    v, i = torch.topk(torch.cat([iv[q0:q0 + 512], s], 1), 15, dim=1); old = torch.gather(ii[q0:q0 + 512], 1, i.clamp(max=14))
                    ii[q0:q0 + 512] = torch.where(i < 15, old, a + (i - 15)); iv[q0:q0 + 512] = v; del s
            thr = tv[:, -1].clone(); del tv; t15 = ii.cpu().numpy()
        # pass 2: nearest centroid of every row, masses, top 0.1% counts per (query, centroid)
        if ds == 'minilm':
            T = T1.tiers(); P = T1.pop(); t15 = np.searchsorted(P, T[t15])  # tier position -> d2 index -> population index (P ascending)
        lab = np.empty(n, np.int32); counts = torch.zeros((nq, k), dtype=torch.int32, device='cuda')
        for a in range(0, n, CH):
            x = torch.from_numpy(get(a, min(a + CH, n))).cuda()
            L = torch.cat([(x[c:c + blk] @ Ct.T).argmax(1) for c in range(0, len(x), blk)]); lab[a:a + len(x)] = L.int().cpu().numpy()
            for q0 in range(0, nq, 512):
                s = Qt[q0:q0 + 512] @ x.T; hit = s >= thr[q0:q0 + 512, None]; r, c = torch.nonzero(hit, as_tuple=True)
                counts[q0:q0 + 512].index_put_((r, L[c]), torch.ones_like(r, dtype=torch.int32), accumulate=True); del s, hit
            if (a // CH) % 10 == 0:
                print('q10 stream', ds, a, n, round(time.monotonic() - t0), 's', flush=True)
        qc = torch.cat([torch.topk(Qt[c:c + 512] @ Ct.T, 2, dim=1).indices for c in range(0, nq, 512)]).cpu().numpy()
        G = torch.cat([torch.topk(Ct[c:c + blk] @ Ct.T, 16, dim=1) .indices for c in range(0, k, blk)]).cpu().numpy()
        GS = torch.cat([torch.topk(Ct[c:c + blk] @ Ct.T, 16, dim=1).values for c in range(0, k, blk)]).cpu().numpy()
        counts = counts.cpu().numpy(); gpu_s = time.monotonic() - t0
    finally:
        g.release()
    self_ = G[:, 0] == np.arange(k); G = np.where(self_[:, None], G[:, 1:], G[:, :15]); GS = np.where(self_[:, None], GS[:, 1:], GS[:, :15])
    mass = np.bincount(lab, minlength=k); np.save(d / 'labels.npy', lab)
    np.savez(d / 'stream.npz', true15_centroid=lab[t15], query_centroids=qc, graph=G, graph_sim=GS, mass=mass, ntop=ntop, counts=counts)
    (d / 'stream.json').write_text(json.dumps(dict(population=n, k=k, ntop=ntop, gpu_seconds=gpu_s, empty_centroids=int((mass == 0).sum()), top01_counted=int(counts.sum()), expected=ntop * nq), indent=1))


def score_partition(part, z):
    """part: container of every centroid (-1 = empty). F4's one-home shares and container sizes by mass."""
    cq = part[z['query_centroids'][:, 0]]; t15 = part[z['true15_centroid']]; cnt = z['counts']
    share15 = float((t15 == cq[:, None]).mean())
    top = np.array([cnt[i, part == cq[i]].sum() for i in range(len(cq))]) / float(z['ntop'])
    sz = np.bincount(part[part >= 0], weights=z['mass'][part >= 0]); sz = sz[sz > 0]
    from experiments.ruler_20261109.f4 import gini
    return dict(k=int(len(sz)), true15_share=100 * share15, top01_share=100 * float(top.mean()), median=float(np.median(sz)), largest=int(sz.max()), gini=gini(sz))


def leiden(ds):
    import igraph as ig, leidenalg as la
    from experiments.ruler_20261109.f4 import balance, MINR
    d = OUT / ds; z = dict(np.load(d / 'stream.npz')); C = np.load(d / 'centroids.npy'); k = len(C); mass = z['mass'].astype(float); live = mass > 0
    G, W = z['graph'], z['graph_sim'].astype(float); src = np.repeat(np.arange(k), 15); e = np.c_[src, G.ravel()]; w = W.ravel(); ok = live[e[:, 0]] & live[e[:, 1]]
    e, w = e[ok], w[ok]; a, b = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1]); key = a.astype(np.int64) * k + b
    u, inv = np.unique(key, return_inverse=True); wu = np.zeros(len(u)); np.maximum.at(wu, inv, w)
    gr = ig.Graph(n=k, edges=np.c_[u // k, u % k].tolist()); sizes = mass / mass[live].mean(); idx = np.flatnonzero(live)
    res = json.loads((d / 'leiden.json').read_text()) if (d / 'leiden.json').exists() else {}

    def cmeans(L, n):
        S = np.zeros((n, C.shape[1])); np.add.at(S, L, C[idx] * mass[idx, None]); return S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)

    def csplit(m, parts):
        Xs = C[idx[m]]; wt = mass[idx[m]]; rng = np.random.default_rng(1); Cc = Xs[rng.choice(len(m), parts, replace=False, p=wt / wt.sum())].copy()
        for _ in range(25):
            asg = (Xs @ Cc.T).argmax(1); Sx = np.zeros_like(Cc); np.add.at(Sx, asg, Xs * wt[:, None]); nr = np.linalg.norm(Sx, axis=1); lv = nr > 0; Cc[lv] = Sx[lv] / nr[lv, None]
        return (Xs @ Cc.T).argmax(1)

    def near(mv, M):
        return np.concatenate([(C[idx[mv[a:a + 65536]]] @ M.T).argmax(1) for a in range(0, len(mv), 65536)])

    for s in SEEDS:
        runs = {}

        def crun(gamma):
            if gamma in runs:
                return runs[gamma]
            t = time.monotonic(); p = la.find_partition(gr, la.CPMVertexPartition, weights=wu.tolist(), node_sizes=sizes.tolist(), resolution_parameter=float(gamma), seed=s + 1, n_iterations=-1)
            lab = np.asarray(p.membership, np.int64); _, sub = np.unique(lab[live], return_inverse=True); raw = int(sub.max() + 1)
            bl, info = balance(sub, mass[idx], near, cmeans, csplit); full = np.full(k, -1, np.int64); full[idx] = bl
            runs[gamma] = dict(resolution=float(gamma), raw_k=raw, seconds=time.monotonic() - t, **info, labels=full); print('leiden', ds, s, gamma, raw, info['k'], round(runs[gamma]['seconds']), 's', flush=True)
            return runs[gamma]
        for gm in np.logspace(-4, 0, 9):
            crun(float(gm))
        for T in TARGETS:
            key = f'leiden-k{T}-s{s}'
            if key in res:
                continue
            for _ in range(12):
                ks = sorted((v['k'], v['resolution']) for v in runs.values()); best = min(ks, key=lambda kr: abs(np.log(kr[0] / T)))
                if abs(np.log(best[0] / T)) < np.log(1.1):
                    break
                lo = max([kr for kr in ks if kr[0] < T], default=None, key=lambda kr: kr[0]); hi = min([kr for kr in ks if kr[0] > T], default=None, key=lambda kr: kr[0])
                crun(float(np.sqrt(lo[1] * hi[1])) if lo and hi else (best[1] * 10 if best[0] < T else best[1] / 10))
            v = min(runs.values(), key=lambda v: abs(np.log(v['k'] / T))); sc = score_partition(v['labels'], z)
            res[key] = dict(sc, resolution=v['resolution'], raw_k=v['raw_k'], dwarfs_merged=v['dwarfs_merged'], giants_split=v['giants_split'])
            np.save(d / f'{key}.npy', v['labels']); (d / 'leiden.json').write_text(json.dumps(res, indent=1)); print(key, res[key], flush=True)
    # comparison: k-means over the centroids, weighted by mass (spherical, two seeds)
    for T in TARGETS:
        for s in (0, 1):
            key = f'kmeans-k{T}-s{s}'
            if key in res:
                continue
            rng = np.random.default_rng(SEED + s); Cc = C[idx[rng.choice(len(idx), T, replace=False, p=mass[idx] / mass[idx].sum())]].copy()
            for _ in range(25):
                asg = np.concatenate([(C[idx[a:a + 65536]] @ Cc.T).argmax(1) for a in range(0, len(idx), 65536)]); S = np.zeros_like(Cc); np.add.at(S, asg, C[idx] * mass[idx, None])
                nr = np.linalg.norm(S, axis=1); lv = nr > 0; Cc[lv] = S[lv] / nr[lv, None]
            full = np.full(k, -1, np.int64); full[idx] = asg; res[key] = score_partition(full, z); print(key, res[key], flush=True)
            (d / 'leiden.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
