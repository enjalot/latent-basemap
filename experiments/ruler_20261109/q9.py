"""Queue Q9: a third level from centroids, against the uniform leaf grid.

Inside each 150-level e-means container (F4's), two leaf sets over the same members:
  centroid leaves  a member's leaf is (its container, its nearest of the 262K layer centroids); a leaf of more than 150
                   members is split by spherical k-means into ceil(n / 150) parts; leaves under 20 members are merged
                   into the nearest remaining leaf of the container (by leaf mean vector)
  grid leaves      hunt-lab's rule on the members' net3 positions: the smallest uniform grid over the container's box
                   whose mean occupied leaf holds at most 74 members
Scores, with 1,000 sampled members per container as queries and truth = their exact 15 nearest among the container's
members: share of the true 15 in the same leaf, and in the same or an adjacent leaf (adjacent = among the leaf's 26
nearest leaves by mean net3 position of its members, for both leaf sets). Leaf sizes: median, largest, share of
members in leaves over 300.

  run <ds> [population]   population 4m (all 150 containers) or big (OpenAlex 18.27M / MONET 19M, 10 containers
                          spanning sizes; members placed with exact lookup at net3 positions)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f4 as F4, q7 as Q7

OUT = F4.ROOT / 'f' / 'q9'; NMEM = 1000; HI, LO = 150, 20


def spherical_split(X, k, iters=20, seed=1):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(X @ C.T, 1); S = np.zeros_like(C); np.add.at(S, a, X); n = np.linalg.norm(S, axis=1); live = n > 0; C[live] = S[live] / n[live, None]
    return np.argmax(X @ C.T, 1)


def centroid_leaves(X, leaf):
    """leaf: nearest layer centroid per member. Split > HI, merge < LO (into nearest remaining leaf by mean vector)."""
    _, lab = np.unique(leaf, return_inverse=True); nxt = int(lab.max()) + 1; sz = np.bincount(lab)
    for c in np.flatnonzero(sz > HI):
        m = np.flatnonzero(lab == c); sub = spherical_split(X[m], int(np.ceil(len(m) / HI))); lab[m[sub > 0]] = nxt + sub[sub > 0] - 1; nxt += int(sub.max())
    sz = np.bincount(lab, minlength=nxt); small = np.flatnonzero((sz > 0) & (sz < LO)); keep = np.flatnonzero(sz >= LO)
    if len(small) and len(keep):
        M = np.zeros((nxt, X.shape[1])); np.add.at(M, lab, X); M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        mv = np.flatnonzero(np.isin(lab, small)); lab[mv] = keep[np.argmax(X[mv] @ M[keep].T, 1)]
    return np.unique(lab, return_inverse=True)[1]


def grid_leaves(Y):
    lo, hi = Y.min(0), Y.max(0); span = np.maximum(hi - lo, 1e-9); G, _, _ = Q7.leaves(Y)
    c = np.minimum(((Y - lo) / span * G).astype(np.int64), G - 1); key = (c[:, 0] * G + c[:, 1]) * G + c[:, 2]
    return np.unique(key, return_inverse=True)[1], G


def score_leaves(lab, Y, sm, tm):
    from scipy.spatial import cKDTree
    n = int(lab.max()) + 1; sz = np.bincount(lab, minlength=n); P = np.zeros((n, 3)); np.add.at(P, lab, Y); P /= sz[:, None]
    kk = min(27, n); _, nb = cKDTree(P).query(P, k=kk); nb = np.atleast_2d(nb)
    adj = [set(r.tolist()) for r in nb]  # the leaf itself plus its 26 nearest leaves
    same = np.mean([np.mean(lab[t] == lab[s]) for s, t in zip(sm, tm)])
    near = np.mean([np.mean([lab[x] in adj[lab[s]] for x in t]) for s, t in zip(sm, tm)])
    return dict(leaves=int(n), median=float(np.median(sz)), largest=int(sz.max()), members_in_leaves_over_300=float((sz[lab] > 300).mean()), same=float(same), same_or_adjacent=float(near))


def members_big(ds, rng):
    """10 containers spanning sizes from the largest allowed population, with members' vectors, nearest layer centroid and net3 positions."""
    import torch
    from experiments.ruler_20261109 import e1 as E1, q3 as Q3
    n, get, rows = Q3.chunks(ds); C150 = np.load(F4.odir(ds) / 'emeans-k150-s0.npz')['centroids']
    if ds == 'openalex':
        V = np.load(F4.ROOT / 'c/d1-emeans-5-k262144/kept.npz')['vectors'].astype(np.float32); W = np.load(F4.ROOT / 'e/e1-net3-k262144/centroid-world.npy')
    else:
        V = np.load(F4.ROOT / 'e/e3-k262144/live.npz')['vectors'].astype(np.float32); W = np.load(F4.ROOT / 'e/e3-net3-k262144-exact/centroid-world.npy')
    lab = np.empty(n, np.int32); g = F4.lease(f'q9-big-{ds}')
    try:
        Ct = torch.from_numpy(C150).cuda()
        for a in range(0, n, 1 << 20):
            lab[a:a + (1 << 20)] = (torch.from_numpy(get(a, min(a + (1 << 20), n))).cuda() @ Ct.T).argmax(1).int().cpu().numpy()
        sz = np.bincount(lab, minlength=150); pick = np.argsort(sz)[np.linspace(0, 149, 10).round().astype(int)]
        out = {}; Vt = torch.from_numpy(V).cuda()
        for c in pick:
            m = np.flatnonzero(lab == c); X = member_rows(ds, rows, m)
            I = torch.cat([torch.topk(torch.from_numpy(X[b:b + 65536]).cuda() @ Vt.T, 15, dim=1).indices for b in range(0, len(X), 65536)]).int().cpu().numpy()
            out[int(c)] = (X, I)
    finally:
        g.release()
    res = {}
    for c, (X, I) in out.items():
        Y = E1.place_global(I, lambda s: X[s], W.astype(np.float64), V, __import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(np.unique(W, axis=0)))
        res[c] = (X, I[:, 0], Y)
    return res, sz


def member_rows(ds, rows, m):
    """Unit vectors of population positions m (sorted), in one gather."""
    from experiments.ruler_20261109 import q3 as Q3
    if ds == 'openalex':
        store = np.load('/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy', mmap_mode='r'); return F4.unit(store[rows[m]])
    return F4.unit(np.load(Q3.OUT / 'monet-ref19m.f16.npy', mmap_mode='r')[m])


def run(ds, population='4m'):
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(20261112); rows = []
    if population == '4m':
        R = F4.load(ds, 'R'); lab = np.load(F4.odir(ds) / 'emeans-k150-s0.npz')['ref'][:, 0]
        leaf = (np.load(F4.ROOT / 'e/e2/exact15-centroids-reference-4000000.npy', mmap_mode='r')[:, 0] if ds == 'openalex'
                else np.load(F4.ROOT / 'e/e3-k262144/top15-exact-reference.npy', mmap_mode='r')[:, 0])
        pos = np.load(F4.ROOT / ('e/e2-net3-c/reference.npy' if ds == 'openalex' else 'e/e3-net3-k262144-exact/reference.npy'), mmap_mode='r')
        groups = ((int(c), R[m], np.asarray(leaf[m]), np.asarray(pos[m], np.float64)) for c in range(150) for m in [np.flatnonzero(lab == c)])
    else:
        big, _ = members_big(ds, rng); groups = ((c, X, lf, Y) for c, (X, lf, Y) in big.items())
    for c, X, lf, Y in groups:
        t = time.monotonic(); sm = np.sort(rng.choice(len(X), min(NMEM, len(X)), replace=False))
        S = X[sm] @ X.T; S[np.arange(len(sm)), sm] = -9; tm = np.argpartition(-S, 15, axis=1)[:, :15]; del S
        cl = centroid_leaves(X, lf); gl, G = grid_leaves(Y)
        row = dict(container=c, members=int(len(X)), centroid=score_leaves(cl, Y, sm, tm), grid=dict(score_leaves(gl, Y, sm, tm), G=int(G)), seconds=time.monotonic() - t)
        rows.append(row); print(ds, population, json.dumps(row), flush=True)
    summ = {}
    for kind in ('centroid', 'grid'):
        summ[kind] = {k: float(np.mean([r[kind][k] for r in rows])) for k in ('same', 'same_or_adjacent', 'median', 'members_in_leaves_over_300')}
        summ[kind]['largest_max'] = int(max(r[kind]['largest'] for r in rows)); summ[kind]['leaves_mean'] = float(np.mean([r[kind]['leaves'] for r in rows]))
    (OUT / f'{ds}-{population}.json').write_text(json.dumps(dict(summary=summ, containers=rows), indent=1)); print(ds, population, json.dumps(summ), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
