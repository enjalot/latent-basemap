"""Part D3: a three-level centroid tree (about 2^9, 2^13, 2^18) for routing and level of detail (OpenAlex).

Fitted on C1's 2M training rows (unit vectors, 768-d), two ways:
  top-down   e-means (spherical, 5 epochs) to 512; inside each cell e-means to its mass share of 8,192;
             inside each of those, its mass share of 262,144 (a cell with one share keeps its mean direction)
  bottom-up  D1's emeans-5 262K centroids as leaves, weighted by training mass; weighted spherical Lloyd
             (25 iterations) of the leaves to 8,192, then of those to 512
Evaluated on the first 4M `proj_8m` references (unseen) and the 4,096 dev queries:
  routing    greedy descent with beam 1, 4, 16 (top-b cells at each level, children only) against the flat
             nearest leaf over all leaves
  detail     at each level, topic and field purity (share of labeled references whose label is their cell's
             majority), and for each query the share of its true top 1% (similarity at or above the L0
             threshold) that falls in its own cell; a point's cell at a level is its flat leaf's ancestor
Outputs: d/d3-{top-down,bottom-up}/{tree.npz,d3.json}. GPU, under the lease.
"""
import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'd'
L0 = ROOT / 'l0'
SIZES = (512, 8192, 262144)
SEED = 20261112


def unit_rows(path, n):
    x = np.load(path, mmap_mode='r'); out = np.empty((n, x.shape[1]), np.float32)
    for a in range(0, n, 500000):
        v = np.asarray(x[a:min(a + 500000, n)], np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True); out[a:a + len(v)] = v
    assert np.isfinite(out).all(); return out


def nearest(X, C, chunk=8192):
    import torch
    Ct = C if torch.is_tensor(C) else torch.from_numpy(C).cuda(); out = torch.empty(len(X), dtype=torch.int64, device='cuda')
    chunk = max(256, min(chunk, 2**28 // len(Ct)))  # score block <= 1 GiB
    for a in range(0, len(X), chunk):
        xb = X[a:a + chunk]; xb = xb if torch.is_tensor(xb) else torch.from_numpy(xb).cuda()
        out[a:a + chunk] = (xb @ Ct.T).argmax(1)
    return out


def emeans(X, k):
    import torch
    from faiss.contrib.e_means import Emeans
    if k <= 1:
        c = X.mean(0, keepdim=True); return c / c.norm(dim=1, keepdim=True)
    em = Emeans(X.shape[1], k, nepochs=5, seed=SEED, spherical=True); C, _ = em.train(X)
    return C.float() / C.float().norm(dim=1, keepdim=True)


def shares(mass, total):
    """Integer split of `total` proportional to mass, at least 1 each, never more than the mass itself."""
    q = mass / mass.sum() * total; k = np.maximum(1, np.floor(q).astype(int))
    rest = int(total - k.sum()); order = np.argsort(-(q - np.floor(q)))
    if rest > 0:
        k[order[:rest]] += 1
    return np.minimum(k, np.maximum(1, mass // 2))


def top_down(X):
    import torch
    levels = [emeans(X, SIZES[0])]; parents = [None]; t = time.monotonic()
    for lvl in (1, 2):
        a = nearest(X, levels[-1]); mass = torch.bincount(a, minlength=len(levels[-1])).cpu().numpy()
        k = shares(mass, SIZES[lvl]); C, P = [], []
        order = torch.argsort(a); starts = np.r_[0, np.cumsum(mass)]
        for c in range(len(mass)):
            if mass[c] == 0:
                continue
            rows = order[starts[c]:starts[c + 1]]; Cc = emeans(X[rows], int(k[c]))
            C.append(Cc); P.append(np.full(len(Cc), c, np.int32))
        levels.append(torch.cat(C)); parents.append(np.concatenate(P))
        print('top-down level', lvl, len(levels[-1]), round(time.monotonic() - t), 's', flush=True)
    return levels, parents, time.monotonic() - t


def weighted_lloyd(V, w, k, iters=25):
    import torch
    g = torch.Generator(device='cuda').manual_seed(SEED)
    C = V[torch.multinomial(w / w.sum(), k, replacement=False, generator=g)].clone()
    for _ in range(iters):
        a = nearest(V, C); S = torch.zeros_like(C).index_add_(0, a, V * w[:, None])
        live = S.norm(dim=1) > 0; C[live] = S[live] / S[live].norm(dim=1, keepdim=True)
    a = nearest(V, C); keep = torch.bincount(a, minlength=k) > 0
    remap = torch.cumsum(keep, 0) - 1
    return C[keep], remap[a]


def bottom_up(X):
    import torch
    t = time.monotonic()
    leaves = torch.from_numpy(np.load(OUT / 'd1-emeans-5-k262144/centroids.npy')).cuda()
    w = torch.bincount(nearest(X, leaves), minlength=len(leaves)).float()
    live = w > 0; leaves, w = leaves[live], w[live]
    C2, p3 = weighted_lloyd(leaves, w, SIZES[1]); w2 = torch.zeros(len(C2), device='cuda').index_add_(0, p3, w)
    C1, p2 = weighted_lloyd(C2, w2, SIZES[0])
    return [C1, C2, leaves], [None, p2.cpu().numpy().astype(np.int32), p3.cpu().numpy().astype(np.int32)], time.monotonic() - t


def descend(Y, levels, parents, beam, chunk=2048):
    """Greedy descent: top-`beam` cells at each level among children of the cells kept above; best leaf at the end."""
    import torch
    p2 = torch.from_numpy(parents[1]).long().cuda(); p3 = torch.from_numpy(parents[2]).long().cuda(); out = torch.empty(len(Y), dtype=torch.int64, device='cuda')
    for a in range(0, len(Y), chunk):
        y = Y[a:a + chunk]; n = len(y)
        s1 = y @ levels[0].T; b1 = s1.topk(min(beam, s1.shape[1]), 1).indices
        m1 = torch.zeros_like(s1, dtype=torch.bool).scatter_(1, b1, True)
        s2 = (y @ levels[1].T).masked_fill(~m1[:, p2], -9.0); b2 = s2.topk(min(beam, s2.shape[1]), 1).indices
        m2 = torch.zeros_like(s2, dtype=torch.bool).scatter_(1, b2, True)
        s3 = (y @ levels[2].T).masked_fill(~m2[:, p3], -9.0); out[a:a + n] = s3.argmax(1)
    return out


def purity(cell, lab):
    ok = lab >= 0; c, l = cell[ok], lab[ok]
    key = c.astype(np.int64) * (int(l.max()) + 1) + l; u, n = np.unique(key, return_counts=True)
    best = np.zeros(int(c.max()) + 1, np.int64); np.maximum.at(best, u // (int(l.max()) + 1), n)
    return float(best.sum() / ok.sum())


def evaluate(name, levels, parents, fit_seconds):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    R = unit_rows(ROOT / 'scratch/proj8m.f16.npy', 4000000); Q = np.load(L0 / 'queries.f32.npy').astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True); Rt = torch.from_numpy(R).cuda(); Qt = torch.from_numpy(Q).cuda()
    rec = dict(tree=name, sizes=[len(c) for c in levels], fit_seconds=fit_seconds, routing={}, levels=[])
    flat = nearest(Rt, levels[2]); flat_q = nearest(Qt, levels[2])
    for b in (1, 4, 16):
        t = time.monotonic(); g = descend(Rt, levels, parents, b)
        rec['routing'][f'beam{b}'] = dict(references_4m=float((g == flat).float().mean()), queries=float((descend(Qt, levels, parents, b) == flat_q).float().mean()),
                                          seconds=time.monotonic() - t)
        print(name, 'beam', b, rec['routing'][f'beam{b}'], flush=True)
    # ancestors of each leaf
    anc = [None, None, np.arange(len(levels[2]))]; anc[1] = parents[2]; anc[0] = parents[1][parents[2]]
    lab = np.load(L0 / 'labels.npz'); f = flat.cpu().numpy(); fq = flat_q.cpu().numpy()
    thr = np.load(L0 / 'context/context-4000000.npz')['thr'][:, 1]
    for lvl in range(3):
        cr = anc[lvl][f]; cq = anc[lvl][fq]; crt = torch.from_numpy(cr).cuda(); share = np.empty(len(Q))
        for a in range(0, len(Q), 64):
            s = Qt[a:a + 64] @ Rt.T; inn = s >= torch.from_numpy(thr[a:a + 64]).cuda()[:, None]
            same = crt[None, :] == torch.from_numpy(cq[a:a + 64]).cuda()[:, None]
            share[a:a + 64] = ((inn & same).sum(1).float() / inn.sum(1).clamp(min=1).float()).cpu().numpy()
        occ = np.bincount(cr, minlength=len(levels[lvl]))
        rec['levels'].append(dict(level=lvl + 1, cells=len(levels[lvl]), occupied_by_references=int((occ > 0).sum()), median_references_per_cell=float(np.median(occ[occ > 0])),
                                  topic_purity=purity(cr, lab['r_topic'][:4000000]), field_purity=purity(cr, lab['r_field'][:4000000]),
                                  query_top1pct_in_own_cell=float(share.mean())))
        print(name, rec['levels'][-1], flush=True)
    import os
    st = os.statvfs('/data2'); free = st.f_bavail * st.f_frsize / 2**30
    big = OUT if free - 1 >= 60 else Path('/data/latent-basemap/ruler-20261109-overflow/d')  # /data2 floor is 60 GiB
    d = OUT / f'd3-{name}'; d.mkdir(parents=True, exist_ok=True); bd = big / f'd3-{name}'; bd.mkdir(parents=True, exist_ok=True)
    rec['tree_saved_to'] = str(bd / 'tree.npz')
    np.savez(bd / 'tree.npz', l1=levels[0].cpu().numpy(), l2=levels[1].cpu().numpy(), l3=levels[2].cpu().numpy(), p2=parents[1], p3=parents[2])
    (d / 'd3.json').write_text(json.dumps(rec, indent=1))


def main(which='both'):
    import torch
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id='ruler-d3'); g.acquire()
    try:
        X = torch.from_numpy(unit_rows(ROOT / 'scratch/train2m.f16.npy', 2000000)).cuda()
        for name, build in (('top-down', top_down), ('bottom-up', bottom_up)):
            if which in (name, 'both') and not (OUT / f'd3-{name}' / 'd3.json').exists():
                levels, parents, s = build(X); evaluate(name, levels, parents, s); del levels, parents; torch.cuda.empty_cache()
    finally:
        g.release()


if __name__ == '__main__':
    main(*sys.argv[1:])
