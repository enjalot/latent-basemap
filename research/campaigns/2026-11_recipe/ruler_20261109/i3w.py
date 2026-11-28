"""Part I, I3 (as revised November 16): wider neighborhoods, separation at 15 and 400, and leaves that follow density.
No refinement. Positions are read in place from H2 / T1 / T3. Outputs under i/i3w.

Maps
  minilm full (84.7M, outside queries): network N2 (g/t1) and N6 (g/t1-n6); 2^18 and 2^21 layers under each network (d50 queries)
  monet full (69.7M): network (N6), 2^18, 2^20, 2^21p (d50 queries)
  openalex 4M, minilm 4M: the network alone (UC / F5's N2) and T3's 262K base cell (d50 queries)

Wider score: for k in 15, 100, 400, 2000, the share of a query's k nearest map rows whose cosine to the query is at or above
its top-0.1% and top-1% thresholds (full size: the truth context's thresholds; 4M: an exact GPU pass).
Separation (full size): share of a query's 15 and 400 nearest map rows in its own Q10 Leiden container (about 150 and 2,048),
beside the share of its true 15 (Q10's stream) and true 400 (a GPU pass) there.
Leaves (minilm 2^21 N6, monet 2^20): uniform grid (Q7's rule, mean leaf <= 74), octree splitting any cell over 150 rows,
Q9's centroid leaves (a row's nearest layer centroid; over 150 split by spherical k-means; under 20 merged into the nearest
remaining leaf by centroid vector). Sizes, depth, share of a query's true 15 in its leaf / its leaf or a touching leaf, and
how many leaves one level-2 container (I4's 20) touches.

  truth <space>          GPU: minilm/monet full: true top 400 ids; openalex4m/minilm4m: exact 0.1% and 1% thresholds
  wide <space> <map>     CPU
  sep <space> <map>      CPU
  leaves <space> <rule>  CPU
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
OUT = ROOT / 'i' / 'i3w'; OUT.mkdir(parents=True, exist_ok=True)
G = ROOT / 'g'; H2D = ROOT / 'h' / 'h2'; KS = (15, 100, 400, 2000)
MAPS = {'minilm': ('net-n2', 'net-n6', 'k18-n2', 'k21-n2', 'k18-n6', 'k21-n6'), 'monet': ('network', 'k18', 'k20', 'k21p'),
        'openalex4m': ('network', 'k262k'), 'minilm4m': ('network', 'k262k')}


def od(s):
    p = OUT / s; p.mkdir(exist_ok=True); return p


def _lease(tag):
    from experiments.ruler_20261109.t2 import lease
    return lease(f'i3w-{tag}')


# ---------------------------------------------------------------- spaces
class Space:
    """n, queries Qv, vec(idx) -> unit float32 by population index, coords(map) -> (query pos, ref pos by population index), thresholds, outside."""
    def __init__(self, s):
        self.s = s
        if s == 'minilm':
            from experiments.ruler_20261109 import t1, f5 as F5
            self.P = t1.pop().astype(np.int64); self.n = len(self.P); self.Qv = F5.Q(); ctx = np.load(G / 't1' / 'context' / f'context-{self.n}.npz')
            self.thr = ctx['thr'][:, :2].astype(np.float32); self.outside = ~np.load(G / 't1' / 'dev-inside-d2.npy')
            T = t1.tiers(); self.t15 = np.searchsorted(self.P, T[ctx['top_idx'][:, :15]]); self._rows = None
        elif s == 'monet':
            from experiments.ruler_20261109 import h2 as H2
            self.n = H2.NTOT; self.Qv = H2.queries_v(); ctx = np.load(H2D / 'context' / f'context-{self.n}.npz'); self.thr = ctx['thr'][:, :2].astype(np.float32)
            self.outside = np.ones(len(self.Qv), bool); self.t15 = ctx['top_idx'][:, :15]; self._pop = None
        else:
            from experiments.ruler_20261109 import t3
            ds = s[:-2]; self.sp = t3.space(ds); self.n = 4000000; self.Qv = self.sp['Q']; self.outside = np.ones(len(self.Qv), bool)
            p = od(s) / 'thr.npy'; self.thr = np.load(p) if p.exists() else None

    def vec(self, idx):
        idx = np.asarray(idx).ravel()
        if self.s == 'minilm':
            from experiments.ruler_20261109 import d2
            if self._rows is None:
                self._rows = d2.Rows()
            d = self.P[idx]; o = np.argsort(d); ds = d[o]; out = np.empty((len(d), 384), np.float32); part = np.searchsorted(self._rows.starts, ds, 'right') - 1
            for p in np.unique(part):
                s0, m = self._rows.parts[p]; sel = np.flatnonzero(part == p); out[o[sel]] = m[ds[sel] - s0]
            return out / np.linalg.norm(out, axis=1, keepdims=True)
        if self.s == 'monet':
            from experiments.ruler_20261109 import h2 as H2
            if self._pop is None:
                self._pop = H2.Pop()
            return self._pop[idx]
        x = np.asarray(self.sp['R'](idx), np.float32); return x / np.linalg.norm(x, axis=1, keepdims=True)

    def coords(self, m):
        """(query positions, ref positions in population order, float64)."""
        if self.s == 'minilm':
            b = G / ('t1' if m.endswith('n2') else 't1-n6')
            if m.startswith('net'):
                from experiments.ruler_20261109 import t1
                qn = np.load(t1.QNET if m == 'net-n6' else Path('/data2/latent-basemap-research/ruler-20261109/f/f5/fit-minilm-A2000000-w2048-d3-s42/query.npy'))
                return np.asarray(qn, np.float64), np.asarray(np.load(b / 'network.f32.npy', mmap_mode='r')[self.P], np.float64)
            k = m.split('-')[0][1:]
            return np.asarray(np.load(b / f'query-d50-k{k}.npy'), np.float64), np.asarray(np.load(b / f'layer-k{k}.f32.npy', mmap_mode='r')[self.P], np.float64)
        if self.s == 'monet':
            if m == 'network':
                return np.asarray(np.load(H2D / 'query-network.npy'), np.float64), np.asarray(np.load(H2D / 'network.f32.npy', mmap_mode='r'), np.float64)
            return np.asarray(np.load(H2D / f'query-d50-{m}.npy'), np.float64), np.asarray(np.load(H2D / f'layer-{m}.f32.npy', mmap_mode='r'), np.float64)
        if m == 'network':
            q, r = self.sp['net']; return np.asarray(q[:4096], np.float64), np.asarray(r[:4000000], np.float64)
        d = G / 't3' / self.s[:-2] / 'base'
        return np.asarray(np.load(d / 'query.npy'), np.float64), np.asarray(np.load(d / 'reference.npy', mmap_mode='r')[:4000000], np.float64)


# ---------------------------------------------------------------- truth (GPU)
def truth(s):
    import torch
    sp = Space(s); nq = len(sp.Qv); full = s in ('minilm', 'monet'); p = od(s) / ('true400.npy' if full else 'thr.npy')
    if p.exists():
        print('done'); return
    g = _lease(f'truth-{s}'); t = time.monotonic(); CH = 1 << 20
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(np.asarray(sp.Qv, np.float32)).cuda()
        K = 400 if full else 40000
        tv = torch.full((nq, K), -9.0, device='cuda'); ti = torch.zeros((nq, K), dtype=torch.int64, device='cuda') if full else None
        for a in range(0, sp.n, CH):
            b = min(a + CH, sp.n)
            if s == 'minilm':
                from experiments.ruler_20261109 import q10
                if a == 0:
                    _, get, _, _ = q10.population('minilm')
                x = get(a, b)
            elif s == 'monet':
                if a == 0:
                    from experiments.ruler_20261109 import h2 as H2
                    pop = H2.Pop()
                x = pop.read(a, b).astype(np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True)
            else:
                x = sp.vec(np.arange(a, b))
            x = torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()
            for q0 in range(0, nq, 64):  # 64 x (1M + 40K) x 4 B = 0.27 GB
                q1 = q0 + 64; sc = Qt[q0:q1] @ x.T; v, i = torch.topk(torch.cat([tv[q0:q1], sc], 1), K, dim=1)
                if full:
                    old = torch.gather(ti[q0:q1], 1, i.clamp(max=K - 1)); ti[q0:q1] = torch.where(i < K, old, a + (i - K))
                tv[q0:q1] = v; del sc
            if (a // CH) % 10 == 0:
                print('i3w truth', s, b, sp.n, round(time.monotonic() - t), 's', flush=True)
        if full:
            np.save(p, ti.cpu().numpy())
        else:
            n01, n1 = int(sp.n * .001), int(sp.n * .01); tvc = tv.cpu().numpy(); np.save(p, np.stack([tvc[:, n01 - 1], tvc[:, n1 - 1]], 1).astype(np.float32))
    finally:
        g.release()
    print('i3w truth', s, round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- wider score
def _knn(s, m, k):
    """The k nearest map rows of every query (population index), cached."""
    from scipy.spatial import cKDTree
    p = od(s) / f'knn{k}-{m}.npy'
    if p.exists():
        return np.load(p)
    sp = Space(s); q, r = sp.coords(m); t = time.monotonic(); tree = cKDTree(r, leafsize=32, balanced_tree=False); del r
    _, I = tree.query(q, k=k, workers=16); I = I.astype(np.int64); np.save(p, I); print('knn', s, m, k, round(time.monotonic() - t), 's', flush=True); return I


def wide(s, m):
    p = od(s) / f'wide-{m}.npz'
    if p.exists():
        print('done'); return
    sp = Space(s); I = _knn(s, m, max(KS)); thr = sp.thr; nq = len(sp.Qv); t = time.monotonic()
    hit01 = np.zeros((nq, max(KS)), bool); hit1 = np.zeros((nq, max(KS)), bool)
    for q0 in range(0, nq, 64):
        idx = I[q0:q0 + 64]; V = sp.vec(idx.ravel()).reshape(len(idx), idx.shape[1], -1); sim = np.einsum('qkd,qd->qk', V, np.asarray(sp.Qv[q0:q0 + 64], np.float32))
        hit01[q0:q0 + 64] = sim >= thr[q0:q0 + 64, 0, None]; hit1[q0:q0 + 64] = sim >= thr[q0:q0 + 64, 1, None]
    out = {}
    for k in KS:
        out[f'top01_k{k}'] = hit01[:, :k].mean(1); out[f'top1_k{k}'] = hit1[:, :k].mean(1)
    np.savez(p, outside=sp.outside, **out); o = sp.outside
    print('wide', s, m, {k: round(100 * float(out[f'top01_k{k}'][o].mean()), 1) for k in KS}, {k: round(100 * float(out[f'top1_k{k}'][o].mean()), 1) for k in KS}, round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- separation (full size)
def q10dir(s):
    return G / 'q10' / 'minilm' if s == 'minilm' else H2D / 'q10' / 'monet'


def sep(s, m):
    p = od(s) / f'sep-{m}.json'
    if p.exists():
        print('done'); return
    sp = Space(s); d = q10dir(s); lab = np.load(d / 'labels.npy', mmap_mode='r'); z = np.load(d / 'stream.npz'); qc = z['query_centroids'][:, 0]; o = sp.outside
    I = _knn(s, m, max(KS))[:, :400]; T400 = np.load(od(s) / 'true400.npy'); rec = {}
    Il = np.asarray(lab[I.ravel()]).reshape(I.shape); Tl = np.asarray(lab[T400.ravel()]).reshape(T400.shape)
    for C in (150, 2048):
        part = np.load(d / f'leiden-k{C}-s0.npy'); cq = part[qc][:, None]
        rec[str(C)] = dict(map15=100 * float((part[Il[:, :15]] == cq)[o].mean()), map400=100 * float((part[Il] == cq)[o].mean()),
                           true15=100 * float((part[Tl[:, :15]] == cq)[o].mean()), true400=100 * float((part[Tl] == cq)[o].mean()))
    p.write_text(json.dumps(rec, indent=1)); print('sep', s, m, rec, flush=True)


# ---------------------------------------------------------------- leaves (full size, network-position layers)
LEAFMAP = {'minilm': 'k21-n6', 'monet': 'k20'}


def _box(r):
    lo, hi = r.min(0), r.max(0); span = np.maximum(hi - lo, 1e-9).max(); return lo, span  # cube box (octree)


def leaf_grid(r, q):
    from experiments.ruler_20261109.t1 import grid_occupancy
    lo, hi = r.min(0), r.max(0); span = np.maximum(hi - lo, 1e-9); Gs = grid_occupancy(r[::7])['grid']  # the Q7 grid size, found on a 1/7 sample
    # refine the grid size on the full set (mean occupied leaf <= 74), starting from the sample's answer
    def cells(X, G):
        return np.clip(((X - lo) / span * G).astype(np.int64), 0, G - 1)
    G_ = Gs
    while True:
        c = cells(r, G_); key = (c[:, 0] * G_ + c[:, 1]) * G_ + c[:, 2]; u, inv = np.unique(key, return_inverse=True)
        if len(r) / len(u) <= 74 or G_ >= 4096:
            break
        G_ = int(G_ * 1.1) + 1
    cq = cells(q, G_); kq = (cq[:, 0] * G_ + cq[:, 1]) * G_ + cq[:, 2]; lq = np.searchsorted(u, kq); lq[(lq >= len(u)) | (u[np.minimum(lq, len(u) - 1)] != kq)] = -1
    boxes = np.stack([c[np.unique(inv, return_index=True)[1]]] * 2, 1).astype(np.float64)  # [leaf, lo/hi, xyz] in cell units
    boxes[:, 1] += 1; qbox = np.stack([cq, cq + 1], 1).astype(np.float64)
    return inv, lq, boxes, qbox, dict(grid=int(G_), depth=None)


def leaf_octree(r, q, cap=150, maxd=21):
    lo, span = _box(r); B = 1 << maxd
    def morton(X):
        c = np.clip(((X - lo) / span * B).astype(np.int64), 0, B - 1); code = np.zeros(len(X), np.uint64)
        for bit in range(maxd):
            for a in range(3):
                code |= ((c[:, a] >> bit) & 1).astype(np.uint64) << np.uint64(3 * bit + (2 - a))
        return code
    code = morton(r); o = np.argsort(code, kind='stable'); sc = code[o]
    leaves = []; cur = [(0, 0)]  # (prefix, depth)
    while cur:
        pre = np.array([c[0] for c in cur], np.uint64); dep = np.array([c[1] for c in cur], np.int64); sh = (3 * (maxd - dep)).astype(np.uint64)
        lo_k = pre << sh; hi_k = np.where(dep == 0, np.uint64(np.iinfo(np.uint64).max), ((pre + np.uint64(1)) << sh) - np.uint64(1))
        a = np.searchsorted(sc, lo_k, 'left'); b = np.searchsorted(sc, hi_k, 'right'); cnt = b - a; nxt = []
        for i in range(len(cur)):
            if cnt[i] == 0:
                continue
            if cnt[i] > cap and dep[i] < maxd:
                nxt.extend((int(pre[i]) * 8 + j, int(dep[i]) + 1) for j in range(8))
            else:
                leaves.append((int(pre[i]), int(dep[i]), int(a[i]), int(b[i])))
        cur = nxt
    lab = np.empty(len(r), np.int64); boxes = np.empty((len(leaves), 2, 3)); depth = np.empty(len(leaves), np.int64); rng_lo = np.empty(len(leaves), np.uint64); rng_hi = np.empty(len(leaves), np.uint64)
    for j, (pre, dp, a, b) in enumerate(leaves):
        lab[o[a:b]] = j; depth[j] = dp; sz = B >> dp; x = [0, 0, 0]; pp = pre; sh = 3 * (maxd - dp)
        rng_lo[j] = np.uint64(pre) << np.uint64(sh); rng_hi[j] = ((np.uint64(pre) + np.uint64(1)) << np.uint64(sh)) - np.uint64(1) if dp > 0 else np.uint64(np.iinfo(np.uint64).max)
        for lvl in range(dp):
            bits = pp & 7; pp >>= 3
            for ax in range(3):
                x[ax] |= ((bits >> (2 - ax)) & 1) << (maxd - dp + lvl)
        boxes[j, 0] = np.array(x); boxes[j, 1] = boxes[j, 0] + sz
    qcode = morton(q); srt = np.argsort(rng_lo); i = np.searchsorted(rng_lo[srt], qcode, 'right') - 1
    lq = np.where((i >= 0) & (qcode <= rng_hi[srt[np.maximum(i, 0)]]), srt[np.maximum(i, 0)], -1)
    dl = depth[lab]
    return lab, lq, boxes, None, dict(depth_max=int(depth.max()), depth_median_rows=float(np.median(dl)), depth_median_leaves=float(np.median(depth)))


def leaves(s, rule):
    p = od(s) / f'leaves-{rule}.json'
    if p.exists():
        print('done'); return
    sp = Space(s); m = LEAFMAP[s]; q, r = sp.coords(m); t = time.monotonic()
    if rule == 'grid':
        lab, lq, boxes, qbox, info = leaf_grid(r, q)
    elif rule == 'octree':
        lab, lq, boxes, qbox, info = leaf_octree(r, q)
    else:
        lab, lq, info = leaf_centroid(s, sp, r, q); boxes = qbox = None
    sz = np.bincount(lab); o = sp.outside; t15 = sp.t15
    same = (lab[t15] == lq[:, None])
    if boxes is not None:
        tb = boxes[lab[t15]]  # [q, 15, 2, 3]
        qb = boxes[np.maximum(lq, 0)][:, None] if True else None
        touch = np.all((tb[:, :, 0] <= qb[:, :, 1]) & (qb[:, :, 0] <= tb[:, :, 1]), axis=-1) & (lq[:, None] >= 0)
    else:
        touch = info.pop('touch')(lq, lab[t15])
    rec = dict(map=m, leaves=int(len(sz)), median=float(np.median(sz)), mean=float(sz.mean()), largest=int(sz.max()), rows_in_leaves_over_300=100 * float((sz[lab] > 300).mean()),
               true15_same_leaf=100 * float(same[o].mean()), true15_same_or_touching=100 * float((same | touch)[o].mean()), query_without_leaf=int((lq < 0).sum()), **info, seconds=time.monotonic() - t)
    # leaves one level-2 container (I4's 20) touches
    i4 = ROOT / 'i' / 'i4' / s / 'members.npz'
    if i4.exists():
        z = np.load(i4); cnt = [int(len(np.unique(lab[z[f'rows-{int(c)}']]))) for c in z['pick']]; rec['leaves_per_level2_container'] = dict(median=float(np.median(cnt)), max=int(max(cnt)), min=int(min(cnt)))
    np.save(od(s) / f'leaves-{rule}.npy', lab.astype(np.int32)); p.write_text(json.dumps(rec, indent=1)); print('leaves', s, rule, rec, flush=True)


def leaf_centroid(s, sp, r, q, HI=150, LO=20):
    """Q9's rule at full size: a row's leaf is its nearest layer centroid; leaves over HI split by spherical k-means on the
    members' vectors; leaves under LO merged into the nearest remaining leaf by centroid vector."""
    from experiments.ruler_20261109 import q9 as Q9
    from scipy.spatial import cKDTree
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        ids = np.load(G / 't1' / 'top15-k21.i32.npy', mmap_mode='r'); top1 = np.asarray(ids[sp.P, 0]) if False else np.concatenate([np.asarray(ids[sp.P[a:a + (1 << 22)], 0]) for a in range(0, sp.n, 1 << 22)])
        V = t1.unit_centroids(21); qtop = np.load(G / 't1-n6' / 'q-top15-exact-k21.npy')[:, 0]
    else:
        from experiments.ruler_20261109 import h2 as H2
        ids = np.load(H2D / 'top15-k20.i32.npy', mmap_mode='r'); top1 = np.concatenate([np.asarray(ids[a:a + (1 << 22), 0]) for a in range(0, sp.n, 1 << 22)])
        V = H2.unit_c('20'); qtop = np.load(H2D / 'q-top15-exact-k20.npy')[:, 0]
    knn = np.load(ROOT / 'h' / 'h1' / 'full' / 'minilm-k21' / 'knn.npz')['I'] if s == 'minilm' else np.load(ROOT / 'i' / 'i3' / 'monet-k20' / 'knn.npz')['I']
    lab = top1.astype(np.int64).copy(); K = len(V); sz = np.bincount(lab, minlength=K); nxt = K; split = 0; parent = list(range(K))
    big = np.flatnonzero(sz > HI); order = np.argsort(lab, kind='stable'); cut = np.r_[0, np.cumsum(sz)]
    for c in big:
        mm = order[cut[c]:cut[c + 1]]; X = sp.vec(mm); sub = Q9.spherical_split(X, int(np.ceil(len(mm) / HI)))
        for j in range(1, int(sub.max()) + 1):
            lab[mm[sub == j]] = nxt; parent.append(int(c)); nxt += 1
        split += 1
    parent = np.array(parent); sz = np.bincount(lab, minlength=nxt); small = (sz > 0) & (sz < LO); remap = np.arange(nxt); merged = 0
    # a small leaf joins the first leaf of its centroid's 16 nearest centroids (exact 16-NN among centroids) that is not small;
    # a small leaf with no such neighbor stays (Q9 merged by leaf mean vector over all leaves; at 2^20-2^21 leaves that search is too large)
    for l in np.flatnonzero(small):
        for nbc in knn[parent[l]][1:]:
            if sz[nbc] >= LO:
                remap[l] = nbc; merged += 1; break
    lr = remap[lab]; uu, lab = np.unique(lr, return_inverse=True)
    qr = remap[qtop]; j = np.searchsorted(uu, qr); lq = np.where((j < len(uu)) & (uu[np.minimum(j, len(uu) - 1)] == qr), j, -1)
    # touching: Q9's adjacency (the leaf and its 26 nearest leaves by mean position of members)
    nl = int(lab.max()) + 1; cnt = np.bincount(lab, minlength=nl); M = np.zeros((nl, 3)); np.add.at(M, lab, r); M /= np.maximum(cnt, 1)[:, None]
    _, nb = cKDTree(M).query(M, k=27)

    def touch(lq_, tl):
        return np.array([[x in set(nb[a]) for x in row] if a >= 0 else [False] * len(row) for a, row in zip(lq_, tl)])
    return lab, lq, dict(split_centroids=int(split), merged_leaves=int(merged), small_leaves=int(small.sum()), touch=touch, adjacency='the leaf and its 26 nearest leaves by mean member position (Q9)')


# ---------------------------------------------------------------- report
def pairs(a, b, o):
    d = (a - b)[o] * 100; m = float(d.mean()); s = float(d.std(ddof=1) / np.sqrt(len(d))); return [m, m - 1.96 * s, m + 1.96 * s]


def report():
    rec = {}
    for s, maps in MAPS.items():
        r = rec[s] = dict(wide={}, sep={}, leaves={}, pairs={})
        Z = {m: np.load(od(s) / f'wide-{m}.npz') for m in maps if (od(s) / f'wide-{m}.npz').exists()}
        for m, z in Z.items():
            o = z['outside']; r['wide'][m] = {f'{t}_k{k}': 100 * float(z[f'{t}_k{k}'][o].mean()) for t in ('top01', 'top1') for k in KS}
        base = {'minilm': 'net-n6', 'monet': 'network', 'openalex4m': 'network', 'minilm4m': 'network'}[s]
        for m, z in Z.items():
            if m != base and base in Z:
                o = z['outside']; r['pairs'][f'{m}-{base}'] = {f'top01_k{k}': pairs(z[f'top01_k{k}'], Z[base][f'top01_k{k}'], o) for k in KS}
        for a, b in (('k21-n6', 'k21-n2'), ('net-n6', 'net-n2'), ('k21-n6', 'k18-n6'), ('k20', 'k18'), ('k21p', 'k20')):
            if a in Z and b in Z:
                o = Z[a]['outside']; r['pairs'][f'{a}-{b}'] = {f'top01_k{k}': pairs(Z[a][f'top01_k{k}'], Z[b][f'top01_k{k}'], o) for k in KS}
        for m in maps:
            f = od(s) / f'sep-{m}.json'
            if f.exists():
                r['sep'][m] = json.loads(f.read_text())
        for rule in ('grid', 'octree', 'centroid'):
            f = od(s) / f'leaves-{rule}.json'
            if f.exists():
                r['leaves'][rule] = json.loads(f.read_text())
    (OUT / 'report.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({s: v['wide'] for s, v in rec.items()}, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
