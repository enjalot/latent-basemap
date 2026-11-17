"""Part J: centroids placed against centroids (J1), EVoC with e-means (J2), and the GPU lane (J3, G1 to G5).
Outputs under ruler-20261109/j/. Shared pieces live here; J1 is j1.py, J2 is j2.py.

Spaces
  minilm     84.7M (T1's population, N6 build g/t1-n6); levels 12, 15 (fitted here), 18, 21 (D2's)
  monet      69.7M (H2); levels 12, 15 (fitted here), 18, 20 (H2's)
  openalex4m, monet4m, minilm4m   T3's three 4M cells; levels 12, 15 (fitted here on the 4M references), 18 (T3's 262K)

G1
  fit <space> <b>       env/emeans, GPU: spherical e-means of 2^b on the space's population, streamed, 3 epochs (H2's rule)
  graphs <space>        pinned env, GPU: exact 16-NN (self first) among each level's centroids; each level's 30 nearest
                        centroids of every coarser level
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
J = ROOT / 'j'; J.mkdir(exist_ok=True)
SEED = 20261116; BLOCK = 65536
SPACES = ('minilm', 'monet', 'openalex4m', 'monet4m', 'minilm4m')
LEVELS = {'minilm': (12, 15, 18, 21), 'monet': (12, 15, 18, 20), 'openalex4m': (12, 15, 18), 'monet4m': (12, 15, 18), 'minilm4m': (12, 15, 18)}


def sd(s):
    p = J / s; p.mkdir(exist_ok=True); return p


def lease(tag):
    from experiments.ruler_20261109.t2 import lease as L
    return L(f'j-{tag}')


def unit(x):
    x = np.asarray(x, np.float32); return x / np.linalg.norm(x, axis=1, keepdims=True)


# ---------------------------------------------------------------- populations (unit float32 by population index)
class Pop:
    def __init__(self, s):
        self.s = s
        if s == 'minilm':
            from experiments.ruler_20261109 import t1, d2
            self.P = t1.pop().astype(np.int64); self.n = len(self.P); self.dim = 384; self.rows = d2.Rows()
        elif s == 'monet':
            from experiments.ruler_20261109 import h2 as H2
            self.h = H2.Pop(); self.n = H2.NTOT; self.dim = 768
        elif s == 'openalex':  # Q19's 18,273,675 rows (Q3's less the four below MIN_ROW)
            from experiments.ruler_20261109 import q19
            self.R = q19.rows(); self.n = len(self.R); self.dim = 768; self.q19 = q19
        else:
            if s == 'monet4m':  # T3's MONET reader (E3.refs) without importing e3, which needs scipy (absent from env/emeans)
                R = np.load('/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy', mmap_mode='r'); self.sp = dict(R=lambda i: np.asarray(R[np.asarray(i)], np.float32))
            else:
                from experiments.ruler_20261109 import t3
                self.sp = t3.space(s[:-2])
            self.n = 4000000; self.dim = self.sp['R'](np.arange(1)).shape[1]

    def read(self, a, b):
        b = min(b, self.n)
        if self.s == 'minilm':
            d = self.P[a:b]; x = self.rows.read(int(d[0]), int(d[-1]) + 1)[d - d[0]]
        elif self.s == 'monet':
            x = self.h.read(a, b)
        elif self.s == 'openalex':
            return self.q19.get(self.R, a, b)
        else:
            x = self.sp['R'](np.arange(a, b))
        return unit(x)

    def __getitem__(self, idx):
        idx = np.asarray(idx).ravel()
        if self.s == 'minilm':
            d = self.P[idx]; o = np.argsort(d); ds = d[o]; out = np.empty((len(d), 384), np.float32); part = np.searchsorted(self.rows.starts, ds, 'right') - 1
            for p in np.unique(part):
                s0, m = self.rows.parts[p]; sel = np.flatnonzero(part == p); out[o[sel]] = m[ds[sel] - s0]
            return unit(out)
        if self.s == 'monet':
            return self.h[idx]
        if self.s == 'openalex':
            return self.q19.vecs(self.R, idx)
        return unit(self.sp['R'](idx))


def level_path(s, b):
    if b in (12, 13, 15):
        return sd(s) / f'level{b}' / 'centroids.npy'
    if s == 'minilm':
        from experiments.ruler_20261109 import t1
        return t1.CENT[b]
    if s == 'monet':
        return ROOT / 'h' / 'h2' / f'centroids-{b}' / 'centroids.npy'
    return None


def centroids(s, b):
    """Unit float32 centroids of level b (4M level 18 = T3's live 262K; MiniLM level 99 = H3's nested children)."""
    if b == 99:
        return unit(np.load(ROOT / 'h' / 'h3' / 'nested' / 'children.npy'))
    if s.endswith('4m') and b == 18:
        from experiments.ruler_20261109 import t3
        return unit(t3.space(s[:-2])['V'])
    return unit(np.load(level_path(s, b)))


# ---------------------------------------------------------------- G1: level fits (env/emeans)
def fit(s, b, epochs=3):
    import torch
    from faiss.contrib.e_means import Emeans
    import queue, threading
    b = int(b); k = 1 << b; out = level_path(s, b).parent; out.mkdir(parents=True, exist_ok=True)
    if (out / 'centroids.npy').exists():
        print('done', s, b); return
    pop = Pop(s); n = pop.n; D = pop.dim; rng = np.random.default_rng(SEED + b); init = np.sort(rng.choice(n, k, replace=False)); start = np.concatenate([pop[init[a:a + (1 << 16)]] for a in range(0, k, 1 << 16)])
    nblk = (n + BLOCK - 1) // BLOCK; rs = np.random.default_rng(SEED + 7)

    def blocks(order, depth=4):
        q = queue.Queue(depth); end = object()
        def work():
            for j in order:
                a = int(j) * BLOCK; x = pop.read(a, a + BLOCK); q.put(x[rs.permutation(len(x))])
            q.put(end)
        threading.Thread(target=work, daemon=True).start()
        while (x := q.get()) is not end:
            yield x
    g = lease(f'fit-{s}-{b}'); t = time.monotonic(); rec = dict(space=s, k=k, rows=n, epochs=int(epochs), seed=SEED + b, spherical=True, streamed=True, order="H2's rule: random 65,536-row block order, shuffled within blocks")
    try:
        torch.cuda.reset_peak_memory_stats(); em = Emeans(D, k, nepochs=int(epochs), seed=SEED + b, spherical=True); em.begin(n, torch.from_numpy(start).cuda()); del start
        B = int(em.recipe['batch_size']); P = 1 << 18; rec.update(batch_size=B, epoch_rows=[int(x) for x in em.recipe['epoch_rows']])
        for e, nrows in enumerate(em.recipe['epoch_rows']):
            te = time.monotonic(); fed = 0; inb = 0; buf = []
            for x in blocks(rng.permutation(nblk)):
                buf.append(x)
                while buf and fed < nrows:
                    cur = np.concatenate(buf) if len(buf) > 1 else buf[0]; buf = []
                    take = min(B - inb, nrows - fed, len(cur), P); piece, rest = cur[:take], cur[take:]
                    r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece)).cuda()); inb += take; fed += take
                    if inb == B or fed == nrows:
                        em.update(r); inb = 0
                    if len(rest):
                        buf = [rest]
                if fed >= nrows:
                    break
                if (fed // BLOCK) % 200 == 0:
                    el = time.monotonic() - te; print('fit', s, b, 'epoch', e, fed, nrows, round(el), 's', flush=True)
            em.end_epoch()
        C = em.finalize(); torch.cuda.synchronize(); rec.update(wall_seconds=time.monotonic() - t, peak_bytes=int(torch.cuda.max_memory_allocated()))
    finally:
        g.release()
    C = unit(C.float().cpu().numpy()); assert np.isfinite(C).all() and len(C) == k; np.save(out / 'centroids.npy', C)
    (out / 'fit.json').write_text(json.dumps(rec, indent=1)); print('fit', rec, flush=True)


# ---------------------------------------------------------------- G1: graphs among centroids (pinned env)
def gdir(s):
    p = sd(s) / 'graphs'; p.mkdir(exist_ok=True); return p


def knn(s, b):
    return np.load(gdir(s) / f'knn16-l{b}.npy')


def parents(s, fine, coarse):
    return np.load(gdir(s) / f'par30-l{fine}-l{coarse}.npy')


def nestpar():
    """GPU: the 30 nearest 2^18 centroids of each of H3's nested children (MiniLM level 99)."""
    from experiments.ruler_20261109 import c_layer as CL
    p = gdir('minilm') / 'par30-l99-l18.npy'
    if p.exists():
        print('done'); return
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; C = centroids('minilm', 99); P = centroids('minilm', 18); g = lease('nestpar')
    try:
        np.save(p, CL.topk(lambda x: C[x], len(C), P, k=30))
    finally:
        g.release()


def graphs(s):
    from experiments.ruler_20261109 import c_layer as CL
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; L = LEVELS[s]; todo = [('knn', b, b) for b in L] + [('par', f, c) for i, f in enumerate(L) for c in L[:i]]
    todo = [x for x in todo if not (gdir(s) / (f'knn16-l{x[1]}.npy' if x[0] == 'knn' else f'par30-l{x[1]}-l{x[2]}.npy')).exists()]
    if not todo:
        print('done'); return
    C = {b: centroids(s, b) for b in L}; g = lease(f'graphs-{s}'); t = time.monotonic(); rec = {}
    try:
        for kind, f, c in todo:
            k = 16 if kind == 'knn' else 30; I = CL.topk(lambda x: C[f][x], len(C[f]), C[c], k=k)
            name = f'knn16-l{f}.npy' if kind == 'knn' else f'par30-l{f}-l{c}.npy'; np.save(gdir(s) / name, I); rec[name] = time.monotonic() - t
            print('graphs', s, name, round(time.monotonic() - t), 's', flush=True)
    finally:
        g.release()
    for b in L:
        I = knn(s, b); rec[f'self-first-l{b}'] = float((I[:, 0] == np.arange(len(I))).mean())
    (gdir(s) / 'graphs.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
