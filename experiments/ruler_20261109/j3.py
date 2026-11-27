"""Part J, J3: the GPU lane's items (G2 to G5); G1 is in j.py.

  g2prep <space>   pinned env: per top level (15, 18 at full size; 15 at 4M) the centroids, their exact 16-NN (self first) with
                   cosine distances, and the network positions (the "init" arm's start)
  (j_umap.py)      cuML env: fresh cuML UMAP in 3D (15 neighbors, min_dist 0.1, seeds 0-2) and umap-learn started from the
                   network positions (cuML 25.02 cannot take initial positions); tops/umap-l<b>-{fresh,init}-s<k>.npy
"""
import json, os, sys, time
import numpy as np

os.environ.setdefault('T1_BUILD', 'n6')
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import j as J, j1 as J1  # noqa: E402

TOPS = {'minilm': (15, 18), 'monet': (15, 18), 'openalex4m': (15,), 'monet4m': (15,), 'minilm4m': (15,)}


def tdir(s):
    p = J.sd(s) / 'tops'; p.mkdir(exist_ok=True); return p


def g2prep(s):
    for b in TOPS[s]:
        p = tdir(s) / f'input-l{b}.npz'
        if p.exists():
            continue
        V = J.centroids(s, b); I = J.knn(s, b).astype(np.int64); d = np.clip(1 - np.einsum('nd,nkd->nk', V, V[I]), 0, None); d[:, 0] = 0
        np.savez(p, knn=I, dist=d.astype(np.float32), net=J1.networld(s, b).astype(np.float32), V=V); print('g2prep', s, b, V.shape, flush=True)


# ---------------------------------------------------------------- G3: a wider network (MiniLM, width 4096)
def _t2(width):
    from experiments.ruler_20261109 import t2
    src = J.ROOT / 'g' / 't2'; t2.WIDTH = int(width); t2.T2 = J.J / 't2'
    t2.gdir = lambda ds, n: src / ds / f'graph-n{int(n)}'; t2.tpath = lambda ds: src / ds / 'train6m.f32.npy'
    return t2


def g3fit():
    """T2's MiniLM recipe on its 6M rows and graph, width 4096 (only hidden_dim changes), 650,874 updates, seed 42."""
    _t2(4096).fit('minilm', 6000000)


def netpos(s, tag):
    """GPU: a network's positions of every row (d2 order for MiniLM, as T1's network.f32.npy) and of the dev queries."""
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    d = J.sd(s) / f'net-{tag}'; d.mkdir(exist_ok=True)
    if (d / 'netpos.json').exists():
        print('done'); return
    pop = J.Pop(s); N = 100000000 if s == 'minilm' else pop.n; lay = np.lib.format.open_memmap(d / 'network.f32.npy', mode='w+', dtype=np.float32, shape=(N, 3))
    if s == 'minilm':
        from experiments.ruler_20261109 import f5 as F5, d2
        Qv = F5.Q(); rows = d2.Rows(); lay[:] = np.nan
    else:
        from experiments.ruler_20261109 import h2 as H2
        Qv = H2.queries_v()
    g = J.lease(f'netpos-{s}-{tag}'); t = time.monotonic()
    try:
        net, _ = global_checkpoint(J1.netmodel(tag), 'cuda')
        f = lambda X: np.concatenate([forward_global(net, np.ascontiguousarray(X[c:c + 131072], np.float32)) for c in range(0, len(X), 131072)])
        for a in range(0, pop.n, 1 << 20):
            b = min(a + (1 << 20), pop.n); p = f(pop.read(a, b))
            if s == 'minilm':
                lay[pop.P[a:b]] = p
            else:
                lay[a:b] = p
        np.save(d / 'query.npy', f(np.asarray(Qv, np.float32)).astype(np.float32))
    finally:
        g.release()
    lay.flush(); (d / 'netpos.json').write_text(json.dumps(dict(model=str(J1.netmodel(tag)), seconds=time.monotonic() - t, rows='population only (other d2 rows NaN)'), indent=1))


# ---------------------------------------------------------------- G5: a network trained on the 2^18 MiniLM centroids
def _t2g5():
    from experiments.ruler_20261109 import t2
    d = J.J / 'g5'; (d / 'minilm').mkdir(parents=True, exist_ok=True); p = d / 'minilm' / 'train6m.f32.npy'
    if not p.exists():
        np.save(p, J.centroids('minilm', 18))
    t2.T2 = d; t2.WIDTH = 2048; t2.tpath = lambda ds: p
    return t2


def g5():
    """T2's recipe (graph: exact 15-NN among the training rows, UMAP fuzzy edges; fit: width 2048, 3D, seed 42, 650,874
    updates) with D2's 262,144 MiniLM centroids as the training rows."""
    t2 = _t2g5(); t2.graph('minilm', 262144); t2.fit('minilm', 262144)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
