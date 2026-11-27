"""P1 maps from an index alone (positions of the partition centroids, then rows placed against them).

  umap <space> <idx> <seed>           cuML env, GPU: cuML UMAP 3D of the partition centroids (15 neighbors, min_dist 0.1,
                                      cosine, spectral, random_state = seed; brute-force kNN), idx/<s>/<idx>/top-umap-s<seed>.npy
  net <space> <idx>                   October env, GPU: L1's net-c100 (T2's recipe, width 2048, 3D, seed 42, 100,000
                                      updates) on the unit partition centroids and their own exact 15-NN graph -> top-net.npy
  place <space> <idx> <top> <arm>     October env, CPU: arm I0 (row at its partition's position), I1 (micro_source10 among
                                      its 15 nearest partition centroids, from the stored vector), I1c (the same from the
                                      row's PQ decode, no vector read). Map dir: OUT/maps/<s>/<idx>.<top>.<arm>
  ref <space>                         the reference maps, read in place (wiki: L2's recipe layer; MONET: M1's chained map)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from common import OUT, WIKI, MONET, Cost, log, sd, space, unit, gpu_ledger, lease  # noqa: E402


def idir(s, idx):
    return OUT / 'idx' / s / idx


def umap(s, idx, seed=0):
    from cuml.manifold import UMAP
    seed = int(seed); p = idir(s, idx) / f'top-umap-s{seed}.npy'
    if p.exists():
        print('done'); return
    C = unit(np.load(idir(s, idx) / 'centroids.f32.npy')); c = Cost(f'umap-{s}-{idx}-s{seed}')
    from experiments.ruler_20261109.j_umap import lease as Lz
    g = Lz(f'lance-umap-{s}-{idx}'); t = time.monotonic()
    try:
        Y = UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', random_state=seed, init='spectral').fit_transform(C)
    finally:
        g.release()
    sec = time.monotonic() - t; Y = np.asarray(Y, np.float64); assert Y.shape == (len(C), 3) and np.isfinite(Y).all(); np.save(p, Y)
    gpu_ledger(f'umap-{s}-{idx}-s{seed}', sec, f'{len(C)} centroids'); (idir(s, idx) / f'top-umap-s{seed}.json').write_text(json.dumps(dict(impl='cuML UMAP', n=len(C), seed=seed, **c.done(gpu_s=sec)), indent=1))


def net(s, idx, updates=100000):
    """L1.netc on this index's centroids (unit vectors)."""
    from experiments.ruler_20261109 import t2
    updates = int(updates); p = idir(s, idx) / 'top-net.npy'
    if p.exists():
        print('done'); return
    d = idir(s, idx) / 'netc'; (d / s).mkdir(parents=True, exist_ok=True); tp = d / s / 'train.f32.npy'; C = unit(np.load(idir(s, idx) / 'centroids.f32.npy'))
    if not tp.exists():
        np.save(tp, C)
    t2.T2 = d; t2.WIDTH = 2048; t2.tpath = lambda ds: tp; t2.DIM[s] = C.shape[1]; n = len(C); c = Cost(f'net-{s}-{idx}'); t0 = time.monotonic()
    t2.graph(s, n); t2.fit(s, n, updates=updates); sec = time.monotonic() - t0
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    fit = d / s / 'fits' / t2.fname(s, n, updates); torch.set_num_threads(8); m = global_checkpoint(fit / f'model-u{updates}.pt', 'cpu')[0]
    Y = forward_global(m, C).astype(np.float64); assert np.isfinite(Y).all(); np.save(p, Y)
    gpu_ledger(f'net-{s}-{idx}', sec, f'net-c100 on {n} centroids (graph + fit; wall incl. CPU graph)')
    (idir(s, idx) / 'top-net.json').write_text(json.dumps(dict(recipe="L1 net-c100: T2's fit, width 2048, 3D, seed 42, 100,000 updates, own exact 15-NN", n=n,
                                                              model=str(fit / f'model-u{updates}.pt'), fit=json.loads((fit / 'fit.json').read_text()).get('fit_seconds'), **c.done(gpu_s=sec)), indent=1))


def decoded(d):
    """Row -> PQ decode (centroid of its partition + codebook), our row order."""
    C = np.load(d / 'centroids.f32.npy'); A = np.load(d / 'assign.i32.npy'); pq = np.load(d / 'pq.u8.npy', mmap_mode='r'); cb = np.load(d / 'codebook.f32.npy'); M = cb.shape[0]; ar = np.arange(M)[None, :]
    return lambda r: (C[A[r]] + cb[ar, np.asarray(pq[r]).astype(np.int64)].reshape(len(r), -1)).astype(np.float32)


def place(s, idx, top, arm):
    from experiments.ruler_20261109 import t3
    m = f'{idx}.{top}.{arm}'; out = sd('maps', s, m); d = idir(s, idx)
    if (out / 'place.json').exists():
        print('done'); return
    sp = space(s); W = np.load(d / f'top-{top}.npy').astype(np.float64); C = np.load(d / 'centroids.f32.npy'); c = Cost(f'place-{s}-{m}'); passes = 0
    if arm == 'I0':
        (out / 'i0.json').write_text(json.dumps(dict(top=str(d / f'top-{top}.npy'), assign=str(d / 'assign.i32.npy'))))
        if s in ('wiki', 'laion'):
            np.save(out / 'query.f32.npy', W[np.load(d / 'near15-query.u16.npy')[:, 0].astype(np.int64)].astype(np.float32))
    else:
        mode = 'vec' if arm == 'I1' else 'code'; I = np.load(d / f'near15-{mode}.u16.npy', mmap_mode='r')
        vec = (lambda r: unit(sp.take(np.arange(int(r[0]), int(r[-1]) + 1)))) if arm == 'I1' else decoded(d)
        Ii = _I32(I); R = t3.place_all(Ii, vec, W, C, {}); assert R.shape == (sp.n, 3) and np.isfinite(R).all(); np.save(out / 'layer.f32.npy', R.astype(np.float32)); passes = 1 if arm == 'I1' else 0
        if s in ('wiki', 'laion'):
            Q = sp.queries(); q = t3.place_all(np.load(d / 'near15-query.u16.npy').astype(np.int32), lambda r: Q[r], W, C, {}); np.save(out / 'query.f32.npy', q.astype(np.float32))
    (out / 'place.json').write_text(json.dumps(dict(space=s, map=m, arm=arm, top=top, idx=idx, query_rule='wiki queries placed by the same rule from their vectors (exact nearest centroids); MONET queries are rows',
                                                    **c.done(passes=passes)), indent=1)); log('place', s, m)


class _I32:
    """uint16 neighbor ids viewed as int32 slices (place_all slices I[a:b])."""
    def __init__(self, I):
        self.I = I

    def __len__(self):
        return len(self.I)

    def __getitem__(self, k):
        return np.asarray(self.I[k]).astype(np.int32)


def ref(s):
    """The reference maps already on record, linked in place (nothing copied)."""
    out = sd('maps', s, 'ref')
    if s in ('wiki', 'laion'):
        (out / 'layer.path').write_text(str(WIKI / 'layer-top-15.f32.npy')); np.save(out / 'query.f32.npy', np.load(WIKI / 'query-top-15.npy').astype(np.float32))
        note = "L2's frozen recipe (e-means 2^15 / 2^18 / 2^20, cuML UMAP top, chain, exact 15 at 2^20, pq32-d50 query lookup), read in place"
    else:
        (out / 'layer.path').write_text(str(MONET / 'map' / 'coords3d.f32.npy')); note = "M1's chained map (C4: umap-learn top from head-map means, 2^18 against 2^15, rows against exact 15 at 2^18, cubified), read in place"
    (out / 'ref.json').write_text(json.dumps(dict(space=s, note=note), indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
