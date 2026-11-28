"""Part E1: the e-means centroids without tiles (C3 on D1's emeans-5 centroids), OpenAlex.

Every arm looks up a point's 15 nearest centroids by pq32 over all centroids (GPU, as in D1) and
places it with micro_source10 against those 15 centroids' positions. Arms differ only in where the
centroids sit:

  tiles    D1's emeans-5 swap cell in C1's 256 tiles (the comparison); nearest-centroid routing
  net2     each centroid vector projected through UC_W2048_D2
  net3     each centroid vector projected through UC_W2048_D3
  mean3    each centroid at the mean UC_W2048_D3 position of its training members (exact assignment)
  refit2   one global 2D t-SNE of the centroids, exact top-15 graph, initialized from net2
  refit3   the same in 3D, initialized from net3

Placement is per point and independent, so each cell places the first 8M proj_8m references once
and the 1M/2M/4M tiers are prefixes. Outputs: /data2/latent-basemap-research/ruler-20261109/e/.

  gpu <k>                 lease the GPU: pq32 top-15 for 8M refs and the queries, exact train
                          assignment, exact centroid graph (k = 262144, 65536, 1000000)
  network <arm>           UC_W2048_D2/D3 positions for refs, queries (net-<arm>) and train rows
  cell <arm> <k> [seed]   build positions and place (seed > 0: jittered refit or tiles layout)
  distance                placed query vs network position, in the network's 15-NN radius
"""
import json, os, subprocess, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.ruler_20261109 import c_layer as CL, l1_lookup as L, l2

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
E = ROOT / 'e'
NREF = 8000000
THREADS = int(os.environ.get('RULER_THREADS', '8'))
JITTER = 0.1  # as C1's layout seeds


def edir(name):
    d = E / name; d.mkdir(parents=True, exist_ok=True); return d


def fit_dir(k):
    return ROOT / 'd' / f'd1-emeans-5-k{int(k)}'


def centroids(k):
    """Live e-means centroids (training mass > 0), in the tiles cell's order where one exists."""
    k = int(k); cell = CL.C / f'd1-emeans-5-k{k}' / 'kept.npz'
    if cell.exists():
        z = np.load(cell); return z['vectors'].astype(np.float32), z['mass']
    g = edir(f'e1-k{k}') / 'live.npz'
    if g.exists():
        z = np.load(g); return z['vectors'], z['mass']
    raise FileNotFoundError(g)


def lease(tag):
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-e1-{tag}'); g.acquire(); return g


def gpu(k):
    """All GPU work for one centroid count."""
    from experiments.ruler_20261109 import d1
    k = int(k); d = edir(f'e1-k{k}'); g = lease(f'gpu-k{k}'); rec = {}
    try:
        os.environ['RULER_TOPK_DEVICE'] = 'cuda'
        if not (CL.C / f'd1-emeans-5-k{k}' / 'kept.npz').exists() and not (d / 'live.npz').exists():  # no tiles cell: live centroids of the fit
            C = np.load(fit_dir(k) / 'centroids.npy')
            lab, _ = d1.assign(lambda a, b: d1.unit_rows(d1.TRAIN, a, b), 2000000, C)
            mass = np.bincount(lab, minlength=len(C)); live = np.flatnonzero(mass > 0)
            np.savez(d / 'live.npz', vectors=C[live], mass=mass[live], fit_index=live)
        V, mass = centroids(k)
        if not (d / 'train-label.npy').exists():
            lab, cos = d1.assign(lambda a, b: d1.unit_rows(d1.TRAIN, a, b), 2000000, V)
            assert np.array_equal(np.bincount(lab, minlength=len(V)), mass), 'training mass differs from the cell'
            np.save(d / 'train-label.npy', lab.astype(np.int32))
        pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(V)).astype(np.float32)
        t = time.monotonic()
        if not (d / 'top15-query.npy').exists():
            np.save(d / 'top15-query.npy', CL.topk(lambda s: L.queries()[s], CL.NQ, D))
        if not (d / f'top15-reference-{NREF}.npy').exists():
            np.save(d / f'top15-reference-{NREF}.npy', CL.topk(lambda s: L.unit(s), NREF, D, log=f'topk k{k}'))
        rec['pq32_top15_seconds'] = time.monotonic() - t; t = time.monotonic()
        if not (d / 'graph-exact16.npy').exists():
            G = CL.topk(lambda s: V[s], len(V), V, k=16)
            assert (G[:, 0] == np.arange(len(G))).mean() > .999
            np.save(d / 'graph-exact16.npy', G)
        rec['graph_seconds'] = time.monotonic() - t
        # the tiles cell at 262K was placed at 4M only; its own top-15 (same D, same order) must agree with ours
        old = CL.C / f'd1-emeans-5-k{k}' / 'top15-reference-4000000.npy'
        if old.exists():
            a = np.load(old, mmap_mode='r')[:200000]; b = np.load(d / f'top15-reference-{NREF}.npy', mmap_mode='r')[:200000]
            rec['agreement_with_tiles_cell_top15'] = float((a == b).all(1).mean())
    finally:
        g.release()
    (d / 'gpu.json').write_text(json.dumps(rec, indent=1)); print('gpu', k, rec, flush=True)


def network(arm):
    """Network positions of the 8M references and the queries (for the network-alone rows and the distance check)."""
    d = edir(f'net-{arm}')
    if not (d / 'reference.npy').exists():
        t = time.monotonic(); np.save(d / 'query.npy', CL.project(arm, L.queries()))
        out = np.lib.format.open_memmap(d / 'reference.tmp.npy', mode='w+', dtype=np.float32, shape=(NREF, 3 if arm.endswith('D3') else 2))
        for a in range(0, NREF, 262144):
            out[a:a + 262144] = CL.project(arm, L.unit(np.arange(a, min(a + 262144, NREF))))
        out.flush(); del out; os.replace(d / 'reference.tmp.npy', d / 'reference.npy')
        (d / 'net.json').write_text(json.dumps(dict(arm=arm, references=NREF, seconds=time.monotonic() - t, threads=THREADS)))
    return np.load(d / 'query.npy'), np.load(d / 'reference.npy', mmap_mode='r')


def train_positions(arm='UC_W2048_D3'):
    from experiments.ruler_20261109 import d1
    p = E / f'train2m-{arm}.npy'
    if not p.exists():
        X = np.concatenate([CL.project(arm, d1.unit_rows(d1.TRAIN, a, min(a + 250000, 2000000))) for a in range(0, 2000000, 250000)])
        np.save(p, X.astype(np.float32))
    return np.load(p)


def refit(k, dim, seed):
    k = int(k); d = edir(f'e1-k{k}'); dst = d / f'refit{dim}-s{seed}.npy'
    if not dst.exists():
        V, _ = centroids(k); init = CL.project('UC_W2048_D2' if dim == 2 else 'UC_W2048_D3', V)
        np.savez(d / f'refit{dim}-input.npz', w0=init.astype(np.float64), g0=np.load(d / 'graph-exact16.npy'))
        subprocess.run([l2.TSNE_PY, '-m', 'experiments.ruler_20261109.e1_tsne', str(d / f'refit{dim}-input.npz'), str(dst), str(THREADS), str(seed), str(JITTER if seed else 0.)],
                       check=True, cwd='/tmp', env={'PYTHONPATH': '/home/enjalot/code/latent-basemap', 'OMP_NUM_THREADS': '1', 'PATH': '/usr/bin:/bin'})
    return np.load(dst).astype(np.float64)


def positions(arm, k, seed):
    V, mass = centroids(k)
    if arm == 'net2':
        return CL.project('UC_W2048_D2', V).astype(np.float64), {}
    if arm == 'net3':
        return CL.project('UC_W2048_D3', V).astype(np.float64), {}
    if arm == 'mean3':
        lab = np.load(E / f'e1-k{int(k)}' / 'train-label.npy'); P = train_positions().astype(np.float64)
        W = np.zeros((len(V), 3)); np.add.at(W, lab, P); return W / mass[:, None], {}
    if arm in ('refit2', 'refit3'):
        dim = int(arm[-1]); W = refit(k, dim, seed)
        rec = json.loads((E / f'e1-k{int(k)}' / f'refit{dim}-s{seed}.json').read_text())
        return W, rec
    raise ValueError(arm)


# ------------------------------------------------------------------ placement, in parallel blocks
_G = {}


def _block(args):
    a, b = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        vec = (lambda s: L.queries()[s]) if _G['query'] else (lambda s: L.unit(s))
        return a, place_global(_G['I'][a:b], lambda s: vec(s + a), _G['W'], _G['D'], _G['tree'])


def place_global(I, vec, W, D, tree):
    """c_layer.place_global (micro_source10 against the 15 nearest centroids over all centroids, no tiles), with a shared tree."""
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    out = np.empty((len(I), W.shape[1]))
    for a in range(0, len(I), 4096):
        loc = np.asarray(I[a:a + 4096]); x = vec(np.arange(a, min(a + 4096, len(I))))
        center = W[loc[:, 0]]; radius = .45 * tree.query(center, k=2)[0][:, 1]
        z = D[loc].astype(np.float64) - x[:, None, :].astype(np.float64)
        gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
        out[a:a + len(loc)] = center + radius[:, None] * source_chart(gram, W[loc], np.ones((len(loc), 15), bool), .1)
    return out


def place_all(I, W, D, query):
    from scipy.spatial import cKDTree
    _G.update(I=I, W=W, D=D, tree=cKDTree(np.unique(W, axis=0)), query=query)
    step = 65536; tasks = [(a, min(a + step, len(I))) for a in range(0, len(I), step)]
    out = np.empty((len(I), W.shape[1]))
    with get_context('fork').Pool(THREADS) as pool:
        for a, v in pool.imap_unordered(_block, tasks):
            out[a:a + len(v)] = v
    return out


def cell(arm, k=262144, seed=0, nref=None):
    k, seed = int(k), int(seed)
    nref = int(nref or (NREF if seed == 0 or (arm.startswith('refit') and seed == 42) else 4000000))  # main cells at 8M, extra seeds at 4M
    name = f'e1-{arm}-k{k}' + (f'-s{seed}' if seed else ''); out = edir(name)
    if (out / 'cell.json').exists():
        print('done', name); return
    if arm == 'tiles':
        return tiles(k, seed, nref)
    t0 = time.monotonic(); c0 = time.process_time()
    W, rec = positions(arm, k, seed); np.save(out / 'centroid-world.npy', W)
    V, _ = centroids(k); pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(V)).astype(np.float32)
    d = E / f'e1-k{k}'; Ir = np.load(d / f'top15-reference-{NREF}.npy', mmap_mode='r')[:nref]; Iq = np.load(d / 'top15-query.npy')
    t1 = time.monotonic(); ref = place_all(Ir, W, D, False); q = place_all(Iq, W, D, True); place_s = time.monotonic() - t1
    assert np.isfinite(ref).all() and np.isfinite(q).all()
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q)
    rec = dict(arm=arm, centroids=int(len(W)), dims=int(W.shape[1]), references=nref, seed=seed, layout=rec, place_wall_seconds=place_s,
               place_core_seconds_estimate=place_s * THREADS, wall_seconds=time.monotonic() - t0,
               request_bytes=len(D) * 32 + pq.bytes()['codebook'] + len(D) * W.shape[1] * 8)
    (out / 'cell.json').write_text(json.dumps(rec, indent=1, default=float)); print('cell', name, json.dumps(rec, default=float), flush=True)


def tiles(k, seed, nref):
    """The tiles arm placed at 8M (seed 0: D1's own layout) or 4M (jittered layout seeds), routing by nearest centroid."""
    name = f'e1-tiles-k{k}' + (f'-s{seed}' if seed else ''); out = edir(name); t0 = time.monotonic()
    z = np.load(CL.C / f'd1-emeans-5-k{k}' / 'kept.npz'); sel = {a: z[a] for a in ('vectors', 'owner', 'mass', 'initial')}
    p, _, _ = CL.windows_partition()
    if seed:
        world, lay = CL.layout(out, sel, p, seed, JITTER)
    else:
        world, lay = z['world'], dict(layout='D1 swap cell, reused')
    pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(sel['vectors'])).astype(np.float32)
    d = E / f'e1-k{k}'; Ir = np.load(d / f'top15-reference-{NREF}.npy', mmap_mode='r')[:nref]; Iq = np.load(d / 'top15-query.npy')
    ro = CL.route_fast(Ir, sel['owner'], 'nearest'); qo = CL.route_fast(Iq, sel['owner'], 'nearest')
    t1 = time.monotonic(); dec = lambda ix: D[ix]
    ref, _ = l2.insert(lambda s: L.unit(s), ro, world, sel['owner'], dec, p)
    q, _ = l2.insert(lambda s: L.queries()[s], qo, world, sel['owner'], dec, p)
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q)
    rec = dict(arm='tiles', centroids=int(len(D)), references=nref, seed=seed, layout=lay, place_wall_seconds=time.monotonic() - t1, wall_seconds=time.monotonic() - t0)
    if not seed:  # D1's 4M placement must be reproduced exactly on the shared prefix
        old = np.load(CL.C / f'd1-emeans-5-k{k}-nearest' / 'reference.npy', mmap_mode='r')
        rec['max_abs_diff_vs_d1_cell_4m'] = float(np.abs(np.asarray(old[:4000000]) - ref[:4000000]).max())
    (out / 'cell.json').write_text(json.dumps(rec, indent=1, default=float)); print('cell', name, json.dumps(rec, default=float), flush=True)


def similarity(A, B):
    """Least-squares similarity transform (rotation/reflection, uniform scale, translation) taking A onto B."""
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, s, Vt = np.linalg.svd(a.T @ b); R = U @ Vt; scale = s.sum() / (a * a).sum()
    return lambda X: (X - ma) @ R * scale + mb


def distance(cells):
    """How far each placed query lands from the same network's own position, in that network's 15-NN radius at 4M and 8M.
    Refit layouts are new frames, so they are first mapped onto the network frame by the similarity transform that best
    takes their centroid positions onto the initializing network's centroid projections. Queries whose network 15-NN
    radius is zero (duplicate positions) are excluded and counted."""
    from scipy.spatial import cKDTree
    res = {}; trees = {}
    for name in cells:
        arm = name.split('-')[1]; net = 'UC_W2048_D3' if arm.endswith('3') else 'UC_W2048_D2'
        nq, nr = network(net); q = np.load(E / name / 'query.npy'); align = None
        if arm.startswith('refit'):
            k = int(name.split('-k')[1].split('-')[0]); V, _ = centroids(k)
            T = similarity(np.load(E / name / 'centroid-world.npy'), CL.project(net, V).astype(np.float64)); q = T(q); align = 'similarity transform on centroids'
        for N in (4000000, 8000000):
            if (net, N) not in trees:
                trees[net, N] = cKDTree(np.asarray(nr[:N], np.float64)).query(nq, k=15, workers=THREADS)[0][:, -1]
            r15 = trees[net, N]; ok = r15 > 0; ratio = np.linalg.norm(q - nq, axis=1)[ok] / r15[ok]
            res[f'{name}@{N}'] = dict(network=net, alignment=align, zero_radius_queries=int((~ok).sum()), median=float(np.median(ratio)), p90=float(np.quantile(ratio, .9)),
                                      within_1=float((ratio <= 1).mean()), within_3=float((ratio <= 3).mean()), within_10=float((ratio <= 10).mean()))
    (E / 'e1-distance.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'gpu':
        gpu(*sys.argv[2:])
    elif cmd == 'network':
        network(sys.argv[2])
    elif cmd == 'train_positions':
        train_positions()
    elif cmd == 'cell':
        cell(*sys.argv[2:])
    elif cmd == 'distance':
        distance(sys.argv[2:])
