"""Part C: the k-means centroid layer for unseen points (C0 routing, C1 build from training rows).

A cell is a set of centroids, each with a pq32 code, a tile owner and fitted world coordinates.
A point (reference or query) arrives with only its embedding. It is routed to a tile using only
shipped data, then placed with L2's insert (pq32 lookup of its 15 nearest centroids in that tile,
then micro_source10 against the centroid layout).

Routing rules (C0):
  nearest   tile of the nearest centroid over all centroids, by pq32 decoded inner product
  majority  majority tile among the 15 nearest centroids over all centroids; ties go to the tied
            tile whose best centroid ranks first. This is October's frozen-support rule
            ("majority of exact source15 training-anchor owners; ties resolved by nearest anchor
            group"), with centroids standing in for the training anchors.

Outputs: /data2/latent-basemap-research/ruler-20261109/c/<cell>/
"""
import json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

from experiments.ruler_20261109 import l1_lookup as L
from experiments.ruler_20261109 import l2

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
C = ROOT / 'c'
SCR = ROOT / 'scratch'
NQ = 4096
THREADS = int(os.environ.get('RULER_THREADS', '8'))
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon/roles-rowwise-v1')
WIN = Path('/data/latent-basemap/sandbox/openalex-windows-20261024/partitions/scale2m-N2-metis256-s42')
PROTECTED = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon/identity/protected_store_rows.v3.u32.npy')


# ------------------------------------------------------------------ global search and routing
def topk(points, n, D, k=15, chunk=4096, log=None):
    """Top-k centroids by inner product over all of D for points(np.arange(a, b)); ties by lower index."""
    import torch
    torch.set_num_threads(THREADS)
    dev = os.environ.get('RULER_TOPK_DEVICE', 'cpu')
    if dev == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False  # exact float32 products, same rule as the CPU path
    Dt = torch.from_numpy(np.ascontiguousarray(D, np.float32)).to(dev)
    chunk = max(256, min(chunk, 2**29 // len(D)))  # score block <= 2 GiB (a 4096 x 1M block ran out of GPU memory)
    I = np.empty((n, k), np.int32); t = time.monotonic()
    for a in range(0, n, chunk):
        b = min(a + chunk, n); x = torch.from_numpy(np.ascontiguousarray(points(np.arange(a, b)), np.float32))
        s = x.to(dev) @ Dt.T
        v, i = torch.topk(s, k, dim=1, largest=True, sorted=True)
        v, i = v.cpu().numpy(), i.cpu().numpy()
        # stable tie order: sort by (-score, index) row-wise
        key = np.argsort(i, axis=1, kind='stable'); i = np.take_along_axis(i, key, 1); v = np.take_along_axis(v, key, 1)
        o = np.argsort(-v, axis=1, kind='stable'); I[a:b] = np.take_along_axis(i, o, 1)
        if log and (a // chunk) % 100 == 0:
            print(log, b, n, round(time.monotonic() - t), 's', flush=True)
    return I


def route(I, owner_c, rule):
    if rule == 'nearest':
        return owner_c[I[:, 0]].astype(np.int32)
    assert rule == 'majority'
    O = owner_c[I]; out = np.empty(len(O), np.int32)
    for r in range(len(O)):
        u, first, cnt = np.unique(O[r], return_index=True, return_counts=True)
        best = cnt == cnt.max(); out[r] = u[best][np.argmin(first[best])]
    return out


def route_fast(I, owner_c, rule):
    """Vectorized route(); checked against route() on a sample."""
    O = owner_c[I].astype(np.int64)
    if rule == 'nearest':
        return O[:, 0].astype(np.int32)
    k = O.shape[1]
    same = O[:, :, None] == O[:, None, :]
    cnt = same.sum(2)                                        # votes for the tile at each rank
    firstpos = np.argmax(same, axis=2)                       # first rank holding that tile
    score = cnt * (k + 1) - firstpos                         # most votes, then earliest first rank
    return O[np.arange(len(O)), np.argmax(score, axis=1)].astype(np.int32)


# ------------------------------------------------------------------ cell assets
def cell_dir(name):
    d = C / name; d.mkdir(parents=True, exist_ok=True); return d


def place(name, kept_world, kept_owner, D, p, ref_vec, nref, rules=('nearest',), log=True, cache=None):
    """Route and insert queries and nref references; writes <name>-<rule>/{reference,query}.npy."""
    d = cell_dir(name); rec = {}
    t = time.monotonic()
    Iq = topk(lambda s: L.queries()[s], NQ, D)
    rec['query_topk_seconds'] = time.monotonic() - t
    t = time.monotonic()
    p_ir = cell_dir(cache or name) / f'top15-reference-{nref}.npy'
    bigger = sorted(cell_dir(cache or name).glob('top15-reference-*.npy'), key=lambda f: int(f.stem.split('-')[-1]))
    bigger = [f for f in bigger if int(f.stem.split('-')[-1]) >= nref]
    if bigger:
        Ir = np.load(bigger[0], mmap_mode='r')[:nref].copy()  # references are a prefix of proj_8m; per-point search is independent
    else:
        Ir = topk(ref_vec, nref, D, log=f'topk {name}' if log else None); np.save(p_ir, Ir)
    rec['reference_topk_seconds'] = time.monotonic() - t
    rec['reference_topk_cpu_seconds_per_million'] = rec['reference_topk_seconds'] * THREADS / (nref / 1e6)
    np.save(d / 'top15-query.npy', Iq)
    for rule in rules:
        out = cell_dir(f'{name}-{rule}')
        if (out / 'reference.npy').exists():
            continue
        qo = route_fast(Iq, kept_owner, rule); ro = route_fast(Ir, kept_owner, rule)
        sample = np.random.default_rng(0).choice(nref, 2000, replace=False)
        assert np.array_equal(route(Ir[sample], kept_owner, rule), ro[sample])
        np.save(out / 'reference-owner.npy', ro); np.save(out / 'query-owner.npy', qo)
        t = time.monotonic()
        dec = lambda ix: D[ix]
        ref, _ = l2.insert(ref_vec, ro, kept_world, kept_owner, dec, p)
        q, _ = l2.insert(lambda s: L.queries()[s], qo, kept_world, kept_owner, dec, p)
        np.save(out / 'reference.npy', ref); np.save(out / 'query.npy', q)
        rec[f'{rule}_insert_seconds'] = time.monotonic() - t
        (out / 'place.json').write_text(json.dumps(dict(cell=name, rule=rule, references=nref, insert_seconds=rec[f'{rule}_insert_seconds']), indent=1))
        print('placed', name, rule, round(rec[f'{rule}_insert_seconds']), 's', flush=True)
    return rec, Iq, Ir


# ------------------------------------------------------------------ C0
def c0():
    """Routing for the L2 kmeans 262K cell: agreement with the saved tiles, then rescore."""
    name = 'c0-kmeans-262144'; d = cell_dir(name)
    fit, p, owner, _ = l2.partition()
    full_owner = np.load(p['owner']['path']); qsaved = full_owner[l2.N:]
    z = np.load(ROOT / 'l2/kmeans-262144/kept.npz')
    kept_world, kept_owner = z['world'], z['owner']
    pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(z['vectors'])).astype(np.float32)
    rec, Iq, Ir = place(name, kept_world, kept_owner, D, p, lambda s: L.unit(s), l2.N, rules=('nearest', 'majority'))
    for rule in ('nearest', 'majority'):
        ro = np.load(C / f'{name}-{rule}' / 'reference-owner.npy'); qo = np.load(C / f'{name}-{rule}' / 'query-owner.npy')
        rec[rule] = dict(reference_agreement=float((ro == owner).mean()), query_agreement=float((qo == qsaved).mean()))
    # where the saved tile ranks among the point's 15 nearest centroids' tiles
    rec['saved_tile_among_top15_tiles'] = dict(reference=float((kept_owner[Ir] == owner[:, None]).any(1).mean()), query=float((kept_owner[Iq] == qsaved[:, None]).any(1).mean()))
    rec['centroids'] = int(len(D))
    (d / 'c0.json').write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float), flush=True)


# ------------------------------------------------------------------ C1 build from training rows
def train_vectors():
    """Unit train_2m vectors (float16 raw store rows in scratch), with the role checks recorded."""
    p = SCR / 'train2m.f16.npy'
    rows = np.load(BENCH / 'train_2m.source_rows.i64.npy')
    checks = dict(train_rows=int(len(rows)),
                  overlap_proj_8m=int(np.isin(rows, np.load(BENCH / 'proj_8m.source_rows.i64.npy')).sum()),
                  overlap_dev_queries=int(np.isin(rows, np.load(BENCH / 'dev_queries.source_rows.i64.npy')).sum()),
                  overlap_test_queries_rows_registry=int(np.isin(rows, np.load(PROTECTED).astype(np.int64)).sum()),
                  pq_codebook_fit_rows='train_4m[:500000] (L1); train_2m is the prefix of train_4m')
    assert checks['overlap_proj_8m'] == checks['overlap_dev_queries'] == checks['overlap_test_queries_rows_registry'] == 0, checks
    if not p.exists():
        from experiments.openalex_scale48_20261024.public_source import Source
        src = Source('openalex-denseon')
        dest = np.lib.format.open_memmap(p, mode='w+', dtype=np.float16, shape=(len(rows), 768))
        for a in range(0, len(rows), 500000):
            dest[a:a + 500000] = src.vectors('train_2m', slice(a, a + 500000), normalize=False)
        dest.flush(); del dest
        x = np.load(p, mmap_mode='r'); pick = np.sort(np.random.default_rng(0).choice(len(rows), 4096, replace=False))
        a = np.asarray(x[pick], np.float32); a /= np.linalg.norm(a, axis=1, keepdims=True)
        assert np.array_equal(a, src.vectors('train_2m', pick, normalize=True)), 'normalization differs'
        src.close()
    x = np.load(p, mmap_mode='r')
    def unit(idx):
        v = np.asarray(x[np.asarray(idx)], np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True); return v
    return unit, checks


def windows_partition():
    p = json.loads((WIN / 'partition.json').read_text())
    owner = np.load(p['owner']['path']); initial = np.load(WIN / 'coarse/train_2m.npy', mmap_mode='r')
    assert len(owner) == len(initial) == 2000000 and p['selection_roles'] == ['train_2m']
    return p, owner, initial


def kmeans_tile(X, kt, rng, iters=15):
    """L2's per-tile spherical k-means (15 Lloyd steps, empty clusters keep their centroid), vectorized."""
    from scipy.sparse import csr_matrix
    C_ = X[rng.choice(len(X), kt, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(X @ C_.T, axis=1)
        S = csr_matrix((np.ones(len(a), np.float32), (a, np.arange(len(a)))), shape=(kt, len(a))) @ X
        nz = np.asarray(np.abs(S).sum(1)).ravel() > 0
        C_[nz] = S[nz] / np.linalg.norm(S[nz], axis=1, keepdims=True)
    a = np.argmax(X @ C_.T, axis=1); mass = np.bincount(a, minlength=kt)
    return C_, a, mass, mass > 0


def build(keep, seed=42, jitter=0.):
    name = f'c1-k{keep}' + (f'-j{seed}' if jitter else '')
    d = cell_dir(name)
    if (d / 'kept.npz').exists():
        z = np.load(d / 'kept.npz'); return name, z['world'], z['owner'], z['vectors'], json.loads(str(z['rec']))
    t0 = time.monotonic(); unit, checks = train_vectors(); p, owner, initial = windows_partition()
    src = C / f'c1-k{keep}' / 'select.npz'
    if src.exists():
        z = np.load(src); sel = {k: z[k] for k in z.files}; sel_seconds = 0.
    else:
        n, k = l2.allocation(owner, keep); rng = np.random.default_rng(20261111 + keep)
        order = np.argsort(owner, kind='stable'); begin = np.r_[0, np.cumsum(n)[:-1]]
        out = dict(vectors=[], mass=[], owner=[], initial=[])
        for t in range(len(n)):
            rows = order[begin[t]:begin[t] + n[t]]; X = unit(rows)
            Cc, a, mass, live = kmeans_tile(X, int(k[t]), rng)
            idx = np.flatnonzero(live); out['vectors'].append(Cc[live].astype(np.float32)); out['mass'].append(mass[live])
            out['initial'].append(np.stack([np.asarray(initial[rows[a == j]], np.float64).mean(0) for j in idx]))
            out['owner'].append(np.full(int(live.sum()), t, np.int32))
        sel = {k_: np.concatenate(v) for k_, v in out.items()}; sel_seconds = time.monotonic() - t0
        np.savez(C / f'c1-k{keep}' / 'select.npz', **sel)
    lay_dir = d
    world, lay = layout(lay_dir, sel, p, seed, jitter)
    rec = dict(cell=name, keep=keep, centroids=int(len(sel['owner'])), seed=seed, jitter=jitter, kmeans_seconds=sel_seconds, **lay,
               build_inputs=dict(vectors='benchmark train_2m only', partition=str(WIN / 'partition.json'), initial=str(WIN / 'coarse/train_2m.npy'), **checks))
    np.savez(d / 'kept.npz', world=world, owner=sel['owner'], vectors=sel['vectors'], mass=sel['mass'], rec=json.dumps(rec, default=float))
    return name, world, sel['owner'], sel['vectors'], rec


def layout(folder, sel, p, seed, jitter):
    owner = sel['owner']; T = int(owner.max()) + 1
    tiles = [np.flatnonzero(owner == t) for t in range(T)]
    G = l2.graph([sel['vectors'][ix] for ix in tiles])
    np.savez(folder / 'tsne-input.npz', **{f'w{t}': sel['initial'][ix] for t, ix in enumerate(tiles)}, **{f'g{t}': g for t, g in enumerate(G)})
    t0 = time.monotonic()
    if not (folder / 'tsne-output.npz').exists():
        subprocess.run([l2.TSNE_PY, '-m', 'experiments.ruler_20261109.l2_tsne', str(folder / 'tsne-input.npz'), str(folder / 'tsne-output.npz'), str(T), str(seed), str(jitter)],
                       check=True, cwd='/tmp', env={'PYTHONPATH': '/home/enjalot/code/latent-basemap', 'OMP_NUM_THREADS': '1', 'PATH': '/usr/bin:/bin'})
    z = np.load(folder / 'tsne-output.npz'); local = np.empty((len(owner), 2), np.float32)
    for t, ix in enumerate(tiles):
        local[ix] = z[f'l{t}']
    from experiments.openalex_windows_20261024.train import pack
    world, _ = pack(local, p, owner)
    return world, dict(layout_cpu_seconds=float(z['cpu_seconds']), layout_wall_seconds=time.monotonic() - t0)


def c1(keep, seed=42, jitter=0., nref=8000000):
    if int(keep) >= 1000000 and os.environ.get('RULER_TOPK_DEVICE') != 'cuda':
        print('c1', keep, 'deferred: global search runs on the GPU after C4 (CPU forecast ~150 core-hours)', flush=True); return
    lease = None
    if os.environ.get('RULER_TOPK_DEVICE') == 'cuda':
        from basemap.run_controller import GpuLease
        lease = GpuLease(timeout=None, controller_id=f'ruler-c1-k{keep}-search'); lease.acquire()
    try:
        _c1(keep, seed, jitter, nref)
    finally:
        if lease:
            lease.release()


def _c1(keep, seed=42, jitter=0., nref=8000000):
    name, world, kowner, vec, rec = build(int(keep), int(seed), float(jitter))
    p, _, _ = windows_partition()
    pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(vec)).astype(np.float32)
    prec, _, _ = place(name, world, kowner, D, p, lambda s: L.unit(s), int(nref), rules=('nearest',), cache=f'c1-k{int(keep)}')
    rec.update(prec, references=int(nref), request_bytes=dict(total=len(D) * 48 + pq.bytes()['codebook'] + len(D) * 2 + 256 * 32))
    (C / name / 'cell.json').write_text(json.dumps(rec, indent=1, default=float))
    print('cell', name, json.dumps({k: rec[k] for k in ('centroids', 'kmeans_seconds', 'layout_cpu_seconds', 'reference_topk_seconds', 'request_bytes')}, default=float), flush=True)


# ------------------------------------------------------------------ C3 centroids on the global map
ROSTER = '/home/enjalot/code/latent-labs/research/campaigns/basemap-coarse-20261109/registrations/measurement-roster-v1.json'


def network(arm):
    from basemap.coarse.models import global_checkpoint
    from basemap.coarse.io import sha
    item = next(m for m in json.loads(Path(ROSTER).read_text())['maps'] if m['dataset'] == 'openalex' and m['arm'] == arm)
    assert sha(item['model']['path']) == item['model']['sha256']
    net, meta = global_checkpoint(item['model']['path'], 'cpu')
    return net, meta, item


def project(arm, X):
    import torch
    from basemap.coarse.models import forward_global
    torch.set_num_threads(THREADS); net, meta, item = network(arm)
    return np.concatenate([forward_global(net, X[a:a + 65536], input_policy=item['input_policy']) for a in range(0, len(X), 65536)])


def network_coords(arm, nref=8000000):
    """The network's own positions for queries and references (UC_W2048_D3 reuses L0's projection)."""
    if arm == 'UC_W2048_D3':
        L0 = ROOT / 'l0/coords/UC_W2048_D3'
        return np.load(L0 / 'query.npy'), np.load(L0 / 'reference.npy', mmap_mode='r')
    d = cell_dir(f'net-{arm}')
    if not (d / 'reference.npy').exists():
        np.save(d / 'query.npy', project(arm, L.queries()))
        out = np.lib.format.open_memmap(d / 'reference.npy', mode='w+', dtype=np.float32, shape=(nref, 2))
        for a in range(0, nref, 262144):
            out[a:a + 262144] = project(arm, L.unit(np.arange(a, min(a + 262144, nref))))
        out.flush(); del out
    return np.load(d / 'query.npy'), np.load(d / 'reference.npy', mmap_mode='r')


def place_global(I, vec, W, D):
    """micro_source10 against the 15 nearest centroids over all centroids; no tiles, no bounds."""
    from scipy.spatial import cKDTree
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    U = np.unique(W, axis=0); tree = cKDTree(U)
    out = np.empty((len(I), W.shape[1]))
    for a in range(0, len(I), 4096):
        loc = np.asarray(I[a:a + 4096]); x = vec(np.arange(a, min(a + 4096, len(I))))
        center = W[loc[:, 0]]; radius = .45 * tree.query(center, k=2)[0][:, 1]
        z = D[loc].astype(np.float64) - x[:, None, :].astype(np.float64)
        gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
        out[a:a + len(loc)] = center + radius[:, None] * source_chart(gram, W[loc], np.ones((len(loc), 15), bool), .1)
    return out


def refit2(vectors, init):
    d = cell_dir('c3-refit2-layout')
    if not (d / 'world.npy').exists():
        G = topk(lambda s: vectors[s], len(vectors), vectors, k=16)
        assert (G[:, 0] == np.arange(len(G))).mean() > .999
        np.savez(d / 'tsne-input.npz', w0=init.astype(np.float64), g0=G)
        subprocess.run([l2.TSNE_PY, '-m', 'experiments.ruler_20261109.c3_tsne', str(d / 'tsne-input.npz'), str(d / 'world.npy'), str(THREADS)],
                       check=True, cwd='/tmp', env={'PYTHONPATH': '/home/enjalot/code/latent-basemap', 'OMP_NUM_THREADS': '1', 'PATH': '/usr/bin:/bin'})
    return np.load(d / 'world.npy').astype(np.float64)


def c3(arm, nref=8000000):
    nref = int(nref); base = C / 'c1-k262144'
    z = np.load(base / 'kept.npz'); vec = z['vectors']
    pq = L.lookup('pq32'); D = pq.index().sa_decode(pq.index().sa_encode(vec)).astype(np.float32)
    Ir = np.load(base / f'top15-reference-{nref}.npy', mmap_mode='r'); Iq = np.load(base / 'top15-query.npy')
    t = time.monotonic()
    if arm == 'net2':
        W = project('UC_W2048_D2', vec).astype(np.float64)
    elif arm == 'net3':
        W = project('UC_W2048_D3', vec).astype(np.float64)
    elif arm == 'refit2':
        W = refit2(vec, project('UC_W2048_D2', vec))
    out = cell_dir(f'c3-{arm}'); np.save(out / 'centroid-world.npy', W)
    ref = place_global(Ir, lambda s: L.unit(s), W, D); q = place_global(Iq, lambda s: L.queries()[s], W, D)
    np.save(out / 'reference.npy', ref); np.save(out / 'query.npy', q)
    rec = dict(arm=arm, centroids=int(len(W)), references=nref, seconds=time.monotonic() - t)
    (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('c3', rec, flush=True)


def c3_distance(arms=('net2', 'net3', 'refit2')):
    """How far a placed query lands from the network's own position, in units of the network's 15-NN radius."""
    from scipy.spatial import cKDTree
    res = {}
    for arm in arms:
        net = 'UC_W2048_D3' if arm == 'net3' else 'UC_W2048_D2'
        nq, nr = network_coords(net); q = np.load(C / f'c3-{arm}' / 'query.npy')
        for N in (4000000, 8000000):
            r15 = cKDTree(np.asarray(nr[:N], np.float64)).query(nq, k=15, workers=THREADS)[0][:, -1]
            ratio = np.linalg.norm(q - nq, axis=1) / r15
            res[f'{arm}@{N}'] = dict(network=net, median=float(np.median(ratio)), p90=float(np.quantile(ratio, .9)), within_1=float((ratio <= 1).mean()))
    (C / 'c3-distance.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'c0':
        c0()
    elif cmd == 'c1':
        c1(*sys.argv[2:])
    elif cmd == 'build':  # CPU part of a C1 cell (k-means and layout), ahead of the GPU search
        print('built', build(int(sys.argv[2]))[0], flush=True)
    elif cmd == 'c3':
        c3(*sys.argv[2:])
    elif cmd == 'c3_distance':
        c3_distance()
    elif cmd == 'network_coords':
        network_coords(sys.argv[2])
