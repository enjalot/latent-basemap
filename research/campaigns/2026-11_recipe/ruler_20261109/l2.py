"""L2: detail against bytes for the pq32 reference layer.

A cell keeps `keep` fitted reference points inside the same 512 tiles of the October 4M-parent
partition, chosen uniformly, by farthest-point coverage in the embedding, or as mass-weighted
k-means centroids standing in for the points. Kept points are laid out with the October cold
t-SNE recipe per tile (reference_core.cold_layout, openTSNE env), with exact-vector kNN graphs.
Every other reference, and every query, is then placed like a query: pq32 lookup of its 15
nearest kept points in its tile, then micro_source10 (source offsets) against the kept layout.
Scores are against all 4M references at their placed or fitted positions.

Deviation from the plan, recorded on the learning page: non-kept points and queries use
micro_source10, not the eight-start race, because the race needs >=128 kept points per tile
and costs ~0.09 CPU s per point (millions of points per cell). The 4M cell reuses the October fit.
"""
import json, subprocess, sys, time
from pathlib import Path

import numpy as np

from experiments.ruler_20261109 import l1_lookup as L
from experiments.ruler_20261109.l0_chain import S48, NAME, N

OUT = Path('/data2/latent-basemap-research/ruler-20261109/l2')
TSNE_PY = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
SIZES = (65536, 262144, 1000000, 2000000)
MIN_PER_TILE = 32


def partition():
    fit = json.loads((S48 / 'fits' / NAME / 'fit.json').read_text())
    p = json.loads(Path(fit['partition']['path']).read_text())
    owner = np.load(p['owner']['path'])[:N]
    initial = np.load(p['initial']['path'], mmap_mode='r')
    return fit, p, owner, initial


def allocation(owner, keep):
    n = np.bincount(owner); k = np.maximum(np.minimum(np.round(keep * n / n.sum()).astype(int), n), np.minimum(MIN_PER_TILE, n))
    return n, k


def select(cell):
    """Per-tile kept rows (positions in proj_8m[:4M]); for kmeans, centroid vectors and masses."""
    keep, how, seed = cell['keep'], cell['selection'], cell.get('seed', 42)
    fit, p, owner, initial = partition(); n, k = allocation(owner, keep)
    rng = np.random.default_rng(20261111 + keep)  # selection does not depend on the layout seed
    out = dict(rows=[], owner=[], vectors=[], mass=[], initial=[])
    order = np.argsort(owner, kind='stable'); begin = np.r_[0, np.cumsum(n)[:-1]]
    for t in range(len(n)):
        rows = order[begin[t]:begin[t] + n[t]]; kt = int(k[t])
        if how == 'uniform':
            pick = np.sort(rng.choice(rows, kt, replace=False))
        elif how == 'fps':
            X = L.unit(rows); d = np.full(len(rows), np.inf); cur = int(rng.integers(len(rows))); chosen = []
            for _ in range(kt):
                chosen.append(cur); d = np.minimum(d, 1 - X @ X[cur]); d[chosen] = -1; cur = int(np.argmax(d))
            pick = np.sort(rows[chosen])
        elif how == 'kmeans':
            X = L.unit(rows); C = X[rng.choice(len(rows), kt, replace=False)].copy()
            for _ in range(15):
                a = np.argmax(X @ C.T, axis=1)
                for j in range(kt):
                    m = a == j
                    if m.any():
                        c = X[m].sum(0); C[j] = c / np.linalg.norm(c)
            a = np.argmax(X @ C.T, axis=1); mass = np.bincount(a, minlength=kt)
            live = mass > 0; C = C[live]; a = np.searchsorted(np.flatnonzero(live), a); mass = mass[live]
            init = np.stack([np.asarray(initial[rows[a == j]], np.float64).mean(0) for j in range(len(C))])
            out['vectors'].append(C.astype(np.float32)); out['mass'].append(mass); out['initial'].append(init)
            out['owner'].append(np.full(len(C), t)); continue
        out['rows'].append(pick); out['owner'].append(np.full(len(pick), t))
        out['initial'].append(np.asarray(initial[pick], np.float64))
    res = {k_: np.concatenate(v) for k_, v in out.items() if v}
    return res


def graph(vectors_by_tile):
    """Exact cosine top-16 (self first) among kept points inside each tile; local indices."""
    G = []
    for X in vectors_by_tile:
        s = X @ X.T; np.fill_diagonal(s, np.inf)
        G.append(np.argsort(-s, axis=1, kind='stable')[:, :16].astype(np.int32))
    return G


def layout(cell, sel):
    folder = OUT / cell['name']; folder.mkdir(parents=True, exist_ok=True)
    owner = sel['owner']; T = int(owner.max()) + 1
    vec = sel['vectors'] if 'vectors' in sel else L.unit(sel['rows'])
    tiles = [np.flatnonzero(owner == t) for t in range(T)]
    G = graph([vec[ix] for ix in tiles])
    np.savez(folder / 'tsne-input.npz', **{f'w{t}': sel['initial'][ix] for t, ix in enumerate(tiles)}, **{f'g{t}': g for t, g in enumerate(G)})
    t0 = time.monotonic()
    if not (folder / 'tsne-output.npz').exists():
      subprocess.run([TSNE_PY, '-m', 'experiments.ruler_20261109.l2_tsne', str(folder / 'tsne-input.npz'), str(folder / 'tsne-output.npz'), str(T), str(cell.get('seed', 42)), str(cell.get('jitter', 0.))],
                   check=True, cwd='/home/enjalot/code/latent-basemap', env={'PYTHONPATH': '/home/enjalot/code/latent-basemap', 'OMP_NUM_THREADS': '1', 'PATH': '/usr/bin:/bin'})
    z = np.load(folder / 'tsne-output.npz'); local = np.empty((len(owner), 2), np.float32)
    for t, ix in enumerate(tiles):
        local[ix] = z[f'l{t}']
    from experiments.openalex_windows_20261024.train import pack
    fit, p, _, _ = partition()
    world, _ = pack(local, p, owner)
    return world, dict(layout_cpu_seconds=float(z['cpu_seconds']), layout_wall_seconds=time.monotonic() - t0)


def insert(points_vec, points_owner, kept_world, kept_owner, kept_decode, p):
    """pq32 lookup of the 15 nearest kept points in the point's tile, then micro_source10."""
    from scipy.spatial import cKDTree
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    geo = Rectangles(p); out = np.empty((len(points_owner), 2)); A = np.empty((len(points_owner), 15), np.int64)
    korder = np.argsort(kept_owner, kind='stable'); kn = np.bincount(kept_owner, minlength=int(points_owner.max()) + 1); kb = np.r_[0, np.cumsum(kn)[:-1]]
    for t in np.unique(points_owner):
        refs = korder[kb[t]:kb[t] + kn[t]]; sel = np.flatnonzero(points_owner == t)
        D = kept_decode(refs); W = np.asarray(kept_world[refs]); tree = cKDTree(np.unique(W, axis=0))
        for a in range(0, len(sel), 4096):
            s = sel[a:a + 4096]; x = points_vec(s)
            loc = np.argsort(-(x @ D.T), axis=1, kind='stable')[:, :15]; A[s] = refs[loc]
            center = W[loc[:, 0]]; _, lower, upper = geo.route(center)
            dist = tree.query(center, k=2)[0][:, 1] if tree.n > 1 else np.zeros(len(s))
            margin = np.minimum(center - lower, upper - center).min(axis=1); radius = np.minimum(.45 * dist, .9 * margin)
            z = D[loc].astype(np.float64) - x[:, None, :].astype(np.float64)
            gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
            direction = source_chart(gram, W[loc], np.ones((len(s), 15), bool), .1)
            out[s] = np.clip(center + radius[:, None] * direction, lower, upper)
    return out, A


def run(name):
    cell = CELLS[name]; folder = OUT / name; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'cell.json').exists():
        print('done', name); return
    t0 = time.monotonic(); fit, p, owner, _ = partition(); pq = L.lookup('pq32')
    rec = dict(cell)
    if cell['keep'] == N:
        kept_rows = np.arange(N); kept_world = np.load(S48 / 'fits' / NAME / 'coordinates.f64.npy'); kept_owner = owner
        kept_decode = lambda ix: pq.decode(kept_rows[ix]); rec['layout'] = 'October 4M cold fit reused'
    else:
        cache = folder / 'kept.npz'
        if cache.exists():
            z = np.load(cache, allow_pickle=False); sel = {k_: z[k_] for k_ in z.files if k_ not in ('world', 'lay')}
            kept_world = z['world']; lay = json.loads(str(z['lay'])); rec['layout_reused_from_cache'] = True
        else:
            sel = select(cell); rec['select_seconds'] = time.monotonic() - t0
            kept_world, lay = layout(cell, sel)
            np.savez(cache, world=kept_world, lay=json.dumps(lay), **sel)
        rec.update(lay); kept_owner = sel['owner']
        if 'vectors' in sel:
            codes = pq.index().sa_encode(sel['vectors']); kept_rows = None
            kept_decode = lambda ix: pq.index().sa_decode(codes[ix]).astype(np.float32); rec['centroids'] = int(len(codes))
            np.save(folder / 'centroid-mass.npy', sel['mass'])
        else:
            kept_rows = sel['rows']; kept_decode = lambda ix: pq.decode(kept_rows[ix])
    n_kept = len(kept_owner); rec['kept_points'] = int(n_kept)
    np.save(folder / 'kept-world.npy', kept_world)
    t1 = time.monotonic()
    ref = np.empty((N, 2))
    if kept_rows is not None:
        ref[kept_rows] = kept_world; rest = np.setdiff1d(np.arange(N), kept_rows)
    else:
        rest = np.arange(N)
    if len(rest):
        ref[rest], _ = insert(lambda s: L.unit(rest[s]), owner[rest], kept_world, kept_owner, kept_decode, p)
    qowner = np.load(p['owner']['path'])[N:]
    qpos, qa = insert(lambda s: L.queries()[s], qowner, kept_world, kept_owner, kept_decode, p)
    rec['insert_seconds'] = time.monotonic() - t1; rec['inserted_references'] = int(len(rest))
    np.save(folder / 'reference.npy', ref); np.save(folder / 'query.npy', qpos)
    per = 32 + 16  # pq code + float64 coordinates per kept point
    rec['request_bytes'] = dict(kept_codes_and_coordinates=n_kept * per, codebook=pq.bytes()['codebook'], tile_owner_and_bounds=n_kept * 2 + 512 * 32,
                                total=n_kept * per + pq.bytes()['codebook'] + n_kept * 2 + 512 * 32)
    rec['elapsed_seconds'] = time.monotonic() - t0
    (folder / 'cell.json').write_text(json.dumps(rec, indent=1, default=float))
    print('cell', name, json.dumps({k: rec[k] for k in ('kept_points', 'elapsed_seconds', 'request_bytes')}, default=float), flush=True)


CELLS = {}
for sel_ in ('uniform', 'fps', 'kmeans'):
    for k_ in SIZES:
        CELLS[f'{sel_}-{k_}'] = dict(name=f'{sel_}-{k_}', keep=k_, selection=sel_, seed=42)
CELLS['uniform-2000000-s1042'] = dict(name='uniform-2000000-s1042', keep=2000000, selection='uniform', seed=1042)
CELLS['uniform-2000000-s2042'] = dict(name='uniform-2000000-s2042', keep=2000000, selection='uniform', seed=2042)
for s_ in (42, 1042, 2042):  # real layout seeds: same kept points, seeded jitter of the cold initialization
    CELLS[f'uniform-2000000-j{s_}'] = dict(name=f'uniform-2000000-j{s_}', keep=2000000, selection='uniform', seed=s_, jitter=0.1)
CELLS['all-4000000'] = dict(name='all-4000000', keep=N, selection='all', seed=42)

if __name__ == '__main__':
    for c in sys.argv[1:]:
        run(c)
