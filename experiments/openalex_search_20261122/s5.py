"""S5: the map layer (October env).

  umap2d       a 2D UMAP of the chain's 32,768 2^15 centroids (umap-learn, cosine, 15 neighbours, seed 42), then the same
               chain rule as the 3D map: 2^18 among their 15 nearest 2^15 (saved parents), 2^20 among their 15 nearest 2^18,
               radius 0.45 (t3.place), then every row by micro_source10 from its saved 15 nearest 2^20 centroids
  score2d      the d50 queries placed on the 2D world, then the d50 score and the wider score (q19), as for the 3D map
  regions <d>  labels as regions on map d (3d | 2d): per field and subfield, centre, spread, and purity over map cells
  sample       a 2M-work sample for the prototype's point cloud: x y z, 2D x y, field code (binary, little-endian)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from common import OUT, N, Q19, QC, log, Cost, unit  # noqa: E402

S5 = OUT / 's5'; S5.mkdir(parents=True, exist_ok=True); M2 = S5 / 'map2d'; M2.mkdir(exist_ok=True)
OA18 = Path('/data2/latent-basemap-research/ruler-20261109/g/t2/openalex/emeans-k262144-n6000000/centroids.npy')


def _place_t3(Vf, Vc, Wc, par, r=.45, K=15):
    from scipy.spatial import cKDTree
    from threadpoolctl import threadpool_limits
    from experiments.ruler_20261109 import t3
    with threadpool_limits(limits=12):
        return t3.place(np.ascontiguousarray(par[:, :K]), Vf, Wc, Vc, cKDTree(np.unique(Wc, axis=0)), K=K, rfrac=r)


def umap2d():
    import umap
    from experiments.ruler_20261109 import q19
    c = Cost('s5-umap2d'); C15 = unit(np.load(QC / 'level15.npy'))
    W15 = umap.UMAP(n_components=2, n_neighbors=15, metric='cosine', random_state=42, n_jobs=1).fit_transform(C15).astype(np.float64)
    C18 = unit(np.load(OA18)); C20 = q19.V(); par18 = np.load(QC / 'par-18-15.i32.npy'); par20 = np.load(QC / 'par-20-18.i32.npy')
    W18 = _place_t3(C18, C15, W15, par18); W20 = _place_t3(C20, C18, W18, par20); assert np.isfinite(W20).all() and W20.shape == (1 << 20, 2)
    np.savez(M2 / 'world.npz', l15=W15, l18=W18, l20=W20); np.save(M2 / 'world-k20.npy', W20); log(c.done())


def _place2d(ab):
    from threadpoolctl import threadpool_limits
    from experiments.openalex_windows_20261024.source_micro_core import source_chart, TRI
    from experiments.ruler_20261109 import q19
    a, b = ab; P = q19._P; loc_all = np.asarray(P['ids'][a:b]); x = q19.get(P['R'], a, b); W, Dv, tree = P['W'], P['D'], P['tree']; pos = np.empty((b - a, W.shape[1]), np.float32)
    with threadpool_limits(limits=1):
        for c in range(0, b - a, 4096):
            loc = loc_all[c:c + 4096]; v = x[c:c + 4096]; center = W[loc[:, 0]]; radius = .45 * tree.query(center, k=2)[0][:, 1]
            z = Dv[loc].astype(np.float64) - v[:, None, :].astype(np.float64); gram = np.einsum('bid,bjd->bij', z, z, optimize=False)[:, TRI[0], TRI[1]].astype(np.float32)
            pos[c:c + 4096] = center + radius[:, None] * source_chart(gram, W[loc], np.ones((len(loc), 15), bool), .1)
    return a, pos


def score2d():
    """Rows and d50 queries on the 2D world, then q19's d50 score and wider score (k up to 10,000)."""
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    from experiments.ruler_20261109 import q19
    import s0
    s0._cap_workers(); d = M2
    for f in ('rows.i64.npy', 'top15-k20.i32.npy', 'context.npz', 'labels.npz', 'pq32.faiss', 'truth-stream.npz', 'search.json'):
        if not (d / f).exists():
            os.symlink(Q19 / f, d / f)
    q19.OUT = d; q19.KS = (15, 100, 400, 2000, 10000); c = Cost('s5-score2d')
    q19.queries_place()
    if not (d / 'place.json').exists():
        R = q19.rows(); W = q19.world(); q19._P.update(R=R, ids=np.load(d / 'top15-k20.i32.npy', mmap_mode='r'), W=W, D=q19.V(), tree=cKDTree(np.unique(W, axis=0)))
        lay = np.lib.format.open_memmap(d / 'layer-k20.f32.npy', mode='w+', dtype=np.float32, shape=(N, 2)); t = time.monotonic()
        with get_context('fork').Pool(12) as pool:
            for a, p in pool.imap_unordered(_place2d, [(a, min(a + 262144, N)) for a in range(0, N, 262144)]):
                lay[a:a + len(p)] = p
        lay.flush(); (d / 'place.json').write_text(json.dumps(dict(rows=N, wall_seconds=time.monotonic() - t, procs=12)))
    q19.score('d50'); q19.wide('d50'); log(c.done())


def _coords(dname):
    p = OUT / 's0' / 'chain' / 'layer-k20.f32.npy' if dname == '3d' else M2 / 'layer-k20.f32.npy'; return np.load(p, mmap_mode='r')


def regions(dname, grid=None):
    """Per label: centre, spread (RMS distance to its centre / the map's RMS radius), and purity over map cells: the share of
    cells (with >= 50 works) where it is the largest label, and its mean share inside those cells; and the map-wide share of
    works whose cell's plurality label is their own. Cells: 32^3 voxels (3D) or 181^2 squares (2D), about 32,768 each."""
    P = np.asarray(_coords(dname), np.float64); dim = P.shape[1]; g0 = grid; grid = int(grid or (32 if dim == 3 else 181))
    z = np.load(OUT / 's3' / 'labels.npz'); names = json.loads((OUT / 's3' / 'label-names.json').read_text())
    lo, hi = np.quantile(P, .001, axis=0), np.quantile(P, .999, axis=0); U = np.clip((P - lo) / (hi - lo), 0, 1 - 1e-9); cell = (U * grid).astype(np.int64)
    key = cell[:, 0] if dim == 1 else (cell[:, 0] * grid + cell[:, 1]) if dim == 2 else (cell[:, 0] * grid + cell[:, 1]) * grid + cell[:, 2]
    uk, ck = np.unique(key, return_inverse=True); ncell = len(uk); csize = np.bincount(ck); big = csize >= 50
    gc = P.mean(0); rms = float(np.sqrt(((P - gc) ** 2).sum(1).mean())); out = dict(map=dname, cells=int(ncell), cells_ge50=int(big.sum()), grid=grid, levels={})
    for lv in ('field', 'subfield'):
        lab = z[lv]; L_ = len(names[lv]); valid = np.array([bool(s) for s in names[lv]])
        cnt = np.zeros((ncell, L_), np.int64); np.add.at(cnt, (ck, lab), 1); cnt[:, ~valid] = 0; tot = cnt.sum(1)
        plur = cnt.argmax(1); share = cnt.max(1) / np.maximum(tot, 1); own_is_plur = float((plur[ck] == lab)[valid[lab]].mean())
        per = []
        for j in np.flatnonzero(valid):
            m = lab == j; n = int(m.sum())
            if n == 0:
                continue
            Pm = P[m]; cen = Pm.mean(0); spread = float(np.sqrt(((Pm - cen) ** 2).sum(1).mean()) / rms)
            mine = big & (plur == j); per.append(dict(label=names[lv][j], works=n, centre=cen.round(3).tolist(), spread=round(spread, 3),
                                                     cells_largest=int(mine.sum()), share_inside=round(float(share[mine].mean()), 3) if mine.any() else None,
                                                     share_of_its_works_in_those_cells=round(float((cnt[mine, j].sum()) / n), 3)))
        per.sort(key=lambda r: -r['works']); sp = np.array([r['spread'] for r in per]); w = np.array([r['works'] for r in per])
        out['levels'][lv] = dict(labels=len(per), works_whose_cell_plurality_is_own=round(own_is_plur, 3), plurality_share_median_cells=round(float(np.median(share[big])), 3),
                                 labels_largest_somewhere=int(sum(r['cells_largest'] > 0 for r in per)), spread_median=round(float(np.median(sp)), 3),
                                 spread_weighted=round(float((sp * w).sum() / w.sum()), 3), per_label=per)
        log(dname, lv, {k: v for k, v in out['levels'][lv].items() if k != 'per_label'})
    (S5 / (f'regions-{dname}.json' if g0 is None else f'regions-{dname}-g{grid}.json')).write_text(json.dumps(out, indent=1))


def sample(n=2000000):
    z = np.load(OUT / 's3' / 'labels.npz'); rng = np.random.default_rng(20261122); pick = np.sort(rng.choice(N, n, replace=False)).astype(np.int32)
    P3 = np.asarray(_coords('3d'), np.float32)[pick]; P2 = np.asarray(_coords('2d'), np.float32)[pick]
    def norm(P):
        lo, hi = np.quantile(P, .001, axis=0), np.quantile(P, .999, axis=0); c = (lo + hi) / 2; s = float((hi - lo).max() / 2); return ((P - c) / s).astype(np.float32), c.tolist(), s
    A3, c3, s3 = norm(P3); A2, c2, s2 = norm(P2); d = OUT / 'proto'; d.mkdir(exist_ok=True)
    pick.tofile(d / 'sample-i.i32'); A3.tofile(d / 'sample-xyz.f32'); A2.tofile(d / 'sample-xy.f32'); z['field'][pick].astype(np.uint8).tofile(d / 'sample-field.u8')
    (d / 'sample.json').write_text(json.dumps(dict(n=n, frame3d=dict(center=c3, scale=s3), frame2d=dict(center=c2, scale=s2))))
    log('sample', n)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
