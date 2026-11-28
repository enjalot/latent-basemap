"""P3: where the map lives in Lance, beside the index (Lance env).

  columns <space> <idx> <p2dir>   add x, y, z, leaf, sub, container to the customer's table by merge on `row` (new data
                                  files only; the vectors are not rewritten), scalar indexes on container (BITMAP), sub,
                                  leaf, x, y, z (BTREE)
  centroids <space> <idx> <p2dir> the centroid table (id, level, parent, partition, container, sub, vector, x, y, z): level 0
                                  = the index's partitions, level 1 = P2's fine centroids, with its own IVF_PQ index
  queries <space> <idx> <p2dir>   latency and bytes read of: every row of a container; vector search restricted to a
                                  container; the rows in a box around a map position; the position of a new vector (one
                                  search of the centroid table + micro_source10), checked against the arm's own placement
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import pyarrow as pa
import lance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from common import OUT, Cost, log, sd, space, unit  # noqa: E402


def labels(s, idx, p2):
    d2 = OUT / 'p2' / s / p2; p3 = OUT / 'p3' / s / idx; A = np.load(OUT / 'idx' / s / idx / 'assign.i32.npy')
    L = np.load(p3 / 'leiden-k150-s0.npy'); Sb = np.load(p3 / f'sub-{p2}.npy'); leaf = np.asarray(np.load(d2 / 'N1x-near15.i32.npy', mmap_mode='r')[:, 0])
    X = np.load(d2 / 'N1x-layer.f32.npy', mmap_mode='r'); return A, L, Sb, leaf, X


def columns(s, idx, p2):
    ds = lance.dataset(str(OUT / 'tables' / f'{s}.lance')); c = Cost(f'p3-columns-{s}')
    if 'container' in ds.schema.names:
        print('done'); return
    A, L, Sb, leaf, X = labels(s, idx, p2); n = len(A); before = sum(p.stat().st_size for p in (OUT / 'tables' / f'{s}.lance').rglob('*') if p.is_file())
    t = pa.table({'row': pa.array(np.arange(n, dtype=np.int64)), 'x': pa.array(np.asarray(X[:, 0], np.float32)), 'y': pa.array(np.asarray(X[:, 1], np.float32)), 'z': pa.array(np.asarray(X[:, 2], np.float32)),
                  'leaf': pa.array(leaf.astype(np.int32)), 'sub': pa.array(Sb[leaf].astype(np.int32)), 'container': pa.array(L[A].astype(np.int32))})
    t0 = time.monotonic(); ds.merge(t, left_on='row'); tm = time.monotonic() - t0; ds = lance.dataset(str(OUT / 'tables' / f'{s}.lance')); ti = {}
    for col, kind in (('container', 'BITMAP'), ('sub', 'BTREE'), ('leaf', 'BTREE'), ('x', 'BTREE'), ('y', 'BTREE'), ('z', 'BTREE')):
        t0 = time.monotonic(); ds.create_scalar_index(col, kind); ti[col] = time.monotonic() - t0
    ds = lance.dataset(str(OUT / 'tables' / f'{s}.lance')); after = sum(p.stat().st_size for p in (OUT / 'tables' / f'{s}.lance').rglob('*') if p.is_file())
    chk = ds.to_table(columns=['row', 'container'], filter='row < 1000'); assert np.array_equal(chk['container'].to_numpy(), L[A[chk['row'].to_numpy()]])
    rec = dict(space=s, merge_s=tm, scalar_index_s=ti, bytes_added=after - before, indices=[i.name for i in ds.describe_indices()], schema=str(ds.schema), **c.done())
    sd('p3', s); (OUT / 'p3' / s / 'columns.json').write_text(json.dumps(rec, indent=1, default=str)); log('columns', rec)


def centroids(s, idx, p2):
    import lancedb
    uri = OUT / 'tables' / f'{s}-centroids.lance'; c = Cost(f'p3-centroids-{s}')
    d2 = OUT / 'p2' / s / p2; p3 = OUT / 'p3' / s / idx; d = OUT / 'idx' / s / idx
    C = unit(np.load(d / 'centroids.f32.npy')); P = len(C); W = np.load(d / f"top-{p2.split('.')[1]}.npy"); FS = np.load(d2 / 'fine.f32.npy'); fo = np.load(d2 / 'fine-offsets.i64.npy'); WF = np.load(d2 / 'fine-pos-N1.f64.npy')
    L = np.load(p3 / 'leiden-k150-s0.npy'); Sb = np.load(p3 / f'sub-{p2}.npy'); part = np.repeat(np.arange(P), np.diff(fo)); nf = len(FS); dim = C.shape[1]
    vec = np.r_[C, FS].astype(np.float32); pos = np.r_[W, WF].astype(np.float32)
    t = pa.table({'id': pa.array(np.arange(P + nf, dtype=np.int64)), 'level': pa.array(np.r_[np.zeros(P), np.ones(nf)].astype(np.int8)), 'parent': pa.array(np.r_[np.full(P, -1), part].astype(np.int64)),
                  'partition': pa.array(np.r_[np.arange(P), part].astype(np.int32)), 'container': pa.array(np.r_[L, L[part]].astype(np.int32)), 'sub': pa.array(np.r_[np.full(P, -1), Sb].astype(np.int32)),
                  'fine_id': pa.array(np.r_[np.full(P, -1), np.arange(nf)].astype(np.int64)),
                  'vector': pa.FixedSizeListArray.from_arrays(pa.array(vec.reshape(-1)), dim), 'x': pa.array(pos[:, 0]), 'y': pa.array(pos[:, 1]), 'z': pa.array(pos[:, 2])})
    db = lancedb.connect(str(OUT / 'tables')); tb = db.create_table(f'{s}-centroids', t, mode='overwrite'); t0 = time.monotonic(); tb.create_index(metric='cosine', vector_column_name='vector'); ti = time.monotonic() - t0
    ds = lance.dataset(str(uri)); ds.create_scalar_index('level', 'BITMAP')
    nb = sum(p.stat().st_size for p in uri.rglob('*') if p.is_file())
    rec = dict(space=s, rows=P + nf, partitions=P, fine=nf, bytes=nb, index_s=ti, index=[ds.index_statistics(i.name)['segments'][0]['num_partitions'] for i in ds.describe_indices() if 'vector' in list(i.field_names)][0], **c.done())
    (OUT / 'p3' / s / 'centroid-table.json').write_text(json.dumps(rec, indent=1, default=str)); log('centroids', rec)


def _timed(fn, reps):
    out = []; st = {}
    for _ in range(reps):
        def cb(x):
            st['b'] = st.get('b', 0) + x.bytes_read
        st['b'] = 0; t = time.perf_counter(); r = fn(cb); out.append((time.perf_counter() - t, st['b'], r))
    lat = np.array([o[0] for o in out]); return dict(ms_median=1000 * float(np.median(lat)), ms_p95=1000 * float(np.quantile(lat, .95)), bytes_median=float(np.median([o[1] for o in out]))), out[-1][2]


def queries(s, idx, p2):
    from experiments.ruler_20261109 import t3
    from scipy.spatial import cKDTree
    ds = lance.dataset(str(OUT / 'tables' / f'{s}.lance')); cds = lance.dataset(str(OUT / 'tables' / f'{s}-centroids.lance')); sp = space(s); c = Cost(f'p3-queries-{s}')
    A, L, Sb, leaf, X = labels(s, idx, p2); rng = np.random.default_rng(11); Q = sp.queries(); res = {}
    cont = rng.choice(np.unique(L[A]), 20, replace=False); i = iter(range(10 ** 9))
    def q_cont(cb):
        k = int(cont[next(i) % 20]); return ds.scanner(columns=['row', 'x', 'y', 'z'], filter=f'container = {k}', scan_stats_callback=cb).to_table().num_rows
    res['rows_of_a_container'], nrow = _timed(q_cont, 20); res['rows_of_a_container']['rows_returned_last'] = nrow
    j = iter(range(10 ** 9)); qc = L[np.load(OUT / 'idx' / s / idx / 'near15-query.u16.npy')[:, 0].astype(np.int64)] if s == 'wiki' else L[A[sp.query_rows()]]
    def q_vs(cb):
        a = next(j) % 50; return ds.scanner(columns=['row'], nearest=dict(column='vector', q=Q[a], k=15), filter=f'container = {int(qc[a])}', prefilter=True, scan_stats_callback=cb).to_table().num_rows
    res['vector_search_in_container'], _ = _timed(q_vs, 50)
    j2 = iter(range(10 ** 9)); P0 = np.asarray(X[rng.choice(sp.n, 50, replace=False)]); span = np.asarray(X[rng.choice(sp.n, 200000, replace=False)]); h = (np.quantile(span, .999, 0) - np.quantile(span, .001, 0)) * 0.01
    def q_box(cb):
        p = P0[next(j2) % 50]; f = ' AND '.join(f'{a} BETWEEN {p[k] - h[k]:.6f} AND {p[k] + h[k]:.6f}' for k, a in enumerate('xyz'))
        return ds.scanner(columns=['row', 'x', 'y', 'z'], filter=f, scan_stats_callback=cb).to_table().num_rows
    res['rows_around_a_position'], nb = _timed(q_box, 50); res['rows_around_a_position'].update(box_half_width=h.tolist(), rows_returned_last=nb)
    # the position of a new vector: one centroid-table search (fine level), then micro_source10 against the 15 returned
    d2 = OUT / 'p2' / s / p2; FS = np.load(d2 / 'fine.f32.npy'); WF = np.load(d2 / 'fine-pos-N1.f64.npy'); tree = cKDTree(np.unique(WF, axis=0)); P = len(np.load(OUT / 'idx' / s / idx / 'centroids.f32.npy'))
    smp = np.sort(rng.choice(sp.n, 200, replace=False)); V = unit(sp.take(smp)); got = []; lat = []
    for a in range(len(V)):
        t = time.perf_counter(); tb = cds.scanner(columns=['fine_id'], nearest=dict(column='vector', q=V[a], k=15, nprobes=8, refine_factor=4), filter='level = 1', prefilter=True).to_table()
        I = tb['fine_id'].to_numpy()[None, :15]; p = t3.place(I, V[a:a + 1], WF, FS, tree, K=I.shape[1]); lat.append(time.perf_counter() - t); got.append(p[0])
    got = np.array(got); ref = np.asarray(X[smp]); gap = np.median(tree.query(WF[::50], k=2)[0][:, 1])
    res['position_of_a_new_vector'] = dict(ms_median=1000 * float(np.median(lat)), ms_p95=1000 * float(np.quantile(lat, .95)), rows=len(V),
        distance_to_arm_position_median_in_fine_gaps=float(np.median(np.linalg.norm(got - ref, axis=1)) / gap), within_one_gap=float((np.linalg.norm(got - ref, axis=1) < gap).mean()))
    res['cost'] = c.done(); (OUT / 'p3' / s / 'queries.json').write_text(json.dumps(res, indent=1)); log('queries', json.dumps(res, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
