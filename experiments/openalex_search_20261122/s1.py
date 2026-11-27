"""S1: the Lance table of the 18,273,675 works and its indexes.

  qcache        (October env) the 4,096 development queries and their store rows -> queries.npz
  table         (env) one Lance table: i (our row index, = Q19's), work (OpenAlex row), store_row, title, doi, year, type,
                field, subfield, topic, vector (float16, as stored), x, y, z (the S0 chain map), fine (nearest 2^20 centroid)
  default       (env) IVF_PQ with LanceDB defaults, as a customer would build it (lancedb create_index, no parameters)
  assign15      (October env, GPU) exact nearest of the Q25 chain's 2^15 spherical e-means centroids for every row, and
                the centroids rescaled to their members' mean (trainers-learning: required before ivf_centroids)
  ours          (env) IVF_PQ with those 32,768 rescaled centroids as ivf_centroids, exact row assignment
                (LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled), the same PQ settings as the default index
  scalar        (env) BTREE on year, BITMAP on field / subfield / topic
  fts           (env) full-text index on title (LanceDB native)
  check <name>  (env) share of rows in their nearest partition (20,000-row sample, exact L2 to the stored centroids)
"""
import glob, json, os, sys, time
from pathlib import Path

import numpy as np

from common import OUT, TABLE, STORE, META, N, D, QC, Q19, Cost, log, rows, unit, du

S1 = OUT / 's1'; S1.mkdir(parents=True, exist_ok=True)
SEED = 20261122


def qcache():
    from common import queries
    Q, qr = queries(); np.savez(OUT / 'queries.npz', Q=Q, qrows=qr); print(Q.shape, np.linalg.norm(Q, axis=1)[:3])


def _meta(R):
    """Metadata columns for the store rows R, in R's order."""
    import pyarrow as pa, pyarrow.parquet as pq
    want = np.sort(R); cols = ['row', 'title', 'doi', 'year', 'type', 'field', 'subfield', 'topic', 'store_row']; parts = []
    for f in sorted(glob.glob(str(META / '*.parquet'))):
        t = pq.read_table(f, columns=cols); sr = t['store_row'].to_numpy().astype(np.int64); pos = np.searchsorted(want, sr); pos[pos >= len(want)] = 0
        hit = want[pos] == sr
        if hit.any():
            parts.append(t.filter(pa.array(hit)))
    t = pa.concat_tables(parts); sr = t['store_row'].to_numpy().astype(np.int64); o = np.argsort(sr); t = t.take(pa.array(o)); sr = sr[o]
    assert len(np.unique(sr)) == len(sr) == len(R), (len(sr), len(R)); idx = np.searchsorted(sr, R); assert (sr[idx] == R).all()
    return t.take(pa.array(idx))


def table():
    import lance, pyarrow as pa
    c = Cost('s1-table'); R = rows(); assert len(R) == N; m = _meta(R); log('metadata', m.num_rows, m.nbytes / 2**30, 'GiB')
    xyz = np.load(OUT / 's0' / 'chain' / 'layer-k20.f32.npy', mmap_mode='r'); fine = np.load(Q19 / 'top15-k20.i32.npy', mmap_mode='r')
    S = np.load(STORE, mmap_mode='r'); B = 1 << 19
    schema = pa.schema([('i', pa.int32()), ('work', pa.int64()), ('store_row', pa.int64()), ('title', pa.string()), ('doi', pa.string()), ('year', pa.int16()),
                        ('type', pa.string()), ('field', pa.string()), ('subfield', pa.string()), ('topic', pa.string()),
                        ('vector', pa.list_(pa.float16(), D)), ('x', pa.float32()), ('y', pa.float32()), ('z', pa.float32()), ('fine', pa.int32())])

    def batches():
        for a in range(0, N, B):
            b = min(a + B, N); o = np.argsort(R[a:b]); v = np.empty((b - a, D), np.float16); v[o] = S[R[a:b][o]]; mm = m.slice(a, b - a); mc = lambda c_: mm[c_].combine_chunks(); p = np.asarray(xyz[a:b], np.float32)
            yield pa.record_batch([pa.array(np.arange(a, b, dtype=np.int32)), mc('row'), pa.array(R[a:b]), mc('title'), mc('doi'), mc('year'), mc('type'), mc('field'), mc('subfield'), mc('topic'),
                                   pa.FixedSizeListArray.from_arrays(pa.array(v.ravel()), D), pa.array(p[:, 0]), pa.array(p[:, 1]), pa.array(p[:, 2]),
                                   pa.array(np.asarray(fine[a:b, 0], np.int32))], schema=schema)
            log('written', b)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches()), str(TABLE), schema=schema, mode='create')
    ds = lance.dataset(str(TABLE)); rec = c.done(rows=ds.count_rows(), bytes=du(TABLE), fragments=len(ds.get_fragments()), lance=lance.__version__)
    (S1 / 'table.json').write_text(json.dumps(rec, indent=1)); log(rec)


def _idx_bytes(ds, name):
    st = ds.index_statistics(name); segs = st.get('segments') or st.get('indices'); b = 0
    for sg in segs:
        u = sg.get('uri')
        if u:
            b += du(Path(u).parent)
    return b, st


def default():
    import lancedb
    c = Cost('s1-default'); db = lancedb.connect(str(TABLE.parent)); tb = db.open_table('works')
    tb.create_index(vector_column_name='vector', index_type='IVF_PQ', name='ivfpq_default')
    import lance
    ds = lance.dataset(str(TABLE)); b, st = _idx_bytes(ds, 'ivfpq_default')
    rec = c.done(how=f"lancedb {lancedb.__version__}: open_table('works').create_index(vector_column_name='vector', index_type='IVF_PQ', name='ivfpq_default'), all else default", index_bytes=b,
                 stats={k: v for k, v in st.items() if k not in ('segments', 'indices')})
    (S1 / 'default.json').write_text(json.dumps(rec, indent=1, default=str)); log(rec)


def assign15():
    """GPU under the lease: exact cosine nearest of the unit 2^15 centroids, then member means (not renormalized)."""
    import torch
    from common import lease, gpu_ledger
    C = unit(np.load(QC / 'level15.npy')); R = rows(); S = np.load(STORE, mmap_mode='r'); a15 = np.empty(N, np.int32); B = 1 << 19
    sums = np.zeros((len(C), D), np.float64); cnt = np.zeros(len(C), np.int64); g = lease('assign15'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ct = torch.from_numpy(C).cuda()
        for a in range(0, N, B):
            b = min(a + B, N); o = np.argsort(R[a:b]); x = np.empty((b - a, D), np.float32); x[o] = S[R[a:b][o]]; x = unit(x); xt = torch.from_numpy(x).cuda()
            am = torch.cat([torch.argmax(xt[r:r + 65536] @ Ct.T, 1) for r in range(0, len(xt), 65536)]).cpu().numpy().astype(np.int32); a15[a:b] = am
            st = torch.zeros((len(C), D), dtype=torch.float64, device='cuda'); st.index_add_(0, torch.from_numpy(am.astype(np.int64)).cuda(), xt.double()); sums += st.cpu().numpy()
            cnt += np.bincount(am, minlength=len(C))
        sec = time.monotonic() - t
    finally:
        g.release()
    gpu_ledger('assign15', sec, 'exact nearest 2^15 for 18.27M rows + member sums')
    M = (sums / np.maximum(cnt, 1)[:, None]).astype(np.float32); M[cnt == 0] = C[cnt == 0]
    np.save(S1 / 'assign15.i32.npy', a15); np.save(S1 / 'level15-mean.f32.npy', M); np.save(S1 / 'level15-count.i64.npy', cnt)
    rec = dict(gpu_s=sec, empty=int((cnt == 0).sum()), size=dict(min=int(cnt.min()), median=float(np.median(cnt)), max=int(cnt.max())), mean_norm_median=float(np.median(np.linalg.norm(M, axis=1))))
    (S1 / 'assign15.json').write_text(json.dumps(rec, indent=1)); log(rec)


CLONE = OUT / 'lance' / 'clone-ivfpq_e15.lance'


def clone():
    """A table whose data files are hard links to the main table's (no vector bytes copied), so each vector index has its own
    table and a search uses the index under test."""
    import lance, shutil
    full = lance.dataset(str(TABLE))
    if CLONE.exists():
        shutil.rmtree(CLONE)
    (CLONE / 'data').mkdir(parents=True); fa = [f.metadata for f in sorted(full.get_fragments(), key=lambda f: f.fragment_id)]
    for m in fa:
        for df in m.files:
            os.link(TABLE / 'data' / df.path, CLONE / 'data' / df.path)
    ds = lance.LanceDataset.commit(str(CLONE), lance.LanceOperation.Overwrite(full.schema, fa)); assert ds.count_rows() == N
    assert (ds.to_table(columns=['i'])['i'].to_numpy() == np.arange(N)).all(); log('clone', ds.count_rows())


def ours():
    import lance
    os.environ['LANCE_USE_HNSW_SPEEDUP_INDEXING'] = 'disabled'   # exact row assignment (trainers-learning)
    C = np.load(S1 / 'level15-mean.f32.npy'); ds = lance.dataset(str(CLONE)); dm = json.loads((S1 / 'default.json').read_text())
    M = 48  # LanceDB's default num_sub_vectors for 768 dims (dim // 16); checked against the default index's stats in check()
    c = Cost('s1-ours'); ds.create_index('vector', 'IVF_PQ', name='ivfpq_e15', metric='l2', num_sub_vectors=M, ivf_centroids=C)
    ds = lance.dataset(str(CLONE)); b, st = _idx_bytes(ds, 'ivfpq_e15')
    rec = c.done(how=f"pylance {lance.__version__}: create_index('vector', 'IVF_PQ', name='ivfpq_e15', metric='l2', num_sub_vectors={M}, ivf_centroids=<32768 member-mean centroids>), LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled",
                 index_bytes=b, stats={k: v for k, v in st.items() if k not in ('segments', 'indices')})
    (S1 / 'ours.json').write_text(json.dumps(rec, indent=1, default=str)); log(rec)


def assign_l2():
    """GPU under the lease: Lance's own rule for given centroids, exact: argmin squared L2 from the stored (float16 -> float32)
    vector to the member-mean centroid as passed. Replaces Lance's in-build exact assignment, which ran > 66 min at 12 cores."""
    import torch
    from common import lease, gpu_ledger
    C = np.load(S1 / 'level15-mean.f32.npy'); R = rows(); S = np.load(STORE, mmap_mode='r'); out = np.empty(N, np.int32); B = 1 << 19; g = lease('assign-l2'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Ct = torch.from_numpy(C).cuda(); c2 = (Ct ** 2).sum(1)
        for a in range(0, N, B):
            b = min(a + B, N); o = np.argsort(R[a:b]); x = np.empty((b - a, D), np.float32); x[o] = S[R[a:b][o]]; xt = torch.from_numpy(x).cuda()
            out[a:b] = torch.cat([torch.argmin(c2[None] - 2 * xt[r:r + 65536] @ Ct.T, 1) for r in range(0, len(xt), 65536)]).cpu().numpy()
        sec = time.monotonic() - t
    finally:
        g.release()
    gpu_ledger('assign-l2', sec, 'exact L2 partition of 18.27M rows to the 32,768 member-mean centroids'); np.save(S1 / 'part-l2.i32.npy', out)
    (S1 / 'assign-l2.json').write_text(json.dumps(dict(gpu_s=sec, empty=int((np.bincount(out, minlength=len(C)) == 0).sum()), same_as_cosine_unit=float((out == np.load(S1 / 'assign15.i32.npy')).mean())), indent=1))


def ours_pre():
    """IVF_PQ on the clone with the 32,768 member-mean centroids and the GPU's exact partitions passed in (the trainers'
    method): Lance then trains PQ, encodes and writes, with no assignment of its own."""
    import lance, pyarrow as pa, shutil
    os.environ['LANCE_USE_HNSW_SPEEDUP_INDEXING'] = 'disabled'
    C = np.load(S1 / 'level15-mean.f32.npy'); part = np.load(S1 / 'part-l2.i32.npy'); ds = lance.dataset(str(CLONE)); fr = sorted(ds.get_fragments(), key=lambda f: f.fragment_id)
    rid = np.concatenate([(np.uint64(f.fragment_id) << np.uint64(32)) + np.arange(f.count_rows(), dtype=np.uint64) for f in fr]); ii = ds.to_table(columns=['i'])['i'].to_numpy()
    pp = OUT / 'lance' / 'parts-e15.lance'
    if pp.exists():
        shutil.rmtree(pp)
    c = Cost('s1-ours-pre'); lance.write_dataset(pa.table(dict(row_id=pa.array(rid, pa.uint64()), partition=pa.array(part[ii].astype(np.uint32), pa.uint32()))), str(pp), max_rows_per_file=1 << 30, max_rows_per_group=1 << 20)
    t0 = time.monotonic(); ds.create_index('vector', 'IVF_PQ', name='ivfpq_e15', metric='l2', num_sub_vectors=48, replace=True, ivf_centroids=C, precomputed_partition_dataset=str(pp)); bs = time.monotonic() - t0
    ds = lance.dataset(str(CLONE)); b, st = _idx_bytes(ds, 'ivfpq_e15')
    rec = c.done(how="pylance create_index('vector', 'IVF_PQ', name='ivfpq_e15', metric='l2', num_sub_vectors=48, ivf_centroids=<32768 member-mean>, precomputed_partition_dataset=<GPU exact L2 partitions>)",
                 create_index_s=bs, index_bytes=b, stats={k: v for k, v in st.items() if k not in ('segments', 'indices')}, superseded='in-build exact assignment stopped after 66 min, 13.8 core-h (unit CPU), not finished')
    (S1 / 'ours.json').write_text(json.dumps(rec, indent=1, default=str)); shutil.rmtree(pp); log(rec)


def scalar():
    import lance
    out = {}
    for tname, uri in (('main', TABLE), ('clone', CLONE)):
        for col, kind in (('year', 'BTREE'), ('field', 'BITMAP'), ('subfield', 'BITMAP'), ('topic', 'BITMAP')):
            ds = lance.dataset(str(uri)); c = Cost(f's1-scalar-{tname}-{col}'); ds.create_scalar_index(col, kind, name=f'{col}_idx', replace=True)
            ds = lance.dataset(str(uri)); b, _ = _idx_bytes(ds, f'{col}_idx'); out[f'{tname}-{col}'] = c.done(kind=kind, index_bytes=b); log(out[f'{tname}-{col}'])
    (S1 / 'scalar.json').write_text(json.dumps(out, indent=1))


def fts():
    import lancedb, lance
    c = Cost('s1-fts'); db = lancedb.connect(str(TABLE.parent)); tb = db.open_table('works'); tb.create_fts_index('title', use_tantivy=False, replace=True)
    ds = lance.dataset(str(TABLE)); names = [i['name'] for i in ds.list_indices()]; nm = [n for n in names if 'title' in n][0]; b, _ = _idx_bytes(ds, nm)
    rec = c.done(how="lancedb create_fts_index('title', use_tantivy=False)", name=nm, index_bytes=b); (S1 / 'fts.json').write_text(json.dumps(rec, indent=1)); log(rec)


def check(name):
    """Share of sampled rows whose index partition is their nearest partition centroid (exact L2 on the stored vector)."""
    import lance
    from lance.file import LanceFileReader
    ds = lance.dataset(str(CLONE if name == 'ivfpq_e15' else TABLE)); st = ds.index_statistics(name); segs = st.get('segments') or st.get('indices'); Ca = ds.centroids(index_name=name); P = len(Ca)
    C = np.asarray(Ca.flatten().to_numpy(zero_copy_only=False), np.float32).reshape(P, -1)
    fr = ds.get_fragments(); starts = {}; o = 0
    for f in fr:
        starts[f.fragment_id] = o; o += f.count_rows()
    rid_all = []; pid_all = []
    for sg in segs:
        aux = Path(sg['uri']).parent / 'auxiliary.idx'; sz = np.array([p['size'] for p in sg['partitions']], np.int64)
        r = LanceFileReader(str(aux)); rid = r.read_all(batch_size=1 << 20).to_table().column('_rowid').to_numpy(); rid_all.append(rid); pid_all.append(np.repeat(np.arange(P, dtype=np.int32), sz))
    rid = np.concatenate(rid_all); pid = np.concatenate(pid_all); phys = np.array([starts[int(x)] for x in (rid >> 32)]) if False else None
    fid = (rid >> 32).astype(np.int64); off = (rid & 0xffffffff).astype(np.int64); base = np.zeros(fid.max() + 1, np.int64)
    for k, v in starts.items():
        base[k] = v
    i = base[fid] + off; assign = np.full(N, -1, np.int32); assign[i] = pid; assert (assign >= 0).all()
    rng = np.random.default_rng(SEED); smp = np.sort(rng.choice(N, 20000, replace=False)); R = rows(); S = np.load(STORE, mmap_mode='r')
    X = np.asarray(S[R[smp]], np.float32); d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]; near = d.argmin(1)
    sizes = np.bincount(assign, minlength=P)
    rec = dict(index=name, num_partitions=P, sub_index=segs[0].get('sub_index'), share_in_nearest_partition=float((near == assign[smp]).mean()), sample=len(smp),
               dist_excess_mean=float((d[np.arange(len(smp)), assign[smp]] - d.min(1)).mean()), sizes=dict(min=int(sizes.min()), median=float(np.median(sizes)), max=int(sizes.max()), empty=int((sizes == 0).sum())),
               centroid_norm_median=float(np.median(np.linalg.norm(C, axis=1))))
    np.save(S1 / f'assign-{name}.i32.npy', assign); (S1 / f'check-{name}.json').write_text(json.dumps(rec, indent=1, default=str)); log(rec)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
