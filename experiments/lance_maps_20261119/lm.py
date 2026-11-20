"""Lance side of the plan (run in the pinned Lance env: OUT/env, pylance 14.0.3, lancedb 0.41.0).

  table <space>                     write the Lance table: columns row (our population position, int64) and vector
                                    (float16); physical order = growth half A then half B, 2^20-row fragments
  index <space> <kind> <tag>        build an index and export what it holds (kinds below)
  export <space> <tag>              re-export an existing index
  growtable <space>                 the half-A table by hard links (no vector bytes copied)

Index kinds:
  default    lancedb.create_index(metric='cosine'), everything else default (the index a customer would have)
  p32k       pylance IVF_PQ cosine, num_partitions=32768, num_sub_vectors=dim/16, Lance's own k-means
  e32k       the same with ivf_centroids = our e-means 2^15 centroids (wiki: L2 level15; MONET: M1 levels/15)
  hnswsq / rq   IVF_HNSW_SQ / IVF_RQ, cosine, defaults (lancedb)

Export (OUT/idx/<space>/<tag>/): centroids.f32.npy, sizes.i64.npy, assign.i32.npy (partition of every row, our row
order), pq.u8.npy (PQ code of every row, our row order), codebook.f32.npy (num_sub_vectors, 256, sub_dim), stats.json,
build.json (time, CPU, memory, bytes), checks.json (row-id round trip, assignment vs nearest centroid, PQ decode).
"""
import json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import pyarrow as pa
import lance

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, Cost, log, sd, space, halves, unit, SEED  # noqa: E402

FRAG = 1 << 20


def turi(s):
    return OUT / 'tables' / f'{s}.lance'


# ---------------------------------------------------------------- tables
def table(s):
    sp = space(s); uri = turi(s)
    if (OUT / 'tables' / f'{s}.json').exists():
        print('done'); return
    if uri.exists():
        shutil.rmtree(uri)
    (OUT / 'tables').mkdir(exist_ok=True); A, B = halves(sp.n); c = Cost(f'table-{s}')
    schema = pa.schema([pa.field('row', pa.int64()), pa.field('vector', pa.list_(pa.float16(), sp.dim))])

    def batches(idx):
        for a in range(0, len(idx), 65536):
            pos = idx[a:a + 65536]; X = sp.take(pos); assert X.shape == (len(pos), sp.dim) and np.isfinite(X).all()
            yield pa.record_batch([pa.array(pos.astype(np.int64)), pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1)), sp.dim)], schema=schema)
    lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches(A)), str(uri), schema, mode='create', max_rows_per_file=FRAG)
    ta = time.monotonic() - c.t0
    ds = lance.write_dataset(pa.RecordBatchReader.from_batches(schema, batches(B)), str(uri), schema, mode='append', max_rows_per_file=FRAG)
    fr = ds.get_fragments(); nA = sum(f.count_rows() for f in fr if f.fragment_id < (len(A) + FRAG - 1) // FRAG)
    assert ds.count_rows() == sp.n and nA == len(A), (ds.count_rows(), nA)
    # row-id round trip on a sample: _rowid -> physical position -> row == stored row
    order = np.r_[A, B]; fs = frag_starts(ds); t = ds.to_table(columns=['row'], with_row_id=True)
    rid = t['_rowid'].to_numpy(); row = t['row'].to_numpy(); assert np.array_equal(order[rowid_to_phys(rid, fs)], row) and np.array_equal(row, order)
    np.save(OUT / 'tables' / f'{s}.order.npy', order)
    nbytes = sum(p.stat().st_size for p in uri.rglob('*') if p.is_file())
    rec = dict(space=s, rows=sp.n, dim=sp.dim, dtype='float16', fragments=len(fr), half_a_rows=len(A), half_a_fragments=int((len(A) + FRAG - 1) // FRAG), bytes=nbytes,
               half_a_write_s=ta, row_id_round_trip='every row: _rowid -> (fragment start + offset) -> order[] == stored row', **c.done(bytes_table=nbytes, passes=1))
    (OUT / 'tables' / f'{s}.json').write_text(json.dumps(rec, indent=1)); log('table', rec)


def frag_starts(ds):
    fr = sorted(ds.get_fragments(), key=lambda f: f.fragment_id); ids = [f.fragment_id for f in fr]; cnt = [f.metadata.physical_rows for f in fr]
    st = np.zeros(max(ids) + 1, np.int64) - 1; acc = 0
    for i, c in zip(ids, cnt):
        st[i] = acc; acc += c
    return st


def rowid_to_phys(rid, fs):
    rid = np.asarray(rid, np.uint64); f = (rid >> np.uint64(32)).astype(np.int64); o = (rid & np.uint64(0xffffffff)).astype(np.int64)
    assert (fs[f] >= 0).all(); return fs[f] + o


# ---------------------------------------------------------------- indexes
def our_centroids(s):
    from common import WIKI, MONET
    p = WIKI / 'level15' / 'centroids.npy' if s.startswith('wiki') else (OUT / 'fits' / 'laion' / 'k2^15' / 'centroids.npy' if s == 'laion' else MONET / 'levels' / '15' / 'centroids.npy')
    return np.load(p).astype(np.float32)


def index(s, kind, tag, uri=None):
    """Build (replace) the index named `tag` and export it."""
    cl = uri; uri = curi(s, cl) if cl else turi(s); sp = space(s); dim = sp.dim; c = Cost(f'index-{s}-{tag}')
    kw = {}
    if kind in ('default', 'hnswsq', 'rq'):
        import lancedb
        db = lancedb.connect(str(uri.parent)); tb = db.open_table(uri.stem)
        it = {'default': 'IVF_PQ', 'hnswsq': 'IVF_HNSW_SQ', 'rq': 'IVF_RQ'}[kind]
        how = f"lancedb {lancedb.__version__}: open_table('{uri.stem}').create_index(metric='cosine', vector_column_name='vector', index_type='{it}', name='{tag}'), everything else default"
        tb.create_index(metric='cosine', vector_column_name='vector', index_type=it, name=tag, replace=True)
    else:
        ds = lance.dataset(str(uri))
        if kind == 'p32k':
            kw = dict(num_partitions=32768)
        elif kind == 'e32k':
            C = our_centroids(s); kw = dict(ivf_centroids=C)
        elif kind.startswith('given:'):                  # centroids from a file (P4 retrain-with-old-centroids)
            kw = dict(ivf_centroids=np.load(kind[6:]).astype(np.float32))
        else:
            raise KeyError(kind)
        how = f"pylance {lance.__version__}: create_index('vector', 'IVF_PQ', metric='cosine', num_sub_vectors={dim // 16}, name='{tag}', " + ', '.join(f'{k}=' + (f'<{v.shape} array>' if hasattr(v, 'shape') else str(v)) for k, v in kw.items()) + ')'
        ds.create_index('vector', 'IVF_PQ', name=tag, metric='cosine', num_sub_vectors=dim // 16, replace=True, **kw)
    build = c.done(ledger=False); log('built', s, tag, build['wall_s'], 's')
    out = sd('idx', s, tag); rec = export(s, tag, cl, out)
    build.update(kind=kind, how=how, index_bytes=rec['index_bytes'], num_partitions=rec['num_partitions'])
    (out / 'build.json').write_text(json.dumps(build, indent=1))
    with open(OUT / 'cpu-ledger.jsonl', 'a') as f:
        f.write(json.dumps(dict(build, tag=f'index-{s}-{tag}')) + '\n')
    log('index', s, tag, json.dumps({k: build[k] for k in ('wall_s', 'cpu_core_h', 'peak_rss_gib', 'index_bytes', 'num_partitions')}))


def _pb_tensor(buf):
    """lance pb Tensor: 1 data_type (varint), 2 shape (packed varints), 3 data (bytes)."""
    b = bytes(buf); i = 0; out = {}

    def varint():
        nonlocal i
        v = 0; sh = 0
        while True:
            x = b[i]; i += 1; v |= (x & 0x7f) << sh; sh += 7
            if not x & 0x80:
                return v
    while i < len(b):
        key = varint(); f, wt = key >> 3, key & 7
        if wt == 0:
            out[f] = varint()
        elif wt == 2:
            ln = varint(); out.setdefault(f, []).append(b[i:i + ln]); i += ln
        else:
            raise ValueError(wt)
    shape = []
    j = 0; sb = out[2][0]
    while j < len(sb):
        v = 0; sh = 0
        while True:
            x = sb[j]; j += 1; v |= (x & 0x7f) << sh; sh += 7
            if not x & 0x80:
                break
        shape.append(v)
    return out.get(1, 0), shape, out[3][0]


def export(s, tag, uri=None, out=None):
    from lance.file import LanceFileReader
    uri = curi(s, uri) if uri else turi(s); out = sd('idx', s, out) if isinstance(out, str) else (out or sd('idx', s, tag)); ds = lance.dataset(str(uri)); c = Cost(f'export-{s}-{tag}')
    st = ds.index_statistics(tag); segs = st['segments'] if 'segments' in st else st['indices']
    order = ds.to_table(columns=['row'])['row'].to_numpy()   # our row of each physical position of this table (clones included)
    fs = frag_starts(ds); n = ds.count_rows(); Ca = ds.centroids(index_name=tag); P = len(Ca)
    C = np.asarray(Ca.flatten().to_numpy(zero_copy_only=False), np.float32).reshape(P, -1); nall = space(s).n; assign = np.full(nall, -1, np.int32); pq = None; cb = None; seg_of = np.full(nall, -1, np.int16)
    sizes = np.zeros(P, np.int64); ib = 0; info = []
    for si, sg in enumerate(segs):
        idxf = Path(sg['uri']); aux = idxf.parent / 'auxiliary.idx'; ib += sum(p.stat().st_size for p in idxf.parent.iterdir() if p.is_file())
        sz = np.array([p['size'] for p in sg['partitions']], np.int64); assert len(sz) == P, (len(sz), P); sizes += sz
        r = LanceFileReader(str(aux)); t = r.read_all(batch_size=1 << 20).to_table(); rid = t['_rowid'].to_numpy(); assert len(rid) == sz.sum()
        rows = order[rowid_to_phys(rid, fs)]; pid = np.repeat(np.arange(P, dtype=np.int32), sz)
        assert (assign[rows] == -1).all(), 'a row in two segments'; assign[rows] = pid; seg_of[rows] = si
        sub = sg.get('sub_index', {}); info.append(dict(uuid=sg['uuid'], rows=int(sz.sum()), sub_index=sub, index_type=sg.get('index_type')))
        if '__pq_code' in t.column_names:
            M = sub['num_sub_vectors']; flat = t['__pq_code'].combine_chunks().values.to_numpy(zero_copy_only=False).astype(np.uint8)
            if sub.get('transposed'):
                codes = np.empty((len(rid), M), np.uint8); o = 0
                for p_, k in enumerate(sz):
                    if k:
                        codes[o:o + k] = flat[o * M:(o + k) * M].reshape(M, k).T
                    o += k
            else:
                codes = flat.reshape(-1, M)
            if pq is None:
                pq = np.zeros((len(assign), M), np.uint8)
            pq[rows] = codes
            meta = json.loads(json.loads(r.metadata().schema.metadata[b'storage_metadata'].decode())[0]); dt, shape, data = _pb_tensor(r.read_global_buffer(meta['codebook_position']))
            dtype = {0: np.uint8, 1: np.float16, 2: np.float32, 3: np.float64}.get(dt, np.float32)  # pb DataType; checked by the decode test below
            # the tensor is labelled (256, dim) but laid out sub-vector major: code c of sub-vector m at flat [(m*256 + c)*ds:...]
            # (found by decoding: this layout gives residual cosine ~0.66 on wiki2m, every other layout ~0)
            cbx = np.frombuffer(data, dtype).astype(np.float32).reshape(M, 256, -1).copy(); cb = cbx if cb is None else cb; info[-1]['codebook'] = dict(dtype=int(dt), shape=shape, layout='(M, 256, dim/M)')
    assert (assign >= 0).sum() == n and (assign[order] >= 0).all(), 'not every row assigned'
    np.save(out / 'centroids.f32.npy', C); np.save(out / 'sizes.i64.npy', sizes); np.save(out / 'assign.i32.npy', assign)
    if len(segs) > 1:
        np.save(out / 'segment.i16.npy', seg_of)
    if pq is not None:
        np.save(out / 'pq.u8.npy', pq); np.save(out / 'codebook.f32.npy', cb)
    stats = {k: v for k, v in st.items() if k not in ('indices', 'segments')}; stats['segments'] = info
    (out / 'stats.json').write_text(json.dumps(stats, indent=1, default=str))
    # checks on a sample of rows: Lance's partition vs the nearest centroid of the normalized vector (L2, as the builder
    # does for cosine), and the PQ decode (centroid + codebook) against the normalized vector
    sp = space(s); rng = np.random.default_rng(SEED); smp = np.sort(rng.choice(np.flatnonzero(assign >= 0), min(20000, n), replace=False))
    X = unit(sp.take(smp)); d = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]; near = d.argmin(1)
    chk = dict(sample=len(smp), lance_partition_is_nearest_centroid=float((near == assign[smp]).mean()),
               lance_partition_dist_excess_mean=float((d[np.arange(len(smp)), assign[smp]] - d.min(1)).mean()), centroid_norm_median=float(np.median(np.linalg.norm(C, axis=1))))
    if pq is not None:
        M = pq.shape[1]; dec = C[assign[smp]] + cb[np.arange(M)[None, :], pq[smp]].reshape(len(smp), -1)
        cos = (unit(dec) * X).sum(1); chk.update(pq_decode_cosine_median=float(np.median(cos)), pq_decode_cosine_p05=float(np.quantile(cos, .05)),
                                                residual_only_cosine_median=float(np.median((unit(cb[np.arange(M)[None, :], pq[smp]].reshape(len(smp), -1)) * unit(X - C[assign[smp]])).sum(1))))
    rec = dict(index=tag, num_partitions=P, sizes=dict(min=int(sizes.min()), median=float(np.median(sizes)), mean=float(sizes.mean()), max=int(sizes.max()),
               over_4x_8192=int((sizes > 4 * 8192).sum()), under_quarter_8192=int((sizes < 2048).sum()), empty=int((sizes == 0).sum())), segments=len(segs), index_bytes=ib, checks=chk, **c.done(ledger=False))
    (out / 'checks.json').write_text(json.dumps(rec, indent=1)); log('export', s, tag, json.dumps(rec)[:1500]); return rec


# ---------------------------------------------------------------- clones by hard links (no vector bytes copied)
def curi(s, name):
    return OUT / 'tables' / f'{s}-{name}.lance'


def clone(s, name, half=None):
    """OUT/tables/<s>-<name>.lance: a table whose data files are hard links to the full table's (one index per clone, so a
    search uses the index under test). half='A': only half A's fragments (the growth start)."""
    full = lance.dataset(str(turi(s))); g = curi(s, name)
    if g.exists():
        shutil.rmtree(g)
    (g / 'data').mkdir(parents=True); fr = sorted(full.get_fragments(), key=lambda f: f.fragment_id); fa = [f.metadata for f in fr]
    if half == 'A':
        A, _ = halves(space(s).n); fa = fa[:(len(A) + FRAG - 1) // FRAG]
    for m in fa:
        for df in m.files:
            os.link(turi(s) / 'data' / df.path, g / 'data' / df.path)
    ds = lance.LanceDataset.commit(str(g), lance.LanceOperation.Overwrite(full.schema, fa))
    want = halves(space(s).n)[0] if half == 'A' else np.load(OUT / 'tables' / f'{s}.order.npy')
    rows = ds.to_table(columns=['row'])['row'].to_numpy(); assert np.array_equal(rows, want); log('clone', s, name, ds.count_rows(), 'rows')


def growappend(s, name='grow'):
    """Append half B's fragments (hard links) to the half-A clone: one Append commit."""
    full = lance.dataset(str(turi(s))); g = curi(s, name); A, B = halves(space(s).n); nA = (len(A) + FRAG - 1) // FRAG
    fr = sorted(full.get_fragments(), key=lambda f: f.fragment_id); fb = [f.metadata for f in fr[nA:]]
    for m in fb:
        for df in m.files:
            if not (g / 'data' / df.path).exists():
                os.link(turi(s) / 'data' / df.path, g / 'data' / df.path)
    ds = lance.dataset(str(g)); ds = lance.LanceDataset.commit(str(g), lance.LanceOperation.Append(fb), read_version=ds.version)
    assert ds.count_rows() == len(A) + len(B); rows = ds.to_table(columns=['row'])['row'].to_numpy(); assert np.array_equal(rows, np.r_[A, B]); log('growappend', s, ds.count_rows(), 'rows, version', ds.version)


def check_reader(s, tag, uri=None):
    """Cross-check the export against Lance's documented VectorIndexReader.read_partition on 20 partitions."""
    from lance.dataset import VectorIndexReader
    uri = curi(s, uri) if uri else turi(s); ds = lance.dataset(str(uri)); rd = VectorIndexReader(ds, tag); A = np.load(OUT / 'idx' / s / tag / 'assign.i32.npy')
    order = ds.to_table(columns=['row'])['row'].to_numpy(); fs = frag_starts(ds); rng = np.random.default_rng(1); bad = 0
    for p in rng.choice(rd.num_partitions(), 20, replace=False):
        rid = rd.read_partition(int(p))['_rowid'].to_numpy(); rows = order[rowid_to_phys(rid, fs)]; bad += int((A[rows] != p).sum()) + abs(len(rows) - int((A == p).sum()))
    log('check_reader', s, tag, 'mismatches', bad); assert bad == 0
    return bad


# ---------------------------------------------------------------- P4: growth on the half-A clone
def _match(Cn, Co):
    """each new centroid's nearest old centroid (cosine of unit centroids) and that cosine"""
    U = unit(Cn); V = unit(Co); m = np.empty(len(U), np.int64); cs = np.empty(len(U), np.float32)
    for a in range(0, len(U), 4096):
        sm = U[a:a + 4096] @ V.T; m[a:a + 4096] = sm.argmax(1); cs[a:a + 4096] = sm.max(1)
    return m, cs


def grow_opt(s, tag='g_half', clone='grow'):
    """optimize_indices() after the append (no retrain); export as g_opt; what changed for the old rows."""
    uri = curi(s, clone); ds = lance.dataset(str(uri)); c = Cost(f'p4-optimize-{s}')
    ds.optimize.optimize_indices(); build = c.done(ledger=False); r = export(s, tag, clone, 'g_opt')
    d0, d1 = OUT / 'idx' / s / tag, OUT / 'idx' / s / 'g_opt'; A0 = np.load(d0 / 'assign.i32.npy'); A1 = np.load(d1 / 'assign.i32.npy'); C0 = np.load(d0 / 'centroids.f32.npy'); C1 = np.load(d1 / 'centroids.f32.npy')
    old = A0 >= 0; same_model = C0.shape == C1.shape and np.allclose(C0, C1)
    rec = dict(space=s, optimize=build, partitions_before=len(C0), partitions_after=len(C1), same_centroids=bool(same_model), segments=r['segments'],
               old_rows=int(old.sum()), new_rows=int(((A1 >= 0) & ~old).sum()), sizes_before=json.loads((d0 / 'checks.json').read_text())['sizes'], sizes_after=r['sizes'])
    if same_model:
        rec['old_rows_changed_partition'] = int((A1[old] != A0[old]).sum())
    else:
        m, cs = _match(C1, C0); rec['old_rows_changed_partition_matched'] = int((m[A1[old]] != A0[old]).sum()); rec['new_centroids_far_from_old'] = int((cs < .999).sum())
    (d1 / 'growth.json').write_text(json.dumps(rec, indent=1)); log('grow_opt', json.dumps(rec)[:1500])
    with open(OUT / 'cpu-ledger.jsonl', 'a') as f:
        f.write(json.dumps(dict(build, tag=f'p4-optimize-{s}')) + '\n')


def grow_retrain(s, tag='g_half', clone='grow'):
    """optimize_indices(retrain=True), then an index built with the pre-retrain centroids passed back in (given)."""
    uri = curi(s, clone); ds = lance.dataset(str(uri)); c = Cost(f'p4-retrain-{s}')
    ds.optimize.optimize_indices(retrain=True); build = c.done(); export(s, tag, clone, 'g_retrain')
    d1, d2 = OUT / 'idx' / s / 'g_opt', OUT / 'idx' / s / 'g_retrain'; A1 = np.load(d1 / 'assign.i32.npy'); A2 = np.load(d2 / 'assign.i32.npy'); C1 = np.load(d1 / 'centroids.f32.npy'); C2 = np.load(d2 / 'centroids.f32.npy')
    m, cs = _match(C2, C1); live = A1 >= 0
    rec = dict(space=s, retrain=build, partitions=len(C2), rows_changed_partition_matched=float((m[A2[live]] != A1[live]).mean()),
               retrained_to_nearest_old_cosine=dict(median=float(np.median(cs)), p05=float(np.quantile(cs, .05)), min=float(cs.min())), old_centroids_without_a_close_new=int((np.bincount(m, minlength=len(C1)) == 0).sum()))
    (d2 / 'growth.json').write_text(json.dumps(rec, indent=1)); log('grow_retrain', json.dumps(rec)[:1500])


def grow_given(s, tag='g_half', clone='grow'):
    uri = curi(s, clone); d1, d2 = OUT / 'idx' / s / 'g_opt', OUT / 'idx' / s / 'g_retrain'; A1 = np.load(d1 / 'assign.i32.npy'); C1 = np.load(d1 / 'centroids.f32.npy'); live = A1 >= 0
    rec = json.loads((d2 / 'growth.json').read_text())
    c2 = Cost(f'p4-given-{s}'); np.save(OUT / 'idx' / s / 'g_opt' / 'centroids-given.npy', C1)
    ds = lance.dataset(str(uri)); ds.create_index('vector', 'IVF_PQ', name=tag, metric='cosine', num_sub_vectors=space(s).dim // 16, replace=True, ivf_centroids=C1)
    rec['given'] = c2.done(); export(s, tag, clone, 'g_given'); A3 = np.load(OUT / 'idx' / s / 'g_given' / 'assign.i32.npy')
    rec['given_rows_changed_partition'] = float((A3[live] != A1[live]).mean())
    (d2 / 'growth.json').write_text(json.dumps(rec, indent=1)); log('grow_retrain', json.dumps(rec)[:1500])

# ---------------------------------------------------------------- exact (index-bypassed) search against our truth
def exactcheck(s, nq=1000, batch=100):
    """Lance's flat search (use_index=False, batch query path) on the first `nq` development queries against our exact
    truth (the first 100 of each query's true top 0.1%, own row excluded on MONET)."""
    nq = int(nq); batch = int(batch); sp = space(s); Q = sp.queries()[:nq]; T = np.asarray(sp.truth()[:nq, :100]); qr = sp.query_rows()
    ds = lance.dataset(str(turi(s))); c = Cost(f'exactcheck-{s}'); got = np.zeros((nq, 100), np.int64); dist = np.zeros((nq, 100), np.float32); lat = []
    for a in range(0, nq, batch):
        t = time.monotonic(); tb = ds.to_table(columns=['row'], nearest=dict(column='vector', q=Q[a:a + batch], k=101, use_index=False)); lat.append(time.monotonic() - t)
        qi = tb['query_index'].to_numpy(); rw = tb['row'].to_numpy(); dd = tb['_distance'].to_numpy()
        for j in range(min(batch, nq - a)):
            m = qi == j; r = rw[m]; e = dd[m]
            if qr is not None:
                keep = r != qr[a + j]; r = r[keep]; e = e[keep]
            got[a + j] = r[:100]; dist[a + j] = e[:100]
        log('exactcheck', s, a + batch, nq, round(lat[-1], 1), 's')
    ov10 = np.mean([len(set(g[:10]) & set(t[:10])) / 10 for g, t in zip(got, T)]); ov100 = np.mean([len(set(g) & set(t)) / 100 for g, t in zip(got, T)])
    X = unit(sp.take(np.sort(np.unique(got[:50].ravel())))); u = np.sort(np.unique(got[:50].ravel())); pos = {int(r): i for i, r in enumerate(u)}
    ours = np.array([[1 - float(X[pos[int(r)]] @ Q[i]) for r in got[i]] for i in range(min(50, nq))])
    rec = dict(space=s, queries=nq, k=100, overlap_at_10=float(ov10), overlap_at_100=float(ov100), exact_rows_equal_share=float((got == T).mean()),
               distance_is_2x_one_minus_cos_max_err=float(np.abs(dist[:len(ours)] - 2 * ours).max()), seconds_per_query=float(sum(lat) / nq), **c.done())
    sd('p0'); (OUT / 'p0' / f'exactcheck-{s}.json').write_text(json.dumps(rec, indent=1)); np.save(OUT / 'p0' / f'exactcheck-{s}-rows.npy', got); log('exactcheck', rec)


def meancent(s, idx='ivfpq_e32k'):
    """Mean (not unit) vectors of each partition's rows under index `idx` (one pass over the vectors): our e-means
    centroids rescaled to the radius Lance's own cosine centroids have, so PQ residuals carry no radial offset."""
    sp = space(s); A = np.load(OUT / 'idx' / s / idx / 'assign.i32.npy'); P = len(np.load(OUT / 'idx' / s / idx / 'centroids.f32.npy')); c = Cost(f'meancent-{s}')
    S = np.zeros((P, sp.dim)); cnt = np.bincount(A, minlength=P)
    for a in range(0, sp.n, 1 << 20):
        b = min(sp.n, a + (1 << 20)); X = unit(sp.take(np.arange(a, b))); L = A[a:b]; o = np.argsort(L, kind='stable'); u, st = np.unique(L[o], return_index=True)
        S[u] += np.add.reduceat(X[o].astype(np.float64), st, axis=0)
    C0 = np.load(OUT / 'idx' / s / idx / 'centroids.f32.npy'); M = np.where(cnt[:, None] > 0, S / np.maximum(cnt, 1)[:, None], C0 * 0.5).astype(np.float32)
    np.save(OUT / 'idx' / s / idx / 'centroids-mean.npy', M); rec = dict(norm_median=float(np.median(np.linalg.norm(M, axis=1))), cos_to_unit_median=float(np.median((unit(M) * unit(C0)).sum(1))), **c.done(passes=1))
    (OUT / 'idx' / s / idx / 'centroids-mean.json').write_text(json.dumps(rec, indent=1)); log('meancent', rec)


def drop(s, name):
    """Delete a hard-link clone after its measurements (frees only its own index files)."""
    g = curi(s, name); nb = sum(p.stat().st_size for p in (g / '_indices').rglob('*') if p.is_file()) if (g / '_indices').exists() else 0
    shutil.rmtree(g); log('drop', s, name, 'index bytes freed', nb)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
