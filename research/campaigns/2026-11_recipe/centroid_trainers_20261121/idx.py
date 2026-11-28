"""Search measure (Lance env via run.sh lancex: pylance 14.0.3, LANCE_USE_HNSW_SPEEDUP_INDEXING=disabled).

  one <space> <k> <tag> <variant>    variant asis (the centroids as the trainer returned them) or mean (rescaled to the
                                     member means of the exact unit assignment of every row)

For one centroid set (seed 0): a hard-link clone of the Lance run's table (no vector bytes copied); a precomputed
partition dataset holding the exact Lance-rule partition of every row (evalg pass1 / pass2), so the trainer is the only
thing that varies; IVF_PQ, cosine, num_sub_vectors = dim / 16, ivf_centroids = the set; a check that every row sits in
the partition given (read back from auxiliary.idx); recall at 10 and 100 against our exact truth (the first 500
development queries, one at a time; MONET drops the query's own row) over nprobes 4 to 256 with refine 20; then the clone
(index included) is deleted. OUT/search/<space>/k<k>/<tag>.<variant>.json
"""
import json, os, shutil, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ct import OUT, LM, Cost, log, space, sd  # noqa: E402

NQS = 2000
NPROBES = (4, 16, 64, 256)
MODES = (('k10_refine20', 10, 20), ('k10_norefine', 10, None), ('k100_refine20_old', 100, 20))   # the last reranks 2,000 rows: kept, labelled


def frag_starts(ds):
    fr = sorted(ds.get_fragments(), key=lambda f: f.fragment_id); ids = [f.fragment_id for f in fr]; cnt = [f.metadata.physical_rows for f in fr]
    st = np.zeros(max(ids) + 1, np.int64) - 1; acc = 0
    for i, c in zip(ids, cnt):
        st[i] = acc; acc += c
    return st, ids, cnt


def rowid_to_phys(rid, fs):
    rid = np.asarray(rid, np.uint64); f = (rid >> np.uint64(32)).astype(np.int64); o = (rid & np.uint64(0xffffffff)).astype(np.int64); assert (fs[f] >= 0).all(); return fs[f] + o


def clone(s, name):
    import lance
    full = lance.dataset(str(LM / 'tables' / f'{s}.lance')); g = OUT / 'tables' / f'{s}-{name}.lance'
    if g.exists():
        shutil.rmtree(g)
    (g / 'data').mkdir(parents=True); fa = [f.metadata for f in sorted(full.get_fragments(), key=lambda f: f.fragment_id)]
    for m in fa:
        for df in m.files:
            os.link(LM / 'tables' / f'{s}.lance' / 'data' / df.path, g / 'data' / df.path)
    ds = lance.LanceDataset.commit(str(g), lance.LanceOperation.Overwrite(full.schema, fa))
    order = np.load(LM / 'tables' / f'{s}.order.npy'); rows = ds.to_table(columns=['row'])['row'].to_numpy(); assert np.array_equal(rows, order); return g, ds, order


def one(s, k, tag, variant):
    import lance, pyarrow as pa
    from lance.file import LanceFileReader
    k = int(k); d = OUT / 'cents' / s / f'k{k}' / f'{tag}.s0'; res_p = sd('search', s, f'k{k}') / f'{tag}.{variant}.json'
    if res_p.exists():
        print('done'); return
    C = np.load(d / ('centroids.f32.npy' if variant == 'asis' else 'centroids-mean.f32.npy')).astype(np.float32); part = np.load(d / f'part-{variant}.i32.npy')
    sp = space(s); assert C.shape == (k, sp.dim) and len(part) == sp.n and part.min() >= 0 and part.max() < k
    name = f'ct-k{k}-{tag}-{variant}'; c = Cost(f'idx-{s}-{name}')
    g, ds, order = clone(s, name); fs, ids, cnt = frag_starts(ds)
    # precomputed partitions: one fragment, one file, (row_id uint64, partition uint32) for every physical row
    rid = np.concatenate([(np.uint64(f) << np.uint64(32)) + np.arange(n, dtype=np.uint64) for f, n in zip(ids, cnt)])
    pp = OUT / 'tables' / f'{s}-{name}.parts.lance'
    if pp.exists():
        shutil.rmtree(pp)
    lance.write_dataset(pa.table(dict(row_id=pa.array(rid, pa.uint64()), partition=pa.array(part[order].astype(np.uint32), pa.uint32()))), str(pp), max_rows_per_file=1 << 30, max_rows_per_group=1 << 20)
    shared = OUT / 'search' / s / f'k{k}' / 'pq-codebook.f32.npy'; kw = {}
    # passing pq_codebook (M, 256, dim/M) back in with precomputed partitions panicked in pylance 14.0.3
    # (arrow cast.rs 'primitive array', 2026-11-22), so every index trains its own PQ codebook: unmeasured variance
    t0 = time.monotonic()
    ds.create_index('vector', 'IVF_PQ', name='ct', metric='cosine', num_sub_vectors=sp.dim // 16, replace=True, ivf_centroids=C, precomputed_partition_dataset=str(pp), **kw)
    build_s = time.monotonic() - t0; log('built', s, name, round(build_s), 's', 'shared codebook' if kw else 'codebook trained here')
    st = ds.index_statistics('ct'); seg = (st['segments'] if 'segments' in st else st['indices'])[0]; sz = np.array([p['size'] for p in seg['partitions']], np.int64)
    aux = Path(seg['uri']).parent / 'auxiliary.idx'; ib = sum(p.stat().st_size for p in aux.parent.iterdir() if p.is_file())
    rd = LanceFileReader(str(aux)); t = rd.read_all(batch_size=1 << 20).to_table(); r = t['_rowid'].to_numpy(); assert len(r) == sp.n == sz.sum()
    got = np.repeat(np.arange(k, dtype=np.int32), sz); rows = order[rowid_to_phys(r, fs)]; mism = int((part[rows] != got).sum())
    Cl = np.asarray(ds.centroids(index_name='ct').flatten().to_numpy(zero_copy_only=False), np.float32).reshape(k, -1); same_c = float(np.abs(Cl - C).max())
    log('partition check', s, name, 'mismatches', mism, 'centroid max diff', same_c)
    assert mism == 0, f'{mism} rows not in their precomputed partition'
    from lm_export import codebook
    np.save(res_p.with_suffix('.codebook.npy'), codebook(rd, seg))          # kept for later checks (small)
    T = np.asarray(sp.truth()[:NQS, :100]); Q = sp.queries()[:NQS]; qr = sp.query_rows(); res = []; per = {}

    def run(qs, kk, **kw2):
        got = []; lat = []
        for i, q in qs:
            kq = kk + (1 if qr is not None else 0); t1 = time.perf_counter()
            tb = ds.scanner(columns=['row'], nearest=dict(column='vector', q=q, k=kq, **kw2)).to_table(); lat.append(time.perf_counter() - t1); rr = tb['row'].to_numpy()
            if qr is not None:
                rr = rr[rr != qr[i]]
            got.append(rr[:kk])
        return got, np.array(lat)
    for mode, kk, rf in MODES:
        for npb in NPROBES:
            kw2 = dict(nprobes=npb) | (dict(refine_factor=rf) if rf else {})
            run(list(enumerate(Q[:20])), kk, **kw2)               # warm this setting
            got, lat = run(list(enumerate(Q)), kk, **kw2)
            r10 = np.array([len(set(a[:10]) & set(b[:10])) / 10 for a, b in zip(got, T)], np.float32); per[f'{mode}_np{npb}'] = r10
            res.append(dict(mode=mode, limit=kk, refine_factor=rf, nprobes=npb, recall10=float(r10.mean()),
                            recall100=float(np.mean([len(set(a) & set(b)) / 100 for a, b in zip(got, T)])) if kk == 100 else None,
                            latency_ms_p50=1000 * float(np.median(lat)), latency_ms_p95=1000 * float(np.quantile(lat, .95)), latency_ms_mean=1000 * float(lat.mean())))
            log('recall', s, name, json.dumps(res[-1]))
    np.savez(res_p.with_suffix('.npz'), **per)
    rec = dict(space=s, k=k, tag=tag, variant=variant, queries=NQS, build_s=build_s, index_bytes=ib, partition_mismatches=mism, centroids_in_index_max_abs_diff=same_c,
               pq_codebook='trained by this build (sharing one codebook panicked in pylance 14.0.3; refit variance unmeasured)',
               lance_threads=os.environ.get('LANCE_CPU_THREADS'), largest=int(sz.max()), empty=int((sz == 0).sum()), results=res, cost={x: v for x, v in c.done(write=False).items() if x != 'tag'})
    res_p.write_text(json.dumps(rec, indent=1))
    from ct import ledger
    ledger('cpu-ledger.jsonl', dict(rec['cost'], tag=f'idx-{s}-{name}'))
    shutil.rmtree(g); shutil.rmtree(pp); log('dropped', g.name, 'index bytes freed', ib)


def queue(fname):
    for line in Path(fname).read_text().splitlines():
        w = line.split()
        if w and not w[0].startswith('#'):
            one(*w)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
