"""P5: lookup as search (Lance env). Recall at 10 and 100 against bytes read, rows reranked and CPU latency per query.

  lance <space> <table> <idxname> <sweep>   Lance's own search on one table (or hard-link clone) holding one vector index.
                                            sweep: 'pq' (nprobes x refine_factor), 'hnsw' (ef), 'rq' (nprobes x refine)
  cent <space> <kind> <arg>                 our centroid lookup returning rows: the members of the nearest centroids,
                                            reranked by their stored vectors (read with Lance take).
                                            kind 'global': wiki L2 2^20 / MONET M1 2^18 (every row in its nearest
                                            fine centroid); 'p2': P2's arm (<arg> = p2 dir): query -> nearest partitions ->
                                            their fine centroids -> members
Truth: wiki and MONET our exact top 100 (population positions; MONET drops the query's own row). Queries: the first
NQS development queries, one at a time, LANCE_CPU_THREADS threads. OUT/p5/<space>/<name>.json
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, Cost, log, sd, space, unit, WIKI, MONET  # noqa: E402

NQS = int(os.environ.get('LM_NQS', '500'))


def truth(s, nq, subset=None):
    """subset 'A': the growth half only (the exact top 100 within it = the first 100 of the full list that fall in it)"""
    sp = space(s)
    if subset == 'A':
        from common import halves
        A, _ = halves(sp.n); inA = np.zeros(sp.n, bool); inA[A] = True; full = np.asarray(sp.truth()[:nq]); T = np.array([r[inA[r]][:100] for r in full])
    elif s == 'laion':
        T = sp.gold()[:nq, :100]                      # the SISAP public gold standard (0-based)
    else:
        T = np.asarray(sp.truth()[:nq, :100])
    return sp, sp.queries()[:nq], T, sp.query_rows()


def recall(got, T, k):
    return float(np.mean([len(set(g[:k]) & set(t[:k])) / k for g, t in zip(got, T)]))


def run_lance(ds, Q, qr, k, **nearest):
    import pyarrow as pa
    got = []; lat = []; br = []; io = []
    for i, q in enumerate(Q):
        st = {}
        def cb(x):
            st['b'] = x.bytes_read; st['io'] = x.iops
        kk = k + (1 if qr is not None else 0); t = time.perf_counter()
        tb = ds.scanner(columns=['row'], nearest=dict(column='vector', q=q, k=kk, **nearest), scan_stats_callback=cb).to_table(); lat.append(time.perf_counter() - t)
        r = tb['row'].to_numpy()
        if qr is not None:
            r = r[r != qr[i]]
        got.append(r[:k]); br.append(st.get('b', -1)); io.append(st.get('io', -1))
    return got, np.array(lat), np.array(br), np.array(io)


def lance(s, table, idxname, sweep, subset='', tag=''):
    import lance as L
    sp, Q, T, qr = truth(s, NQS, subset or None); uri = OUT / 'tables' / f'{table}.lance'; ds = L.dataset(str(uri))
    names = [i.name for i in ds.describe_indices() if 'vector' in list(i.field_names)]; assert names == [idxname], (names, idxname)
    st = ds.index_statistics(idxname); P = st['indices'][0]['num_partitions'] if 'indices' in st else st['segments'][0]['num_partitions']
    c = Cost(f'p5-{s}-{table}-{idxname}'); res = []
    if sweep in ('pq', 'rq'):
        nps = [p for p in (1, 4, 16, 64, 256) if p <= P] if P <= 4096 else [4, 16, 64, 256, 1024]
        grid = [dict(nprobes=p, refine_factor=r) for p in nps for r in (None, 5, 20)]
    elif sweep == 'pqshort':
        grid = [dict(nprobes=p, refine_factor=r) for p in (4, 16, 64) for r in (None, 20)]
    elif sweep == 'hnsw':
        grid = [dict(nprobes=1, ef=128), dict(nprobes=2, ef=128), dict(nprobes=4, ef=300)]   # ef >= k; each query reads a 1M-row HNSW partition (cold: ~1 to 2 s)
    else:
        raise KeyError(sweep)
    run_lance(ds, Q[:20], qr, 100, **grid[len(grid) // 2])          # warm the index cache once
    for g in grid:
        kw = {k: v for k, v in g.items() if v is not None}; got, lat, br, io = run_lance(ds, Q, qr, 100, **kw)
        r = dict(config=g, recall10=recall(got, T, 10), recall100=recall(got, T, 100), latency_ms_mean=1000 * float(lat.mean()), latency_ms_p95=1000 * float(np.quantile(lat, .95)),
                 bytes_read_mean=float(br.mean()), iops_mean=float(io.mean()), reranked=(100 * g['refine_factor'] if g.get('refine_factor') else 0))
        res.append(r); log('p5', s, table, idxname, json.dumps(r))
    rec = dict(space=s, table=table, index=idxname, partitions=P, queries=NQS, results=res, **c.done())
    sd('p5', s); (OUT / 'p5' / s / f'lance-{table}-{idxname}{tag}.json').write_text(json.dumps(rec, indent=1))


def cent(s, kind, arg=''):
    """Members of the nearest `c` fine centroids, reranked exactly; rows read from the Lance table by take()."""
    import lance as L
    sp, Q, T, qr = truth(s, NQS); ds = L.dataset(str(OUT / 'tables' / f'{s}.lance')); n = sp.n
    order = np.load(OUT / 'tables' / f'{s}.order.npy'); inv = np.empty(n, np.int64); inv[order] = np.arange(n)
    if kind == 'global':
        V = np.load((WIKI / 'level20' if s == 'wiki' else MONET / 'levels' / '18') / 'centroids.npy').astype(np.float32)
        lab = np.asarray(np.load((WIKI / 'top15-20.i32.npy') if s == 'wiki' else (MONET / 'top15-18.i32.npy'), mmap_mode='r')[:, 0]); route = None; name = 'cent-global'
    else:
        d = OUT / 'p2' / s / arg; V = np.load(d / 'fine.f32.npy'); fo = np.load(d / 'fine-offsets.i64.npy'); lab = np.asarray(np.load(d / 'N1x-near15.i32.npy', mmap_mode='r')[:, 0])
        idx = d.name.split('.')[0]; C = np.load(OUT / 'idx' / s / idx / 'centroids.f32.npy'); route = (C, (C ** 2).sum(1), fo); name = f'cent-p2-{arg}'
    o = np.argsort(lab, kind='stable'); st = np.r_[0, np.cumsum(np.bincount(lab, minlength=len(V)))]
    c = Cost(f'p5-{s}-{name}'); res = []
    grid = [dict(probes=p, centroids=k) for p, k in ((8, 16), (8, 64), (16, 64), (16, 256), (32, 256), (64, 1024))] if route else [dict(centroids=k) for k in (16, 64, 256, 1024)]
    for g in grid:
        got = []; lat = []; br = []; rr = []
        for i, q in enumerate(Q):
            t = time.perf_counter()
            if route:
                C, cn, fo_ = route; ps = np.argsort(-(2 * C @ q - cn)); ps = ps[np.diff(fo_)[ps] > 0][:g['probes']]; cand = np.concatenate([np.arange(fo_[p], fo_[p + 1]) for p in ps]); sc = V[cand] @ q
                top = cand[np.argsort(-sc)[:g['centroids']]]
            else:
                sc = V @ q; top = np.argpartition(-sc, g['centroids'])[:g['centroids']]
            rows = np.concatenate([o[st[j]:st[j + 1]] for j in top])
            if qr is not None:
                rows = rows[rows != qr[i]]
            ph = np.sort(inv[rows]); tb = ds.take(ph, columns=['row', 'vector']); X = np.asarray(tb['vector'].combine_chunks().flatten().to_numpy(zero_copy_only=False), np.float32).reshape(len(ph), -1)
            r = tb['row'].to_numpy(); s_ = unit(X) @ q; got.append(r[np.argsort(-s_)[:100]]); lat.append(time.perf_counter() - t); br.append(len(ph) * sp.dim * 2); rr.append(len(ph))
        r = dict(config=g, recall10=recall(got, T, 10), recall100=recall(got, T, 100), latency_ms_mean=1000 * float(np.mean(lat)), latency_ms_p95=1000 * float(np.quantile(lat, .95)),
                 vector_bytes_read_mean=float(np.mean(br)), reranked=float(np.mean(rr)))
        res.append(r); log('p5', s, name, json.dumps(r))
    rec = dict(space=s, lookup=name, fine=len(V), queries=NQS, results=res, note='centroid scores exact float32 in numpy; rows read with Lance take; bytes = rows x dim x 2 (vector payload only)', **c.done())
    sd('p5', s); (OUT / 'p5' / s / f'{name}.json').write_text(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
