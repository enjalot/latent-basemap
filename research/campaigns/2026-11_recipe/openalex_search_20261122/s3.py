"""S3: search through Lance (env).

  labels             field / subfield / topic / year codes of every row, read back from the Lance table -> s3/labels.npz
  typed_enc          the 245 subfield names and 500 sampled topic names encoded with the query prompt (CPU) -> s3/typed.npz
  typed_exact        exact top 100 of the typed queries: unfiltered, within the label's field, within the label's subfield
                     (topic names), and within 2015-2020 -> s3/typed-exact.npz
  example <index>    by example: the 4,096 development vectors; nprobes x refine sweep; recall@10 / @100 against exact; warm
                     latency (one query at a time, quiet machine, three repeats) -> s3/example-<index>.json + per-query npz
  cold <index>       cold latency and bytes: the table's and index's pages dropped (posix_fadvise DONTNEED) before each query
  typed <index>      typed queries: recall against exact, the label-share proxy against a random paper's neighbours, latency
  filtered <index>   typed queries with prefilters (field, subfield, year range): recall against filtered exact, latency
  keyword            full-text search on titles (known-item: 2 to 4 title words of a random work) and keyword-then-neighbours
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

from common import OUT, TABLE, N, D, Cost, log, qcache, busy_cores

S3 = OUT / 's3'; S3.mkdir(parents=True, exist_ok=True); EX = OUT / 'exact'
SEED = 20261122; YEARS = (2015, 2020)
SWEEP = [dict(nprobes=p, refine_factor=r) for p in (8, 16, 32, 64, 128) for r in (None, 5, 20)]


def ds():
    import lance
    return lance.dataset(str(TABLE))


def labels():
    t = ds().to_table(columns=['i', 'field', 'subfield', 'topic', 'year']); assert (t['i'].to_numpy() == np.arange(N)).all()
    out = {}; names = {}
    for c in ('field', 'subfield', 'topic'):
        a = t[c].to_numpy(zero_copy_only=False).astype(object); a = np.where(a == None, '', a).astype(str); u, code = np.unique(a, return_inverse=True)  # noqa: E711
        out[c] = code.astype(np.int32); names[c] = u.tolist()
    y = t['year'].to_numpy(zero_copy_only=False); out['year'] = np.nan_to_num(y.astype(np.float64), nan=-1).astype(np.int16)
    # parents: the majority field of each subfield / topic, the majority subfield of each topic
    par = {}
    for ch, pa_ in (('subfield', 'field'), ('topic', 'field'), ('topic', 'subfield')):
        m = np.zeros((len(names[ch]), len(names[pa_])), np.int64); np.add.at(m, (out[ch], out[pa_]), 1); par[f'{ch}_{pa_}'] = m.argmax(1).astype(np.int32)
    np.savez(S3 / 'labels.npz', **out, **par); (S3 / 'label-names.json').write_text(json.dumps(names)); log({k: len(v) for k, v in names.items()})


def L():
    z = np.load(S3 / 'labels.npz'); n = json.loads((S3 / 'label-names.json').read_text()); return z, n


def typed_enc():
    import torch
    from s2 import load, enc
    torch.set_num_threads(8); z, nm = L(); sub = [s for s in nm['subfield'] if s]; rng = np.random.default_rng(SEED)
    cnt = np.bincount(z['topic'], minlength=len(nm['topic'])); ok = [i for i, s in enumerate(nm['topic']) if s and cnt[i] >= 100]
    tp = sorted(rng.choice(ok, 500, replace=False).tolist()); top = [nm['topic'][i] for i in tp]
    m, _ = load(); E = enc(m, sub + top); assert E.shape == (len(sub) + 500, 768) and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-4)
    kind = np.array(['subfield'] * len(sub) + ['topic'] * 500); code = np.array([nm['subfield'].index(s) for s in sub] + tp, np.int32)
    np.savez(S3 / 'typed.npz', E=E.astype(np.float32), kind=kind, code=code, text=np.array(sub + top)); log(len(sub), 'subfields', len(top), 'topics')


def _filters():
    """For each typed query: (column, code) of its field filter and subfield filter (topics: own subfield; subfields: none)."""
    z, nm = L(); t = np.load(S3 / 'typed.npz'); kind, code = t['kind'], t['code']
    fld = np.where(kind == 'subfield', z['subfield_field'][np.where(kind == 'subfield', code, 0)], z['topic_field'][np.where(kind == 'topic', code, 0)])
    sub = np.where(kind == 'topic', z['topic_subfield'][np.where(kind == 'topic', code, 0)], code)
    return dict(field=fld.astype(np.int32), subfield=sub.astype(np.int32))


def typed_exact(k=100):
    """Exact top-k (cosine on unit float32 rows) of every typed query, unfiltered and under each prefilter, in one scan."""
    import torch
    from common import rows, STORE
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '12'))); c = Cost('s3-typed-exact')
    z, _ = L(); t = np.load(S3 / 'typed.npz'); Q = torch.from_numpy(t['E']); f = _filters(); nq = len(Q); R = rows(); S = np.load(STORE, mmap_mode='r')
    modes = ['none', 'field', 'subfield', 'year']; best = {m: (torch.full((nq, k), -9.0), torch.zeros((nq, k), dtype=torch.int64)) for m in modes}; B = 1 << 18
    fq = torch.from_numpy(f['field'])[:, None]; sq = torch.from_numpy(f['subfield'])[:, None]
    for a in range(0, N, B):
        b = min(a + B, N); o = np.argsort(R[a:b]); x = np.empty((b - a, D), np.float32); x[o] = S[R[a:b][o]]; x /= np.linalg.norm(x, axis=1, keepdims=True)
        s = Q @ torch.from_numpy(x).T; yr = torch.from_numpy(z['year'][a:b].astype(np.int32))[None]
        masks = dict(none=None, field=torch.from_numpy(z['field'][a:b])[None] == fq, subfield=torch.from_numpy(z['subfield'][a:b])[None] == sq, year=((yr >= YEARS[0]) & (yr <= YEARS[1])).expand(nq, -1))
        for m in modes:
            ss = s if masks[m] is None else s.masked_fill(~masks[m], -9.0); v, i = torch.topk(ss, min(k, b - a), 1); bv, bi = best[m]
            v2, j = torch.topk(torch.cat([bv, v], 1), k, 1); best[m] = (v2, torch.gather(torch.cat([bi, i + a], 1), 1, j))
    np.savez(S3 / 'typed-exact.npz', **{f'idx_{m}': best[m][1].numpy().astype(np.int32) for m in modes}, **{f'sim_{m}': best[m][0].numpy() for m in modes})
    c.done(nq=nq)


def _search(d, q, k, index, nprobes, refine_factor, filt=None, cols=('i',)):
    qb = d.scanner(columns=list(cols), nearest=dict(column='vector', q=q, k=k, nprobes=nprobes, refine_factor=refine_factor, use_index=True),
                   filter=filt, prefilter=filt is not None, with_row_id=False)
    return qb.to_table()


def _quiet(limit=1.0):
    me = {os.getpid()}; reads = []
    while True:
        b = busy_cores(3.0, exclude=me); reads = (reads + [round(b, 2)])[-3:]
        if len(reads) == 3 and max(reads) < limit:
            return reads
        log('waiting for a quiet machine, other processes', b); time.sleep(30)


def _only(index):
    """The vector index used: Lance picks the vector index on the column; with two, keep only `index` visible by checking out
    a version? pylance 14 uses the most recent vector index on the column, so the two are measured on two hard-link clones."""
    import lance
    p = OUT / 'lance' / f'clone-{index}.lance'
    return lance.dataset(str(p)) if p.exists() else ds()


def recall(I, T, k):
    return np.array([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(I, T)])


def example(index, nq=1024, nlat=1000):
    d = _only(index); Q, _ = qcache(); T = np.load(EX / 'dev-top100.npz')['idx']; res = []; c = Cost(f's3-example-{index}')
    for sw in SWEEP:
        I10 = []; I100 = []
        for q in Q[:nq]:
            I100.append(_search(d, q, 100, index, **sw)['i'].to_numpy())
        I100 = np.array([np.pad(x, (0, 100 - len(x)), constant_values=-1) for x in I100])
        for q in Q[:nq]:
            I10.append(_search(d, q, 10, index, **sw)['i'].to_numpy())
        I10 = np.array([np.pad(x, (0, 10 - len(x)), constant_values=-1) for x in I10])
        r10 = recall(I10, T, 10); r100 = recall(I100, T, 100); tag = f"np{sw['nprobes']}-rf{sw['refine_factor']}"
        np.savez(S3 / f'example-{index}-{tag}.npz', I10=I10, I100=I100, r10=r10, r100=r100)
        res.append(dict(**sw, recall10=float(r10.mean()), recall100=float(r100.mean()))); log(index, res[-1])
    rec = dict(index=index, sweep=res, recall_cost=c.done(ledger=True)); (S3 / f'example-{index}.json').write_text(json.dumps(rec, indent=1))


def latency(index, nlat=500, settings='16:20,32:20,64:20', which='example'):
    """Warm latency, one query at a time, on a quiet machine, three repeats; background recorded."""
    import pyarrow  # noqa
    d = _only(index); Q, _ = qcache(); out = []; nlat = int(nlat)
    if which == 'typed':
        Q = np.load(S3 / 'typed.npz')['E']
    for st in settings.split(','):
        p, r = st.split(':'); sw = dict(nprobes=int(p), refine_factor=None if r == 'None' else int(r))
        for k in (10, 100):
            for q in Q[:50]:
                _search(d, q, k, index, **sw)
            reps = []
            for rep in range(3):
                bg = _quiet(); ts = []
                for q in Q[:nlat]:
                    t0 = time.perf_counter(); _search(d, q, k, index, **sw); ts.append(1000 * (time.perf_counter() - t0))
                bg2 = busy_cores(3.0, exclude={os.getpid()}); reps.append(dict(median_ms=float(np.median(ts)), p95_ms=float(np.quantile(ts, .95)), background_before=bg, background_after=round(bg2, 2)))
            out.append(dict(**sw, k=k, which=which, median_ms=float(np.median([x['median_ms'] for x in reps])), p95_ms=float(np.median([x['p95_ms'] for x in reps])), repeats=reps)); log(index, out[-1])
    (S3 / f'latency-{which}-{index}.json').write_text(json.dumps(out, indent=1))


def _evict(paths):
    n = 0
    for root in paths:
        for f in Path(root).rglob('*'):
            if f.is_file():
                fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
    return n


def cold(index, nq=50, settings='16:20,64:20'):
    """Cold: before each query the table's files are dropped from the page cache and the dataset is reopened."""
    import lance
    from common import _io
    Q, _ = qcache(); p = OUT / 'lance' / f'clone-{index}.lance'; root = p if p.exists() else TABLE; out = []; nq = int(nq)
    for st in settings.split(','):
        pr, r = st.split(':'); sw = dict(nprobes=int(pr), refine_factor=None if r == 'None' else int(r)); ts = []; rb = []; open_ms = []
        bg = _quiet()
        for q in Q[:nq]:
            _evict([root, TABLE]); t0 = time.perf_counter(); d = lance.dataset(str(root)); t1 = time.perf_counter(); io0 = _io()
            _search(d, q, 10, index, **sw); ts.append(1000 * (time.perf_counter() - t1)); open_ms.append(1000 * (t1 - t0)); rb.append(_io()[0] - io0[0])
        out.append(dict(**sw, k=10, cold_median_ms=float(np.median(ts)), cold_p95_ms=float(np.quantile(ts, .95)), open_median_ms=float(np.median(open_ms)),
                        disk_read_median_mib=float(np.median(rb)) / 2**20, disk_read_p95_mib=float(np.quantile(rb, .95)) / 2**20, background=bg, nq=nq)); log(index, out[-1])
    (S3 / f'cold-{index}.json').write_text(json.dumps(out, indent=1))


def _share(I, lab, code, k):
    I = I[:, :k]; ok = I >= 0; return np.array([(lab[i[o]] == c).mean() if o.any() else np.nan for i, o, c in zip(I, ok, code)])


def typed(index, nprobes=32, refine_factor=20):
    """Recall of Lance against exact for typed queries, and the label-share proxy: the share of the top 10 / 100 carrying the
    query's label, against the same share among a random paper-of-that-label's exact neighbours (by example)."""
    d = _only(index); z, nm = L(); t = np.load(S3 / 'typed.npz'); E, kind, code = t['E'], t['kind'], t['code']; T = np.load(S3 / 'typed-exact.npz')['idx_none']
    I = np.array([np.pad(_search(d, q, 100, index, nprobes, refine_factor)['i'].to_numpy(), (0, 0)) for q in E])
    np.save(S3 / f'typed-{index}.I100.npy', I); r10 = recall(I, T, 10); r100 = recall(I, T, 100); rec = dict(index=index, nprobes=nprobes, refine_factor=refine_factor)
    for kd in ('subfield', 'topic'):
        m = kind == kd; lab = z[kd]
        for k in (10, 100):
            rec[f'{kd}_share_top{k}_lance'] = float(np.nanmean(_share(I[m], lab, code[m], k))); rec[f'{kd}_share_top{k}_exact'] = float(np.nanmean(_share(T[m], lab, code[m], k)))
        rec[f'{kd}_recall10'] = float(r10[m].mean()); rec[f'{kd}_recall100'] = float(r100[m].mean())
        base = np.bincount(lab, minlength=len(nm[kd])) / N; rec[f'{kd}_base_rate_median'] = float(np.median(base[code[m]]))
    (S3 / f'typed-{index}.json').write_text(json.dumps(rec, indent=1)); log(rec)


def random_paper_ref():
    """For each typed query's label: one random paper carrying it; its exact 100 neighbours (by example) and their label share."""
    from common import STORE, rows
    z, _ = L(); t = np.load(S3 / 'typed.npz'); kind, code = t['kind'], t['code']; rng = np.random.default_rng(SEED); pick = []
    for kd, c in zip(kind, code):
        cand = np.flatnonzero(z[kd] == c); pick.append(int(rng.choice(cand)))
    pick = np.array(pick); R = rows(); S = np.load(STORE, mmap_mode='r'); X = np.asarray(S[R[pick]], np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
    np.save(S3 / 'randpaper.npy', X); np.save(S3 / 'randpaper-rows.npy', pick)


def random_paper_score():
    z, _ = L(); t = np.load(S3 / 'typed.npz'); kind, code = t['kind'], t['code']; I = np.load(S3 / 'randpaper.top101.npz')['idx']; pick = np.load(S3 / 'randpaper-rows.npy')
    I = np.array([[j for j in row if j != p][:100] for row, p in zip(I, pick)]); rec = {}
    for kd in ('subfield', 'topic'):
        m = kind == kd
        for k in (10, 100):
            rec[f'{kd}_share_top{k}_random_paper'] = float(np.nanmean(_share(I[m], z[kd], code[m], k)))
    (S3 / 'randpaper.json').write_text(json.dumps(rec, indent=1)); log(rec)


def filtered(index, nprobes=32, refine_factor=20, nlat=200):
    d = _only(index); z, nm = L(); t = np.load(S3 / 'typed.npz'); E = t['E']; f = _filters(); TT = np.load(S3 / 'typed-exact.npz'); out = []
    esc = lambda s: s.replace("'", "''")
    for mode in ('field', 'subfield', 'year'):
        T = TT[f'idx_{mode}']; I = []; ts = []
        for j, q in enumerate(E):
            if mode == 'year':
                fl = f'year >= {YEARS[0]} AND year <= {YEARS[1]}'
            else:
                fl = f"{mode} = '{esc(nm[mode][f[mode][j]])}'"
            t0 = time.perf_counter(); r = _search(d, q, 100, index, nprobes, refine_factor, filt=fl)['i'].to_numpy(); ts.append(1000 * (time.perf_counter() - t0))
            I.append(np.pad(r, (0, 100 - len(r)), constant_values=-1))
        I = np.array(I); np.save(S3 / f'filtered-{index}-{mode}.I100.npy', I)
        sel = {'field': np.bincount(z['field'])[f['field']] / N, 'subfield': np.bincount(z['subfield'])[f['subfield']] / N,
               'year': np.full(len(E), ((z['year'] >= YEARS[0]) & (z['year'] <= YEARS[1])).mean())}[mode]
        out.append(dict(mode=mode, nprobes=nprobes, refine_factor=refine_factor, recall10=float(recall(I, T, 10).mean()), recall100=float(recall(I, T, 100).mean()),
                        returned_full_100=float((I >= 0).all(1).mean()), selectivity_median=float(np.median(sel)), median_ms_unquiet=float(np.median(ts)), p95_ms_unquiet=float(np.quantile(ts, .95))))
        log(index, out[-1])
    (S3 / f'filtered-{index}.json').write_text(json.dumps(out, indent=1))


def filtered_latency(index, nprobes=32, refine_factor=20, nlat=200):
    nprobes, refine_factor, nlat = int(nprobes), int(refine_factor), int(nlat)
    d = _only(index); _, nm = L(); E = np.load(S3 / 'typed.npz')['E']; f = _filters(); out = []; esc = lambda s: s.replace("'", "''")
    for mode in ('field', 'subfield', 'year'):
        fl = [f'year >= {YEARS[0]} AND year <= {YEARS[1]}' if mode == 'year' else f"{mode} = '{esc(nm[mode][f[mode][j]])}'" for j in range(len(E))]
        for j in range(20):
            _search(d, E[j], 100, index, nprobes, refine_factor, filt=fl[j])
        reps = []
        for rep in range(3):
            bg = _quiet(); ts = []
            for j in range(nlat):
                t0 = time.perf_counter(); _search(d, E[j], 100, index, nprobes, refine_factor, filt=fl[j]); ts.append(1000 * (time.perf_counter() - t0))
            reps.append(dict(median_ms=float(np.median(ts)), p95_ms=float(np.quantile(ts, .95)), background_before=bg))
        out.append(dict(mode=mode, median_ms=float(np.median([r['median_ms'] for r in reps])), p95_ms=float(np.median([r['p95_ms'] for r in reps])), repeats=reps)); log(out[-1])
    (S3 / f'filtered-latency-{index}.json').write_text(json.dumps(out, indent=1))


def keyword(nq=300, index='ivfpq_default'):
    nq = int(nq)
    """Known-item keyword search: 2 to 4 consecutive words from a random work's title; is the work in the top 10? Then
    keyword-then-neighbours: the first hit's stored vector as the query (no encoder)."""
    import re
    d = _only(index); rng = np.random.default_rng(SEED + 1); pick = np.sort(rng.choice(N, nq, replace=False)); titles = d.take(pick, columns=['title']).to_pydict()['title']
    qs = []
    for t_ in titles:
        w = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", t_ or ''); n = int(rng.integers(2, 5))
        if len(w) >= 2:
            s = int(rng.integers(0, max(1, len(w) - n + 1))); qs.append(' '.join(w[s:s + n]))
        else:
            qs.append(None)
    for q in [x for x in qs if x][:20]:
        d.to_table(full_text_query=q, columns=['i'], limit=10)
    bg = _quiet(); hits = []; ts = []; tn = []
    for p, q in zip(pick, qs):
        if not q:
            continue
        t0 = time.perf_counter(); r = d.to_table(full_text_query=q, columns=['i', 'vector'], limit=10); ts.append(1000 * (time.perf_counter() - t0))
        ids = r['i'].to_numpy(); hits.append(p in ids)
        if len(ids):
            v = np.asarray(r['vector'][0].values.to_numpy(zero_copy_only=False), np.float32)
            t1 = time.perf_counter(); _search(d, v, 10, index, 32, 20); tn.append(1000 * (time.perf_counter() - t1))
    rec = dict(n=len(ts), queries_example=[x for x in qs if x][:10], known_item_in_top10=float(np.mean(hits)), fts_median_ms=float(np.median(ts)), fts_p95_ms=float(np.quantile(ts, .95)),
               then_neighbours_median_ms=float(np.median(tn)), then_neighbours_p95_ms=float(np.quantile(tn, .95)), total_median_ms=float(np.median(ts) + np.median(tn)), background_before=bg)
    (S3 / 'keyword.json').write_text(json.dumps(rec, indent=1)); log(rec)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
