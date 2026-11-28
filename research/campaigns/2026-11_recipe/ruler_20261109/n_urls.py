"""MONET 104M world, N10b: original-image URLs for the complement, then a resolve check on a sample.

  pull [workers]     url / width / height for the 8,865 complement shards (global shard ids 2015..10879) from
                     hf:jasperai/monet, as latent-craft's pull_pool_urls.py did for the pool's 2,015; one parquet per shard,
                     row count checked against the 256px thumbnail store's shard; resumable (.done markers); back off on
                     Hub errors (HTTP 429) and resume. Output beside the pool's table: /data2/monet/pool-complement-urls/
  resolve [n]        n URLs drawn uniformly over every row that has one (pool and complement); one HEAD each (one GET if the
                     HEAD fails), generic client name, 16 at a time, no other retries; records status and final host only.
Reads nothing it writes into /data2/monet/pool-20m/, pool-complement-88m/ or the thumbnail store.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = 'jasperai/monet'; FULL = Path('/data2/monet/pool-complement-88m/full_shards.json'); THUMBS = Path('/data2/monet/pool-20m-thumbs256/shards')
OUT = Path('/data2/monet/pool-complement-urls'); SH = OUT / 'shards'; POOLURLS = Path('/data2/monet/pool-20m-urls/shards')
N_OUT = Path('/data2/latent-basemap-research/ruler-20261109/n/monet-104m')
WANTED = ('url', 'width', 'height'); FIRST = 2015; TOTAL = 10880


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def _read(shard_path):
    import fsspec, pyarrow.parquet as pq
    fs = fsspec.filesystem('hf'); last = None
    for attempt in range(8):
        try:
            with fs.open(f'datasets/{REPO}/{shard_path}', 'rb') as fh:
                pf = pq.ParquetFile(fh); cols = [c for c in WANTED if c in pf.schema_arrow.names]; return pf.read(columns=cols), pf.metadata.num_rows
        except Exception as e:  # Hub 429s and transient errors: back off, then resume
            last = e; time.sleep(min(300, 5 * 2 ** attempt))
    raise RuntimeError(f'{shard_path}: {last}')


def shard(args):
    import pyarrow as pa, pyarrow.parquet as pq
    gi, path = args; base = SH / f'{gi:04d}'
    if base.with_suffix('.done').exists():
        return dict(shard_idx=gi, skipped=True)
    t = time.time(); table, n = _read(path); tm = json.loads((THUMBS / f'{gi:04d}.meta.json').read_text())
    assert tm['shard_path'] == path and tm['n_rows'] == n, (gi, path, n, tm)
    names = table.column_names; urls = [u if isinstance(u, str) and u else None for u in table.column('url').to_pylist()] if 'url' in names else [None] * n

    def dim(c):
        if c not in names:
            return np.zeros(n, np.int32)
        a = np.nan_to_num(table.column(c).to_numpy(zero_copy_only=False).astype('float64'), nan=0, posinf=0, neginf=0); return np.clip(a, 0, 2**31 - 1).astype(np.int32)
    out = pa.table({'local_row': pa.array(np.arange(n, dtype=np.int32)), 'url': pa.array(urls, type=pa.string()), 'width': pa.array(dim('width')), 'height': pa.array(dim('height'))})
    tmp = base.with_suffix('.parquet.tmp'); pq.write_table(out, tmp, compression='zstd'); os.replace(tmp, base.with_suffix('.parquet'))
    meta = dict(shard_idx=gi, shard_path=path, n_rows=n, n_with_url=sum(1 for u in urls if u), has_url_column='url' in names, wall_s=round(time.time() - t, 1))
    base.with_suffix('.meta.json').write_text(json.dumps(meta)); base.with_suffix('.done').touch(); return dict(meta, skipped=False)


def pull(workers=8):
    shards = json.loads(FULL.read_text())['shards']; assert len(shards) == TOTAL; SH.mkdir(parents=True, exist_ok=True)
    todo = [(gi, shards[gi]) for gi in range(FIRST, TOTAL) if not (SH / f'{gi:04d}.done').exists()]; t = time.time(); k = 0; fail = []
    log('urls', TOTAL - FIRST, 'complement shards,', len(todo), 'to go,', workers, 'workers')
    with ProcessPoolExecutor(int(workers)) as ex:
        futs = {ex.submit(shard, a): a for a in todo}
        for f in as_completed(futs):
            k += 1
            try:
                f.result()
            except Exception as e:
                fail.append(dict(shard=futs[f][0], error=str(e)[:300]))
            if k % 200 == 0:
                log('urls', k, len(todo), round(time.time() - t), 's', 'failed', len(fail))
    metas = [json.loads((SH / f'{gi:04d}.meta.json').read_text()) for gi in range(FIRST, TOTAL) if (SH / f'{gi:04d}.done').exists()]
    rec = dict(schema='monet-complement-urls-2026-11-19', repo=REPO, shard_order='global shard ids (pool-complement-88m/full_shards.json); prov_shard_idx of the complement indexes it',
               columns=list(('local_row',) + WANTED), first_shard=FIRST, n_shards=TOTAL - FIRST, n_shards_done=len(metas), failed=fail,
               rows=int(sum(m['n_rows'] for m in metas)), rows_with_url=int(sum(m['n_with_url'] for m in metas)),
               lookup='global row r >= 19,344,847 -> (pool-complement-88m/prov_shard_idx[r - 19,344,847], prov_local_row) -> shards/{gi:04d}.parquet[local_row]',
               bytes=int(sum(p.stat().st_size for p in SH.glob('*.parquet'))), seconds=round(time.time() - t), shards=metas)
    (OUT / 'manifest.json').write_text(json.dumps(rec, indent=1)); log('urls done', {k_: rec[k_] for k_ in ('n_shards_done', 'rows', 'rows_with_url', 'bytes')}, 'failed', len(fail))


def _url_table(gi):
    import pyarrow.parquet as pq
    d = POOLURLS if gi < FIRST else SH; return pq.read_table(d / f'{gi:04d}.parquet', columns=['url']).column('url').to_pylist()


def _check(url):
    import urllib.request, urllib.error
    from urllib.parse import urlparse
    hdr = {'User-Agent': 'Mozilla/5.0 (compatible; generic-client/1.0)', 'Accept': '*/*'}
    res = dict(host=urlparse(url).netloc.lower())
    for method in ('HEAD', 'GET'):  # one HEAD, then one GET if it fails; no other retries
        try:
            req = urllib.request.Request(url, method=method, headers=dict(hdr, **({'Range': 'bytes=0-0'} if method == 'GET' else {})))
            with urllib.request.urlopen(req, timeout=15) as r:
                res.update(status=r.status, method=method, content_type=(r.headers.get('Content-Type') or '')[:40], final_host=urlparse(r.geturl()).netloc.lower()); return res
        except urllib.error.HTTPError as e:
            res.update(status=e.code, method=method)
        except Exception as e:
            res.update(status=None, method=method, error=type(e).__name__)
    return res


def resolve(n=10000, threads=16):
    """A uniform sample of rows with a URL (sampling shards by their URL counts, then a row within)."""
    pool = json.loads((POOLURLS.parent / 'manifest.json').read_text())['shards']; comp = json.loads((OUT / 'manifest.json').read_text())['shards']
    cnt = np.zeros(TOTAL, np.int64)
    for m in pool + comp:
        cnt[m['shard_idx']] = m['n_with_url']
    rng = np.random.default_rng(20261119); total = int(cnt.sum()); draw = np.sort(rng.choice(total, int(n), replace=False)); cum = np.cumsum(cnt)
    gi = np.searchsorted(cum, draw, side='right'); within = draw - (cum[gi] - cnt[gi]); urls = []
    for g in np.unique(gi):
        u = [x for x in _url_table(int(g)) if x]
        for w in within[gi == g]:
            urls.append(u[int(w)])
    t = time.time(); out = []
    with ThreadPoolExecutor(int(threads)) as ex:
        for k, r in enumerate(ex.map(_check, urls)):
            out.append(r)
            if k % 1000 == 999:
                log('resolve', k + 1, len(urls), round(time.time() - t), 's')
    ok = [r for r in out if r.get('status') is not None and 200 <= r['status'] < 400]
    img = [r for r in ok if r.get('content_type', '').startswith('image')]
    from collections import Counter
    st = Counter(str(r.get('status')) if r.get('status') is not None else r.get('error', 'error') for r in out)
    hosts = Counter(r['host'] for r in out)
    rec = dict(sampled=len(out), rows_with_url_total=total, rule='uniform over rows with a URL (pool + complement), default_rng(20261119); one HEAD, one GET (bytes=0-0) if the HEAD fails; 15 s timeout; 16 at a time; generic User-Agent',
               resolve_2xx_3xx=len(ok), resolve_share=round(100 * len(ok) / len(out), 2), image_content_type=len(img), image_share=round(100 * len(img) / len(out), 2),
               status_counts=dict(st.most_common(25)), top_hosts=dict(hosts.most_common(15)), seconds=round(time.time() - t))
    (N_OUT / 'urls-resolve.json').write_text(json.dumps(rec, indent=1)); log('resolve', {k_: rec[k_] for k_ in ('sampled', 'resolve_share', 'image_share', 'status_counts')})


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
