"""S4 latency: the tree-layout client reading by range, locally or over HTTP from the LAN server (env).

Client state loaded once (counted separately as the lookup): the level's centroids (float16), node start/end positions, the
PQ32 codebook, the int4 scale. Per query: rank the level's centroids, open the N best nodes (adjacent nodes merged into one
range of blocks.bin), score every work from its PQ32 code, read the best R works' int4 vectors (adjacent merged), rerank.

  run <mode> <level> <N> <R> [which] [nq]   mode local | http (one keep-alive connection) | http6 (six, as a browser)
"""
import http.client, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import OUT, N, D, Q19, QC, CENT20, log, unit, qcache, busy_cores

T = OUT / 's4' / 'tree'; S3 = OUT / 's3'; HOST = os.environ.get('OS_HTTP', '192.168.1.129:8814'); URLP = os.environ.get('OS_URLP', '/tree/')
OA18 = Path('/data2/latent-basemap-research/ruler-20261109/g/t2/openalex/emeans-k262144-n6000000/centroids.npy')
BLK = 43; V4 = D // 2


class Store:
    def __init__(self, mode):
        self.mode = mode; self.req = 0; self.bytes = 0
        if mode == 'local':
            self.fd = {n: os.open(T / n, os.O_RDONLY) for n in ('blocks.bin', 'vec-i4.bin')}
        else:
            import threading
            self.n = 6 if mode == 'http6' else 1; self.tl = threading.local(); self.pool = ThreadPoolExecutor(self.n)   # one keep-alive connection per worker thread

    def _get(self, j, name, a, b):
        for _ in range(3):
            cx = getattr(self.tl, 'cx', None) or http.client.HTTPConnection(HOST, timeout=60); self.tl.cx = cx
            try:
                cx.request('GET', URLP + name, headers={'Range': f'bytes={a}-{b - 1}'}); r = cx.getresponse(); d = r.read(); assert r.status == 206 and len(d) == b - a, (r.status, len(d), b - a); return d
            except (http.client.HTTPException, ConnectionError, OSError, AttributeError):
                cx.close(); self.tl.cx = None
        raise IOError('http')

    def read(self, name, ranges):
        self.req += len(ranges); self.bytes += sum(b - a for a, b in ranges)
        if self.mode == 'local':
            return [os.pread(self.fd[name], b - a, a) for a, b in ranges]
        if self.n == 1:
            return [self._get(0, name, a, b) for a, b in ranges]   # same thread every time: one connection
        return list(self.pool.map(lambda x: self._get(x[0] % self.n, name, *x[1]), enumerate(ranges)))


def merge(a, b):
    o = np.argsort(a); a, b = a[o], b[o]; out = []
    for x, y in zip(a, b):
        if out and out[-1][1] == x:
            out[-1][1] = y
        else:
            out.append([int(x), int(y)])
    return out


class Client:
    def __init__(self, level):
        import faiss
        self.C = (unit(np.load(QC / 'level15.npy')) if level == 15 else unit(np.load(OA18)) if level == 18 else unit(np.load(CENT20))).astype(np.float16).astype(np.float32)
        self.st = np.load(T / f'node{level}-start.i64.npy'); self.en = np.load(T / f'node{level}-end.i64.npy'); ix = faiss.read_index(str(Q19 / 'pq32.faiss')); pq = faiss.downcast_index(ix).pq
        self.cb = faiss.vector_to_array(pq.centroids).reshape(pq.M, pq.ksub, pq.dsub).astype(np.float32); self.scale = np.fromfile(T / 'i4-scale.f32', np.float32); self.ar = np.arange(32)
        self.lookup_bytes = self.C.size * 2 + self.st.nbytes + self.en.nbytes + self.cb.nbytes

    def search(self, st, q, n, r, k=100):
        t0 = time.perf_counter(); top = np.argpartition(-(self.C @ q), n)[:n]; top = top[self.st[top] < self.en[top]]; t = dict(lookup=time.perf_counter() - t0)
        rg = merge(self.st[top], self.en[top]); bufs = st.read('blocks.bin', [(a * BLK, b * BLK) for a, b in rg])
        arr = np.frombuffer(b''.join(bufs), np.uint8).reshape(-1, BLK); pos = np.concatenate([np.arange(a, b) for a, b in rg]); ids = arr[:, :4].copy().view('<u4').ravel()
        LUT = np.einsum('mkd,md->mk', self.cb, q.reshape(32, -1)); s = LUT[self.ar, arr[:, 4:36]].sum(1); t['codes'] = time.perf_counter() - t0 - t['lookup']
        j = np.argsort(-s)[:r]; p = np.sort(pos[j]); rv = merge(p, p + 1); vb = st.read('vec-i4.bin', [(a * V4, b * V4) for a, b in rv])
        b4 = np.frombuffer(b''.join(vb), np.uint8).reshape(-1, V4); qv = np.empty((len(b4), D), np.int8); qv[:, 0::2] = (b4 & 15).astype(np.int8) - 8; qv[:, 1::2] = (b4 >> 4).astype(np.int8) - 8
        pid = ids[j][np.argsort(pos[j])]; out = pid[np.argsort(-((qv.astype(np.float32) * self.scale) @ q))[:k]].astype(np.int64); t['rerank'] = time.perf_counter() - t0 - t['lookup'] - t['codes']; t['total'] = time.perf_counter() - t0
        return out, t


def run(mode, level, n, r, which='dev', nq=300):
    sys.path.insert(0, str(Path(__file__).parent)); from s3 import _quiet
    level, n, r, nq = int(level), int(n), int(r), int(nq); cl = Client(level); Q = qcache()[0] if which == 'dev' else np.load(S3 / 'typed.npz')['E']
    TT = np.load(OUT / 'exact' / 'dev-top100.npz')['idx'] if which == 'dev' else np.load(S3 / 'typed-exact.npz')['idx_none']; st = Store(mode)
    for q in Q[:10]:
        cl.search(st, q, n, r)
    reps = []
    for rep in range(3):
        bg = _quiet(); st.req = st.bytes = 0; tt = {k: [] for k in ('lookup', 'codes', 'rerank', 'total')}; rec10 = []
        for q, t_ in zip(Q[:nq], TT[:nq]):
            o, t = cl.search(st, q, n, r); rec10.append(len(set(o[:10].tolist()) & set(t_[:10].tolist())) / 10)
            for k in tt:
                tt[k].append(1000 * t[k])
        reps.append(dict(background_before=bg, background_after=round(busy_cores(3.0, exclude={os.getpid()}), 2), **{f'{k}_median_ms': float(np.median(v)) for k, v in tt.items()},
                         total_p95_ms=float(np.quantile(tt['total'], .95)), requests_per_query=st.req / nq, kib_per_query=st.bytes / nq / 1024, recall10=float(np.mean(rec10))))
        log(mode, level, n, r, reps[-1])
    rec = dict(mode=mode, level=level, N=n, R=r, which=which, nq=nq, host=None if mode == 'local' else HOST, lookup_mib=cl.lookup_bytes / 2**20,
               median_ms=float(np.median([x['total_median_ms'] for x in reps])), p95_ms=float(np.median([x['total_p95_ms'] for x in reps])), repeats=reps)
    (OUT / 's4' / f'http-{mode}{os.environ.get("OS_TAG", "")}-L{level}-N{n}-R{r}-{which}.json').write_text(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
