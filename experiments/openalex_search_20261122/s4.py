"""S4: our own centroid search from static files (env).

Files (OUT/s4/files/, served read-only by range from the LAN server through ~/.agent/openalex-search/s4):
  lookup.json            sizes, offsets of everything below, the int8 scale
  cent-pq32.u8           the existing 2^20 lookup (Q19's d50): every centroid's PQ32 code (32 B), loaded once by a client
  pq32-codebook.f32      (32, 256, 24) codebook of Q19's pq32 (fitted on 500K population rows)
  cent-f16.bin           the 2^20 centroids, float16, 1,536 B each: the lookup's rerank of its best 50 (one range each)
  offsets.u64            row offset of each centroid's block (2^20 + 1), loaded once
  blocks.bin             per centroid, contiguous: ids (u32 row index i) | PQ32 codes | labels (field u8, subfield u16,
                         topic u16, year u16): 43 B per work, one range per centroid
  vec-i8.bin             the works' vectors in the same order, int8 with one scale per dimension (768 B per work); the
                         rerank reads its candidates' ranges, adjacent candidates coalesced
  Rows are grouped by their nearest 2^20 centroid (the saved top-15's first).

  build              write the files (12 threads)
  run <mode> <N> <R> query loop: mode local (os.pread) | http (one keep-alive connection to the LAN server) | http6 (six
                     connections, as a browser) ; N centroids opened, R candidates reranked; queries = dev / typed / filtered
  sweep              local recall sweep over N = 4..128, R = 100, 400, dev and typed queries -> s4/sweep.json
"""
import http.client, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import OUT, N, D, Q19, CENT20, Cost, log, rows, unit, qcache, busy_cores

S4 = OUT / 's4'; F = S4 / 'files'; F.mkdir(parents=True, exist_ok=True); S3 = OUT / 's3'
BLK = 4 + 32 + 7
HOST = os.environ.get('OS_HTTP', '192.168.1.129:8800'); URLP = '/openalex-search/s4/'


def build():
    import faiss
    c = Cost('s4-build'); faiss.omp_set_num_threads(12); R = rows(); fine = np.ascontiguousarray(np.load(Q19 / 'top15-k20.i32.npy', mmap_mode='r')[:, 0])
    K = 1 << 20; order = np.argsort(fine, kind='stable').astype(np.int64); cnt = np.bincount(fine, minlength=K); off = np.zeros(K + 1, np.uint64); off[1:] = np.cumsum(cnt)
    off.tofile(F / 'offsets.u64'); ix = faiss.read_index(str(Q19 / 'pq32.faiss')); pq = faiss.downcast_index(ix).pq; M, ks, dsub = pq.M, pq.ksub, pq.dsub
    cb = faiss.vector_to_array(pq.centroids).reshape(M, ks, dsub).astype(np.float32); cb.tofile(F / 'pq32-codebook.f32')
    Cn = unit(np.load(CENT20)); Cn.astype(np.float16).tofile(F / 'cent-f16.bin'); ix.sa_encode(Cn).tofile(F / 'cent-pq32.u8')
    z = np.load(S3 / 'labels.npz'); S = np.load(__import__('common').STORE, mmap_mode='r')
    smp = np.sort(np.random.default_rng(1).choice(N, 200000, replace=False)); Xs = unit(S[R[smp]]); scale = (np.abs(Xs).max(0) / 127).astype(np.float32); scale.tofile(F / 'i8-scale.f32')
    fb = open(F / 'blocks.bin', 'wb'); fv = open(F / 'vec-i8.bin', 'wb'); B = 1 << 20
    cuts = np.unique(np.r_[0, off[np.searchsorted(off, np.arange(B, N, B))].astype(np.int64), N])   # chunk edges on centroid edges
    for a, b in zip(cuts[:-1], cuts[1:]):
        ii = order[a:b]; src = R[ii]; o = np.argsort(src); X = np.empty((b - a, D), np.float32); X[o] = S[src[o]]; X = unit(X)
        codes = ix.sa_encode(X); q8 = np.clip(np.rint(X / scale), -127, 127).astype(np.int8)
        # blocks are per centroid; within this chunk rows are already grouped and ordered, so write per-centroid segments in order
        fc = fine[ii]; cuts = np.flatnonzero(np.diff(fc)) + 1; starts = np.r_[0, cuts]; ends = np.r_[cuts, len(ii)]
        lab = np.empty((b - a, 7), np.uint8); lab[:, 0] = z['field'][ii]; lab[:, 1:3] = z['subfield'][ii].astype('<u2').view(np.uint8).reshape(-1, 2)
        lab[:, 3:5] = z['topic'][ii].astype('<u2').view(np.uint8).reshape(-1, 2); lab[:, 5:7] = z['year'][ii].astype('<i2').view(np.uint8).reshape(-1, 2)
        ids = ii.astype('<u4')
        for s, e in zip(starts, ends):
            fb.write(ids[s:e].tobytes()); fb.write(codes[s:e].tobytes()); fb.write(lab[s:e].tobytes())
        fv.write(q8.tobytes()); log('s4 build', b)
    fb.close(); fv.close()
    rec = dict(files={p.name: p.stat().st_size for p in F.iterdir()}, int8_dequant_cos_median=float(np.median((unit(np.clip(np.rint(Xs / scale), -127, 127) * scale) * Xs).sum(1))),
               centroids=K, empty_centroids=int((cnt == 0).sum()), rows_per_centroid=dict(median=float(np.median(cnt)), p99=float(np.quantile(cnt, .99)), max=int(cnt.max())),
               chunks=len(cuts) - 1)
    (F / 'lookup.json').write_text(json.dumps(dict(K=K, M=M, ksub=ks, dsub=dsub, block_bytes_per_work=BLK, vec_bytes_per_work=D, rows=N), indent=1))
    rec.update(c.done()); (S4 / 'build.json').write_text(json.dumps(rec, indent=1)); log(rec)


class Store:
    """Reads ranges locally (pread) or over HTTP (keep-alive; `conns` parallel connections) and counts requests and bytes."""
    def __init__(self, mode):
        self.mode = mode; self.req = 0; self.bytes = 0
        if mode == 'local':
            self.fd = {n: os.open(F / n, os.O_RDONLY) for n in ('cent-f16.bin', 'blocks.bin', 'vec-i8.bin')}
        else:
            self.n = 6 if mode == 'http6' else 1; self.cx = [http.client.HTTPConnection(HOST, timeout=30) for _ in range(self.n)]; self.pool = ThreadPoolExecutor(self.n) if self.n > 1 else None

    def _get(self, j, name, a, b):
        cx = self.cx[j]
        for attempt in range(2):
            try:
                cx.request('GET', URLP + name, headers={'Range': f'bytes={a}-{b - 1}'}); r = cx.getresponse(); d = r.read(); assert r.status == 206 and len(d) == b - a, (r.status, len(d), b - a); return d
            except (http.client.HTTPException, ConnectionError):
                cx.close(); self.cx[j] = cx = http.client.HTTPConnection(HOST, timeout=30)
        raise IOError('http failed')

    def read(self, name, ranges):
        self.req += len(ranges); self.bytes += sum(b - a for a, b in ranges)
        if self.mode == 'local':
            return [os.pread(self.fd[name], b - a, a) for a, b in ranges]
        if self.pool is None:
            return [self._get(0, name, a, b) for a, b in ranges]
        return list(self.pool.map(lambda x: self._get(x[0] % self.n, name, *x[1]), enumerate(ranges)))


class Searcher:
    def __init__(self):
        L = json.loads((F / 'lookup.json').read_text()); self.M = L['M']; self.cb = np.fromfile(F / 'pq32-codebook.f32', np.float32).reshape(L['M'], L['ksub'], L['dsub'])
        self.cpq = np.fromfile(F / 'cent-pq32.u8', np.uint8).reshape(-1, L['M']); self.off = np.fromfile(F / 'offsets.u64', np.uint64).astype(np.int64)
        self.scale = np.fromfile(F / 'i8-scale.f32', np.float32); self.ar = np.arange(self.M)

    def lut(self, q):
        return np.einsum('mkd,md->mk', self.cb, q.reshape(self.M, -1))

    def search(self, st, q, n, r, k=100, filt=None):
        """filt: (column index in the 7 label bytes as 'field'|'subfield'|'topic'|'year', predicate on the decoded values)."""
        t = {}; t0 = time.perf_counter(); T = self.lut(q); s = T[self.ar, self.cpq].sum(1); L_ = max(50, 2 * n); cand = np.argpartition(-s, L_)[:L_]
        cv = st.read('cent-f16.bin', [(int(c) * 2 * D, (int(c) + 1) * 2 * D) for c in cand]); cvv = np.frombuffer(b''.join(cv), np.float16).reshape(-1, D).astype(np.float32)
        top = cand[np.argsort(-(cvv @ q))[:n]]; t['lookup'] = time.perf_counter() - t0
        rr = [(self.off[c] * BLK, self.off[c + 1] * BLK) for c in top if self.off[c + 1] > self.off[c]]; blocks = st.read('blocks.bin', rr); ids = []; pos = []; sc = []
        for (a, b), (c, buf) in zip(rr, zip([c for c in top if self.off[c + 1] > self.off[c]], blocks)):
            m = (b - a) // BLK; arr = np.frombuffer(buf, np.uint8); i_ = arr[:4 * m].view('<u4'); cd = arr[4 * m:36 * m].reshape(m, 32); lb = arr[36 * m:].reshape(m, 7)
            keep = np.ones(m, bool) if filt is None else filt(lb)
            ids.append(i_[keep]); pos.append(np.arange(self.off[c], self.off[c + 1])[keep]); sc.append(T[self.ar, cd[keep]].sum(1))
        ids = np.concatenate(ids) if ids else np.zeros(0, np.uint32); pos = np.concatenate(pos) if pos else np.zeros(0, np.int64); sc = np.concatenate(sc) if sc else np.zeros(0)
        t['codes'] = time.perf_counter() - t0 - t['lookup']
        if len(ids) == 0:
            t['rerank'] = 0.0; t['total'] = time.perf_counter() - t0; return np.zeros(0, np.int64), t
        j = np.argsort(-sc)[:r]; p = np.sort(pos[j]); ranges = []
        for x in p:
            if ranges and ranges[-1][1] == x * D:
                ranges[-1][1] = (x + 1) * D
            else:
                ranges.append([x * D, (x + 1) * D])
        vb = st.read('vec-i8.bin', [tuple(x) for x in ranges]); V = np.frombuffer(b''.join(vb), np.int8).reshape(-1, D).astype(np.float32) * self.scale
        pid = ids[j][np.argsort(pos[j])]; out = pid[np.argsort(-(V @ q))[:k]].astype(np.int64); t['rerank'] = time.perf_counter() - t0 - t['lookup'] - t['codes']; t['total'] = time.perf_counter() - t0
        return out, t


def recall(I, T, k):
    return np.array([len(set(a[:k].tolist()) & set(b[:k].tolist())) / k for a, b in zip(I, T)])


def _filters():
    sys.path.insert(0, str(Path(__file__).parent)); import s3
    return s3._filters()


def _pred(mode, val):
    if mode == 'field':
        return lambda lb: lb[:, 0] == val
    if mode == 'subfield':
        return lambda lb: lb[:, 1:3].copy().view('<u2').ravel() == val
    y0, y1 = val
    return lambda lb: (lambda y: (y >= y0) & (y <= y1))(lb[:, 5:7].copy().view('<i2').ravel())


def sweep(ns='4,8,16,32,64,128', rs='100,400', nd=1024):
    S = Searcher(); st = Store('local'); out = []; Qd, _ = qcache(); Td = np.load(OUT / 'exact' / 'dev-top100.npz')['idx']; Qd, Td = Qd[:int(nd)], Td[:int(nd)]   # first 1,024 dev queries
    ty = np.load(S3 / 'typed.npz'); Et = ty['E']; TT = np.load(S3 / 'typed-exact.npz'); f = _filters()
    for n in map(int, ns.split(',')):
        for r in map(int, rs.split(',')):
            for name, Q, T, fl in [('dev', Qd, Td, None), ('typed', Et, TT['idx_none'], None)] + [(f'filtered-{m}', Et, TT[f'idx_{m}'], m) for m in ('field', 'subfield', 'year')]:
                st.req = st.bytes = 0; I = []; tt = []
                for j, q in enumerate(Q):
                    filt = None if fl is None else _pred(fl, (2015, 2020) if fl == 'year' else int(f[fl][j]))
                    o, t = S.search(st, q, n, r, 100, filt); I.append(np.pad(o, (0, 100 - len(o)), constant_values=-1)); tt.append(t['total'])
                I = np.array(I); rec = dict(queries=name, N=n, R=r, recall10=float(recall(I, T, 10).mean()), recall100=float(recall(I, T, 100).mean()), full100=float((I >= 0).all(1).mean()),
                                           requests_per_query=st.req / len(Q), kib_per_query=float(st.bytes / len(Q) / 1024), local_median_ms_unquiet=1000 * float(np.median(tt)))
                np.save(S4 / f'sweep-{name}-N{n}-R{r}.npy', I); out.append(rec); log(rec)
    (S4 / 'sweep.json').write_text(json.dumps(out, indent=1))


def run(mode, n, r, which='dev', nq=500):
    """Latency on a quiet machine, three repeats, background recorded."""
    sys.path.insert(0, str(Path(__file__).parent)); from s3 import _quiet
    S = Searcher(); n, r, nq = int(n), int(r), int(nq); Q = qcache()[0] if which == 'dev' else np.load(S3 / 'typed.npz')['E']; reps = []
    st = Store(mode)
    for q in Q[:20]:
        S.search(st, q, n, r)
    for rep in range(3):
        bg = _quiet(); st.req = st.bytes = 0; tt = {k: [] for k in ('lookup', 'codes', 'rerank', 'total')}
        for q in Q[:nq]:
            _, t = S.search(st, q, n, r)
            for k in tt:
                tt[k].append(1000 * t[k])
        reps.append(dict(background_before=bg, **{f'{k}_median_ms': float(np.median(v)) for k, v in tt.items()}, total_p95_ms=float(np.quantile(tt['total'], .95)),
                         requests_per_query=st.req / nq, kib_per_query=st.bytes / nq / 1024))
        log(mode, n, r, reps[-1])
    rec = dict(mode=mode, N=n, R=r, which=which, host=HOST if mode != 'local' else None, median_ms=float(np.median([x['total_median_ms'] for x in reps])),
               p95_ms=float(np.median([x['total_p95_ms'] for x in reps])), repeats=reps)
    (S4 / f'run-{mode}-N{n}-R{r}-{which}.json').write_text(json.dumps(rec, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
