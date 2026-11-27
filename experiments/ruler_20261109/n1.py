"""MONET 104M world (latent-labs/guides/plan-monet-100m-world-20261119.md, N0 to N9; the lab side builds the bundles).

Row ids are global MONET rows (vector-sources.json order: pool-20m [0, 19,344,847), then pool-complement-88m). Every
per-row array here is in **storage order**: the order the world's vectors are stored, so each pass reads its stores
near-sequentially (a sorted full copy would be 159 GB, over the plan's storage ceiling):
  segment A  the 69,722,800 universality clean references, in role order (Q3's head + H2's staged tail, frozen PCA-768)
  segment B  kept pool rows outside A, in pool order (M1's PCA-768 copy of the pool)
  segment C  every other kept row, in global order (a new PCA-768 copy made here: pca768-c.f16.npy)
rows.npy maps a position to its global row. Held, sealed and query-role rows are dropped by identity before any vector is
read (M1's C1 rule over all rows); 100,000 further rows are held out as "new images" (never fitted, never placed except N8).

  n0                 inventory and storage forecast
  n1                 rows and roles
  n2 [procs]         PCA-768 of segment C (and of the new-image rows outside A and B), digests checked
  fit <name>         env/emeans, GPU: spherical e-means, 3 epochs, streamed (15, 18, 20, q10 = one per 500 rows)
  search             GPU: truth (top 0.1%, 1% histogram), top 15 at 2^20, top 1 at 2^18 / 2^15 / q10, N6 positions, graphs
  place              CPU: chain c20-18-15 with N6 at the top, every row by micro_source10
  client             pq64 client file at 2^20 (I1's recipe: codebook on 500K world rows)
  queries            client-path lookup and placement of the 4,096 queries
  score              GPU: wider score, strict shares at 0.1% / 1%, B15, for the chain (d50 and exact queries) and N6 alone
  newimg             GPU + CPU: the 100,000 held-out rows through the client path; the old 69.7M file on the 34M rows it never saw
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'n' / 'monet-104m'
M1 = ROOT / 'm' / 'hunt-monet'; H2 = ROOT / 'h' / 'h2'
NALL = 103816750; NPOOL = 19344847; D = 768
POOL = Path('/data2/monet/pool-20m'); COMP = Path('/data2/monet/pool-complement-88m')
U = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/monet')
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-full')
IDMETA = Path('/data/latent-basemap/sandbox/hierarchy-20261018/monet-identity-metadata-v1')
PCAREC = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-pca768/identity/pca-vector-digest-receipt.json')
THUMBS = Path('/data2/monet/pool-20m-thumbs256/shards')
SEED = 20261119; NQ = 4096; NNEW = 100000
HELD_KINDS = ('heldout', 'sealed_metadata_only', 'fitted_rotation')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def lease(tag):
    from experiments.ruler_20261109.t2 import lease as L  # fail-closed wait + 26 GiB torch cap
    return L(f'n1-{tag}')


def free_gib(p):
    s = os.statvfs(p); return round(s.f_bavail * s.f_frsize / 2**30, 1)


# ---------------------------------------------------------------- N0
def n0():
    OUT.mkdir(parents=True, exist_ok=True)
    stores = {'A head (Q3, role positions 0..19M)': ROOT / 'f/q3/monet-ref19m.f16.npy', 'A tail (H2 staged, role positions 19M..69.7M)': H2 / 'ref-tail.f16.npy',
              'B pool (M1, kept pool rows)': M1 / 'pca768.f16.npy', 'frozen PCA model': Path('/data2/monet/random-dino-6m/pca768-model.npz'),
              'DINO pool': POOL / 'dino1536.f16.npy', 'DINO complement': COMP / 'dino1536.f16.npy', 'thumbnail store (256px, all rows)': THUMBS}
    rec = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), free_gib={p: free_gib(p) for p in ('/', '/data', '/data2')}, floors_gib={'/data': 400, '/data2': 300},
               ceilings=dict(gpu_stage_hours=8, cpu_core_hours=100, new_gib=160),
               stores={k: dict(path=str(v), real=str(Path(v).resolve()), bytes=(Path(v).stat().st_size if Path(v).is_file() else None)) for k, v in stores.items()})
    for k, v in rec['stores'].items():
        assert not v['real'].startswith('/archive'), k
    ref = np.load(U / 'roles' / 'reference_clean.rows.u32.npy', mmap_mode='r'); pool = np.load(M1 / 'rows.npy')
    inref = np.isin(pool, np.asarray(ref).astype(np.int64))
    cov = dict(reference_clean=int(len(ref)), m1_pool_kept=int(len(pool)), m1_pool_kept_in_reference=int(inref.sum()), covered_by_A_or_B=int(len(ref) + (~inref).sum()))
    cov['needing_pca_upper_bound'] = NALL - cov['covered_by_A_or_B']; rec['coverage'] = cov
    gb = lambda n, b: round(n * b / 2**30, 1)
    rec['forecast_gib'] = {
        'N2 PCA-768 for rows with none (upper bound, before held rows are dropped)': gb(cov['needing_pca_upper_bound'], 2 * D),
        'N1 rows, roles, thumbnail validity': 2.5,
        'N4 top-15 ids at 2^20 (int32) + top-1 cosines + assignments': gb(NALL, 15 * 4 + 4 + 12),
        'N4 truth (4,096 x top 0.1%, int32) + network positions': gb(NQ * (NALL // 1000), 4) + gb(NALL, 12),
        'N3 centroids (2^15, 2^18, 2^20, ~207K q10, float32)': gb((1 << 15) + (1 << 18) + (1 << 20) + 207600, 4 * D),
        'N5 layer + offsets + lab frame coords': gb(NALL, 12 + 6 + 12),
        'N6 client (pq64 codes, positions, codebook, f16 vectors)': 1.7,
        'N8 the 34M rows under the old file: ids and two placements': gb(34100000, 2 * 15 * 4 + 24),
        'N9 labels, leaves': gb(NALL, 4 * 6),
        'N10 bundles (plan estimate, both leaf sizes; forecast again before N10)': 9.0}
    rec['forecast_total_gib'] = round(sum(rec['forecast_gib'].values()), 1)
    rec['after_forecast_free_gib_data2'] = round(rec['free_gib']['/data2'] - rec['forecast_total_gib'], 1)
    assert rec['forecast_total_gib'] <= 160 and rec['after_forecast_free_gib_data2'] >= 300, rec
    (OUT / 'n0.json').write_text(json.dumps(rec, indent=1)); log('n0', json.dumps({k: rec[k] for k in ('free_gib', 'coverage', 'forecast_total_gib', 'after_forecast_free_gib_data2')}))


# ---------------------------------------------------------------- N1
def n1():
    """Rows by identity only; no vector is read."""
    if (OUT / 'roles.json').exists():
        print('done'); return
    t = time.monotonic(); rec = dict(rule="M1's C1 rule over all 103,816,750 rows: drop every row in a universality MONET role of kind heldout, sealed_metadata_only "
                                          "or fitted_rotation, every row of the evaluation query set and the benchmark's dev and test query rows, and every row "
                                          "sharing an identity component with any of them; ids only, no vectors read")
    vs = json.loads((BENCH / 'identity' / 'vector-sources.json').read_text())
    assert [r['path'] for r in vs['source_records']] == [str(POOL / 'dino1536.f16.npy'), str(COMP / 'dino1536.f16.npy')] and vs['expected_rows'] == NALL
    assert vs['source_records'][1]['full_position_start'] == NPOOL
    # identity of the complement rows: id-prefix / id-value against the complement's id.npy, every 97th row (the pool was checked row by row in M1)
    pre = np.load(IDMETA / 'id-prefix.u16.npy', mmap_mode='r'); val = np.load(IDMETA / 'id-value.u64.npy', mmap_mode='r'); cid = np.load(COMP / 'id.npy', allow_pickle=True)  # object strings, 1.9 GB
    sel = np.arange(0, len(cid), 97); ids = np.asarray(cid[sel]); p = np.array([int(x[:3]) for x in ids], np.uint16); v = np.array([int(x[4:], 16) for x in ids], np.uint64)
    bad = int(((p != np.asarray(pre[NPOOL + sel])) | (v != np.asarray(val[NPOOL + sel]))).sum()); assert bad == 0 and len(cid) == NALL - NPOOL
    rec['row_space'] = dict(rows=NALL, pool=NPOOL, complement=int(len(cid)), complement_identity_checked=int(len(sel)), complement_identity_mismatches=bad,
                            pool_identity='checked row by row in M1 (0 mismatches)')
    roles = json.loads((U / 'roles.json').read_text())['records']; held = {}
    for name, r in roles.items():
        if r['role'] in HELD_KINDS:
            held[name] = np.load(U / 'roles' / f'{name}.rows.u32.npy').astype(np.int64)
    held['evaluation-v1 queries'] = np.load(U / 'evaluation-v1' / 'queries.npz')['source_rows'].astype(np.int64)
    RV = BENCH / 'roles-paired-assignment-rowwise-v3'
    for nm in ('dev_queries', 'test_queries'):
        held[f'benchmark {nm}'] = np.load(RV / f'{nm}.source_rows.i64.npy').astype(np.int64)
        held[f'benchmark {nm} identity components'] = np.load(RV / f'{nm}.identity_components.source_rows.u64.npy').astype(np.int64)
    allheld = np.unique(np.concatenate(list(held.values()))); comp = np.load(U / 'components.u32.npy', mmap_mode='r'); assert len(comp) == NALL
    hc = np.unique(np.asarray(comp[allheld])); drop = np.zeros(NALL, bool); drop[allheld] = True; direct = int(drop.sum())
    for a in range(0, NALL, 1 << 23):
        b = min(NALL, a + (1 << 23)); drop[a:b] |= np.isin(np.asarray(comp[a:b]), hc)
    rec['roles'] = {k: int(len(x)) for k, x in held.items()}; rec['held_rows_total'] = int(len(allheld)); rec['held_rows_dropped'] = direct
    rec['component_rows_dropped'] = int(drop.sum()) - direct; rec['dropped'] = int(drop.sum()); kept = ~drop; rec['kept'] = int(kept.sum())
    # M1's pool rows are this rule's pool rows
    m1rows = np.load(M1 / 'rows.npy'); assert np.array_equal(m1rows, np.flatnonzero(kept[:NPOOL])), 'M1 pool rows differ'
    # new images: 100,000 kept rows, uniform
    keptrows = np.flatnonzero(kept); rng = np.random.default_rng(SEED); newimg = np.sort(rng.choice(keptrows, NNEW, replace=False)); world = kept.copy(); world[newimg] = False
    # storage order
    ref = np.load(U / 'roles' / 'reference_clean.rows.u32.npy').astype(np.int64); assert kept[ref].all(), 'a clean reference is a held row'
    inA = np.zeros(NALL, bool); inA[ref] = True
    segA = np.flatnonzero(world[ref]); rowsA = ref[segA]                                   # role positions, ascending
    inB = np.zeros(NALL, bool); inB[m1rows] = True; inB &= ~inA
    m1pos = np.flatnonzero(inB[m1rows]); segB = m1pos[world[m1rows[m1pos]]]; rowsB = m1rows[segB]  # positions in M1's rows.npy
    cfile = np.flatnonzero(kept & ~inA & ~inB)                                              # rows of the new PCA file (global order)
    segC = np.flatnonzero(world[cfile]); rowsC = cfile[segC]
    rows = np.concatenate([rowsA, rowsB, rowsC]); assert len(rows) == int(world.sum()) and len(np.unique(rows)) == len(rows)
    np.save(OUT / 'rows.npy', rows); np.save(OUT / 'seg-a-rolepos.npy', segA); np.save(OUT / 'seg-b-m1pos.npy', segB); np.save(OUT / 'seg-c-filepos.npy', segC)
    np.save(OUT / 'pca-c-rows.npy', cfile); np.save(OUT / 'newimg-rows.npy', newimg)
    # where each new image's vector is: (store, index)
    rpos = np.full(NALL, -1, np.int64); rpos[ref] = np.arange(len(ref)); bpos = np.full(NALL, -1, np.int64); bpos[m1rows] = np.arange(len(m1rows)); cpos = np.full(NALL, -1, np.int64); cpos[cfile] = np.arange(len(cfile))
    st = np.where(inA[newimg], 0, np.where(inB[newimg], 1, 2)); ix = np.where(st == 0, rpos[newimg], np.where(st == 1, bpos[newimg], cpos[newimg])); assert (ix >= 0).all()
    np.savez(OUT / 'newimg-src.npz', store=st, index=ix)
    qpos = np.sort(np.random.default_rng(SEED + 1).choice(len(rows), NQ, replace=False)); np.save(OUT / 'queries-pos.npy', qpos); np.save(OUT / 'queries.npy', rows[qpos])
    rec.update(world=int(len(rows)), segments=dict(A_reference_clean=int(len(segA)), B_pool_outside_A=int(len(segB)), C_new_pca=int(len(segC))),
               pca_c_file_rows=int(len(cfile)), new_images=dict(n=NNEW, rule=f'uniform over kept rows, numpy default_rng({SEED}); out of every fit and map', in_A=int((st == 0).sum()), in_B=int((st == 1).sum()), in_C=int((st == 2).sum())),
               rows_reference_never_saw=int(len(rows) - len(segA)),
               queries=dict(n=NQ, rule=f'uniform over world positions, default_rng({SEED + 1}); they stay in the world', file='queries-pos.npy (storage positions), queries.npy (global rows)'),
               order='storage order: A (role order), B (pool order), C (global order); rows.npy maps position -> global row', seconds=time.monotonic() - t)
    (OUT / 'roles.json').write_text(json.dumps(rec, indent=1)); log('n1', json.dumps({k: rec[k] for k in ('dropped', 'kept', 'world', 'segments', 'pca_c_file_rows', 'new_images')}))


# ---------------------------------------------------------------- N2: PCA-768 for the rows with none
def _pca_init():
    global _PC
    r = json.loads(PCAREC.read_text()); tr = r['pca_transform']; model = np.load(tr['model_path'])
    mean = np.ascontiguousarray(model['mean'], np.float32); comps = np.ascontiguousarray(model['components'], np.float32)
    assert hashlib.sha256(mean.tobytes()).hexdigest() == tr['mean_sha256'] and hashlib.sha256(comps.tobytes()).hexdigest() == tr['components_sha256']
    _PC = dict(mean=mean, comps=comps, dig=np.load(r['digests']['path'], mmap_mode='r'), src=np.load(COMP / 'dino1536.f16.npy', mmap_mode='r'), op=tr['operation'], model=tr['model_path'])


def _pca_block(args):
    """M1's C2 operation: a 20,000-row source block, its kept rows padded to 20,000, frozen PCA, unit, float16, digests."""
    from threadpoolctl import threadpool_limits
    a, b, want = args; BLK = 20000
    with threadpool_limits(limits=4):
        raw = np.asarray(_PC['src'][a - NPOOL:b - NPOOL], np.float32)[want - a]; m = len(raw)
        pad = np.zeros((BLK, 1536), np.float32); pad[:m] = raw
        y = (pad - _PC['mean']) @ _PC['comps']; y /= np.linalg.norm(y, axis=1, keepdims=True) + np.float32(1e-12)
    v = np.ascontiguousarray(y[:m].astype('<f2'))
    h = np.array([np.void(hashlib.blake2b(memoryview(x).cast('B'), digest_size=16).digest()) for x in v], dtype='V16')
    return a, v, int((h != np.asarray(_PC['dig'][want])).sum())


def n2(procs=6):
    from multiprocessing import get_context
    target = OUT / 'pca768-c.f16.npy'
    if (OUT / 'pca768-c.json').exists():
        print('done'); return
    rows = np.load(OUT / 'pca-c-rows.npy'); n = len(rows); assert rows.min() >= NPOOL, 'segment C rows are all complement rows'
    BLK = 20000; tasks = []
    for a in range(NPOOL, NALL, BLK):
        lo, hi = np.searchsorted(rows, [a, min(NALL, a + BLK)])
        if hi > lo:
            tasks.append((a, min(NALL, a + BLK), rows[lo:hi]))
    pos = {t[0]: int(np.searchsorted(rows, t[2][0])) for t in tasks}
    hdr = {'descr': '<f2', 'fortran_order': False, 'shape': (n, D)}; t0 = time.monotonic(); done = 0; bad = 0
    with open(target, 'wb') as f:
        np.lib.format.write_array_header_1_0(f, hdr); base = f.tell(); f.truncate(base + n * D * 2)
    fd = os.open(target, os.O_WRONLY)
    try:
        with get_context('spawn').Pool(int(procs), initializer=_pca_init) as pool:
            for k, (a, v, nb) in enumerate(pool.imap_unordered(_pca_block, tasks, chunksize=4)):
                os.pwrite(fd, v.tobytes(), base + pos[a] * D * 2); done += len(v); bad += nb
                if k % 200 == 199:
                    os.fdatasync(fd); log('n2', done, n, 'digest mismatches', bad, round(time.monotonic() - t0), 's')
        os.fdatasync(fd)
    finally:
        os.close(fd)
    assert done == n and bad == 0, (done, n, bad)
    r = json.loads(PCAREC.read_text()); tr = r['pca_transform']
    rec = dict(rows=n, dim=D, dtype='float16', order='pca-c-rows.npy (global order)', model=tr['model_path'], operation=tr['operation'], block_rows=BLK, blas_threads=4, procs=int(procs),
               digest_mismatches=bad, digest_checked=n, bytes=target.stat().st_size, seconds=time.monotonic() - t0)
    (OUT / 'pca768-c.json').write_text(json.dumps(rec, indent=1)); log('n2 done', rec)


# ---------------------------------------------------------------- the world's vectors
class Pop:
    """World rows as float32 PCA-768 (unit up to float16 rounding), storage order, read in place from A, B and C."""
    def __init__(self):
        # index arrays in RAM (830 MB): __getitem__ indexes them per call, and a memmap would be re-read from disk every time
        self.a = np.load(OUT / 'seg-a-rolepos.npy'); self.b = np.load(OUT / 'seg-b-m1pos.npy'); self.c = np.load(OUT / 'seg-c-filepos.npy')
        self.na, self.nb, self.nc = len(self.a), len(self.b), len(self.c); self.n = self.na + self.nb + self.nc; self.dim = D
        self.head = np.load(ROOT / 'f/q3/monet-ref19m.f16.npy', mmap_mode='r'); self.tail = np.load(H2 / 'ref-tail.f16.npy', mmap_mode='r'); self.HEAD = len(self.head)
        self.B = np.load(M1 / 'pca768.f16.npy', mmap_mode='r'); self.C = np.load(OUT / 'pca768-c.f16.npy', mmap_mode='r')

    def _rng(self, store, idx):
        """Rows idx (ascending) of a store, read as one covering slice."""
        if not len(idx):
            return np.zeros((0, D), np.float32)
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        return np.asarray(store[lo:hi], np.float32)[np.asarray(idx) - lo]

    def _a(self, rp):
        h = rp < self.HEAD; out = []
        if h.any():
            out.append(self._rng(self.head, rp[h]))
        if (~h).any():
            out.append(self._rng(self.tail, rp[~h] - self.HEAD))
        return np.concatenate(out) if len(out) > 1 else out[0]

    def read(self, a, b):
        out = []; na, nab = self.na, self.na + self.nb
        if a < na:
            out.append(self._a(np.asarray(self.a[a:min(b, na)])))
        if b > na and a < nab:
            out.append(self._rng(self.B, np.asarray(self.b[max(a, na) - na:min(b, nab) - na])))
        if b > nab:
            out.append(self._rng(self.C, np.asarray(self.c[max(a, nab) - nab:b - nab])))
        return np.concatenate(out) if len(out) > 1 else out[0]

    def __getitem__(self, idx):
        idx = np.asarray(idx).ravel(); o = np.argsort(idx, kind='stable'); s = idx[o]; out = np.empty((len(idx), D), np.float32)
        na, nab = self.na, self.na + self.nb
        for lo, hi, f in ((0, na, lambda x: self._gather_a(np.asarray(self.a)[x])), (na, nab, lambda x: np.asarray(self.B[np.asarray(self.b)[x - na]], np.float32)),
                          (nab, self.n, lambda x: np.asarray(self.C[np.asarray(self.c)[x - nab]], np.float32))):
            m = (s >= lo) & (s < hi)
            if m.any():
                out[o[m]] = f(s[m])
        return out

    def _gather_a(self, rp):
        out = np.empty((len(rp), D), np.float32); h = rp < self.HEAD
        if h.any():
            out[h] = self.head[rp[h]]
        if (~h).any():
            out[~h] = self.tail[rp[~h] - self.HEAD]
        return out


def newimg_vectors():
    """The 100,000 held-out rows' vectors (N8 only), from whichever store holds them."""
    z = np.load(OUT / 'newimg-src.npz'); st, ix = z['store'], z['index']; out = np.empty((len(st), D), np.float32)
    head = np.load(ROOT / 'f/q3/monet-ref19m.f16.npy', mmap_mode='r'); tail = np.load(H2 / 'ref-tail.f16.npy', mmap_mode='r'); HEAD = len(head)
    B = np.load(M1 / 'pca768.f16.npy', mmap_mode='r'); C = np.load(OUT / 'pca768-c.f16.npy', mmap_mode='r')
    for k, (store, sel) in enumerate(((head, (st == 0) & (ix < HEAD)), (tail, (st == 0) & (ix >= HEAD)), (B, st == 1), (C, st == 2))):
        if sel.any():
            i = ix[sel] - (HEAD if k == 1 else 0); o = np.argsort(i); r = np.empty((len(i), D), np.float32); r[o] = store[i[o]]; out[sel] = r
    return out



# ---------------------------------------------------------------- N3: centroid levels (env/emeans, GPU)
LEVELS = {'15': 1 << 15, '18': 1 << 18, '20': 1 << 20}
BLOCK = 65536


def fit(name, epochs=3):
    """M1's fit (streamed spherical e-means, H2's block order: random 65,536-row block order, shuffled within blocks) on every
    world row; name 15 / 18 / 20, or q10 (one centroid per 500 rows)."""
    import torch, queue, threading
    from faiss.contrib.e_means import Emeans
    d = OUT / 'levels' / name; d.mkdir(parents=True, exist_ok=True)
    if (d / 'centroids.npy').exists():
        print('done', name); return
    pop = Pop(); n = pop.n; SEEDF = SEED + len(name) * 7 + sum(map(ord, name)); k = int(round(n / 500)) if name == 'q10' else LEVELS[name]
    rng = np.random.default_rng(SEEDF); init = np.sort(rng.choice(n, k, replace=False)); start = np.concatenate([pop[init[a:a + (1 << 16)]] for a in range(0, k, 1 << 16)])
    nblk = (n + BLOCK - 1) // BLOCK; rs = np.random.default_rng(SEEDF + 7)

    def blocks(order, depth=4):
        q = queue.Queue(depth); end = object()
        def work():
            for j in order:
                a = int(j) * BLOCK; x = pop.read(a, min(n, a + BLOCK)); q.put(x[rs.permutation(len(x))])
            q.put(end)
        threading.Thread(target=work, daemon=True).start()
        while (x := q.get()) is not end:
            yield x
    g = lease(f'fit-{name}'); t = time.monotonic(); rec = dict(name=name, k=k, rows=n, epochs=int(epochs), seed=SEEDF, spherical=True, streamed=True, order="H2's rule")
    try:
        torch.cuda.reset_peak_memory_stats(); em = Emeans(D, k, nepochs=int(epochs), seed=SEEDF, spherical=True); em.begin(n, torch.from_numpy(start).cuda()); del start
        B = int(em.recipe['batch_size']); P = 1 << 18; rec.update(batch_size=B, epoch_rows=[int(x) for x in em.recipe['epoch_rows']])
        for e, nrows in enumerate(em.recipe['epoch_rows']):
            fed = 0; inb = 0; buf = []
            for x in blocks(rng.permutation(nblk)):
                buf.append(x)
                while buf and fed < nrows:
                    cur = np.concatenate(buf) if len(buf) > 1 else buf[0]; buf = []
                    take = min(B - inb, nrows - fed, len(cur), P); piece, rest = cur[:take], cur[take:]
                    r = em.accumulate(torch.from_numpy(np.ascontiguousarray(piece)).cuda()); inb += take; fed += take
                    if inb == B or fed == nrows:
                        em.update(r); inb = 0
                    if len(rest):
                        buf = [rest]
                if fed >= nrows:
                    break
            em.end_epoch(); log('fit', name, 'epoch', e, round(time.monotonic() - t), 's')
        C = em.finalize(); torch.cuda.synchronize(); rec.update(wall_seconds=time.monotonic() - t, peak_bytes=int(torch.cuda.max_memory_allocated()))
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); assert np.isfinite(C).all() and len(C) == k
    np.save(d / 'centroids.npy', C); (d / 'fit.json').write_text(json.dumps(rec, indent=1)); log('fit', rec)


def cent(name):
    return np.load(OUT / 'levels' / name / 'centroids.npy')


NETDIR = H2 / 'monet' / 'fits' / 'monet-n6000000-w2048-d3-s42'


def model_path():
    return NETDIR / 'model-u650874.pt'


# ---------------------------------------------------------------- N4: search (pinned env, GPU)
NB = 65536  # similarity histogram bins over [-1, 1] for each query's top-1% threshold


def _prefetch(pop, n, CH, depth=3):
    import queue, threading
    q = queue.Queue(depth); end = object()
    def work():
        for a in range(0, n, CH):
            q.put((a, pop.read(a, min(n, a + CH))))
        q.put(end)
    threading.Thread(target=work, daemon=True).start()
    while (it := q.get()) is not end:
        yield it


def search():
    """One lease, two passes over the world's vectors (exact float32, TF32 off):
      truth   each query's exact top 0.1% (ids by descending cosine, own row excluded) and a 65,536-bin histogram of its
              cosines for the top-1% threshold
      assign  every row: top 15 at 2^20 (+ top-1 cosine), top 1 at 2^18, 2^15 and q10, its N6 network position; per (query,
              q10 centroid) the count of the query's top 0.1% rows (Q10's stream)
      graphs  2^15 16-NN, 2^18 -> 30 nearest 2^15, 2^20 -> 30 nearest 2^18, q10 15-NN with cosines, queries' 2 nearest q10,
              2^18 and 2^20 nearest neighbours"""
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    if (OUT / 'search.json').exists():
        print('done'); return
    pop = Pop(); n = pop.n; qpos = np.load(OUT / 'queries-pos.npy'); ntop = n // 1000; n1p = n // 100; CH = 1 << 20
    C = {k: cent(k) for k in ('15', '18', '20', 'q10')}; Qv = pop[qpos]; Qv /= np.linalg.norm(Qv, axis=1, keepdims=True); np.save(OUT / 'queries.f32.npy', Qv)
    g = lease('search'); t0 = time.monotonic(); rec = dict(rows=n, ntop=ntop, n1pct=n1p, precision='float32, TF32 off')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        Qt = torch.from_numpy(Qv).cuda(); qp = torch.from_numpy(qpos).cuda()
        tv = torch.full((NQ, ntop), -9.0, device='cuda'); ti = torch.zeros((NQ, ntop), dtype=torch.int32, device='cuda'); hist = torch.zeros((NQ, NB), dtype=torch.int32, device='cuda')
        for a, xh in _prefetch(pop, n, CH):
            x = torch.from_numpy(xh).cuda(); x /= x.norm(dim=1, keepdim=True); ids = torch.arange(a, a + len(x), device='cuda', dtype=torch.int32)
            for q0 in range(0, NQ, 256):
                s_ = Qt[q0:q0 + 256] @ x.T; me = qp[q0:q0 + 256] - a; ok = (me >= 0) & (me < len(x))
                if ok.any():
                    s_[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
                b_ = ((s_.clamp(-1, 1) + 1) * (NB / 2)).long().clamp_(0, NB - 1); b_[s_ < -2] = 0
                hist[q0:q0 + 256].scatter_add_(1, b_, torch.ones_like(b_, dtype=torch.int32)); del b_
                v, i = torch.topk(torch.cat([tv[q0:q0 + 256], s_], 1), ntop, dim=1); del s_
                old = torch.gather(ti[q0:q0 + 256], 1, i.clamp(max=ntop - 1)); new = ids[(i - ntop).clamp(min=0)]
                ti[q0:q0 + 256] = torch.where(i < ntop, old, new); tv[q0:q0 + 256] = v; del v, i, old, new
            if (a // CH) % 8 == 0:
                log('truth', a + len(x), n, round(time.monotonic() - t0), 's')
        thr = tv[:, -1].clone(); np.save(OUT / 'true-top.i32.npy', ti.cpu().numpy()); np.save(OUT / 'true-thr.npy', thr.cpu().numpy())
        hc = hist.cpu().numpy().astype(np.int64); del tv, ti, hist; torch.cuda.empty_cache()
        cum = np.cumsum(hc[:, ::-1], axis=1); jb = (cum >= n1p).argmax(1); thr1 = 1 - 2 * (jb + 1) / NB  # lower edge of the bin where the top 1% is reached
        np.save(OUT / 'true-thr1.npy', thr1.astype(np.float32)); rec['truth_seconds'] = time.monotonic() - t0
        # assignments
        Ct = {k: torch.from_numpy(v).cuda() for k, v in C.items()}; kq = len(C['q10']); net = global_checkpoint(model_path(), 'cuda')[0]
        top15 = np.lib.format.open_memmap(OUT / 'top15-20.i32.npy', 'w+', np.int32, (n, 15)); cos1 = np.lib.format.open_memmap(OUT / 'cos1-20.f16.npy', 'w+', np.float16, (n,))
        netpos = np.lib.format.open_memmap(OUT / 'network.f32.npy', 'w+', np.float32, (n, 3)); lab = {k: np.empty(n, np.int32) for k in ('15', '18', 'q10')}
        counts = torch.zeros((NQ, kq), dtype=torch.int32, device='cuda'); t1 = time.monotonic(); B = 1024  # 1,024 x 2^20 x 4 B = 4.3 GB per block
        for k_, (a, xh) in enumerate(_prefetch(pop, n, CH)):
            x = torch.from_numpy(xh).cuda(); x /= x.norm(dim=1, keepdim=True); m = len(x); I = []; S1 = []
            for c in range(0, m, B):
                v, i = torch.topk(x[c:c + B] @ Ct['20'].T, 15, dim=1); I.append(i.int()); S1.append(v[:, 0]); del v, i
            top15[a:a + m] = torch.cat(I).cpu().numpy(); cos1[a:a + m] = torch.cat(S1).cpu().numpy().astype(np.float16); del I, S1
            for k in ('15', '18', 'q10'):
                bk = max(B, (1 << 30) // len(C[k])); out = []
                for c in range(0, m, bk):
                    out.append((x[c:c + bk] @ Ct[k].T).argmax(1).int())
                L = torch.cat(out); lab[k][a:a + m] = L.cpu().numpy()
                if k == 'q10':
                    Lq = L.long()
            netpos[a:a + m] = forward_global(net, xh / np.linalg.norm(xh, axis=1, keepdims=True), batch=65536)
            for q0 in range(0, NQ, 256):
                s_ = Qt[q0:q0 + 256] @ x.T; me = qp[q0:q0 + 256] - a; ok = (me >= 0) & (me < m)
                if ok.any():
                    s_[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
                hit = s_ >= thr[q0:q0 + 256, None]; r_, c_ = torch.nonzero(hit, as_tuple=True)
                counts[q0:q0 + 256].index_put_((r_, Lq[c_]), torch.ones_like(r_, dtype=torch.int32), accumulate=True); del s_, hit, r_, c_
            if k_ % 8 == 0:
                for mm in (top15, cos1, netpos):
                    mm.flush()
                el = time.monotonic() - t1; log('assign', a + m, n, round(el), 's', f'forecast {el / (a + m) * n / 3600:.2f} h')
        for mm in (top15, cos1, netpos):
            mm.flush()
        del top15, cos1, netpos; rec['assign_seconds'] = time.monotonic() - t1

        def knn(A, Bm, k, blk=None):
            I_ = []; V_ = []; blk = blk or max(64, min(4096, (1 << 29) // len(Bm)))  # score block <= 2 GiB
            for c in range(0, len(A), blk):
                v, i = torch.topk(A[c:c + blk] @ Bm.T, k, dim=1); I_.append(i); V_.append(v)
            return torch.cat(I_).cpu().numpy(), torch.cat(V_).cpu().numpy()
        G15, _ = knn(Ct['15'], Ct['15'], 17); p18, _ = knn(Ct['18'], Ct['15'], 30); p20, _ = knn(Ct['20'], Ct['18'], 30)
        Gq, Sq = knn(Ct['q10'], Ct['q10'], 16); qc, _ = knn(Qt, Ct['q10'], 2); G18, _ = knn(Ct['18'], Ct['18'], 2); G20, _ = knn(Ct['20'], Ct['20'], 2)
        counts = counts.cpu().numpy(); rec['gpu_seconds'] = time.monotonic() - t0
    finally:
        g.release()
    self_ = G15[:, 0] == np.arange(len(G15)); G15 = np.where(self_[:, None], G15[:, 1:], G15[:, :16])
    np.savez(OUT / 'graphs.npz', knn15=G15, par18_15=p18, par20_18=p20, nn18=G18, nn20=G20)
    for k, v in lab.items():
        np.save(OUT / f'assign-{k}.i32.npy', v)
    selfq = Gq[:, 0] == np.arange(kq); Gq = np.where(selfq[:, None], Gq[:, 1:], Gq[:, :15]); Sq = np.where(selfq[:, None], Sq[:, 1:], Sq[:, :15])
    t15 = np.load(OUT / 'true-top.i32.npy', mmap_mode='r')[:, :15]; mass = np.bincount(lab['q10'], minlength=kq)
    qd = OUT / 'q10' / 'world'; qd.mkdir(parents=True, exist_ok=True)
    if not (qd / 'centroids.npy').exists():
        os.symlink(OUT / 'levels' / 'q10' / 'centroids.npy', qd / 'centroids.npy')
    np.save(qd / 'labels.npy', lab['q10'])
    np.savez(qd / 'stream.npz', true15_centroid=lab['q10'][t15], query_centroids=qc, graph=Gq, graph_sim=Sq, mass=mass, ntop=ntop, counts=counts)
    rec.update(q10_k=kq, q10_empty=int((mass == 0).sum()), top01_counted=int(counts.sum()), expected=int(ntop * NQ), thr1_bins=NB,
               sizes={k: dict(k=len(C[k]), empty=int((np.bincount(lab[k], minlength=len(C[k])) == 0).sum())) for k in lab})
    (OUT / 'search.json').write_text(json.dumps(rec, indent=1)); log('search', rec)


def search_rest():
    """Resume of search() after its first run (2026-11-19 20:03 to 22:25 UTC) finished the truth pass and the 2^20 top 15,
    top-1 cosines and network positions (all flushed and checked complete), then failed in the graph step (a 16 GiB score
    block against the 2^20 centroids; the torch cap raised OutOfMemoryError with 19.7 GB of the card free). One lease: a pass
    for the top 1 at 2^18, 2^15 and q10 and the Q10 counts (saved before anything else), then the graphs in <= 2 GiB blocks."""
    import torch
    if (OUT / 'search.json').exists():
        print('done'); return
    for f in ('true-top.i32.npy', 'true-thr.npy', 'true-thr1.npy', 'top15-20.i32.npy', 'cos1-20.f16.npy', 'network.f32.npy'):
        assert (OUT / f).exists(), f
    pop = Pop(); n = pop.n; qpos = np.load(OUT / 'queries-pos.npy'); ntop = n // 1000; CH = 1 << 20; Qv = np.load(OUT / 'queries.f32.npy')
    C = {k: cent(k) for k in ('15', '18', '20', 'q10')}; kq = len(C['q10']); lab = {k: np.empty(n, np.int32) for k in ('15', '18', 'q10')}
    g = lease('search-rest'); t0 = time.monotonic(); rec = dict(rows=n, ntop=ntop, n1pct=n // 100, precision='float32, TF32 off', first_run='truth and 2^20 pass 20:03-22:25 UTC; graph step failed (16 GiB block), resumed here')
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; Qt = torch.from_numpy(Qv).cuda(); qp = torch.from_numpy(qpos).cuda(); thr = torch.from_numpy(np.load(OUT / 'true-thr.npy')).cuda()
        Ct = {k: torch.from_numpy(v).cuda() for k, v in C.items()}; counts = torch.zeros((NQ, kq), dtype=torch.int32, device='cuda'); B = 1024
        for k_, (a, xh) in enumerate(_prefetch(pop, n, CH)):
            x = torch.from_numpy(xh).cuda(); x /= x.norm(dim=1, keepdim=True); m = len(x)
            for k in ('15', '18', 'q10'):
                bk = max(B, (1 << 29) // len(C[k])); out = []
                for c in range(0, m, bk):
                    out.append((x[c:c + bk] @ Ct[k].T).argmax(1).int())
                L = torch.cat(out); lab[k][a:a + m] = L.cpu().numpy()
                if k == 'q10':
                    Lq = L.long()
            for q0 in range(0, NQ, 256):
                s_ = Qt[q0:q0 + 256] @ x.T; me = qp[q0:q0 + 256] - a; ok = (me >= 0) & (me < m)
                if ok.any():
                    s_[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
                hit = s_ >= thr[q0:q0 + 256, None]; r_, c_ = torch.nonzero(hit, as_tuple=True)
                counts[q0:q0 + 256].index_put_((r_, Lq[c_]), torch.ones_like(r_, dtype=torch.int32), accumulate=True); del s_, hit, r_, c_
            if k_ % 8 == 0:
                el = time.monotonic() - t0; log('assign-rest', a + m, n, round(el), 's', f'forecast {el / (a + m) * n / 3600:.2f} h')
        counts = counts.cpu().numpy(); rec['assign_seconds'] = time.monotonic() - t0
        for k, v in lab.items():
            np.save(OUT / f'assign-{k}.i32.npy', v)
        np.save(OUT / 'q10-counts.i32.npy', counts)

        def knn(A, Bm, k):
            blk = max(64, min(4096, (1 << 29) // len(Bm))); I_ = []; V_ = []
            for c in range(0, len(A), blk):
                v, i = torch.topk(A[c:c + blk] @ Bm.T, k, dim=1); I_.append(i.cpu()); V_.append(v.cpu())
            return torch.cat(I_).numpy(), torch.cat(V_).numpy()
        G15, _ = knn(Ct['15'], Ct['15'], 17); p18, _ = knn(Ct['18'], Ct['15'], 30); p20, _ = knn(Ct['20'], Ct['18'], 30)
        Gq, Sq = knn(Ct['q10'], Ct['q10'], 16); qc, _ = knn(Qt, Ct['q10'], 2); G18, _ = knn(Ct['18'], Ct['18'], 2); G20, _ = knn(Ct['20'], Ct['20'], 2)
        rec['gpu_seconds'] = time.monotonic() - t0
    finally:
        g.release()
    self_ = G15[:, 0] == np.arange(len(G15)); G15 = np.where(self_[:, None], G15[:, 1:], G15[:, :16])
    np.savez(OUT / 'graphs.npz', knn15=G15, par18_15=p18, par20_18=p20, nn18=G18, nn20=G20)
    selfq = Gq[:, 0] == np.arange(kq); Gq = np.where(selfq[:, None], Gq[:, 1:], Gq[:, :15]); Sq = np.where(selfq[:, None], Sq[:, 1:], Sq[:, :15])
    t15 = np.load(OUT / 'true-top.i32.npy', mmap_mode='r')[:, :15]; mass = np.bincount(lab['q10'], minlength=kq)
    qd = OUT / 'q10' / 'world'; qd.mkdir(parents=True, exist_ok=True)
    if not (qd / 'centroids.npy').exists():
        os.symlink(OUT / 'levels' / 'q10' / 'centroids.npy', qd / 'centroids.npy')
    np.save(qd / 'labels.npy', lab['q10'])
    np.savez(qd / 'stream.npz', true15_centroid=lab['q10'][t15], query_centroids=qc, graph=Gq, graph_sim=Sq, mass=mass, ntop=ntop, counts=counts)
    rec.update(q10_k=kq, q10_empty=int((mass == 0).sum()), top01_counted=int(counts.sum()), expected=int(ntop * NQ), thr1_bins=NB,
               sizes={k: dict(k=len(C[k]), empty=int((np.bincount(lab[k], minlength=len(C[k])) == 0).sum())) for k in lab},
               k20_empty=int((np.bincount(np.asarray(np.load(OUT / 'top15-20.i32.npy', mmap_mode='r')[:, 0]), minlength=1 << 20) == 0).sum()))
    (OUT / 'search.json').write_text(json.dumps(rec, indent=1)); log('search', rec)


# ---------------------------------------------------------------- N5: the map (pinned env, CPU)
def net_cpu(X):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    torch.set_num_threads(8); net = global_checkpoint(model_path(), 'cpu')[0]
    return np.concatenate([forward_global(net, np.asarray(X[a:a + 65536], np.float32)) for a in range(0, len(X), 65536)])


def world():
    """Chain c20-18-15: N6 positions the 2^15 centroids; 2^18 against 15 nearest 2^15, 2^20 against 15 nearest 2^18 (J1's step)."""
    from experiments.ruler_20261109 import j1
    p = OUT / 'map' / 'world.npz'; p.parent.mkdir(exist_ok=True)
    if not p.exists():
        G = np.load(OUT / 'graphs.npz'); W15 = net_cpu(cent('15')).astype(np.float64)
        W18 = j1.step_place(cent('18'), cent('15'), W15, G['par18_15'], .45, 15); W20 = j1.step_place(cent('20'), cent('18'), W18, G['par20_18'], .45, 15)
        assert np.isfinite(W20).all(); np.savez(p, W=W20, l15=W15, l18=W18, l20=W20)
    z = np.load(p); return z['W'], {15: z['l15'], 18: z['l18'], 20: z['l20']}


def place():
    """Every world row against its exact 15 nearest 2^20 centroids by micro_source10 (radius 0.45); then the lab's frame
    (robust_percentile_cubify 0.1-99.9, 2% pad) to [0,1]^3 for the bundles."""
    from experiments.ruler_20261109 import t3
    sys.path.insert(0, '/home/enjalot/code/latent-hunt-lab/pipeline/scale'); from common import compute_frame, to_unit  # noqa
    d = OUT / 'map'
    if (d / 'meta.json').exists():
        print('done'); return
    t = time.monotonic(); W, _ = world(); tw = time.monotonic() - t; pop = Pop(); I = np.load(OUT / 'top15-20.i32.npy', mmap_mode='r')
    R = t3.place_all(I, lambda s: pop.read(int(s[0]), int(s[-1]) + 1), W, cent('20'), {}); assert np.isfinite(R).all() and len(R) == pop.n
    np.save(d / 'layer.f32.npy', R.astype(np.float32)); fr = compute_frame(R); U_ = to_unit(R, fr); np.save(d / 'coords3d.f32.npy', U_.astype(np.float32)); (d / 'frame.json').write_text(json.dumps(fr, indent=1))
    rec = dict(rows=int(len(R)), order='storage order (rows.npy)', chain='c20-18-15, N6 (H2 monet-n6000000-w2048-d3-s42, 650,874 updates) at the 2^15 level; 15 parents, radius 0.45; rows micro_source10 against exact 15 nearest 2^20',
               world_seconds=tw, place_seconds=time.monotonic() - t - tw, threads=t3.THREADS)
    (d / 'meta.json').write_text(json.dumps(rec, indent=1)); log('place', rec)


# ---------------------------------------------------------------- N6: client file
def client():
    """I1's pq64-d50 client at 2^20: a pq64 codebook trained on 500,000 world rows (seeded), the 2^20 centroids' codes, their
    chain positions, the codebook, and float16 centroid vectors for the rerank."""
    import faiss
    dd = OUT / 'client-k20'; dd.mkdir(exist_ok=True)
    if (dd / 'index.json').exists():
        print('done'); return
    pop = Pop(); rng = np.random.default_rng(SEED + 2); tr = pop[np.sort(rng.choice(pop.n, 500000, replace=False))]; tr /= np.linalg.norm(tr, axis=1, keepdims=True)
    t = time.monotonic(); ix = faiss.IndexPQ(D, 64, 8, faiss.METRIC_INNER_PRODUCT); faiss.omp_set_num_threads(16); ix.train(tr); faiss.write_index(ix, str(OUT / 'pq64.faiss'))
    V = cent('20').astype(np.float32); W, _ = world()
    ix.sa_encode(V).tofile(dd / 'codes.u8'); W.astype(np.float32).tofile(dd / 'positions.f32'); faiss.vector_to_array(ix.pq.centroids).astype(np.float32).tofile(dd / 'codebook.f32')
    V.astype(np.float16).tofile(dd / 'vectors.f16')
    rec = {f.name: f.stat().st_size for f in dd.iterdir()}; rec['client_file_bytes'] = sum(v for k, v in rec.items() if k != 'vectors.f16'); rec['per_query_fetch_bytes'] = 50 * D * 2
    (dd / 'index.json').write_text(json.dumps(dict(centroids=len(V), dim=D, pq=dict(M=64, nbits=8, training_rows=500000, seed=SEED + 2), lookup='pq64 shortlist 50, float16 rerank to 15, micro_source10',
                                                   network=str(model_path()), sizes=rec, seconds=time.monotonic() - t), indent=1)); log('client', rec)


def lookup(X, Dpq, V, W, tag, CHK=1024):
    """GPU, one lease, per 1,024-row chunk: exact top 15 over V (float32, TF32 off); the pq shortlist of 50 over the decoded
    codes Dpq; the shortlist reranked by float16-rounded centroid vectors to 15 (I1's pq64-d50). CPU: micro_source10
    placement of both. Returns (exact ids, d50 ids, exact positions, d50 positions)."""
    import torch
    n = len(X); ex = np.empty((n, 15), np.int32); d50 = np.empty((n, 15), np.int32); g = lease(f'lookup-{tag}'); t = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        Vt = torch.from_numpy(np.ascontiguousarray(V, np.float32)).cuda(); Pt = torch.from_numpy(np.ascontiguousarray(Dpq, np.float32)).cuda()
        Vh = torch.from_numpy(np.ascontiguousarray(V, np.float32).astype(np.float16)).cuda()
        for a in range(0, n, CHK):
            x = torch.from_numpy(np.ascontiguousarray(X[a:min(n, a + CHK)], np.float32)).cuda()
            ex[a:a + len(x)] = torch.topk(x @ Vt.T, 15, dim=1).indices.int().cpu().numpy()
            sl = torch.topk(x @ Pt.T, 50, dim=1).indices; sim = torch.einsum('bd,bkd->bk', x, Vh[sl].float())
            o = torch.topk(sim, 15, dim=1).indices; d50[a:a + len(x)] = torch.gather(sl, 1, o).int().cpu().numpy(); del x, sl, sim, o
            if (a // CHK) % 2000 == 0:
                log('lookup', tag, a, n, round(time.monotonic() - t), 's')
        del Vt, Pt, Vh; torch.cuda.empty_cache()
    finally:
        g.release()
    Vx = V.astype(np.float16).astype(np.float32)
    return ex, d50, place_vecs(ex, X, W, V), place_vecs(d50, X, W, Vx)


_PV = {}


def _pv(ab):
    from experiments.ruler_20261109 import t3
    from threadpoolctl import threadpool_limits
    a, b = ab
    with threadpool_limits(limits=1):
        return a, t3.place(_PV['I'][a:b], np.asarray(_PV['X'][a:b], np.float32), _PV['W'], _PV['D'], _PV['tree'])


def place_vecs(I, X, W, Dv, procs=12):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    _PV.update(I=I, X=X, W=W, D=Dv, tree=cKDTree(np.unique(W, axis=0))); out = np.empty((len(I), 3)); tasks = [(a, min(a + 32768, len(I))) for a in range(0, len(I), 32768)]
    with get_context('fork').Pool(int(procs)) as pool:
        for a, v in pool.imap_unordered(_pv, tasks):
            out[a:a + len(v)] = v
    return out


def pq_decoded(ixpath, V):
    import faiss
    ix = faiss.read_index(str(ixpath)); return ix.sa_decode(ix.sa_encode(np.ascontiguousarray(V, np.float32))).astype(np.float32)


def queries():
    """The 4,096 queries through the client path (pq64 shortlist 50, f16 rerank, placement) and exactly."""
    p = OUT / 'queries.json'
    if p.exists():
        print('done'); return
    Qv = np.load(OUT / 'queries.f32.npy'); V = cent('20').astype(np.float32); W, _ = world(); t = time.monotonic()
    ex, d50, pe, pd = lookup(Qv, pq_decoded(OUT / 'pq64.faiss', V), V, W, 'queries')
    qpos = np.load(OUT / 'queries-pos.npy'); same = float(np.mean([len(set(x) & set(y)) for x, y in zip(ex, np.load(OUT / 'top15-20.i32.npy', mmap_mode='r')[qpos])]) / 15)
    np.save(OUT / 'query-d50.npy', pd.astype(np.float32)); np.save(OUT / 'query-exact.npy', pe.astype(np.float32)); np.save(OUT / 'q-d50-ids.npy', d50)
    found = float(np.mean([len(set(a) & set(b)) for a, b in zip(d50, ex)]) / 15)
    lay = np.load(OUT / 'map' / 'layer.f32.npy', mmap_mode='r')[qpos]
    rec = dict(exact15_found_by_d50=found, exact15_same_as_search_pass=same, exact_placement_equals_layer_max_abs=float(np.abs(pe - lay).max()), seconds=time.monotonic() - t); p.write_text(json.dumps(rec, indent=1)); log('queries', rec)


# ---------------------------------------------------------------- N7: scores (pinned env, GPU)
KS = (15, 100, 400, 2000, 10000)
MAPS = {'chain-d50': ('map/layer.f32.npy', 'query-d50.npy'), 'chain-exact': ('map/layer.f32.npy', None), 'network': ('network.f32.npy', None)}


def score(test=None):
    """Per map, per query (its own row excluded everywhere): wide@k (share of the k nearest map rows in the true top 0.1%),
    B15, share at 0.1% (true top 0.1% within the map's nearest 0.1%), share at 1% (true top 1% by the histogram threshold,
    within the map's nearest 1%, from one stream over the vectors). Queries placed by the client path (chain-d50) or at their
    own row's position (chain-exact, network). Each map pass is saved as it ends (scores/<map>-pass.npz); the 1% stream then
    runs for every map that lacks a final file. test=1: plumbing test on the first 12M rows and 64 queries, into scores-test/."""
    import torch
    out = OUT / ('scores-test' if test else 'scores'); out.mkdir(exist_ok=True); maps = [m for m in MAPS if not (out / f'{m}.npz').exists()]
    if not maps:
        print('done'); return
    pop = Pop(); n = pop.n; qpos = np.load(OUT / 'queries-pos.npy'); true = np.load(OUT / 'true-top.i32.npy', mmap_mode='r'); thr1 = np.load(OUT / 'true-thr1.npy'); Qv = np.load(OUT / 'queries.f32.npy'); nq = NQ
    qsel = np.arange(NQ)
    if test:
        n = 12000000; qsel = np.flatnonzero(qpos < n)[:64]; nq = len(qsel); assert nq > 8
    K = n // 1000; K1 = n // 100; qpos_s = qpos[qsel]; Qv_s = Qv[qsel]; thr1_s = thr1[qsel]
    lay = lambda f: np.ascontiguousarray(np.load(OUT / f, mmap_mode='r')[:n], np.float32)
    qry = lambda m, R: torch.from_numpy(np.load(OUT / MAPS[m][1])[qsel].astype(np.float32)).cuda() if MAPS[m][1] else R[torch.from_numpy(qpos_s).cuda()].clone()
    g = lease('score-test' if test else 'score'); t0 = time.monotonic()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False; qp = torch.from_numpy(qpos_s).cuda()
        for m in maps:
            if (out / f'{m}-pass.npz').exists():
                continue
            R = torch.from_numpy(lay(MAPS[m][0])).cuda(); Q = qry(m, R)
            wide = np.zeros((nq, len(KS)), np.float32); r01 = np.zeros(nq, np.float32); b15 = np.zeros(nq, np.float32); mthr = np.zeros(nq, np.float32); B = 4
            for q0 in range(0, nq, B):
                qb = Q[q0:q0 + B]; d = (qb[:, 0, None] - R[None, :, 0]) ** 2; d += (qb[:, 1, None] - R[None, :, 1]) ** 2; d += (qb[:, 2, None] - R[None, :, 2]) ** 2  # 4 x n, 1.7 GB per term
                d[torch.arange(len(d)), qp[q0:q0 + B]] = float('inf')
                v, i = torch.topk(d, K, dim=1, largest=False); mthr[q0:q0 + B] = torch.kthvalue(d, K1, dim=1).values.cpu().numpy(); del d, v
                tb = torch.from_numpy(np.asarray(true[qsel[q0:q0 + B]])).cuda()
                for j in range(len(i)):
                    hit = torch.isin(i[j], tb[j]); c = torch.cumsum(hit.float(), 0)
                    wide[q0 + j] = [float(c[k - 1]) / k for k in KS]; r01[q0 + j] = float(c[-1]) / K; b15[q0 + j] = float(torch.isin(i[j, :15], tb[j, :15]).float().mean())
                if q0 % 1024 == 0:
                    log('score map', m, q0, round(time.monotonic() - t0), 's')
            np.savez(out / f'{m}-pass.npz', wide=wide, r01=r01, b15=b15, mthr=mthr); del R, Q; torch.cuda.empty_cache()
            log('score map', m, {k: round(100 * float(wide[:, i].mean()), 1) for i, k in enumerate(KS)})
        res = {m: dict(np.load(out / f'{m}-pass.npz')) for m in maps}; files = sorted({MAPS[m][0] for m in maps})
        Rs = {f: torch.from_numpy(lay(f)).cuda() for f in files}; Qs = {m: qry(m, Rs[MAPS[m][0]]) for m in maps}
        Mt = {m: torch.from_numpy(res[m]['mthr']).cuda() for m in maps}; T1 = torch.from_numpy(thr1_s).cuda(); Qt = torch.from_numpy(Qv_s).cuda()
        both = {m: torch.zeros(nq, dtype=torch.int64, device='cuda') for m in maps}; tc = torch.zeros(nq, dtype=torch.int64, device='cuda')
        for a, xh in _prefetch(pop, n, 1 << 20):
            x = torch.from_numpy(xh).cuda(); x /= x.norm(dim=1, keepdim=True)
            for c in range(0, len(x), 131072):
                xs = x[c:c + 131072]; tm = (Qt @ xs.T) >= T1[:, None]; me = qp - (a + c); ok = (me >= 0) & (me < len(xs))
                if ok.any():
                    tm[torch.nonzero(ok)[:, 0], me[ok]] = False
                tc += tm.sum(1)
                for m in maps:
                    r = Rs[MAPS[m][0]][a + c:a + c + len(xs)]; q = Qs[m]
                    dd = (q[:, None, 0] - r[None, :, 0]) ** 2; dd += (q[:, None, 1] - r[None, :, 1]) ** 2; dd += (q[:, None, 2] - r[None, :, 2]) ** 2
                    both[m] += (tm & (dd <= Mt[m][:, None])).sum(1); del dd
                del tm
            if (a // (1 << 20)) % 16 == 0:
                log('score 1%', a, n, round(time.monotonic() - t0), 's')
        tcn = tc.cpu().numpy()
        for m in maps:
            res[m]['r1'] = (both[m].cpu().numpy() / np.maximum(tcn, 1)).astype(np.float32); res[m]['true1_count'] = tcn
        del Rs, Qs, Qt; torch.cuda.empty_cache(); sec = time.monotonic() - t0
    finally:
        g.release()
    for m in maps:
        np.savez(out / f'{m}.npz', gpu_seconds=sec, **res[m])
    summary = {}
    for m in MAPS:
        z = np.load(out / f'{m}.npz'); summary[m] = {**{str(k): round(100 * float(z['wide'][:, i].mean()), 2) for i, k in enumerate(KS)}, 'share0.1': round(100 * float(z['r01'].mean()), 2),
                                                    'share1': round(100 * float(z['r1'].mean()), 2), 'B15': round(100 * float(z['b15'].mean()), 2), 'true1_count_median': int(np.median(z['true1_count']))}
    (out.parent / ('scores-test.json' if test else 'scores.json')).write_text(json.dumps(dict(queries=nq, rows=n, maps=summary, seconds=sec, test=bool(test)), indent=1)); log('score', summary)


# ---------------------------------------------------------------- N8: new images
OLD = dict(centroids=H2 / 'centroids-20' / 'centroids.npy', pq=ROOT / 'i' / 'i1' / 'pq64.faiss', world=ROOT / 'j' / 'monet' / 'worlds' / 'c20-18-15.npz')


def _stats(ex, d50, pe, pd, W):
    from scipy.spatial import cKDTree
    found = np.array([len(set(a) & set(b)) for a, b in zip(d50, ex)]) / 15; dist = np.linalg.norm(pd - pe, axis=1)
    gap = cKDTree(np.unique(W, axis=0)).query(W[ex[:, 0]], k=2)[0][:, 1]; rel = dist / np.maximum(gap, 1e-12)
    q = lambda x: {f'p{p}': round(float(np.percentile(x, p)), 5) for p in (50, 90, 99)}
    return dict(rows=int(len(ex)), exact15_found=round(100 * float(found.mean()), 2), top1_same=round(100 * float((d50[:, 0] == ex[:, 0]).mean()), 2),
                distance=dict(mean=round(float(dist.mean()), 5), **q(dist)), distance_in_nearest_centroid_gaps=dict(mean=round(float(rel.mean()), 3), **q(rel)),
                within_one_gap=round(100 * float((rel <= 1).mean()), 2), map_span=[round(float(x), 3) for x in (W.max(0) - W.min(0))])


def newimg(part='both'):
    """(a) the 100,000 held-out rows through this build's client path, against their exact placement; (b) the 34M world rows the
    69.7M centroids never saw (segments B and C) through the old 69.7M file (H2's 2^20 centroids, I1's pq64, the working
    chain positions), against exact placement in the old map."""
    rec = json.loads((OUT / 'newimg.json').read_text()) if (OUT / 'newimg.json').exists() else {}
    if part in ('both', 'held') and 'held_out_100k' not in rec:
        X = newimg_vectors(); X /= np.linalg.norm(X, axis=1, keepdims=True); V = cent('20').astype(np.float32); W, _ = world(); t = time.monotonic()
        ex, d50, pe, pd = lookup(X, pq_decoded(OUT / 'pq64.faiss', V), V, W, 'newimg')
        np.savez(OUT / 'newimg-100k.npz', exact=ex, d50=d50, pos_exact=pe.astype(np.float32), pos_d50=pd.astype(np.float32))
        rec['held_out_100k'] = dict(**_stats(ex, d50, pe, pd, W), seconds=time.monotonic() - t); (OUT / 'newimg.json').write_text(json.dumps(rec, indent=1)); log('newimg 100k', rec['held_out_100k'])
    if part in ('both', 'old') and 'old_file_34m' not in rec:
        from experiments.ruler_20261109 import h2 as H
        Vo = H.unit_c('20'); Wo = np.load(OLD['world'])['W']; assert len(Wo) == len(Vo); pop = Pop(); a0 = pop.na; n = pop.n - a0; t = time.monotonic()

        class Tail:  # world rows outside segment A, read in storage order
            shape = (n, D)
            def __len__(self):
                return n
            def __getitem__(self, s):
                if isinstance(s, slice):
                    x = pop.read(a0 + s.start, a0 + min(s.stop, n)); x /= np.linalg.norm(x, axis=1, keepdims=True); return x
                s = np.asarray(s); x = pop.read(a0 + int(s[0]), a0 + int(s[-1]) + 1); x /= np.linalg.norm(x, axis=1, keepdims=True); return x[s - s[0]]
        ex, d50, pe, pd = lookup(Tail(), pq_decoded(OLD['pq'], Vo), Vo, Wo, 'old34m')
        np.savez(OUT / 'newimg-old34m.npz', exact=ex, d50=d50, pos_exact=pe.astype(np.float32), pos_d50=pd.astype(np.float32))
        rec['old_file_34m'] = dict(**_stats(ex, d50, pe, pd, Wo), files={k: str(v) for k, v in OLD.items()}, seconds=time.monotonic() - t)
        (OUT / 'newimg.json').write_text(json.dumps(rec, indent=1)); log('newimg old', rec['old_file_34m'])



# ---------------------------------------------------------------- N9: world (containers, leaves, travel)
def global_prov():
    """Thumbnail key for every global row: (prov_shard_idx, prov_local_row), pool then complement (shard ids are global)."""
    sh = np.concatenate([np.load(POOL / 'prov_shard_idx.npy'), np.load(COMP / 'prov_shard_idx.npy')]); lr = np.concatenate([np.load(POOL / 'prov_local_row.npy'), np.load(COMP / 'prov_local_row.npy')])
    assert len(sh) == NALL and len(lr) == NALL; return sh, lr


def thumbs():
    """Per world row (storage order): the length of its 256px thumbnail span in the full store (0 = failed decode)."""
    p = OUT / 'thumb-len.u32.npy'
    if p.exists():
        print('done'); return
    t = time.monotonic(); sh, lr = global_prov(); rows = np.load(OUT / 'rows.npy'); s = sh[rows].astype(np.int64); l = lr[rows].astype(np.int64); ln = np.zeros(len(rows), np.uint32)
    o = np.argsort(s, kind='stable'); u, st = np.unique(s[o], return_index=True); st = np.r_[st, len(o)]
    for i, g in enumerate(u):
        off = np.fromfile(THUMBS / f'{int(g):04d}.offsets.u64', dtype='<u8'); m = o[st[i]:st[i + 1]]; ln[m] = (off[l[m] + 1] - off[l[m]]).astype(np.uint32)
    np.save(p, ln); allz = 0
    rec = dict(world_rows=int(len(rows)), zero_length=int((ln == 0).sum()), shards=int(len(u)), seconds=time.monotonic() - t, store=str(THUMBS),
               note='manifest-full.json reports 159,617 failed decodes over all 103,816,750 rows; these are zero-length spans, never chosen as pictures')
    (OUT / 'thumbs.json').write_text(json.dumps(rec, indent=1)); log('thumbs', rec)


def containers():
    """cugraph env: Q10's Leiden over the world's q10 centroids (one per 500 rows; similarity-weighted 15-NN; mass as node
    size; F4's balance rule) at about 150 and 2,048, two seeds (seed 0 is the world's); then I4's level 2 inside each level-1
    container. Row labels: the row's q10 centroid's container (M1's C5)."""
    from experiments.ruler_20261109 import q10, i4
    d = OUT / 'q10' / 'world'
    if (OUT / 'labels-l2.i32.npy').exists():
        print('done'); return
    t = time.monotonic(); q10.OUT = OUT / 'q10'; q10.TARGETS = (150, 2048); q10.SEEDS = (0,); q10.leiden('world')  # seed 1 (stability) not run: ~13 min per Leiden run at 207K centroids
    i4.CFG['world'] = dict(q10=d); i4.OUT = OUT / 'i4'; i4.level2('world')
    lab = np.load(d / 'labels.npy'); L1 = np.load(d / 'leiden-k150-s0.npy'); L2 = np.load(OUT / 'i4' / 'world' / 'level2.npy')
    r1, r2 = L1[lab], L2[lab]; assert (r1 >= 0).all() and (r2 >= 0).all()
    pair = np.unique(np.c_[L2[L2 >= 0], L1[L2 >= 0]], axis=0); assert len(np.unique(pair[:, 0])) == len(pair), 'level 2 does not nest'
    np.save(OUT / 'labels-l1.i32.npy', r1.astype(np.int32)); np.save(OUT / 'labels-l2.i32.npy', r2.astype(np.int32))
    sz = lambda x: dict(k=int(len(np.unique(x))), median=float(np.median(np.bincount(x)[np.bincount(x) > 0])), largest=int(np.bincount(x).max()), smallest=int(np.bincount(x)[np.bincount(x) > 0].min()))
    rec = dict(l1=sz(r1), l2=sz(r2), leiden=json.loads((d / 'leiden.json').read_text()), level2=json.loads((OUT / 'i4' / 'world' / 'level2.json').read_text()), seconds=time.monotonic() - t)
    (OUT / 'containers.json').write_text(json.dumps(rec, indent=1)); log('containers', json.dumps({k: rec[k] for k in ('l1', 'l2', 'seconds')}))


def leaves(b):
    """M1's C6 at 2^b (18 or 20): a row's leaf is (its sub-container, its nearest 2^b centroid); within a sub-container a leaf
    over 4x the level's mean is split by spherical k-means (25 iterations), one under a quarter of the mean joins its
    centroid's nearest neighbour's leaf in the same sub-container (else the sub-container's largest). Per leaf: count,
    sub-container, mean and extent on the map, and the 8 members nearest its mean vector among rows with a thumbnail."""
    b = str(b); p = OUT / f'leaf-{b}.i32.npy'
    if p.exists():
        print('done'); return
    t = time.monotonic(); pop = Pop(); n = pop.n; L2 = np.load(OUT / 'labels-l2.i32.npy')
    c = np.load(OUT / 'assign-18.i32.npy') if b == '18' else np.asarray(np.load(OUT / 'top15-20.i32.npy', mmap_mode='r')[:, 0])
    k = len(cent(b)); mean = n / k; G = np.load(OUT / 'graphs.npz')[f'nn{b}']; nn = np.where(G[:, 0] == np.arange(k), G[:, 1], G[:, 0])
    key = L2.astype(np.int64) * k + c; u, leaf, cnt = np.unique(key, return_inverse=True, return_counts=True); leaf = leaf.astype(np.int64); del key
    ul2, uc = u // k, u % k; small = cnt < mean / 4; pos = {int(x): i for i, x in enumerate(u)}; tgt = np.arange(len(u)); big_of = {}
    for i in np.argsort(-cnt):
        big_of.setdefault(int(ul2[i]), i)
    for i in np.flatnonzero(small):
        j = pos.get(int(ul2[i]) * k + int(nn[uc[i]]))
        tgt[i] = j if (j is not None and not small[j]) else big_of[int(ul2[i])]
    leaf = tgt[leaf]; merged = int(small.sum()); del pos
    _, leaf = np.unique(leaf, return_inverse=True); leaf = leaf.astype(np.int64); cnt = np.bincount(leaf); log('leaves', b, 'merged', merged, round(time.monotonic() - t), 's')
    giants = np.flatnonzero(cnt > 4 * mean); nxt = len(cnt); order = np.argsort(leaf, kind='stable'); starts = np.r_[0, np.cumsum(cnt)]; split = 0
    for gi in giants:
        mem = np.sort(order[starts[gi]:starts[gi + 1]]); X = pop[mem]; parts = int(np.ceil(len(mem) / mean)); rng = np.random.default_rng(SEED + int(gi))
        K = X[rng.choice(len(X), parts, replace=False)].copy()
        for _ in range(25):
            a = (X @ K.T).argmax(1); S = np.zeros_like(K); np.add.at(S, a, X); nr = np.linalg.norm(S, axis=1); lv = nr > 0; K[lv] = S[lv] / nr[lv, None]
        a = (X @ K.T).argmax(1); _, a = np.unique(a, return_inverse=True); leaf[mem[a > 0]] = nxt + a[a > 0] - 1; nxt += int(a.max()); split += 1
    del order; _, leaf = np.unique(leaf, return_inverse=True); leaf = leaf.astype(np.int32); nl = int(leaf.max()) + 1; cnt = np.bincount(leaf, minlength=nl)
    sub = np.zeros(nl, np.int64); sub[leaf] = L2; assert np.array_equal(sub[leaf], L2), 'leaves do not nest in level 2'
    log('leaves', b, 'split', split, 'leaves', nl, round(time.monotonic() - t), 's')
    import scipy.sparse as sp
    S = np.zeros((nl, D), np.float32); CH = 1 << 20
    for a in range(0, n, CH):
        x = pop.read(a, min(n, a + CH)); A = sp.csr_matrix((np.ones(len(x), np.float32), (leaf[a:a + len(x)], np.arange(len(x)))), shape=(nl, len(x))); S += A @ x
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12); cs = np.empty(n, np.float32)
    for a in range(0, n, CH):
        x = pop.read(a, min(n, a + CH)); cs[a:a + len(x)] = np.einsum('nd,nd->n', x, S[leaf[a:a + CH]])
    del S; has = np.load(OUT / 'thumb-len.u32.npy') > 0; cs[~has] = -9.0                     # never a picture
    o = np.lexsort((-cs, leaf)); st = np.r_[0, np.cumsum(cnt)]; rows = np.load(OUT / 'rows.npy'); hc = np.bincount(leaf, weights=has, minlength=nl).astype(np.int64)
    pick = [rows[o[st[i]:st[i] + min(8, hc[i])]].tolist() for i in range(nl)]
    M = np.load(OUT / 'map' / 'coords3d.f32.npy'); mp = np.zeros((nl, 3)); np.add.at(mp, leaf, M); mp /= cnt[:, None]
    lo = np.full((nl, 3), np.inf); hi = np.full((nl, 3), -np.inf); np.minimum.at(lo, leaf, M); np.maximum.at(hi, leaf, M)
    np.save(p, leaf)
    js = dict(level=int(b), rows_per_centroid=mean, leaves=nl, merged_small=merged, split_giants=split, no_picture=int((hc == 0).sum()),
              sizes=dict(median=float(np.median(cnt)), max=int(cnt.max()), min=int(cnt.min()), over300=int((cnt > 300).sum()), rows_in_over300=float(cnt[cnt > 300].sum() / n)),
              note='pictures are global MONET rows (thumbnail key: prov_shard_idx / prov_local_row of pool then complement); rows without a thumbnail are never pictures; mean/extent on map/coords3d ([0,1]^3)',
              leaf=[dict(id=i, sub=int(sub[i]), count=int(cnt[i]), mean=[round(float(x), 5) for x in mp[i]], lo=[round(float(x), 5) for x in lo[i]], hi=[round(float(x), 5) for x in hi[i]], pictures=pick[i]) for i in range(nl)])
    (OUT / f'leaves-{b}.json').write_text(json.dumps(js, separators=(',', ':'))); log('leaves', b, {k_: js[k_] for k_ in ('leaves', 'merged_small', 'split_giants', 'no_picture', 'sizes')}, round(time.monotonic() - t), 's')


def travel():
    """C8 (m_travel.py) on this map: travel to the container centre in container spacings, spread, home, for ~150 and ~2,048."""
    from scipy.spatial import cKDTree
    p = OUT / 'scores' / 'travel.json'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        print('done'); return
    Y = np.load(OUT / 'map' / 'coords3d.f32.npy').astype(np.float64); out = dict(definition='as m_travel.py (M1 C8)', rows=int(len(Y)), cells={})
    for ln, lab in (('leiden150', np.load(OUT / 'labels-l1.i32.npy')), ('leiden2048', np.load(OUT / 'labels-l2.i32.npy'))):
        k = int(lab.max()) + 1; order = np.argsort(lab, kind='stable'); start = np.searchsorted(lab[order], np.arange(k + 1))
        C = np.stack([np.median(Y[order[start[c]:start[c + 1]]], axis=0) if start[c + 1] > start[c] else np.full(3, 1e9) for c in range(k)])
        live = start[1:] > start[:-1]; tree = cKDTree(C[live]); ids = np.flatnonzero(live)
        gap = tree.query(C[live], k=2)[0][:, 1]; unit = float(np.median(gap)); gapc = np.zeros(k); gapc[ids] = gap
        d = np.linalg.norm(Y - C[lab], axis=1); near = ids[tree.query(Y, k=1, workers=12)[1]]; home = near == lab; per = []
        for c in ids:
            m = order[start[c]:start[c + 1]]; per.append(dict(id=int(c), rows=int(len(m)), travel_median=float(np.median(d[m]) / unit), spread=float(np.median(d[m]) / gapc[c]), home=float(home[m].mean())))
        tt = d / unit
        out['cells'][f'chain/{ln}'] = dict(containers=int(live.sum()), spacing_unit=unit, travel_median=float(np.median(tt)), travel_p90=float(np.quantile(tt, .9)), beyond_one_spacing=float((tt > 1).mean()),
                                          home=float(home.mean()), spread_median=float(np.median([q['spread'] for q in per])), home_worst_decile=float(np.quantile([q['home'] for q in per], .1)), per_container=per)
        log('travel', ln, {k_: round(v, 3) for k_, v in out['cells'][f'chain/{ln}'].items() if isinstance(v, float)})
    p.write_text(json.dumps(out))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
