"""Hunt MONET world compute (plan-hunt-monet-world-20261117, "Compute (folded in)", C1 to C7).

Outputs under ruler-20261109/m/hunt-monet/, in the hunt-lab `scale` substrate conventions. Row space: the 19,344,847-row
MONET pool (`/data2/monet/pool-20m`), which C1 proves is rows [0, 19,344,847) of the universality / benchmark MONET row
space (pool-20m then pool-complement-88m) by exact image identity.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/ruler-20261109/m/hunt-monet')
POOL = Path('/data2/monet/pool-20m')
N = 19344847
U = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/monet')
BENCH = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-full')
IDMETA = Path('/data/latent-basemap/sandbox/hierarchy-20261018/monet-identity-metadata-v1')
SEED = 20261118


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- C1: rows
HELD_KINDS = ('heldout', 'sealed_metadata_only', 'fitted_rotation')


def c1():
    """Rows by identity only: no vector of any role row is read."""
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'rows.npy').exists():
        print('done'); return
    t = time.monotonic(); rec = dict(rule="drop every pool row in a universality MONET role of kind heldout, sealed_metadata_only or fitted_rotation, "
                                          "every row sharing an identity component with one, every row of the evaluation query set, and the benchmark's "
                                          "dev and test query rows with their identity-component rows; ids only, no vectors read")
    # 1. the row space: the pool is rows [0, N) of the 103.8M space, checked by exact image identity
    vs = json.loads((BENCH / 'identity' / 'vector-sources.json').read_text())
    assert vs['source_records'][0]['path'] == str(POOL / 'dino1536.f16.npy') and vs['source_records'][0]['full_position_start'] == 0 and vs['source_records'][0]['shape'][0] == N
    pre = np.load(IDMETA / 'id-prefix.u16.npy', mmap_mode='r'); val = np.load(IDMETA / 'id-value.u64.npy', mmap_mode='r'); pid = np.load(POOL / 'id.npy', mmap_mode='r')
    bad = 0
    for a in range(0, N, 2000000):
        b = min(N, a + 2000000); ids = np.asarray(pid[a:b])
        assert np.all(np.char.str_len(ids) == 20)
        p = np.array([int(x[:3]) for x in ids], np.uint16); v = np.array([int(x[4:], 16) for x in ids], np.uint64)
        bad += int(((p != pre[a:b]) | (v != val[a:b])).sum())
    assert bad == 0, bad
    sr = np.load(BENCH / 'identity' / 'source-row-ids.u32.npy', mmap_mode='r')
    assert np.array_equal(np.asarray(sr[:N]), np.arange(N, dtype=np.uint32)), 'source row ids are not positions'
    rec['row_space'] = dict(pool_rows=N, identity_mismatches=bad, source_row_ids_are_positions=True,
                            basis='vector-sources.json orders pool-20m rows [0, 19,344,847) first; id-prefix/id-value of those rows equal the pool id.npy row by row')
    # 2. held rows in the 103.8M space
    roles = json.loads((U / 'roles.json').read_text())['records']; held = {}; counts = {}
    for name, r in roles.items():
        if r['role'] in HELD_KINDS:
            x = np.load(U / 'roles' / f'{name}.rows.u32.npy').astype(np.int64); held[name] = x
    q = np.load(U / 'evaluation-v1' / 'queries.npz')
    held['evaluation-v1 queries'] = q['source_rows'].astype(np.int64)
    RV = BENCH / 'roles-paired-assignment-rowwise-v3'
    for nm in ('dev_queries', 'test_queries'):
        held[f'benchmark {nm}'] = np.load(RV / f'{nm}.source_rows.i64.npy').astype(np.int64)
        held[f'benchmark {nm} identity components'] = np.load(RV / f'{nm}.identity_components.source_rows.u64.npy').astype(np.int64)
    allheld = np.unique(np.concatenate(list(held.values())))
    for k, x in held.items():
        counts[k] = dict(rows=int(len(x)), in_pool=int((x < N).sum()))
    comp = np.load(U / 'components.u32.npy', mmap_mode='r')
    hc = np.unique(np.asarray(comp[allheld]))
    drop = np.zeros(N, bool); drop[allheld[allheld < N]] = True; direct = int(drop.sum())
    for a in range(0, N, 1 << 23):
        b = min(N, a + (1 << 23)); drop[a:b] |= np.isin(np.asarray(comp[a:b]), hc)
    rec['roles'] = counts; rec['held_rows_total'] = int(len(allheld)); rec['held_rows_in_pool'] = direct
    rec['component_rows_in_pool'] = int(drop.sum()) - direct; rec['dropped'] = int(drop.sum())
    rows = np.flatnonzero(~drop).astype(np.int64); rec['kept'] = int(len(rows))
    np.save(OUT / 'rows.npy', rows)
    rng = np.random.default_rng(SEED); qpos = np.sort(rng.choice(len(rows), 4096, replace=False))
    np.save(OUT / 'queries.npy', rows[qpos]); np.save(OUT / 'queries-pos.npy', qpos)
    rec['queries'] = dict(n=4096, rule=f'uniform over kept rows, numpy default_rng({SEED}); they stay in the world', file='queries.npy (pool rows), queries-pos.npy (positions in rows.npy)')
    rec['seconds'] = time.monotonic() - t
    (OUT / 'roles.json').write_text(json.dumps(rec, indent=1)); log('c1', json.dumps({k: rec[k] for k in ('held_rows_in_pool', 'component_rows_in_pool', 'dropped', 'kept')}))


# ---------------------------------------------------------------- C2: PCA-768 vectors
PCAREC = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-pca768/identity/pca-vector-digest-receipt.json')


def c2(threads=4):
    """The ruler's frozen MONET PCA-768 (the receipt's exact operation and 20,000-row padded GEMM at 4 BLAS threads), every
    kept pool row, in rows.npy order, float16; each row's bytes checked against the registered BLAKE2b-128 digest."""
    import hashlib
    from threadpoolctl import threadpool_limits
    target = OUT / 'pca768.f16.npy'
    if (OUT / 'pca768.json').exists():
        print('done'); return
    r = json.loads(PCAREC.read_text()); tr = r['pca_transform']; model = np.load(tr['model_path'])
    mean = np.ascontiguousarray(model['mean'], np.float32); comps = np.ascontiguousarray(model['components'], np.float32)
    assert hashlib.sha256(mean.tobytes()).hexdigest() == tr['mean_sha256'] and hashlib.sha256(comps.tobytes()).hexdigest() == tr['components_sha256']
    dig = np.load(r['digests']['path'], mmap_mode='r'); rows = np.load(OUT / 'rows.npy'); n = len(rows)
    src = np.load(POOL / 'dino1536.f16.npy', mmap_mode='r'); assert src.shape == (N, 1536)
    keep = np.zeros(N, bool); keep[rows] = True
    hdr = {'descr': '<f2', 'fortran_order': False, 'shape': (n, 768)}; t = time.monotonic(); done = 0; bad = 0; BLK = 20000
    with open(target, 'wb') as f, threadpool_limits(limits=int(threads)):
        np.lib.format.write_array_header_1_0(f, hdr)
        for a in range(0, N, BLK):
            b = min(N, a + BLK); k = keep[a:b]; idx = np.flatnonzero(k) + a
            if not len(idx):
                continue
            raw = np.asarray(src[a:b], np.float32)[k]; m = len(raw)
            pad = np.zeros((BLK, 1536), np.float32); pad[:m] = raw
            y = (pad - mean) @ comps; y /= np.linalg.norm(y, axis=1, keepdims=True) + np.float32(1e-12)
            v = np.ascontiguousarray(y[:m].astype('<f2'))
            h = np.array([np.void(hashlib.blake2b(memoryview(x).cast('B'), digest_size=16).digest()) for x in v], dtype='V16')
            bad += int((h != np.asarray(dig[idx])).sum()); f.write(v.tobytes()); done += m
            if (a // BLK) % 50 == 0:
                log('c2', done, n, 'digest mismatches', bad, round(time.monotonic() - t), 's')
    assert done == n
    rec = dict(rows=n, dim=768, dtype='float16', order='rows.npy', model=tr['model_path'], operation=tr['operation'], block_rows=BLK, blas_threads=int(threads),
               digest_mismatches=bad, digest_checked=n, seconds=time.monotonic() - t)
    (OUT / 'pca768.json').write_text(json.dumps(rec, indent=1)); log('c2 done', rec)


# ---------------------------------------------------------------- C3: centroid levels (env/emeans, GPU)
LEVELS = {'15': 1 << 15, '16': 1 << 16, '18': 1 << 18}
BLOCK = 65536


class Pop:
    """Kept pool rows as unit float32 PCA-768, in rows.npy order (read in place)."""
    def __init__(self):
        self.X = np.load(OUT / 'pca768.f16.npy', mmap_mode='r'); self.n, self.dim = self.X.shape

    def read(self, a, b):
        return np.asarray(self.X[a:b], np.float32)

    def __getitem__(self, idx):
        return np.asarray(self.X[np.sort(idx)], np.float32) if len(idx) else np.zeros((0, self.dim), np.float32)


def lease(tag):
    from experiments.ruler_20261109.t2 import lease as L
    return L(f'hunt-{tag}')


def fit(name, epochs=3):
    """Streamed spherical e-means as j.fit (H2's block order), on every kept row. name: 15 / 16 / 18, q10 (one per 500 rows)
    or e150 (k = 150, 5 epochs, fitted on a 2M uniform sample of rows, the plan's v0 step 2 on PCA-768)."""
    import torch
    from faiss.contrib.e_means import Emeans
    import queue, threading
    d = OUT / 'levels' / name; d.mkdir(parents=True, exist_ok=True)
    if (d / 'centroids.npy').exists():
        print('done', name); return
    pop = Pop(); n = pop.n; D = pop.dim; SEEDF = SEED + len(name) * 7 + sum(map(ord, name))
    if name == 'e150':
        rng = np.random.default_rng(SEEDF); sel = np.sort(rng.choice(n, 2000000, replace=False)); X = pop[sel]; k = 150
        g = lease('fit-e150'); t = time.monotonic()
        try:
            Xt = torch.from_numpy(X).cuda(); em = Emeans(D, k, nepochs=5, seed=SEEDF, spherical=True); C, _ = em.train(Xt); torch.cuda.synchronize(); wall = time.monotonic() - t
        finally:
            g.release()
        C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(d / 'centroids.npy', C)
        (d / 'fit.json').write_text(json.dumps(dict(k=k, training_rows=2000000, epochs=5, seed=SEEDF, spherical=True, wall_seconds=wall), indent=1)); log('fit', name, wall); return
    k = int(round(n / 500)) if name == 'q10' else LEVELS[name]
    rng = np.random.default_rng(SEEDF); init = np.sort(rng.choice(n, k, replace=False)); start = np.concatenate([pop[init[a:a + (1 << 16)]] for a in range(0, k, 1 << 16)])
    nblk = (n + BLOCK - 1) // BLOCK; rs = np.random.default_rng(SEEDF + 7)

    def blocks(order, depth=4):
        q = queue.Queue(depth); end = object()
        def work():
            for j in order:
                a = int(j) * BLOCK; x = pop.read(a, a + BLOCK); q.put(x[rs.permutation(len(x))])
            q.put(end)
        threading.Thread(target=work, daemon=True).start()
        while (x := q.get()) is not end:
            yield x
    g = lease(f'fit-{name}'); t = time.monotonic(); rec = dict(name=name, k=k, rows=n, epochs=int(epochs), seed=SEEDF, spherical=True, streamed=True, order="H2's rule: random 65,536-row block order, shuffled within blocks")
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


# ---------------------------------------------------------------- GPU passes (pinned env): truth, assignments, graphs
NQ = 4096


def search():
    """One lease, three passes over pca768 (exact float32, TF32 off):
      truth   each query's exact top 0.1% of kept rows (ids by descending cosine; its own row excluded)
      assign  every row: top 15 at 2^18 (ids + the top-1 cosine), top 1 at 2^15, 2^16, q10 and e150; per (query, q10
              centroid) the count of the query's top 0.1% rows (Q10's stream)
      graphs  2^15 16-NN, 2^18 -> 30 nearest 2^15, q10 16-NN with cosines, queries' two nearest q10 centroids"""
    import torch
    if (OUT / 'search.json').exists():
        print('done'); return
    pop = Pop(); n = pop.n; qpos = np.load(OUT / 'queries-pos.npy'); ntop = n // 1000; CH = 1 << 20
    torch.backends.cuda.matmul.allow_tf32 = False; C = {k: cent(k) for k in ('15', '16', '18', 'q10', 'e150')}
    g = lease('search'); t0 = time.monotonic(); rec = {}
    try:
        Qt = torch.from_numpy(pop[qpos]).cuda(); assert np.all(np.diff(qpos) > 0)
        qp = torch.from_numpy(qpos).cuda()
        # truth
        tv = torch.full((NQ, ntop), -9.0, device='cuda'); ti = torch.zeros((NQ, ntop), dtype=torch.int32, device='cuda')
        for a in range(0, n, CH):
            x = torch.from_numpy(pop.read(a, min(a + CH, n))).cuda(); ids = torch.arange(a, a + len(x), device='cuda', dtype=torch.int32)
            for q0 in range(0, NQ, 256):
                s = Qt[q0:q0 + 256] @ x.T; me = qp[q0:q0 + 256] - a; ok = (me >= 0) & (me < len(x))
                if ok.any():
                    s[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
                v, i = torch.topk(torch.cat([tv[q0:q0 + 256], s], 1), ntop, dim=1); del s
                old = torch.gather(ti[q0:q0 + 256], 1, i.clamp(max=ntop - 1)); new = ids[(i - ntop).clamp(min=0)]
                ti[q0:q0 + 256] = torch.where(i < ntop, old, new); tv[q0:q0 + 256] = v
            if (a // CH) % 4 == 0:
                log('truth', a + len(x), n, round(time.monotonic() - t0), 's')
        thr = tv[:, -1].clone(); np.save(OUT / 'true-top.i32.npy', ti.cpu().numpy()); np.save(OUT / 'true-sim32.npy', tv[:, :32].cpu().numpy()); np.save(OUT / 'true-thr.npy', thr.cpu().numpy())
        del tv, ti; torch.cuda.empty_cache(); rec['truth_seconds'] = time.monotonic() - t0
        # assignments
        Ct = {k: torch.from_numpy(v).cuda() for k, v in C.items()}; kq = len(C['q10'])
        top15 = np.lib.format.open_memmap(OUT / 'top15-18.i32.npy', 'w+', np.int32, (n, 15)); cos1 = np.empty(n, np.float32)
        lab = {k: np.empty(n, np.int32) for k in ('15', '16', 'q10', 'e150')}; cos16 = np.empty(n, np.float32)
        counts = torch.zeros((NQ, kq), dtype=torch.int32, device='cuda'); t1 = time.monotonic(); B = 2048  # 2048 x 2^18 x 4 B = 2.1 GB per block
        for a in range(0, n, CH):
            x = torch.from_numpy(pop.read(a, min(a + CH, n))).cuda(); m = len(x)
            I = []; S1 = []
            for c in range(0, m, B):
                v, i = torch.topk(x[c:c + B] @ Ct['18'].T, 15, dim=1); I.append(i.int()); S1.append(v[:, 0])
            top15[a:a + m] = torch.cat(I).cpu().numpy(); cos1[a:a + m] = torch.cat(S1).cpu().numpy()
            for k in ('15', '16', 'q10', 'e150'):
                bk = max(B, (1 << 28) // len(C[k])); out = []; outs = []
                for c in range(0, m, bk):
                    v, i = (x[c:c + bk] @ Ct[k].T).max(1); out.append(i.int()); outs.append(v)
                L = torch.cat(out); lab[k][a:a + m] = L.cpu().numpy()
                if k == '16':
                    cos16[a:a + m] = torch.cat(outs).cpu().numpy()
                if k == 'q10':
                    Lq = L.long()
            for q0 in range(0, NQ, 256):
                s = Qt[q0:q0 + 256] @ x.T; me = qp[q0:q0 + 256] - a; ok = (me >= 0) & (me < m)
                if ok.any():
                    s[torch.nonzero(ok)[:, 0], me[ok]] = -9.0
                hit = s >= thr[q0:q0 + 256, None]; r, c = torch.nonzero(hit, as_tuple=True)
                counts[q0:q0 + 256].index_put_((r, Lq[c]), torch.ones_like(r, dtype=torch.int32), accumulate=True); del s, hit
            if (a // CH) % 4 == 0:
                log('assign', a + m, n, round(time.monotonic() - t1), 's')
        top15.flush(); del top15; rec['assign_seconds'] = time.monotonic() - t1
        for k, v in lab.items():
            np.save(OUT / f'assign-{k}.i32.npy', v)
        np.save(OUT / 'cos1-18.f32.npy', cos1); np.save(OUT / 'cos1-16.f32.npy', cos16)
        # graphs
        def knn(A, Bm, k, blk=4096):
            I = []; V = []
            for c in range(0, len(A), blk):
                v, i = torch.topk(A[c:c + blk] @ Bm.T, k, dim=1); I.append(i); V.append(v)
            return torch.cat(I).cpu().numpy(), torch.cat(V).cpu().numpy()
        G15, _ = knn(Ct['15'], Ct['15'], 17); par, _ = knn(Ct['18'], Ct['15'], 30); Gq, Sq = knn(Ct['q10'], Ct['q10'], 16); qc, _ = knn(Qt, Ct['q10'], 2)
        G16, _ = knn(Ct['16'], Ct['16'], 2); G18, _ = knn(Ct['18'], Ct['18'], 2)
        counts = counts.cpu().numpy(); rec['gpu_seconds'] = time.monotonic() - t0
    finally:
        g.release()
    self_ = G15[:, 0] == np.arange(len(G15)); G15 = np.where(self_[:, None], G15[:, 1:], G15[:, :16])
    np.savez(OUT / 'graphs.npz', knn15=G15, par18_15=par, nn16=G16, nn18=G18)
    selfq = Gq[:, 0] == np.arange(kq); Gq = np.where(selfq[:, None], Gq[:, 1:], Gq[:, :15]); Sq = np.where(selfq[:, None], Sq[:, 1:], Sq[:, :15])
    t15 = np.load(OUT / 'true-top.i32.npy', mmap_mode='r')[:, :15]; mass = np.bincount(lab['q10'], minlength=kq)
    qd = OUT / 'q10' / 'hunt'; qd.mkdir(parents=True, exist_ok=True)
    os.symlink(OUT / 'levels' / 'q10' / 'centroids.npy', qd / 'centroids.npy') if not (qd / 'centroids.npy').exists() else None
    np.save(qd / 'labels.npy', lab['q10'])
    np.savez(qd / 'stream.npz', true15_centroid=lab['q10'][t15], query_centroids=qc, graph=Gq, graph_sim=Sq, mass=mass, ntop=ntop, counts=counts)
    rec.update(rows=n, ntop=ntop, q10_k=kq, q10_empty=int((mass == 0).sum()), top01_counted=int(counts.sum()), expected=int(ntop * NQ),
               sizes={k: dict(k=len(C[k]), empty=int((np.bincount(lab[k], minlength=len(C[k])) == 0).sum())) for k in lab})
    (OUT / 'search.json').write_text(json.dumps(rec, indent=1)); log('search', rec)


# ---------------------------------------------------------------- C4: the chained map
HEAD = Path('/data2/hunt-lab/scale/monet-19m/coords3d.f32.npy')  # the 12M head's map of the pool, [0,1]^3, identity row order


def head():
    """The head's map for kept rows (rows.npy order), read in place."""
    return np.asarray(np.load(HEAD, mmap_mode='r')[np.load(OUT / 'rows.npy')], np.float32)


def c4top(seed=0, threads=16):
    """cuML env (umap-learn): each 2^15 centroid at the mean head-map position of its members, then UMAP of the 2^15
    centroids from there (3D, 15 neighbors, min_dist 0.1, cosine, exact 15-NN). cuML 25.02 cannot take initial positions,
    so this is umap-learn on the CPU, as G2's init arm."""
    import umap, numba
    p = OUT / 'map' / 'top-15.npy'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        print('done'); return
    numba.set_num_threads(int(threads)); C = cent('15'); k = len(C); L = np.load(OUT / 'assign-15.i32.npy'); H = head()
    S = np.zeros((k, 3)); np.add.at(S, L, H); m = np.bincount(L, minlength=k); G = np.load(OUT / 'graphs.npz')['knn15']
    W0 = np.where(m[:, None] > 0, S / np.maximum(m, 1)[:, None], np.nan)
    for _ in range(5):  # an empty centroid takes the mean of its nearest non-empty neighbors
        bad = np.flatnonzero(np.isnan(W0[:, 0]))
        if not len(bad):
            break
        W0[bad] = np.nanmean(W0[G[bad, :5]], axis=1)
    assert np.isfinite(W0).all()
    knn = np.c_[np.arange(k), G[:, :14]]; dist = 1 - np.einsum('kd,kjd->kj', C, C[knn]).clip(-1, 1); dist[:, 0] = 0
    t = time.monotonic(); Z = (W0 - W0.mean(0)) / W0.std() * 3
    Y = umap.UMAP(n_components=3, n_neighbors=15, min_dist=.1, metric='cosine', init=Z, random_state=int(seed), precomputed_knn=(knn, dist), n_jobs=int(threads)).fit_transform(C)
    Y = np.asarray(Y, np.float64); assert np.isfinite(Y).all(); np.save(p, Y); np.save(OUT / 'map' / 'top-15-init.npy', W0)
    (OUT / 'map' / 'top-15.json').write_text(json.dumps(dict(impl=f'umap-learn {umap.__version__} (CPU)', n_neighbors=15, min_dist=.1, metric='cosine', seed=int(seed),
        init="mean head-map position of each 2^15 centroid's members (standardized x3); empty centroids from neighbors", empty=int((m == 0).sum()), seconds=time.monotonic() - t), indent=1))
    log('c4top', time.monotonic() - t)


def c4place():
    """Pinned env: 2^18 against its 15 nearest 2^15 (J1's chain step, radius 0.45), then every row against its exact 15
    nearest 2^18 by micro_source10, then the lab's frame rule (robust_percentile_cubify 0.1-99.9, 2% pad) to [0,1]^3."""
    from experiments.ruler_20261109 import j1, t3
    sys.path.insert(0, '/home/enjalot/code/latent-hunt-lab/pipeline/scale'); from common import compute_frame, to_unit  # noqa
    d = OUT / 'map'
    if (d / 'coords3d.f32.npy').exists():
        print('done'); return
    t = time.monotonic(); Wt = np.load(d / 'top-15.npy'); par = np.load(OUT / 'graphs.npz')['par18_15']
    W18 = j1.step_place(cent('18'), cent('15'), Wt, par, .45, 15); assert np.isfinite(W18).all(); np.save(d / 'world-18.npy', W18); tw = time.monotonic() - t
    pop = Pop(); I = np.load(OUT / 'top15-18.i32.npy', mmap_mode='r')
    R = t3.place_all(I, lambda s: pop.read(int(s[0]), int(s[-1]) + 1), W18, cent('18'), {}); assert np.isfinite(R).all()
    np.save(d / 'raw.f32.npy', R.astype(np.float32)); fr = compute_frame(R); U = to_unit(R, fr)
    np.save(d / 'coords3d.f32.npy', U); (d / 'frame.json').write_text(json.dumps(fr, indent=1))
    rec = dict(rows=int(len(U)), order='rows.npy', chain='fine-18-15: top umap-learn of 2^15 from head-map means; 2^18 against 15 nearest 2^15; rows against exact 15 nearest 2^18; micro_source10 radius 0.45',
               world_seconds=tw, place_seconds=time.monotonic() - t - tw, threads=t3.THREADS, clipped=float(((R < np.array(fr['extent'][0::2])) | (R > np.array(fr['extent'][1::2]))).any(1).mean()))
    (d / 'meta.json').write_text(json.dumps(rec, indent=1)); log('c4place', rec)


# ---------------------------------------------------------------- C5: containers (env/cugraph)
def c5():
    """Q10's Leiden over the pool's q10 centroids (one per 500 rows; similarity-weighted 15-NN; mass as node size; F4's
    balance rule) at about 150 and 2,048, two seeds (seed 0 is the world's); then I4's level 2: inside each level-1
    container, Leiden over its own q10 centroids to round(2048 x mass share). Row labels: the row's q10 centroid's container."""
    from experiments.ruler_20261109 import q10, i4
    d = OUT / 'q10' / 'hunt'
    if (OUT / 'labels-l2.i32.npy').exists():
        print('done'); return
    q10.OUT = OUT / 'q10'; q10.TARGETS = (150, 2048); q10.leiden('hunt')
    i4.CFG['hunt'] = dict(q10=d); i4.OUT = OUT / 'i4'; i4.level2('hunt')
    lab = np.load(d / 'labels.npy'); L1 = np.load(d / 'leiden-k150-s0.npy'); L2 = np.load(OUT / 'i4' / 'hunt' / 'level2.npy')
    r1, r2 = L1[lab], L2[lab]; assert (r1 >= 0).all() and (r2 >= 0).all()
    # level 2 must nest in level 1
    pair = np.unique(np.c_[L2[L2 >= 0], L1[L2 >= 0]], axis=0); assert len(np.unique(pair[:, 0])) == len(pair), 'level 2 does not nest'
    np.save(OUT / 'labels-l1.i32.npy', r1.astype(np.int32)); np.save(OUT / 'labels-l2.i32.npy', r2.astype(np.int32))
    np.save(OUT / 'labels-emeans150.i32.npy', np.load(OUT / 'assign-e150.i32.npy'))
    sz = lambda x: dict(k=int(len(np.unique(x))), median=float(np.median(np.bincount(x)[np.bincount(x) > 0])), largest=int(np.bincount(x).max()), smallest=int(np.bincount(x)[np.bincount(x) > 0].min()))
    rec = dict(l1=sz(r1), l2=sz(r2), emeans150=sz(np.load(OUT / 'assign-e150.i32.npy')), leiden=json.loads((d / 'leiden.json').read_text()), level2=json.loads((OUT / 'i4' / 'hunt' / 'level2.json').read_text()))
    (OUT / 'containers.json').write_text(json.dumps(rec, indent=1)); log('c5', json.dumps({k: rec[k] for k in ('l1', 'l2', 'emeans150')}))


# ---------------------------------------------------------------- C6: leaves (pinned env, CPU)
def c6(b):
    """Leaves from centroids, nested in level 2: a row's leaf is (its sub-container, its nearest 2^b centroid). Within a
    sub-container, a leaf over 4x the level's mean (rows / 2^b) is split by spherical k-means on its members (25 iterations,
    parts = ceil(count / mean)); one under a quarter of the mean joins the leaf of its centroid's nearest neighbor centroid in
    the same sub-container (else the sub-container's largest leaf). Per leaf: count, sub-container, mean and extent on the
    chained map, and the 8 members nearest the leaf's mean vector."""
    b = str(b); p = OUT / f'leaf-{b}.i32.npy'
    if p.exists():
        print('done'); return
    t = time.monotonic(); pop = Pop(); n = pop.n; L2 = np.load(OUT / 'labels-l2.i32.npy')
    c = np.load(OUT / 'assign-16.i32.npy') if b == '16' else np.asarray(np.load(OUT / 'top15-18.i32.npy', mmap_mode='r')[:, 0])
    k = len(cent(b)); mean = n / k; G = np.load(OUT / 'graphs.npz')[f'nn{b}']; nn = np.where(G[:, 0] == np.arange(k), G[:, 1], G[:, 0])
    key = L2.astype(np.int64) * k + c; u, leaf, cnt = np.unique(key, return_inverse=True, return_counts=True); leaf = leaf.astype(np.int64)
    ul2, uc = u // k, u % k
    # merge small: into (same l2, nn centroid) if it exists and is not small, else the l2's largest leaf
    small = cnt < mean / 4; pos = {int(x): i for i, x in enumerate(u)}; tgt = np.arange(len(u))
    big_of = {}
    for i in np.argsort(-cnt):
        big_of.setdefault(int(ul2[i]), i)
    for i in np.flatnonzero(small):
        j = pos.get(int(ul2[i]) * k + int(nn[uc[i]]))
        tgt[i] = j if (j is not None and not small[j]) else big_of[int(ul2[i])]
    leaf = tgt[leaf]; merged = int(small.sum())
    _, leaf = np.unique(leaf, return_inverse=True); leaf = leaf.astype(np.int64); cnt = np.bincount(leaf)
    # split large
    giants = np.flatnonzero(cnt > 4 * mean); nxt = len(cnt); order = np.argsort(leaf, kind='stable'); starts = np.r_[0, np.cumsum(cnt)]; split = 0
    for gi in giants:
        mem = np.sort(order[starts[gi]:starts[gi + 1]]); X = pop[mem]; parts = int(np.ceil(len(mem) / mean)); rng = np.random.default_rng(SEED + int(gi))
        K = X[rng.choice(len(X), parts, replace=False)].copy()
        for _ in range(25):
            a = (X @ K.T).argmax(1); S = np.zeros_like(K); np.add.at(S, a, X); nr = np.linalg.norm(S, axis=1); lv = nr > 0; K[lv] = S[lv] / nr[lv, None]
        a = (X @ K.T).argmax(1); _, a = np.unique(a, return_inverse=True); leaf[mem[a > 0]] = nxt + a[a > 0] - 1; nxt += int(a.max()); split += 1
    _, leaf = np.unique(leaf, return_inverse=True); leaf = leaf.astype(np.int32); nl = int(leaf.max()) + 1; cnt = np.bincount(leaf, minlength=nl)
    sub = np.zeros(nl, np.int64); sub[leaf] = L2; assert np.array_equal(sub[leaf], L2), 'leaves do not nest in level 2'
    # mean vectors, then each row's cosine to its leaf mean (one pass), then 8 nearest per leaf
    S = np.zeros((nl, pop.dim)); CH = 1 << 20
    import scipy.sparse as sp
    for a in range(0, n, CH):
        x = pop.read(a, min(n, a + CH)); A = sp.csr_matrix((np.ones(len(x), np.float32), (leaf[a:a + len(x)], np.arange(len(x)))), shape=(nl, len(x))); S += A @ x
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12); S = S.astype(np.float32); cs = np.empty(n, np.float32)
    for a in range(0, n, CH):
        x = pop.read(a, min(n, a + CH)); cs[a:a + len(x)] = np.einsum('nd,nd->n', x, S[leaf[a:a + CH]])
    o = np.lexsort((-cs, leaf)); st = np.r_[0, np.cumsum(cnt)]; rows = np.load(OUT / 'rows.npy')
    pick = [rows[o[st[i]:st[i] + min(8, cnt[i])]].tolist() for i in range(nl)]
    M = np.load(OUT / 'map' / 'coords3d.f32.npy'); mp = np.zeros((nl, 3)); np.add.at(mp, leaf, M); mp /= cnt[:, None]
    lo = np.full((nl, 3), np.inf); hi = np.full((nl, 3), -np.inf); np.minimum.at(lo, leaf, M); np.maximum.at(hi, leaf, M)
    np.save(p, leaf)
    js = dict(level=int(b), rows_per_centroid=mean, leaves=nl, merged_small=merged, split_giants=split, sizes=dict(median=float(np.median(cnt)), max=int(cnt.max()), min=int(cnt.min()),
              over300=int((cnt > 300).sum()), rows_in_over300=float(cnt[cnt > 300].sum() / n)),
              note='pictures are pool row ids (positions in the 19,344,847-row pool and its thumbnails); mean/extent on the chained map (coords3d, [0,1]^3)',
              leaf=[dict(id=i, sub=int(sub[i]), count=int(cnt[i]), mean=[round(float(x), 5) for x in mp[i]], lo=[round(float(x), 5) for x in lo[i]], hi=[round(float(x), 5) for x in hi[i]], pictures=pick[i]) for i in range(nl)])
    (OUT / f'leaves-{b}.json').write_text(json.dumps(js, separators=(',', ':'))); log('c6', b, {k: js[k] for k in ('leaves', 'merged_small', 'split_giants', 'sizes')}, round(time.monotonic() - t), 's')


# ---------------------------------------------------------------- C7: scores on both maps
KS = (15, 100, 400, 2000, 10000)
MAPS = {'head': 'the 12M parametric head (hunt-lab monet-19m coords3d)', 'chain': 'the chained map (C4)'}


def mapcoords(name):
    return head() if name == 'head' else np.load(OUT / 'map' / 'coords3d.f32.npy')


def c7map(name):
    """GPU: each query's exact nearest 0.1% of rows on the map (its own row excluded), then per query: wide@k (share of the
    k nearest map rows in the true top 0.1%), B15 (true 15 among the 15 nearest on the map), R0.1% (true top 0.1% within
    the nearest 0.1% on the map)."""
    import torch
    p = OUT / 'scores' / f'map-{name}.npz'; p.parent.mkdir(exist_ok=True)
    if p.exists():
        print('done'); return
    M = mapcoords(name); n = len(M); K = n // 1000; qpos = np.load(OUT / 'queries-pos.npy'); true = np.load(OUT / 'true-top.i32.npy', mmap_mode='r'); CH = 1 << 20
    g = lease(f'map-{name}'); t0 = time.monotonic()
    try:
        R = torch.from_numpy(np.ascontiguousarray(M, np.float32)).cuda(); Q = R[torch.from_numpy(qpos).cuda()].clone()
        wide = np.zeros((NQ, len(KS)), np.float32); r01 = np.zeros(NQ, np.float32); b15 = np.zeros(NQ, np.float32); top15 = np.zeros((NQ, 15), np.int32)
        for q0 in range(0, NQ, 256):
            qb = Q[q0:q0 + 256]; bd = torch.full((len(qb), K), float('inf'), device='cuda'); bi = torch.zeros((len(qb), K), dtype=torch.int32, device='cuda')
            me = torch.from_numpy(qpos[q0:q0 + 256]).cuda()
            for a in range(0, n, CH):
                r = R[a:a + CH]; d = (qb[:, 0, None] - r[None, :, 0]) ** 2; d += (qb[:, 1, None] - r[None, :, 1]) ** 2; d += (qb[:, 2, None] - r[None, :, 2]) ** 2
                j = me - a; ok = (j >= 0) & (j < len(r))
                if ok.any():
                    d[torch.nonzero(ok)[:, 0], j[ok]] = float('inf')
                v, i = torch.topk(torch.cat([bd, d], 1), K, dim=1, largest=False); del d
                old = torch.gather(bi, 1, i.clamp(max=K - 1)); new = (i - K).clamp(min=0).to(torch.int32) + a
                bi = torch.where(i < K, old, new); bd = v
            tb = torch.from_numpy(np.asarray(true[q0:q0 + 256])).cuda()
            for j in range(len(qb)):
                hit = torch.isin(bi[j], tb[j]); c = torch.cumsum(hit.float(), 0)
                wide[q0 + j] = [float(c[k - 1]) / k for k in KS]; r01[q0 + j] = float(c[-1]) / K
                b15[q0 + j] = float(torch.isin(bi[j, :15], tb[j, :15]).float().mean())
            top15[q0:q0 + 256] = bi[:, :15].cpu().numpy()
            if q0 % 1024 == 0:
                log('map', name, q0, round(time.monotonic() - t0), 's')
        del R, Q; torch.cuda.empty_cache(); sec = time.monotonic() - t0
    finally:
        g.release()
    np.savez(p, wide=wide, r01=r01, b15=b15, top15=top15, seconds=sec); log('c7map', name, {f'wide{k}': round(100 * float(wide[:, i].mean()), 1) for i, k in enumerate(KS)}, 'B15', round(100 * float(b15.mean()), 1), 'R0.1%', round(100 * float(r01.mean()), 1))


FIB = None


def hulls(P, lab, sample, keep=.3, dirs=96):
    """hunt-lab's hull measures (proto/cluster/build_map.py, copied): per container, the convex hull of its full membership
    and of its core (the `keep` share nearest its densest spot on a smoothed 40^3 histogram, support points along 96
    directions). Purity = share of rows inside the hull that belong to it; points-in = share of rows inside 0, 1, 2, >= 3
    hulls. Inside counts are over a fixed uniform sample of rows (`sample`), which the lab did over all of its 1M rows."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull
    g = (1 + 5 ** .5) / 2; i = np.arange(dirs) + .5; phi = np.arccos(1 - 2 * i / dirs); th = 2 * np.pi * i / g
    fib = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    Ps = P[sample].astype(np.float64); ls = lab[sample]; K = int(lab.max()) + 1

    def inside(H, X):
        return (X @ H.equations[:, :3].T + H.equations[:, 3] <= 1e-9).all(1)

    def mode(X, G=40):
        v = np.minimum((X * G).astype(int), G - 1); occ = np.zeros((G, G, G)); np.add.at(occ, tuple(v.T), 1)
        occ = ndimage.gaussian_filter(occ, 1.0); return (np.array(np.unravel_index(occ.argmax(), occ.shape)) + .5) / G

    def members_in(H, pts):
        box = ((Ps >= pts.min(0)) & (Ps <= pts.max(0))).all(1); idx = np.flatnonzero(box); return idx[inside(H, Ps[idx])]
    multi = np.zeros(len(Ps), np.int16); multi_full = np.zeros(len(Ps), np.int16); pur = []; pur_full = []; cov = []
    order = np.argsort(lab, kind='stable'); st = np.r_[0, np.cumsum(np.bincount(lab, minlength=K))]
    for ci in range(K):
        X = P[order[st[ci]:st[ci + 1]]].astype(np.float64)
        if len(X) < 8:
            continue
        d = np.linalg.norm(X - mode(X), axis=1); core = X[d <= np.quantile(d, keep)]; core = X if len(core) < 8 else core
        pts = core[np.unique(((core - core.mean(0)) @ fib.T).argmax(0))]; H = ConvexHull(pts)
        ins = members_in(H, pts); multi[ins] += 1; own = ls[ins] == ci; pur.append(float(own.mean()) if len(ins) else 0.0); cov.append(float(own.sum() / max(1, (ls == ci).sum())))
        HF = ConvexHull(X); insf = members_in(HF, X); multi_full[insf] += 1; pur_full.append(float((ls[insf] == ci).mean()) if len(insf) else 0.0)
    pin = lambda m: [round(100 * float((m == k).mean()), 2) for k in (0, 1, 2)] + [round(100 * float((m >= 3).mean()), 2)]
    return dict(containers=len(pur), core=dict(keep=keep, purity_median=round(100 * float(np.median(pur)), 2), coverage_median=round(100 * float(np.median(cov)), 2), points_in_0_1_2_3plus=pin(multi)),
                full=dict(purity_median=round(100 * float(np.median(pur_full)), 2), points_in_0_1_2_3plus=pin(multi_full)), sample_rows=int(len(Ps)))


def c7():
    """CPU: the score table from both maps' passes, the partition shares, leaf sizes and the hull measures."""
    p = OUT / 'scores.json'; n = len(np.load(OUT / 'rows.npy', mmap_mode='r')); qpos = np.load(OUT / 'queries-pos.npy'); t15 = np.load(OUT / 'true-top.i32.npy', mmap_mode='r')[:, :15]
    res = dict(rows=n, queries=NQ, true_top01_rows=n // 1000, maps={})
    for m in MAPS:
        z = np.load(OUT / 'scores' / f'map-{m}.npz')
        res['maps'][m] = dict(desc=MAPS[m], **{f'wide{k}': round(100 * float(z['wide'][:, i].mean()), 2) for i, k in enumerate(KS)}, B15=round(100 * float(z['b15'].mean()), 2), R01=round(100 * float(z['r01'].mean()), 2))
    parts = {'l1 (Leiden ~150)': OUT / 'labels-l1.i32.npy', 'l2 (nested ~2,048)': OUT / 'labels-l2.i32.npy', 'emeans150': OUT / 'labels-emeans150.i32.npy', 'leaf16': OUT / 'leaf-16.i32.npy', 'leaf18': OUT / 'leaf-18.i32.npy'}
    res['partitions'] = {}
    for k, f in parts.items():
        L = np.load(f); cnt = np.bincount(L); res['partitions'][k] = dict(groups=int((cnt > 0).sum()), median=float(np.median(cnt[cnt > 0])), largest=int(cnt.max()),
            true15_same=round(100 * float((L[t15] == L[qpos][:, None]).mean()), 2), rows_in_over300=round(100 * float(cnt[cnt > 300].sum() / n), 2))
    rng = np.random.default_rng(SEED + 3); sample = np.sort(rng.choice(n, 2000000, replace=False)); res['hulls'] = {}
    for m in MAPS:
        P = mapcoords(m)
        for k in ('l1 (Leiden ~150)', 'emeans150'):
            t = time.monotonic(); res['hulls'][f'{m} / {k}'] = hulls(P, np.load(parts[k]), sample); log('hulls', m, k, res['hulls'][f'{m} / {k}'], round(time.monotonic() - t), 's')
    p.write_text(json.dumps(res, indent=1)); log('c7', json.dumps(res['maps']))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
