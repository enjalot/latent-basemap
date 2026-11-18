"""Part G, T2: the 6M study. Training rows for centroids and for the network, on OpenAlex and MiniLM.

Rows (nested: 2M is the first 2M of 6M):
  openalex  the first 6M of F3's permutation (f/f3/train-rows.u32.npy), store vectors normalized
  minilm    g/t2/minilm/rows-6m.i64.npy from t1_pop.py: roles-v5 train_2m, then 4M fresh rows
References and queries are each space's Part F instrument: OpenAlex the L0 scorer (benchmark proj_8m, dev queries,
labels), MiniLM F5/Q5 (roles-v5 proj_8m, dev_queries). Tiers 1M, 2M, 4M, 8M.

  data <ds>                 unit training rows (OpenAlex float16, MiniLM float32) and the manifest
  emeans <ds> <k> <n>       env/emeans, 5 epochs, spherical, seed 20261112; k in 2^18, 2^20, 2^21; n in 2M, 6M
  search <ds> <k> <n>       GPU: live centroids (training mass), exact top-15 for 8M references and the queries,
                            pq32 shortlist of 50 for the queries
  cell <ds> <k> <n> <x> [net]  x in exact | d50; positions through net (default: the space's base network)
  score <ds> <map>          R1 measures at 1M/2M/4M/8M (OpenAlex adds labels through L0)
  graph <ds> <n>            exact 15-NN among the n training rows (GPU), UMAP 0.6 fuzzy edges
  fit <ds> <n> [updates]    the F5 constructor (fit_seed recipe, width 2048, 3D, seed 42)
  netcoords <ds> <fit>      queries, 8M references and training rows through a T2 network
"""
import hashlib, json, os, signal, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
T2 = ROOT / 'g' / 't2'
SEED = 20261112; UPDATES = 650874; WIDTH = 2048
DIM = dict(openalex=768, minilm=384)
TIERS = (1000000, 2000000, 4000000, 8000000)
STORE = '/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy'
UC = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/openalex')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def lease(tag):
    from experiments.ruler_20261109.f5 import wait_gpu_free
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-t2-{tag}'); g.acquire(); wait_gpu_free(lease=g); cap_gpu(); return g


GPU_CAP_GIB = 26  # leaves >= 4 GB of the 32 GB card free (CUDA context and cuBLAS workspace sit outside the cap)


def cap_gpu(gib=GPU_CAP_GIB):
    """Cap torch's allocator (cache included) for this process, as fit() does; past it torch raises an ordinary
    OutOfMemoryError (the lane records FAILED) instead of filling the card (2026-11-18: an uncapped L2 search reached
    480 MiB free). Only when torch is already imported, so a lease taken for ollama naming opens no CUDA context."""
    torch = sys.modules.get('torch')
    if torch is None or not torch.cuda.is_available():
        return
    torch.cuda.set_per_process_memory_fraction(min(1.0, gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory))


def tpath(ds):
    return T2 / ds / ('train6m.f16.npy' if ds == 'openalex' else 'train6m.f32.npy')


def X(ds, n, a=0):
    """Unit float32 training rows a..n."""
    x = np.load(tpath(ds), mmap_mode='r'); out = np.empty((n - a, DIM[ds]), np.float32)
    for c in range(a, n, 500000):
        out[c - a:min(c + 500000, n) - a] = x[c:min(c + 500000, n)]
    return out


def data(ds):
    out = T2 / ds; out.mkdir(parents=True, exist_ok=True)
    if (out / 'data.json').exists():
        print('done'); return
    t = time.monotonic(); rec = dict(dataset=ds)
    if ds == 'openalex':
        rows = np.load(ROOT / 'f/f3/train-rows.u32.npy')[:6000000].astype(np.int64); np.save(out / 'rows-6m.i64.npy', rows)
        store = np.load(STORE, mmap_mode='r'); dst = np.lib.format.open_memmap(tpath(ds), mode='w+', dtype=np.float16, shape=(len(rows), 768))
        for a in range(0, len(rows), 250000):
            r = rows[a:a + 250000]; o = np.argsort(r); v = np.empty((len(r), 768), np.float32); v[o] = np.asarray(store[r[o]], np.float32)
            n = np.linalg.norm(v, axis=1, keepdims=True); assert (n > 0).all() and np.isfinite(v).all(); dst[a:a + len(r)] = (v / n).astype(np.float16)
        dst.flush(); del dst
        uc = np.load(UC / 'roles/train_A_4000000.rows.u32.npy').astype(np.int64)
        rec.update(source='first 6M of f/f3/train-rows.u32.npy (F3 permutation; F3 manifest has the role checks)', f3_manifest_sha256=sha(ROOT / 'f/f3/manifest.json'),
                   in_UC_W2048_D3_training_rows=dict(of_6m=int(np.isin(rows, uc).sum()), of_first_2m=int(np.isin(rows[:2000000], uc).sum())),
                   in_benchmark_train_2m=int(np.isin(rows, np.load('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon/roles-rowwise-v1/train_2m.source_rows.i64.npy')).sum()))
    else:
        from experiments.ruler_20261109 import f5 as F5
        rows = np.load(out / 'rows-6m.i64.npy'); m = json.loads((out / 'manifest.json').read_text())
        dst = np.lib.format.open_memmap(tpath(ds), mode='w+', dtype=np.float32, shape=(len(rows), 384))
        head = np.load(F5.F5 / 'train2m.f32.npy', mmap_mode='r'); dst[:2000000] = head
        chk = F5.gather(rows[:2000000:997]); rec['train_2m_head_matches_f5'] = bool(np.allclose(chk, head[:2000000:997], atol=1e-6))
        for a in range(2000000, len(rows), 500000):
            dst[a:a + 500000] = F5.gather(rows[a:a + 500000])
        dst.flush(); del dst; rec.update(source='g/t2/minilm/rows-6m.i64.npy', manifest_checks=m['checks'])
    rec['seconds'] = time.monotonic() - t; (out / 'data.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


# ---------------------------------------------------------------- spaces: queries, references, base network
def Q(ds):
    if ds == 'openalex':
        from experiments.ruler_20261109 import l1_lookup as L
        return L.queries()
    from experiments.ruler_20261109 import f5 as F5
    return F5.Q()


def R(ds):
    """8M unit references, indexable by position arrays."""
    if ds == 'openalex':
        from experiments.ruler_20261109.l0_score import Units
        u = Units(8000000)

        class W:
            shape = (8000000, 768)
            def __len__(self): return 8000000
            def __getitem__(self, idx):
                if isinstance(idx, slice):
                    a, b, _ = idx.indices(8000000); idx = np.arange(a, b)
                return u[np.asarray(idx)]
        return W()
    from experiments.ruler_20261109 import q5
    return q5.R8()


def base_project(ds, V):
    if ds == 'openalex':
        from experiments.ruler_20261109 import c_layer as CL
        return CL.project('UC_W2048_D3', V)
    from experiments.ruler_20261109 import f5 as F5
    return F5.project(V)


def pq32(ds):
    if ds == 'openalex':
        from experiments.ruler_20261109 import l1_lookup as L
        return L.lookup('pq32').index()
    from experiments.ruler_20261109 import f5 as F5
    return F5.pq32()


def cdir(ds, k, n):
    k, n = int(k), int(n)
    if ds == 'minilm' and n == 2000000 and k == 262144:
        return ROOT / 'f/f5/emeans-k262144'
    if ds == 'minilm' and n == 2000000 and k == 1048576:
        return ROOT / 'f/f5/q5/emeans-k1048576'
    return T2 / ds / f'emeans-k{k}-n{n}'


# ---------------------------------------------------------------- centroids
def emeans(ds, k, n):
    import torch
    from faiss.contrib.e_means import Emeans
    k, n = int(k), int(n); out = cdir(ds, k, n); out.mkdir(parents=True, exist_ok=True)
    if (out / 'centroids.npy').exists():
        print('done', out); return
    Xh = X(ds, n); g = lease(f'emeans-{ds}-{k}-{n}'); stream = Xh.nbytes > 8 * 2**30
    try:
        torch.cuda.reset_peak_memory_stats(); t = time.monotonic(); em = Emeans(DIM[ds], k, nepochs=5, seed=SEED, spherical=True)
        if not stream:
            Xt = torch.from_numpy(Xh).cuda(); del Xh; C, _ = em.train(Xt)
        else:  # rows stay in host memory (D2's streaming API): seeded random start rows, permuted batches in pieces of <= 1M
            rng = np.random.default_rng(SEED); start = torch.from_numpy(Xh[np.sort(rng.choice(n, k, replace=False))]).cuda()
            em.begin(n, start); B = em.recipe['batch_size']; P = min(B, 1 << 20 if k * DIM[ds] <= 2**29 else 1 << 16)  # smaller pieces for 2^21 x 768
            for nrows in em.recipe['epoch_rows']:
                order = rng.permutation(n)[:nrows]
                for a in range(0, nrows, B):
                    idx = order[a:a + B]; r = None
                    for c in range(0, len(idx), P):
                        r = em.accumulate(torch.from_numpy(Xh[np.sort(idx[c:c + P])]).cuda())
                    em.update(r)
                em.end_epoch()
            C = em.finalize()
        torch.cuda.synchronize(); wall = time.monotonic() - t; peak = torch.cuda.max_memory_allocated()
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(out / 'centroids.npy', C)
    (out / 'fit.json').write_text(json.dumps(dict(dataset=ds, k=k, rows=n, epochs=5, seed=SEED, wall_seconds=wall, peak_bytes=peak, backend=em.recipe['assignment_backend'], streamed=bool(stream),
                                                  rows_per_centroid=n / k), indent=1))
    print('emeans', ds, k, n, wall, flush=True)


def search(ds, k, n):
    from experiments.ruler_20261109 import c_layer as CL
    k, n = int(k), int(n); d = cdir(ds, k, n); os.environ['RULER_TOPK_DEVICE'] = 'cuda'; rec = {}
    if (d / 'search.json').exists() or ((d / 'top15-exact-reference-8m.npy').exists() and (d / 'top50-pq32short-query.npy').exists() and (d / 'live.npz').exists()):
        mark = T2 / ds / f'search-k{k}-n{n}.json'
        if not mark.exists():
            mark.write_text(json.dumps(dict(reused=str(d)), indent=1))
        print('done', d); return
    Rr = R(ds); Qv = Q(ds); g = lease(f'search-{ds}-{k}-{n}'); t = time.monotonic()
    try:
        if not (d / 'live.npz').exists():
            xt = np.load(tpath(ds), mmap_mode='r'); C = np.load(d / 'centroids.npy')
            lab = CL.topk(lambda s: np.asarray(xt[s], np.float32), n, C, k=1)[:, 0]; mass = np.bincount(lab, minlength=len(C)); keep = np.flatnonzero(mass > 0)
            np.savez(d / 'live.npz', vectors=C[keep], mass=mass[keep], fit_index=keep); rec['empty'] = int((mass == 0).sum())
        V = np.load(d / 'live.npz')['vectors'].astype(np.float32); ix = pq32(ds); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32)
        if not (d / 'top15-exact-reference-8m.npy').exists():
            np.save(d / 'top15-exact-reference-8m.npy', CL.topk(lambda s: Rr[s], 8000000, V, log=f't2 {ds} k{k} n{n}'))
        for tag, Xq, kk in (('exact', V, 15), ('pq32short', Dpq, 50)):
            if not (d / f'top{kk}-{tag}-query.npy').exists():
                np.save(d / f'top{kk}-{tag}-query.npy', CL.topk(lambda s: Qv[s], len(Qv), Xq, k=kk))
        rec.update(live=int(len(V)), gpu_seconds=time.monotonic() - t)
    finally:
        g.release()
    (d / 'search.json').write_text(json.dumps(rec, indent=1)); (T2 / ds / f'search-k{k}-n{n}.json').write_text(json.dumps(rec, indent=1)); print('search', ds, k, n, rec, flush=True)


def world(ds, k, n, net=None):
    d = cdir(ds, k, n); p = d / 'world.npy' if net is None else T2 / ds / 'worlds' / f'k{int(k)}-n{int(n)}-{net}.npy'; p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        V = np.load(d / 'live.npz')['vectors'].astype(np.float32)
        np.save(p, (base_project(ds, V) if net is None else net_project(ds, net, V)).astype(np.float64))
    return np.load(p)


def cname(ds, k, n, x, net=None):
    return T2 / ds / 'cells' / (f'k{int(k)}-n{int(n)}-{x}' + (f'-{net}' if net else ''))


def cell(ds, k, n, x, net=None):
    from experiments.ruler_20261109 import e1 as E1, f1 as F1
    k, n = int(k), int(n); net = None if net in (None, 'base') else net; out = cname(ds, k, n, x, net); out.mkdir(parents=True, exist_ok=True)
    if (out / 'cell.json').exists():
        print('done', out); return
    d = cdir(ds, k, n); V = np.load(d / 'live.npz')['vectors'].astype(np.float32); W = world(ds, k, n, net); Vx = F1.f16(V); Qv = Q(ds); Rr = R(ds)
    from experiments.ruler_20261109 import l1_lookup as L
    L.unit = lambda s: Rr[np.asarray(s)]; L.queries = lambda: Qv; t = time.monotonic(); rec = dict(dataset=ds, k=k, rows=n, lookup=x, live=int(len(V)), network=net or 'base')
    nref = 8000000 if net is None else 4000000
    ref_path = cname(ds, k, n, 'exact', net) / 'reference.npy'
    if x == 'exact':
        Ir = np.load(d / 'top15-exact-reference-8m.npy', mmap_mode='r')[:nref]
        np.save(out / 'reference.npy', E1.place_all(Ir, W, V, False).astype(np.float32)); q = E1.place_all(np.load(d / 'top15-exact-query.npy'), W, V, True)
    else:
        assert ref_path.exists(); os.symlink(ref_path, out / 'reference.npy')
        Iq = F1.rerank(np.load(d / 'top50-pq32short-query.npy'), lambda s: Qv[s], Vx, len(Qv)); q = E1.place_all(Iq, W, Vx, True)
        ex = np.load(d / 'top15-exact-query.npy'); rec['top15_overlap_with_exact'] = float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15)
    np.save(out / 'query.npy', q.astype(np.float32)); rec['seconds'] = time.monotonic() - t; rec['references'] = nref
    (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('cell', rec, flush=True)


# ---------------------------------------------------------------- scoring
def coords(ds, m):
    """m: 'base' (the space's network alone), 'net-<fit>' (a T2 network alone), or a cell name under cells/."""
    if m == 'base':
        if ds == 'openalex':
            from experiments.ruler_20261109 import e1 as E1
            d = ROOT / 'e/net-UC_W2048_D3'; return np.load(d / 'query.npy'), np.load(d / 'reference.npy', mmap_mode='r')
        p = ROOT / 'f/f5/fit-minilm-A2000000-w2048-d3-s42'; return np.load(p / 'query.npy'), np.load(ROOT / 'f/f5/q5/network-reference-8m.npy', mmap_mode='r')
    if m.startswith('net-'):
        d = T2 / ds / 'fits' / m[4:]; return np.load(d / 'query.npy'), np.load(d / 'reference.npy', mmap_mode='r')
    d = T2 / ds / 'cells' / m; return np.load(d / 'query.npy'), np.load(d / 'reference.npy', mmap_mode='r')


def score(ds, m, tiers=None):
    from basemap.ruler import score as S
    qm, rm = coords(ds, m); tiers = [int(t) for t in (tiers.split(',') if tiers else TIERS) if int(t) <= len(rm)]
    for n in tiers:
        target = T2 / ds / 'per-query' / m / f'{n}.npz'
        if target.exists():
            continue
        t = time.monotonic()
        if ds == 'openalex':
            from experiments.ruler_20261109 import l0_score as L0
            qids, rids, ctx, truth, ql, rl = L0.setup(n)
            res, I = S.score_map(np.asarray(qm, np.float64), np.asarray(rm[:n], np.float64), rids, qids, truth, ctx, np.load(L0.L0 / 'queries.f32.npy'), L0.Units(n), ql, rl)
        else:
            from experiments.ruler_20261109 import f5 as F5, q5
            ids = np.load(q5.OUT / 'ref8m.ids.npy'); qi = np.load(F5.F5 / 'queries.ids.npy')
            ctx = dict(np.load(q5.OUT / 'context' / 'context-8000000.npz' if n == 8000000 else F5.F5 / 'context' / f'context-{n}.npz'))
            truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                         meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
            res, I = S.score_map(np.asarray(qm, np.float64), np.asarray(rm[:n], np.float64), ids[:n], qi, truth, ctx, F5.Q(), q5.R8(), None, None)
        res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
        print('scored', ds, m, n, {kk: round(float(np.nanmean(res[kk])), 4) for kk in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%', 'vote_topic') if kk in res},
              round(time.monotonic() - t), 's', flush=True)


# ---------------------------------------------------------------- networks
def fname(ds, n, updates=UPDATES, seed=42):
    return f'{ds}-n{int(n)}-w{WIDTH}-d3-s{int(seed)}' + ('' if int(updates) == UPDATES else f'-u{int(updates)}')


def graph(ds, n):
    import torch
    n = int(n); folder = T2 / ds / f'graph-n{n}'; folder.mkdir(parents=True, exist_ok=True); rec = {}
    if (folder / 'fuzzy.json').exists():
        print('done', folder); return
    Xh = X(ds, n)
    if not (folder / 'knn_indices.npy').exists():
        g = lease(f'graph-{ds}-{n}'); t = time.monotonic()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False; Xt = torch.from_numpy(Xh).cuda(); ids = np.empty((n, 15), np.int32); sim = np.empty((n, 15), np.float32)
            blk = max(64, (1 << 30) // n)  # score block <= 4 GB
            for a in range(0, n, blk):
                s = Xt[a:a + blk] @ Xt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = -9
                v, i = torch.topk(s, 15, dim=1); ids[a:a + len(s)] = i.int().cpu().numpy(); sim[a:a + len(s)] = v.cpu().numpy(); del s
                if (a // blk) % 2000 == 0:
                    print('graph', ds, n, a, round(time.monotonic() - t), 's', flush=True)
            rec['knn_gpu_seconds'] = time.monotonic() - t; del Xt; torch.cuda.empty_cache()
        finally:
            g.release()
        np.save(folder / 'knn_indices.npy', ids); np.save(folder / 'knn_cosine_distances.npy', (1 - np.clip(sim, -1, 1)).astype(np.float32))
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    import umap
    from umap.umap_ import fuzzy_simplicial_set
    from basemap.graph_validation import data_fingerprint
    ids = np.load(folder / 'knn_indices.npy'); dist = np.load(folder / 'knn_cosine_distances.npy')
    assert not np.any(ids == np.arange(n)[:, None])
    ki = np.empty((n, 16), np.int64); kd = np.empty((n, 16), np.float32); ki[:, 0] = np.arange(n); ki[:, 1:] = ids; kd[:, 0] = 0; kd[:, 1:] = dist; del ids
    t = time.monotonic(); f, _, _ = fuzzy_simplicial_set(X=np.empty((n, 1), np.float32), n_neighbors=16, random_state=42, metric='euclidean', knn_indices=ki, knn_dists=kd)
    coo = f.tocoo(); assert coo.nnz > 0 and np.isfinite(coo.data).all(); del f, ki, kd
    edges = folder / 'fuzzy_edges.npz'; np.savez(edges, sources=coo.row.astype(np.int32), targets=coo.col.astype(np.int32), weights=coo.data.astype(np.float32), n_nodes=np.int64(n))
    fp_ids, fp = data_fingerprint(Xh); input_sha = hashlib.sha256(memoryview(Xh).cast('B')).hexdigest()
    manifest = dict(schema='graph_manifest.v1', n_nodes=n, n_edges=int(coo.nnz), data_len=n, data_fingerprint=fp, data_fingerprint_n=len(fp_ids),
                    normalized_input_full_sha256=input_sha, graph_sha256=sha(edges), graph_bytes=edges.stat().st_size, role_binding=dict(role=f'ruler T2 {ds} first {n} training rows'))
    (folder / 'fuzzy_edges.manifest.json').write_text(json.dumps(manifest, indent=1))
    rec.update(edge_count=int(coo.nnz), fuzzy_seconds=time.monotonic() - t, umap_version=umap.__version__, input_sha256=input_sha, edges=str(edges),
               manifest=str(folder / 'fuzzy_edges.manifest.json'), mean_radius15=float(dist[:, -1].mean()))
    (folder / 'fuzzy.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def gdir(ds, n):
    if ds == 'minilm' and int(n) == 2000000:
        return ROOT / 'f/f5/graph'
    return T2 / ds / f'graph-n{int(n)}'


def fit(ds, n, updates=UPDATES, seed=42):
    """F5.fit with the training rows, graph and update count as arguments."""
    n, updates, seed = int(n), int(updates), int(seed)
    for k, v in dict(GROUPED_NEGATIVES='0', ENDPOINT_REUSE='0', PER_BATCH_EDGE_THRESHOLD='400000000').items():
        os.environ[k] = v
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    import torch
    from experiments.scale_explained_20261026.dose_fit import controlled_config, model_state_sha
    from experiments.universality_capacity_20261028 import observed_training
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    out = T2 / ds / 'fits' / fname(ds, n, updates, seed); out.mkdir(parents=True, exist_ok=True)
    if (out / 'fit.json').exists():
        print('done', out); return
    fr = json.loads((gdir(ds, n) / 'fuzzy.json').read_text()); g = lease(f'fit-{ds}-{n}'); started = time.monotonic()
    try:
        torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(26 * 1024**3 / torch.cuda.get_device_properties(0).total_memory); torch.cuda.reset_peak_memory_stats()
        x = X(ds, n); input_sha = hashlib.sha256(memoryview(x).cast('B')).hexdigest(); assert input_sha == fr['input_sha256']
        recipe = controlled_config(n, fr['edge_count'], 3, DIM[ds], seed=seed, target_updates=updates)
        kwargs = dict(recipe['kwargs'], hidden_dim=WIDTH, gpu_resident_data=True, gpu_resident_vram_budget_gb=26,
                      require_graph_manifest=True, graph_manifest_path=fr['manifest'], graph_manifest_sha256=sha(fr['manifest']))
        policy = dict(clock='successful_updates', refresh_period=29813, rank_seed_base=271028 + 1000 * (seed - 42), repulsion_scale=.5**.75, checkpoint_period=50000)
        f5c = json.loads((ROOT / 'f/f5/fit-minilm-A2000000-w2048-d3-s42/fit.json').read_text())['constructor']
        diff_f5 = {k: (f5c.get(k), kwargs.get(k)) for k in set(f5c) | set(kwargs) if f5c.get(k) != kwargs.get(k)}
        identity = dict(experiment='ruler-t2', cell=out.name, seed=seed, dimension=3, input_sha256=input_sha, fuzzy_graph=fr['edges'])
        observation = dict(curve_updates=[], export_updates=[updates], checkpoint_dir=str(out), model_dir=str(out))
        Model = observed_training.factory(policy, identity, observation)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); model = Model(**kwargs)
        signal.signal(signal.SIGTERM, lambda *_: setattr(model, '_uc_stop_requested', True))
        resume = sorted(out.glob('ckpt-step*.pt'), key=lambda p: int(p.stem.split('step')[1])); t = time.monotonic()
        model.fit(x, precomputed_edges_path=fr['edges'], random_state=seed, checkpoint_every_epochs=0, checkpoint_dir=str(out),
                  resume_from=str(resume[-1]) if resume else None, verbose=False)
        torch.cuda.synchronize(); fit_seconds = time.monotonic() - t; stats = model._train_stats
        if int(stats['positive_lr_optimizer_steps']) != updates:
            print('stopped early at', int(stats['positive_lr_optimizer_steps'])); return
        final = out / f'model-u{updates}.pt'; loaded = ParametricUMAP.load(str(final), device='cuda'); assert model_state_sha(loaded.model) == model_state_sha(model.model)
        del loaded, model, x; torch.cuda.empty_cache()
        (out / 'fit.json').write_text(json.dumps(dict(status='complete', cell=out.name, dataset=ds, rows=n, dimension=3, width=WIDTH, updates=updates, recipe=recipe, constructor=kwargs,
            rank_policy=policy, constructor_diff_vs_f5=diff_f5, input_sha256=input_sha, model=dict(path=str(final), sha256=sha(final)), fit_seconds=fit_seconds,
            elapsed_seconds=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated()), indent=1, default=str))
        for p in out.glob('ckpt-step*.pt'):
            p.unlink()
        print('complete', out.name, fit_seconds, flush=True)
    finally:
        g.release()


_NETS = {}


def net_project(ds, fitname, V):
    import torch
    from basemap.coarse.models import global_checkpoint, forward_global
    torch.set_num_threads(int(os.environ.get('RULER_THREADS', '8')))
    if fitname not in _NETS:
        d = T2 / ds / 'fits' / fitname; _NETS[fitname] = global_checkpoint(next(d.glob('model-u*.pt')), 'cpu')[0]
    net = _NETS[fitname]; return np.concatenate([forward_global(net, np.asarray(V[a:a + 65536], np.float32)) for a in range(0, len(V), 65536)])


def netcoords(ds, fitname):
    d = T2 / ds / 'fits' / fitname
    if (d / 'reference.npy').exists():
        print('done'); return
    t = time.monotonic(); Rr = R(ds); np.save(d / 'query.npy', net_project(ds, fitname, Q(ds)))
    out = np.lib.format.open_memmap(d / 'reference.tmp.npy', mode='w+', dtype=np.float32, shape=(8000000, 3))
    for a in range(0, 8000000, 262144):
        out[a:a + 262144] = net_project(ds, fitname, Rr[np.arange(a, min(a + 262144, 8000000))])
    out.flush(); del out; os.replace(d / 'reference.tmp.npy', d / 'reference.npy')
    n = json.loads((d / 'fit.json').read_text())['rows']; xt = np.load(tpath(ds), mmap_mode='r')
    np.save(d / 'train.npy', np.concatenate([net_project(ds, fitname, np.asarray(xt[a:min(a + 262144, n)], np.float32)) for a in range(0, n, 262144)]))
    print('netcoords', ds, fitname, time.monotonic() - t, flush=True)


KEYS = ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')
CELLS = ((262144, 2000000), (1048576, 2000000), (262144, 6000000), (1048576, 6000000), (2097152, 6000000))


def _pq(ds, m, n):
    p = T2 / ds / 'per-query' / m / f'{n}.npz'
    return np.load(p) if p.exists() else None


def _emb_topic(n):
    from experiments.ruler_20261109 import l0_score as L0
    return L0.embedding(n)['vote_topic']


def _row(ds, m, n):
    z = _pq(ds, m, n)
    if z is None:
        return None
    r = {k: 100 * float(np.nanmean(z[k])) for k in KEYS}
    if ds == 'openalex':
        e = _emb_topic(n); v = z['vote_topic']; ok = ~(np.isnan(v) | np.isnan(e)); r['topic_retention'] = 100 * float(v[ok].mean() / e[ok].mean())
    return r


def _pair(ds, a, b, n, reps=2000):
    za, zb = _pq(ds, a, n), _pq(ds, b, n)
    if za is None or zb is None:
        return None
    rng = np.random.default_rng(20261114); out = {}
    for k in KEYS + (('vote_topic',) if ds == 'openalex' else ()):
        d = 100 * (za[k] - zb[k]); ok = ~np.isnan(d); d = d[ok]; ix = rng.integers(0, len(d), size=(reps, len(d)))
        out[k] = [float(d.mean()), *map(float, np.quantile(d[ix].mean(1), [.025, .975]))]
    return out


def report():
    rep = dict(centroids={}, centroid_pairs={}, networks={}, network_pairs={})
    for ds in ('openalex', 'minilm'):
        for x in ('exact', 'd50'):
            for k, n in CELLS:
                m = f'k{k}-n{n}-{x}'
                for t in TIERS:
                    r = _row(ds, m, t)
                    if r:
                        r.update(training_rows_per_centroid=n / k, references_per_centroid=t / k); rep['centroids'][f'{ds}|{m}|{t}'] = r
            for t in TIERS:
                for a, b, why in (((262144, 6000000), (262144, 2000000), 'rows at 262K'), ((1048576, 6000000), (1048576, 2000000), 'rows at 1M'),
                                  ((1048576, 2000000), (262144, 2000000), 'count at 2M rows'), ((1048576, 6000000), (262144, 6000000), 'count at 6M rows'),
                                  ((2097152, 6000000), (1048576, 6000000), '2M against 1M at 6M rows')):
                    p = _pair(ds, f'k{a[0]}-n{a[1]}-{x}', f'k{b[0]}-n{b[1]}-{x}', t)
                    if p:
                        rep['centroid_pairs'][f'{ds}|{x}|{t}|{why}'] = p
        for t in TIERS:
            r = _row(ds, 'base', t)
            if r:
                rep['networks'][f'{ds}|base|{t}'] = r
        fits = sorted(p.name for p in (T2 / ds / 'fits').glob('*') if (p / 'fit.json').exists()) if (T2 / ds / 'fits').exists() else []
        names = {'N2': 'base' if ds == 'minilm' else f'net-{fname(ds, 2000000)}', 'N6': f'net-{fname(ds, 6000000)}', 'N6-long': f'net-{fname(ds, 6000000, 2 * UPDATES)}'}
        lay = lambda nm, n, x: (f'k262144-n{n}-{x}' if nm == 'N2' and ds == 'minilm' else f'k262144-n{n}-{x}-{names[nm][4:]}')
        for nm, mm in names.items():
            n = 2000000 if nm == 'N2' else 6000000
            for t in (4000000,):
                r = _row(ds, mm, t)
                if r:
                    rep['networks'][f'{ds}|{nm}|network|{t}'] = r
                for x in ('exact', 'd50'):
                    r = _row(ds, lay(nm, n, x), t)
                    if r:
                        rep['networks'][f'{ds}|{nm}|layer-{x}|{t}'] = r
        for nm in ('N6', 'N6-long'):
            p = _pair(ds, names[nm], names['N2'], 4000000)
            if p:
                rep['network_pairs'][f'{ds}|{nm}-N2|network|4000000'] = p
            for x in ('exact', 'd50'):
                p = _pair(ds, lay(nm, 6000000, x), lay('N2', 2000000, x), 4000000)
                if p:
                    rep['network_pairs'][f'{ds}|{nm}-N2|layer-{x}|4000000'] = p
    for ds in ('openalex', 'minilm'):
        if (T2 / ds / 'data.json').exists():
            rep[f'{ds}_data'] = json.loads((T2 / ds / 'data.json').read_text())
    (T2 / 'report.json').write_text(json.dumps(rep, indent=1)); print('report', len(rep['centroids']), len(rep['networks']), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
