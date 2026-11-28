"""Part F5: MiniLM (fineweb-edu / RedPajama-V2 / Pile, all-MiniLM-L6-v2, 384-d): instrument, network and layer.

Roles: the October 19 benchmark's minilm-mix roles-v5 (dev_queries 4,096, train_2m, the proj_4m prefix of
proj_8m), which are component-disjoint by construction and exclude the registered protected rows, the prior
held-out registries and the invalid-row quarantine. test_queries is never opened. `roles` re-checks the
exclusions on the row ids and writes the manifest.

  roles        manifest + unit float32 vectors in f/f5/ (train2m, queries, ref4m)
  context      exact truth and context at 1M/2M/4M references (basemap.ruler.score.build_context, CPU)
  graph        exact 15-NN among the 2M training rows (GPU), UMAP 0.6 fuzzy edges (CPU), graph manifest
  fit          UC_W2048_D3-type network: the R3 2M recipe (fit_seed.py) at width 2048, input 384; GPU
  emeans       env/emeans: 262,144 centroids, spherical, 5 epochs, on the 2M training rows (GPU)
  layer        live centroids, net3 positions, pq32 (fitted on 500K training rows), searches (GPU)
  cell <x>     exact | pq32 | d50  (references exact except for pq32; queries per lookup); write coords
  score <map>  R1 neighbor measures at 1M/2M/4M
"""
import hashlib, json, os, signal, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/data2/latent-basemap-research/ruler-20261109')
F5 = ROOT / 'f' / 'f5'
B = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix')
TIERS = (1000000, 2000000, 4000000)
N = 4000000; D = 384; K = 262144; SEED = 20261112; UPDATES = 650874; WIDTH = 2048


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def records():
    r = json.loads((B / 'identity/vector-sources.json').read_text()); g = 0; out = []
    for x in r['source_records']:
        out.append((g, x['shape'][0], x['path'])); g += x['shape'][0]
    assert g == 405547778; return out


def gather(rows):
    """Unit float32 vectors of global rows, read in sorted order from the raw shards."""
    rows = np.asarray(rows, np.int64); order = np.argsort(rows); srt = rows[order]; out = np.empty((len(rows), D), np.float32)
    recs = records(); starts = np.array([r[0] for r in recs])
    which = np.searchsorted(starts, srt, 'right') - 1
    for w in np.unique(which):
        g, n, path = recs[w]; m = np.memmap(path, dtype=np.float32, mode='r').reshape(-1, D); sel = np.flatnonzero(which == w)
        out[order[sel]] = m[srt[sel] - g]
    nrm = np.linalg.norm(out, axis=1); assert (nrm > 0).all() and np.isfinite(out).all(); out /= nrm[:, None]; return out


def roles():
    F5.mkdir(parents=True, exist_ok=True); man = dict(source=str(B / 'roles-v5/manifest.json'), source_sha256=sha(B / 'roles-v5/manifest.json'), roles={}, checks={})
    r = {k: np.load(B / f'roles-v5/{k}.source_rows.i64.npy') for k in ('dev_queries', 'train_2m', 'proj_4m')}
    ids = {k: np.load(B / f'roles-v5/{k}.stable_ids.npy') for k in r}
    prot = np.load(B / 'identity/protected-source-rows.i64.npy'); prior = np.load(B / 'identity/prior-protected-rows.i64.npy')
    invalid = np.fromfile(B / 'identity/invalid-rows.u64.bin', dtype=np.uint64).astype(np.int64)
    for k, v in r.items():
        man['roles'][k] = dict(rows=int(len(v)), sha256=sha(B / f'roles-v5/{k}.source_rows.i64.npy'), unique=bool(len(np.unique(v)) == len(v)))
        man['checks'][k] = dict(protected=int(np.isin(v, prot).sum()), prior_heldout=int(np.isin(v, prior).sum()), invalid=int(np.isin(v, invalid).sum()))
        assert sum(man['checks'][k].values()) == 0, (k, man['checks'][k])
    man['checks']['pairwise_disjoint'] = {f'{a}/{b}': int(np.isin(r[a], r[b]).sum()) for a in r for b in r if a < b}
    assert sum(man['checks']['pairwise_disjoint'].values()) == 0
    dq = np.load(B / 'roles-v5/dev_queries.identity_components.source_rows.u64.npy').astype(np.int64)
    man['checks']['dev_query_identity_components_in_train_or_refs'] = int(np.isin(dq, np.r_[r['train_2m'], r['proj_4m']]).sum()); assert man['checks']['dev_query_identity_components_in_train_or_refs'] == 0
    man['test_queries_opened'] = False
    man['policy'] = 'benchmark roles-v5: component-disjoint seeded allocation (manifest selection_receipt); protected, prior held-out and invalid rows re-checked here on row ids'
    t = time.monotonic()
    np.save(F5 / 'queries.f32.npy', gather(r['dev_queries'])); np.save(F5 / 'train2m.f32.npy', gather(r['train_2m']))
    np.save(F5 / 'ref4m.f32.npy', gather(r['proj_4m'])); np.save(F5 / 'ref4m.ids.npy', ids['proj_4m'].astype(np.int64)); np.save(F5 / 'queries.ids.npy', ids['dev_queries'].astype(np.int64))
    man['gather_seconds'] = time.monotonic() - t
    (F5 / 'roles.json').write_text(json.dumps(man, indent=1)); print(json.dumps(man, indent=1), flush=True)


def Q():
    return np.load(F5 / 'queries.f32.npy')


def R(mmap=True):
    return np.load(F5 / 'ref4m.f32.npy', mmap_mode='r' if mmap else None)


def context():
    from basemap.ruler import score as S
    S.build_context(Q(), R(), np.load(F5 / 'ref4m.ids.npy'), TIERS, F5 / 'context')


def lease(tag):
    sys.path.insert(0, '/home/enjalot/code/latent-basemap')
    from basemap.run_controller import GpuLease
    g = GpuLease(timeout=None, controller_id=f'ruler-f5-{tag}'); g.acquire(); wait_gpu_free(lease=g); return g


GPU_NEED_MIB = 28000  # recall-* services down (2026-11-18 recovery); 26000 only while they hold ~4.3 GB resident


def wait_gpu_free(need_mib=GPU_NEED_MIB, limit_s=1800, lease=None):
    """The previous lease holder may release before its process exits and frees its cached memory; wait for it.
    Fails closed (2026-11-18 crash: the old version warned and carried on, and a cuML fit on a full card hung the driver):
    if need_mib is not free within limit_s, release the lease (when given) so the lane's next step is not blocked, and raise.
    Memory this process already holds (its own CUDA context and allocator cache from an earlier step in the same process,
    e.g. l2fresh.fitall fitting several levels) is reusable by it, so it counts as free here."""
    import subprocess
    t = time.monotonic(); free = -1
    while time.monotonic() - t < limit_s:
        free = int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout.split()[0])
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
        own = sum(int(m) for pid, m in (line.split(',') for line in apps.strip().splitlines() if line.strip()) if int(pid) == os.getpid())
        if free + own >= need_mib:
            return
        time.sleep(3)
    if lease is not None:
        lease.release()
    raise RuntimeError(f'GPU memory busy: {free} MiB free (plus this process\'s own) < {need_mib} MiB after {limit_s} s; not starting (lease released)')


def graph():
    import torch
    folder = F5 / 'graph'; folder.mkdir(exist_ok=True); rec = {}
    X = np.load(F5 / 'train2m.f32.npy'); n = len(X)
    if not (folder / 'knn_indices.npy').exists():
        g = lease('graph'); t = time.monotonic()
        try:
            torch.backends.cuda.matmul.allow_tf32 = False; Xt = torch.from_numpy(X).cuda(); ids = np.empty((n, 15), np.int32); sim = np.empty((n, 15), np.float32)
            for a in range(0, n, 512):  # a 512 x 2M score block is 4 GB
                s = Xt[a:a + 512] @ Xt.T; s[torch.arange(len(s)), torch.arange(a, a + len(s))] = -9
                v, i = torch.topk(s, 15, dim=1); ids[a:a + len(s)] = i.int().cpu().numpy(); sim[a:a + len(s)] = v.cpu().numpy()
            rec['knn_gpu_seconds'] = time.monotonic() - t
        finally:
            g.release()
        np.save(folder / 'knn_indices.npy', ids); np.save(folder / 'knn_cosine_distances.npy', (1 - np.clip(sim, -1, 1)).astype(np.float32))
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    import umap
    from umap.umap_ import fuzzy_simplicial_set
    from basemap.graph_validation import data_fingerprint
    ids = np.load(folder / 'knn_indices.npy'); dist = np.load(folder / 'knn_cosine_distances.npy')
    assert not np.any(ids == np.arange(n)[:, None])
    ki = np.empty((n, 16), np.int64); kd = np.empty((n, 16), np.float32); ki[:, 0] = np.arange(n); ki[:, 1:] = ids; kd[:, 0] = 0; kd[:, 1:] = dist
    t = time.monotonic(); f, _, _ = fuzzy_simplicial_set(X=np.empty((n, 1), np.float32), n_neighbors=16, random_state=42, metric='euclidean', knn_indices=ki, knn_dists=kd)
    coo = f.tocoo(); assert coo.nnz > 0 and np.isfinite(coo.data).all()
    edges = folder / 'fuzzy_edges.npz'; np.savez(edges, sources=coo.row.astype(np.int32), targets=coo.col.astype(np.int32), weights=coo.data.astype(np.float32), n_nodes=np.int64(n))
    fp_ids, fp = data_fingerprint(X); input_sha = hashlib.sha256(memoryview(X).cast('B')).hexdigest()
    manifest = dict(schema='graph_manifest.v1', n_nodes=n, n_edges=int(coo.nnz), data_len=n, data_fingerprint=fp, data_fingerprint_n=len(fp_ids),
                    normalized_input_full_sha256=input_sha, graph_sha256=sha(edges), graph_bytes=edges.stat().st_size, role_binding=dict(role='minilm-mix roles-v5 train_2m'))
    (folder / 'fuzzy_edges.manifest.json').write_text(json.dumps(manifest, indent=1))
    rec.update(edge_count=int(coo.nnz), fuzzy_seconds=time.monotonic() - t, umap_version=umap.__version__, input_sha256=input_sha, edges=str(edges),
               manifest=str(folder / 'fuzzy_edges.manifest.json'), mean_radius15=float(dist[:, -1].mean()))
    (folder / 'fuzzy.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def fit():
    for k, v in dict(GROUPED_NEGATIVES='0', ENDPOINT_REUSE='0', PER_BATCH_EDGE_THRESHOLD='400000000').items():
        os.environ[k] = v
    sys.path.insert(0, '/data/latent-basemap/parametric-umap06-site')
    import torch
    from experiments.scale_explained_20261026.dose_fit import controlled_config, model_state_sha
    from experiments.universality_capacity_20261028 import observed_training
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    from basemap.coarse.models import global_checkpoint, forward_global
    out = F5 / 'fit-minilm-A2000000-w2048-d3-s42'; out.mkdir(exist_ok=True)
    if (out / 'fit.json').exists():
        print('done'); return
    fr = json.loads((F5 / 'graph/fuzzy.json').read_text()); g = lease('fit'); started = time.monotonic()
    try:
        torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(26 * 1024**3 / torch.cuda.get_device_properties(0).total_memory); torch.cuda.reset_peak_memory_stats()
        x = np.load(F5 / 'train2m.f32.npy'); input_sha = hashlib.sha256(memoryview(x).cast('B')).hexdigest(); assert input_sha == fr['input_sha256']
        recipe = controlled_config(2000000, fr['edge_count'], 3, D, seed=42, target_updates=UPDATES)
        kwargs = dict(recipe['kwargs'], hidden_dim=WIDTH, gpu_resident_data=True, gpu_resident_vram_budget_gb=26,
                      require_graph_manifest=True, graph_manifest_path=fr['manifest'], graph_manifest_sha256=sha(fr['manifest']))
        policy = dict(clock='successful_updates', refresh_period=29813, rank_seed_base=271028, repulsion_scale=.5**.75, checkpoint_period=50000)
        # the R3 OpenAlex 3D control's recipe, for the record of what differs
        ctl = json.loads((ROOT / 'r3/fits/openalex-A2000000-w1024-d3-s43/fit.json').read_text())
        diff_c = {k: (ctl['constructor'].get(k), kwargs.get(k)) for k in set(ctl['constructor']) | set(kwargs) if ctl['constructor'].get(k) != kwargs.get(k)}
        identity = dict(experiment='ruler-f5', cell=out.name, seed=42, dimension=3, input_sha256=input_sha, fuzzy_graph=fr['edges'])
        observation = dict(curve_updates=[], export_updates=[UPDATES], checkpoint_dir=str(out), model_dir=str(out))
        Model = observed_training.factory(policy, identity, observation)
        torch.manual_seed(42); torch.cuda.manual_seed_all(42); model = Model(**kwargs)
        signal.signal(signal.SIGTERM, lambda *_: setattr(model, '_uc_stop_requested', True))
        resume = sorted(out.glob('ckpt-step*.pt'), key=lambda p: int(p.stem.split('step')[1])); t = time.monotonic()
        model.fit(x, precomputed_edges_path=fr['edges'], random_state=42, checkpoint_every_epochs=0, checkpoint_dir=str(out),
                  resume_from=str(resume[-1]) if resume else None, verbose=False)
        torch.cuda.synchronize(); fit_seconds = time.monotonic() - t; stats = model._train_stats
        if int(stats['positive_lr_optimizer_steps']) != UPDATES:
            print('stopped early at', int(stats['positive_lr_optimizer_steps'])); return
        final = out / f'model-u{UPDATES}.pt'; loaded = ParametricUMAP.load(str(final), device='cuda'); assert model_state_sha(loaded.model) == model_state_sha(model.model)
        del loaded, model, x; torch.cuda.empty_cache()
        net, meta = global_checkpoint(final, 'cuda'); assert meta['dimension'] == 3 and meta['width'] == WIDTH
        t = time.monotonic(); np.save(out / 'query.npy', forward_global(net, Q())); refs = R()
        dest = np.lib.format.open_memmap(out / 'reference.npy', mode='w+', dtype=np.float32, shape=(N, 3))
        for a in range(0, N, 131072):
            dest[a:a + 131072] = forward_global(net, np.asarray(refs[a:a + 131072]))
        dest.flush(); del dest
        np.save(out / 'train.npy', np.concatenate([forward_global(net, np.load(F5 / 'train2m.f32.npy', mmap_mode='r')[a:a + 131072]) for a in range(0, 2000000, 131072)]))
        (out / 'fit.json').write_text(json.dumps(dict(status='complete', cell=out.name, dataset='minilm-mix', dimension=3, width=WIDTH, updates=UPDATES, recipe=recipe, constructor=kwargs,
            rank_policy=policy, constructor_diff_vs_r3_openalex_d3=diff_c, input_sha256=input_sha, model=dict(path=str(final), sha256=sha(final)), fit_seconds=fit_seconds,
            projection_seconds=time.monotonic() - t, elapsed_seconds=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated()), indent=1, default=str))
        for p in out.glob('ckpt-step*.pt'):
            p.unlink()
        print('complete', fit_seconds, flush=True)
    finally:
        g.release()


def net_model():
    from basemap.coarse.models import global_checkpoint
    out = F5 / 'fit-minilm-A2000000-w2048-d3-s42'; return global_checkpoint(out / f'model-u{UPDATES}.pt', 'cpu')[0]


def project(X):
    import torch
    from basemap.coarse.models import forward_global
    torch.set_num_threads(8); net = net_model(); return np.concatenate([forward_global(net, X[a:a + 65536]) for a in range(0, len(X), 65536)])


def emeans():
    import torch
    from faiss.contrib.e_means import Emeans
    out = F5 / f'emeans-k{K}'; out.mkdir(exist_ok=True)
    if (out / 'centroids.npy').exists():
        return
    Xh = np.load(F5 / 'train2m.f32.npy'); g = lease('emeans')
    try:
        X = torch.from_numpy(Xh).cuda(); t = time.monotonic(); em = Emeans(D, K, nepochs=5, seed=SEED, spherical=True); C, _ = em.train(X); torch.cuda.synchronize(); wall = time.monotonic() - t
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(out / 'centroids.npy', C)
    (out / 'fit.json').write_text(json.dumps(dict(k=K, epochs=5, seed=SEED, wall_seconds=wall, backend=em.recipe['assignment_backend']), indent=1))


def pq32():
    import faiss
    p = F5 / 'pq32.faiss'
    if not p.exists():
        faiss.omp_set_num_threads(8); ix = faiss.IndexPQ(D, 32, 8, faiss.METRIC_INNER_PRODUCT); ix.train(np.load(F5 / 'train2m.f32.npy', mmap_mode='r')[:500000].copy()); faiss.write_index(ix, str(p))
    return faiss.read_index(str(p))


def layer():
    from experiments.ruler_20261109 import c_layer as CL
    out = F5 / f'emeans-k{K}'; rec = {}
    C = np.load(out / 'centroids.npy'); Xt = np.load(F5 / 'train2m.f32.npy', mmap_mode='r')
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; g = lease('layer'); t0 = time.monotonic()
    try:
        if not (out / 'live.npz').exists():
            lab = CL.topk(lambda s: np.asarray(Xt[s]), 2000000, C, k=1)[:, 0]; mass = np.bincount(lab, minlength=K); keep = np.flatnonzero(mass > 0)
            np.savez(out / 'live.npz', vectors=C[keep], mass=mass[keep], fit_index=keep); rec['empty'] = int((mass == 0).sum())
        V = np.load(out / 'live.npz')['vectors'].astype(np.float32); ix = pq32(); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32); Rm = R()
        for tag, X, kk in (('exact', V, 15), ('pq32', Dpq, 15), ('pq32short', Dpq, 50)):
            if not (out / f'top{kk}-{tag}-query.npy').exists():
                np.save(out / f'top{kk}-{tag}-query.npy', CL.topk(lambda s: Q()[s], len(Q()), X, k=kk))
            if tag != 'pq32short' and not (out / f'top15-{tag}-reference.npy').exists():
                np.save(out / f'top15-{tag}-reference.npy', CL.topk(lambda s: np.asarray(Rm[s]), N, X, log=f'f5 {tag}'))
        rec['gpu_seconds'] = time.monotonic() - t0
    finally:
        g.release()
    if not (out / 'world.npy').exists():
        np.save(out / 'world.npy', project(np.load(out / 'live.npz')['vectors'].astype(np.float32)).astype(np.float64))
    (out / 'layer.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def cell(x):
    from experiments.ruler_20261109 import e1 as E1, f1 as F1, l1_lookup as L
    out = F5 / f'cell-{x}'; out.mkdir(exist_ok=True)
    if (out / 'cell.json').exists():
        print('done', x); return
    d = F5 / f'emeans-k{K}'; V = np.load(d / 'live.npz')['vectors'].astype(np.float32); W = np.load(d / 'world.npy')
    ix = pq32(); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32); Vx = F1.f16(V); Rm = R(); Qv = Q()
    L.unit = lambda s: np.asarray(Rm[np.asarray(s)], np.float32); L.queries = lambda: Qv; t = time.monotonic(); rec = dict(cell=x)
    if x == 'pq32':
        ref = E1.place_all(np.load(d / 'top15-pq32-reference.npy', mmap_mode='r'), W, Dpq, False); q = E1.place_all(np.load(d / 'top15-pq32-query.npy'), W, Dpq, True)
        np.save(out / 'reference.npy', ref.astype(np.float32))
    else:
        if not (F5 / 'cell-exact' / 'reference.npy').exists():
            assert x == 'exact'
            np.save(out / 'reference.npy', E1.place_all(np.load(d / 'top15-exact-reference.npy', mmap_mode='r'), W, V, False).astype(np.float32))
        elif x != 'exact':
            os.symlink(F5 / 'cell-exact' / 'reference.npy', out / 'reference.npy')
        if x == 'exact':
            q = E1.place_all(np.load(d / 'top15-exact-query.npy'), W, V, True)
        else:
            assert x == 'd50'; Iq = F1.rerank(np.load(d / 'top50-pq32short-query.npy'), lambda s: Qv[s], Vx, len(Qv)); q = E1.place_all(Iq, W, Vx, True)
            ex = np.load(d / 'top15-exact-query.npy'); rec['top15_overlap_with_exact'] = float(np.mean([len(set(a) & set(b)) for a, b in zip(Iq, ex)]) / 15)
    np.save(out / 'query.npy', q.astype(np.float32)); rec['seconds'] = time.monotonic() - t
    (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def coords(m):
    if m == 'network':
        d = F5 / 'fit-minilm-A2000000-w2048-d3-s42'
    else:
        d = F5 / f'cell-{m}'
    return np.load(d / 'query.npy').astype(np.float64), np.load(d / 'reference.npy', mmap_mode='r')


def score(m):
    from basemap.ruler import score as S
    ids = np.load(F5 / 'ref4m.ids.npy'); qi = np.load(F5 / 'queries.ids.npy'); Rm = R(); qm, rm = coords(m)
    for n in TIERS:
        target = F5 / 'per-query' / m / f'{n}.npz'
        if target.exists():
            continue
        ctx = dict(np.load(F5 / 'context' / f'context-{n}.npz')); o = ctx['truth_offsets']
        truth = dict(offsets=o, ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
        t = time.monotonic(); res, I = S.score_map(qm, np.asarray(rm[:n], np.float64), ids[:n], qi, truth, ctx, Q(), Rm, None, None)
        res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
        print('scored', m, n, {k: float(np.nanmean(res[k])) for k in ('B15', 'B2000', 'R0.1%', 'R1%', 'in_top_0.1%', 'in_top_1%') if k in res}, round(time.monotonic() - t), 's', flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
