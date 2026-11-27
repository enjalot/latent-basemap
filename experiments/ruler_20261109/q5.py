"""Queue Q5: F5's layer on MiniLM at 8M references, with 262K and 1M centroids.

References: the benchmark minilm-mix `proj_8m` role (its first 4M are F5's `proj_4m`, nested by construction and
checked here). 16M references are not available: proj_8m is the largest projection role, and drawing more would
need a new role allocation. Centroids are fitted on F5's 2M training rows (1M centroids: 2 training rows each).

  data          gather proj_8m rows 4M..8M (unit float32), check the nesting, context at 8M (CPU)
  emeans1m      env/emeans: 2^20 centroids, 5 epochs, on the 2M training rows (GPU)
  search        live 1M centroids; exact top-15 for 8M references at 262K and 1M; queries exact, pq32-shortlist-50 (GPU)
  cell <k> <x>  k in {262144, 1048576}, x in {exact, d50}: references exact, queries by x; positions through the F5 network
  score <map>   R1 neighbor measures at 4M and 8M
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f5 as F5

D = F5.F5; OUT = D / 'q5'; N8 = 8000000; TIERS = (4000000, 8000000)


def R8():
    head = np.load(D / 'ref4m.f32.npy', mmap_mode='r'); tail = np.load(OUT / 'ref8m-tail.f32.npy', mmap_mode='r')

    class Cat:
        shape = (N8, 384)
        def __len__(self): return N8
        def __getitem__(self, idx):
            if isinstance(idx, slice):
                a, b, _ = idx.indices(N8); idx = np.arange(a, b)
            idx = np.asarray(idx); out = np.empty((len(idx), 384), np.float32); h = idx < 4000000
            out[h] = head[idx[h]]; out[~h] = tail[idx[~h] - 4000000]; return out
    return Cat()


def data():
    OUT.mkdir(parents=True, exist_ok=True)
    p8 = np.load(F5.B / 'roles-v5/proj_8m.source_rows.i64.npy'); p4 = np.load(F5.B / 'roles-v5/proj_4m.source_rows.i64.npy')
    assert np.array_equal(p8[:4000000], p4), 'proj_4m is not the proj_8m prefix'
    prot = np.load(F5.B / 'identity/protected-source-rows.i64.npy'); prior = np.load(F5.B / 'identity/prior-protected-rows.i64.npy')
    invalid = np.fromfile(F5.B / 'identity/invalid-rows.u64.bin', dtype=np.uint64).astype(np.int64)
    tr = np.load(F5.B / 'roles-v5/train_2m.source_rows.i64.npy'); dq = np.load(F5.B / 'roles-v5/dev_queries.source_rows.i64.npy')
    checks = dict(protected=int(np.isin(p8, prot).sum()), prior=int(np.isin(p8, prior).sum()), invalid=int(np.isin(p8, invalid).sum()),
                  train=int(np.isin(p8, tr).sum()), dev=int(np.isin(p8, dq).sum()))
    assert sum(checks.values()) == 0, checks
    if not (OUT / 'ref8m-tail.f32.npy').exists():
        np.save(OUT / 'ref8m-tail.f32.npy', F5.gather(p8[4000000:]))
    ids = np.load(F5.B / 'roles-v5/proj_8m.stable_ids.npy').astype(np.int64); assert np.array_equal(ids[:4000000], np.load(D / 'ref4m.ids.npy'))
    np.save(OUT / 'ref8m.ids.npy', ids)
    from basemap.ruler import score as S
    R = np.concatenate([np.load(D / 'ref4m.f32.npy'), np.load(OUT / 'ref8m-tail.f32.npy')])
    S.build_context(F5.Q(), R, ids, (N8,), OUT / 'context')
    (OUT / 'data.json').write_text(json.dumps(dict(checks=checks, nested_prefix=True, references=N8, not_available='16M: no larger projection role in minilm-mix roles-v5'), indent=1))


def emeans1m():
    import torch
    from faiss.contrib.e_means import Emeans
    out = OUT / 'emeans-k1048576'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'centroids.npy').exists():
        return
    Xh = np.load(D / 'train2m.f32.npy'); g = F5.lease('q5-emeans')
    try:
        X = torch.from_numpy(Xh).cuda(); t = time.monotonic(); em = Emeans(384, 1 << 20, nepochs=5, seed=F5.SEED, spherical=True); C, _ = em.train(X); torch.cuda.synchronize(); wall = time.monotonic() - t
    finally:
        g.release()
    C = C.float().cpu().numpy(); C /= np.linalg.norm(C, axis=1, keepdims=True); np.save(out / 'centroids.npy', C)
    (out / 'fit.json').write_text(json.dumps(dict(k=1 << 20, epochs=5, rows=2000000, wall_seconds=wall), indent=1))


def kdir(k):
    return D / 'emeans-k262144' if int(k) == 262144 else OUT / 'emeans-k1048576'


def search():
    from experiments.ruler_20261109 import c_layer as CL
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'; R = R8(); Q = F5.Q(); Xt = np.load(D / 'train2m.f32.npy', mmap_mode='r'); g = F5.lease('q5-search'); rec = {}
    try:
        for k in (262144, 1048576):
            d = kdir(k); t = time.monotonic()
            if not (d / 'live.npz').exists():
                C = np.load(d / 'centroids.npy'); lab = CL.topk(lambda s: np.asarray(Xt[s]), 2000000, C, k=1)[:, 0]; mass = np.bincount(lab, minlength=len(C)); keep = np.flatnonzero(mass > 0)
                np.savez(d / 'live.npz', vectors=C[keep], mass=mass[keep], fit_index=keep)
            V = np.load(d / 'live.npz')['vectors'].astype(np.float32); ix = F5.pq32(); Dpq = ix.sa_decode(ix.sa_encode(V)).astype(np.float32)
            if not (d / 'top15-exact-reference-8m.npy').exists():
                np.save(d / 'top15-exact-reference-8m.npy', CL.topk(lambda s: R[s], N8, V, log=f'q5 k{k}'))
            for tag, X, kk in (('exact', V, 15), ('pq32short', Dpq, 50)):
                if not (d / f'top{kk}-{tag}-query.npy').exists():
                    np.save(d / f'top{kk}-{tag}-query.npy', CL.topk(lambda s: Q[s], len(Q), X, k=kk))
            rec[str(k)] = dict(live=int(len(V)), seconds=time.monotonic() - t)
    finally:
        g.release()
    for k in (262144, 1048576):
        d = kdir(k)
        if not (d / 'world.npy').exists():
            np.save(d / 'world.npy', F5.project(np.load(d / 'live.npz')['vectors'].astype(np.float32)).astype(np.float64))
    (OUT / 'search.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def cell(k, x):
    from experiments.ruler_20261109 import e1 as E1, f1 as F1, l1_lookup as L
    k = int(k); out = OUT / f'cell-k{k}-{x}'; out.mkdir(parents=True, exist_ok=True)
    if (out / 'cell.json').exists():
        print('done'); return
    d = kdir(k); V = np.load(d / 'live.npz')['vectors'].astype(np.float32); W = np.load(d / 'world.npy'); Vx = F1.f16(V); R = R8(); Qv = F5.Q()
    L.unit = lambda s: R[np.asarray(s)]; L.queries = lambda: Qv; t = time.monotonic(); rec = dict(k=k, lookup=x, live=int(len(V)))
    ref_path = OUT / f'cell-k{k}-exact' / 'reference.npy'
    if x == 'exact':
        np.save(out / 'reference.npy', E1.place_all(np.load(d / 'top15-exact-reference-8m.npy', mmap_mode='r'), W, V, False).astype(np.float32))
        q = E1.place_all(np.load(d / 'top15-exact-query.npy'), W, V, True)
    else:
        os.symlink(ref_path, out / 'reference.npy')
        Iq = F1.rerank(np.load(d / 'top50-pq32short-query.npy'), lambda s: Qv[s], Vx, len(Qv)); q = E1.place_all(Iq, W, Vx, True)
    np.save(out / 'query.npy', q.astype(np.float32)); rec['seconds'] = time.monotonic() - t; (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print(rec, flush=True)


def score(m):
    """m: network, or a cell name 'k262144-exact' etc. Network 8M positions are projected here on first use."""
    from basemap.ruler import score as S
    ids = np.load(OUT / 'ref8m.ids.npy'); qi = np.load(D / 'queries.ids.npy'); R = R8()
    if m == 'network':
        net_dir = D / 'fit-minilm-A2000000-w2048-d3-s42'; p = OUT / 'network-reference-8m.npy'
        if not p.exists():
            np.save(p, np.concatenate([np.load(net_dir / 'reference.npy'), F5.project(np.load(OUT / 'ref8m-tail.f32.npy'))]).astype(np.float32))
        qm, rm = np.load(net_dir / 'query.npy').astype(np.float64), np.load(p, mmap_mode='r')
    else:
        c = OUT / f'cell-{m}'; qm, rm = np.load(c / 'query.npy').astype(np.float64), np.load(c / 'reference.npy', mmap_mode='r')
    for n in TIERS:
        target = OUT / 'per-query' / m / f'{n}.npz'
        if target.exists():
            continue
        cpath = D / 'context' / 'context-4000000.npz' if n == 4000000 else OUT / 'context' / f'context-{n}.npz'
        ctx = dict(np.load(cpath))
        truth = dict(offsets=ctx['truth_offsets'], ids=ctx['truth_ids'], weights=ctx['truth_weights'], eligible_counts=np.full(len(qi), n, np.int64), cutoff=ctx['cutoff'],
                     meta=dict(metric='cosine', tie_policy='cpu-fp32 exact equality, fractional boundary mass', k=15))
        t = time.monotonic(); res, I = S.score_map(qm, np.asarray(rm[:n], np.float64), ids[:n], qi, truth, ctx, F5.Q(), R, None, None)
        res['top15'] = I[:, :15].astype(np.int32); target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
        print('scored', m, n, {kk: float(np.nanmean(res[kk])) for kk in ('in_top_0.1%', 'in_top_1%', 'B15', 'B2000', 'R0.1%', 'R1%')}, round(time.monotonic() - t), 's', flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
