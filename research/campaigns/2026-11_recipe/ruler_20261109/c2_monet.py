"""C2: C1's centroid layer on MONET (frozen-PCA DINO, 768-d), scored on R1's MONET instrument.

Build (training rows only, `train_A_2000000`, read through the byte-verified frozen PCA):
  graph      exact cosine 15-NN among the 2M training rows (GPU, float32, TF32 off)
  partition  October recipe (openalex_windows_20261024.scale_atlas): METIS 256 on the symmetrized
             15-NN graph, floorplan of the parent 2D map. No MONET parent from October exists; the
             parent is UC_W2048_D2 (MONET) applied to the training rows, recorded as a deviation.
  pq32       faiss IndexPQ M=32, inner product, fitted on the first 500K training rows
  centroids  C1's per-tile spherical k-means (65K, 262K), cold October layout, packed in the floorplan
Insert the 4,096 R1 development queries and the first 4M clean references with C0's `nearest` rule
and micro_source10. The exact arm uses the same centroids and layout with full centroid vectors for
routing and lookup.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

from experiments.ruler_20261109 import c_layer as CL, l2, r1

C = CL.C
M2 = C / 'c2-monet'
SCR = CL.SCR
REF = Path('/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy')
TRAIN = 'train_A_2000000'


def train_unit():
    p = SCR / 'monet-train2m.f16.npy'
    if not p.exists():
        from experiments.universality_capacity_20261028 import sources
        src = sources.Source('monet'); role = src.role(TRAIN)
        rows = np.asarray(role.rows).astype(np.int64)
        ref_rows = np.load(r1.UC / 'monet/roles/reference_clean.rows.u32.npy', mmap_mode='r')[:4000000].astype(np.int64)
        q_rows = r1.queries('monet')[2]
        checks = dict(train_rows=int(len(rows)), overlap_reference_clean_4m=int(np.isin(rows, ref_rows).sum()), overlap_dev_queries=int(np.isin(rows, q_rows).sum()))
        assert checks['overlap_reference_clean_4m'] == checks['overlap_dev_queries'] == 0, checks
        t = time.monotonic(); x = role.materialize(np.float16)  # every row passes the frozen-PCA digest
        checks.update(frozen_pca_verified_rows=int(src.verified_rows), read_seconds=time.monotonic() - t)
        np.save(p, x); src.close(); M2.mkdir(parents=True, exist_ok=True)
        (M2 / 'train-checks.json').write_text(json.dumps(checks, indent=1))
    x = np.load(p, mmap_mode='r')
    def unit(idx):
        v = np.asarray(x[np.asarray(idx)], np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True); return v
    return unit


def parent():
    p = M2 / 'parent-train2m.npy'
    if not p.exists():
        import torch
        from basemap.coarse.models import global_checkpoint, forward_global
        from basemap.coarse.io import sha
        torch.set_num_threads(CL.THREADS)
        item = next(m for m in json.loads(Path(CL.ROSTER).read_text())['maps'] if m['dataset'] == 'monet' and m['arm'] == 'UC_W2048_D2')
        assert sha(item['model']['path']) == item['model']['sha256']
        net, _ = global_checkpoint(item['model']['path'], 'cpu'); unit = train_unit()
        y = np.concatenate([forward_global(net, unit(np.arange(a, min(a + 65536, 2000000))), input_policy=item['input_policy']) for a in range(0, 2000000, 65536)])
        np.save(p, y.astype(np.float64))
    return np.load(p)


def pq():
    import faiss
    p = M2 / 'pq.faiss'
    if not p.exists():
        faiss.omp_set_num_threads(CL.THREADS)
        idx = faiss.IndexPQ(768, 32, 8, faiss.METRIC_INNER_PRODUCT); idx.train(train_unit()(np.arange(500000))); faiss.write_index(idx, str(p))
    return faiss.read_index(str(p))


def prepare():
    M2.mkdir(parents=True, exist_ok=True); train_unit(); parent(); pq(); print('prepared', flush=True)


def graph():
    """Exact 15-NN among training rows (GPU), then METIS 256 and the floorplan, October recipe."""
    pk = M2 / 'knn15.npy'
    if not pk.exists():
        os.environ['RULER_TOPK_DEVICE'] = 'cuda'
        from basemap.run_controller import GpuLease
        lease = GpuLease(timeout=None, controller_id='ruler-c2-knn'); lease.acquire()
        try:
            unit = train_unit(); X = unit(np.arange(2000000))
            I = CL.topk(lambda s: X[s], len(X), X, k=16, chunk=8192, log='knn')
        finally:
            lease.release()
        self_first = (I[:, 0] == np.arange(len(I))).mean()
        knn = np.where(I[:, :1] == np.arange(len(I))[:, None], I[:, 1:], I[:, :15])  # drop self (duplicates keep the other copy)
        np.save(pk, knn.astype(np.int32)); (M2 / 'knn.json').write_text(json.dumps(dict(self_first=float(self_first))))
    knn = np.load(pk)
    from experiments.openalex_windows_20261024.atlas_partition import graph as G, metis, floorplan
    from experiments.openalex_windows_20261024.common import bind
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    from experiments.openalex_windows_20261024.train import pack
    t = time.monotonic(); a = G(knn); owner, cut = metis(a, 256); del a
    y = parent(); lo, hi, geometry = floorplan(y, owner)
    for fn, arr in [('owner.i32.npy', owner), ('lower.f64.npy', lo), ('upper.f64.npy', hi)]:
        np.save(M2 / fn, arr)
    p = dict(status='complete', name='monet-train2m-N2-metis256-s42', dataset='monet', training_rows=2000000, dimension=2, method='metis',
             requested_leaves=256, realized_leaves=int(len(np.unique(owner))), owner=bind(M2 / 'owner.i32.npy'), lower=bind(M2 / 'lower.f64.npy'),
             upper=bind(M2 / 'upper.f64.npy'), geometry=geometry, cut_weight=cut, training_graph_coverage=float((owner[knn] == owner[:, None]).mean()),
             parent='UC_W2048_D2 (MONET) on train_A_2000000; deviation: October had no MONET parent', selection_roles=[TRAIN],
             occupancy_quantiles=np.quantile(np.bincount(owner), [0, .05, .5, .95, 1]).tolist(), seconds=time.monotonic() - t)
    (M2 / 'partition.json').write_text(json.dumps(p, indent=1, default=str))
    coarse, _ = pack(y, p, owner); assert np.array_equal(Rectangles(p).route(coarse)[0][:, 1], owner)
    np.save(M2 / 'coarse-train2m.npy', coarse)
    print('partition', {k: p[k] for k in ('cut_weight', 'training_graph_coverage', 'occupancy_quantiles')}, flush=True)


def partition():
    p = json.loads((M2 / 'partition.json').read_text())
    return p, np.load(M2 / 'owner.i32.npy'), np.load(M2 / 'coarse-train2m.npy', mmap_mode='r')


def build(keep):
    d = CL.cell_dir(f'c2-monet-k{keep}')
    if (d / 'kept.npz').exists():
        z = np.load(d / 'kept.npz'); return z['world'], z['owner'], z['vectors']
    unit = train_unit(); p, owner, initial = partition()
    n, k = l2.allocation(owner, keep); rng = np.random.default_rng(20261111 + keep)
    order = np.argsort(owner, kind='stable'); begin = np.r_[0, np.cumsum(n)[:-1]]
    out = dict(vectors=[], mass=[], owner=[], initial=[]); t0 = time.monotonic()
    for t in range(len(n)):
        rows = order[begin[t]:begin[t] + n[t]]; X = unit(rows)
        Cc, a, mass, live = CL.kmeans_tile(X, int(k[t]), rng)
        out['vectors'].append(Cc[live].astype(np.float32)); out['mass'].append(mass[live])
        out['initial'].append(np.stack([np.asarray(initial[rows[a == j]], np.float64).mean(0) for j in np.flatnonzero(live)]))
        out['owner'].append(np.full(int(live.sum()), t, np.int32))
    sel = {k_: np.concatenate(v) for k_, v in out.items()}; ks = time.monotonic() - t0
    world, lay = CL.layout(d, sel, p, 42, 0.)
    rec = dict(keep=keep, centroids=int(len(sel['owner'])), kmeans_seconds=ks, **lay)
    np.savez(d / 'kept.npz', world=world, owner=sel['owner'], vectors=sel['vectors'], mass=sel['mass'], rec=json.dumps(rec, default=float))
    return world, sel['owner'], sel['vectors']


def place(keep, arm='pq32'):
    """Route and insert R1's MONET dev queries and the first 4M clean references (GPU search)."""
    keep = int(keep); name = f'c2-monet-k{keep}-{arm}'; out = CL.cell_dir(name)
    if (out / 'reference.npy').exists():
        return
    world, kowner, vec = build(keep); p, _, _ = partition()
    D = vec if arm == 'exact' else pq().sa_decode(pq().sa_encode(vec)).astype(np.float32)
    R = np.load(REF, mmap_mode='r'); Q = r1.queries('monet')[0].astype(np.float32)
    ref_vec = lambda s: np.asarray(R[np.asarray(s)], np.float32); q_vec = lambda s: Q[s]
    os.environ['RULER_TOPK_DEVICE'] = 'cuda'
    from basemap.run_controller import GpuLease
    lease = GpuLease(timeout=None, controller_id=f'ruler-{name}'); lease.acquire()
    try:
        t = time.monotonic(); Ir = CL.topk(ref_vec, 4000000, D, log=f'topk {name}'); Iq = CL.topk(q_vec, len(Q), D); search = time.monotonic() - t
    finally:
        lease.release()
    ro = CL.route_fast(Ir, kowner, 'nearest'); qo = CL.route_fast(Iq, kowner, 'nearest')
    t = time.monotonic(); dec = lambda ix: D[ix]
    ref, _ = l2.insert(ref_vec, ro, world, kowner, dec, p); q, _ = l2.insert(q_vec, qo, world, kowner, dec, p)
    np.save(out / 'reference.npy', ref.astype(np.float32)); np.save(out / 'query.npy', q.astype(np.float32))
    rec = dict(cell=name, centroids=int(len(D)), search_gpu_seconds=search, insert_seconds=time.monotonic() - t,
               # per centroid: code (32 B pq32, or 768 float32) + float64 x,y + int16 owner; pq32 adds its codebook; 256 tile bounds
               request_bytes=dict(total=len(D) * ((32 if arm == 'pq32' else 768 * 4) + 16 + 2) + (32 * 256 * 24 * 4 if arm == 'pq32' else 0) + 256 * 32))
    (out / 'cell.json').write_text(json.dumps(rec, indent=1)); print('placed', rec, flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
