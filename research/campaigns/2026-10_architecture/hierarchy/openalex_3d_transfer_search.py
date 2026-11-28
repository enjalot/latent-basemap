"""Qualified source searches for a fixed eight-window 3D transfer pilot."""
from dataclasses import asdict
import gc
import math
import mmap
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from openalex_local_search import norm, array_sha, audit
from monet_roles import header

OUT = H/'openalex-3d-transfer-search-v1'
GRAPHS = H/'openalex-4m-window-graphs-pilot-v1'
WINDOWS = list(range(0, 128, 16))


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def search(w, source, vectors, ids, route, lease, cp, cagra):
    start = time.monotonic(); key = f'3d-w{w:03d}'; folder = OUT/key; folder.mkdir()
    gr = read(GRAPHS/key/'complete.json'); assert gr['graph_gate_passed']
    for name, digest in gr['files'].items(): checked(GRAPHS/key/name, digest)
    anchors = np.load(GRAPHS/key/'anchor_indices.u32.npy')
    features = vectors[anchors]; assert array_sha(features) == gr['source_vector_sha256']
    vectors._mmap.madvise(mmap.MADV_DONTNEED)
    rows = np.flatnonzero(route == w).astype(np.uint32); assert len(rows) >= 128
    queries = norm(source[ids[rows]]); source._mmap.madvise(mmap.MADV_DONTNEED)
    data = cp.asarray(features); wide = data.astype(cp.float64); wide /= cp.linalg.norm(wide, axis=1, keepdims=True)
    index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128, graph_degree=64,
        build_algo='nn_descent', nn_descent_niter=20), data)
    nearest = np.empty((len(rows), 30), np.int32); cosine = np.empty((len(rows), 30), np.float64); attempts = []
    for topk, width, count in [(512, 8, 128), (1024, 16, 256)]:
        params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=256)
        for begin in range(0, len(rows), 256):
            check(); end = min(begin+256, len(rows)); q = cp.asarray(queries[begin:end])
            qw = q.astype(cp.float64); qw /= cp.linalg.norm(qw, axis=1, keepdims=True)
            _, raw = cagra.search(params, index, q, count); candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
            assert bool(cp.all((candidate >= 0) & (candidate < len(features))))
            score = cp.einsum('qkd,qd->qk', wide[candidate], qw)
            repeated = cp.zeros(candidate.shape, bool); repeated[:, 1:] = candidate[:, 1:] == candidate[:, :-1]; score[repeated] = -cp.inf
            order = cp.argsort(-score, axis=1, kind='stable')[:, :30]
            nearest[begin:end] = cp.asnumpy(cp.take_along_axis(candidate, order, axis=1))
            cosine[begin:end] = cp.asnumpy(cp.take_along_axis(score, order, axis=1)); lease.check()
        selected, recall, quality = audit(features, queries, nearest, cosine, w)
        attempts.append({'itopk': topk, 'search_width': width, 'candidates': count, **quality})
        if quality['gate_passed']: break
    assert quality['gate_passed'], '3D local source search failed before any candidate quality'
    assert np.all(np.diff(np.sort(nearest, axis=1), axis=1) > 0) and np.all(np.diff(cosine, axis=1) <= 0)
    for name, values in [('map-rows.u32.npy', rows), ('nearest-local.i32.npy', nearest), ('cosine.f64.npy', cosine),
                         ('audit-query-local.u32.npy', selected.astype(np.uint32)), ('audit-recall.f64.npy', recall)]: np.save(folder/name, values)
    record = {'status': 'complete', 'utc': now(), 'dimension': 3, 'window': w, 'queries': len(rows),
              'seconds': time.monotonic()-start, 'local_source_search_gate_passed': True, 'attempts': attempts,
              'source_vector_sha256': array_sha(features), 'query_vector_sha256': array_sha(queries),
              'graph_receipt_sha256': sha(GRAPHS/key/'complete.json'), 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'candidate_quality_computed': False, 'new_confirmation_used': False, 'final_test_queries_used': False}
    write(folder/'complete.json', record)
    del index, data, wide, q, qw, raw, candidate, score, repeated, order
    gc.collect(); cp.cuda.Stream.null.synchronize(); lease.check(); return record


def run():
    start = time.monotonic(); plan = read(H/'openalex-3d-transfer-search-intent-v1.json'); write(OUT/'contract.json', plan)
    # This dependency releases the8CPU score reservation; no scientific dependency.
    dependency = H/'monet-scale-scores1m-v1'
    while not (dependency/'terminal.json').exists(): check(); time.sleep(5)
    assert read(dependency/'terminal.json')['status'] in ['complete', 'failed_or_interrupted']
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    nativepath = C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy'
    base = np.load(nativepath); assert base.shape == (2005000, 3)
    centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy'); assert centers.shape == (128, 3)
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(queries, np.arange(250000, 255000)); ids = np.r_[refs, queries].astype(np.uint32)
    anchors = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy'); assert not np.intersect1d(ids, anchors).size
    route = np.empty(len(ids), np.int16)
    for begin in range(0, len(ids), 4096):
        check(); end = min(begin+4096, len(ids))
        route[begin:end] = np.linalg.norm(base[begin:end].astype(np.float64)[:, None]-centers, axis=2).argmin(1)
    witness = np.sort(np.random.default_rng(2026101964).choice(len(ids), 4096, replace=False))
    for row in witness:
        ds = [math.sqrt(math.fsum((float(x)-float(y))**2 for x, y in zip(base[row], center))) for center in centers]
        assert route[row] == min(range(128), key=lambda j: (ds[j], j))
    active = np.isin(route, WINDOWS); subset = np.flatnonzero(active[-5000:]).astype(np.uint32)
    assert len(subset) >= 100
    for name, values in [('evaluation-store-rows.u32.npy', ids), ('geometry-route.i16.npy', route),
                         ('pilot-query-local.u32.npy', subset), ('route-witness-map-rows.u32.npy', witness.astype(np.uint32))]: np.save(OUT/name, values)
    sourcepath = ROOT/'candidate-pool/embeddings.f16.npy'; vectorpath = C/'support4m-graph-v1/graph/anchor-vectors.f32.npy'
    before = [header(p) for p in [sourcepath, vectorpath]]
    source = np.load(sourcepath, mmap_mode='r'); vectors = np.load(vectorpath, mmap_mode='r'); records = []
    with Lease('hierarchy-openalex-3d-transfer-search') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource()); limit = rmm.mr.LimitingResourceAdaptor(stats, 28000000000)
        rmm.mr.set_current_device_resource(limit); cp.cuda.set_allocator(rmm_cupy_allocator)
        for w in WINDOWS:
            records.append(search(w, source, vectors, ids, route, lease, cp, cagra))
            write(OUT/'progress.json', {'status': 'qualifying_3d_transfer_neighbors', 'utc': now(), 'completed_windows': len(records), 'total_windows': 8})
        allocation = asdict(stats.allocation_counts)
    assert before == [header(p) for p in [sourcepath, vectorpath]]
    assert sum(r['queries'] for r in records) == int(active.sum())
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'windows': WINDOWS, 'pilot_query_count': len(subset), 'active_map_rows': int(active.sum()),
          'development_queries_by_window': {str(w): int((route[-5000:] == w).sum()) for w in WINDOWS},
          'regions': records, 'all_searches_qualified': True, 'route_scalar_witnesses': 4096,
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')}, 'RMM_allocations': allocation,
          'sampled_whole_device_peak_bytes': lease.peak, 'source_headers_unchanged': True,
          'new_confirmation_used': False, 'final_test_queries_used': False,
          'scope': 'Eight preexisting coherent3D94K windows, sameold2Mreference/5Kdevelopment roles, frozennativecenter route. Qualified local source neighbors only. No fitting or map quality; partial-domain pilot, not a full3D model.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
