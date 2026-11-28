"""Qualify local source neighbors for both frozen OpenAlex routing policies."""
from dataclasses import asdict
import gc
import hashlib
import mmap
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from monet_roles import header

OUT = H/'openalex-local-search-v1'
ROUTES = H/'openalex-local-routes-v1'
GRAPHS = H/'openalex-4m-window-graphs-full2d-v1'
TOL = 1e-12


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def norm(values):
    x = np.array(values, dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all()
    return x


def array_sha(a):
    # Flatten first so a legitimate empty query batch has a byte-view as well.
    return hashlib.sha256(memoryview(np.ascontiguousarray(a).reshape(-1)).cast('B')).hexdigest()


def audit(features, queries, nearest, cosine, w):
    selected = np.sort(np.random.default_rng(2026101948+w).choice(len(queries), min(128, len(queries)), replace=False))
    x = features.astype(np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = queries[selected].astype(np.float64); q /= np.linalg.norm(q, axis=1, keepdims=True)
    scores = q @ x.T; values = np.empty((len(selected), 2)); errors = []; ties = []
    for i, row in enumerate(scores):
        for j, k in enumerate([15, 30]):
            boundary = np.partition(row, len(row)-k)[len(row)-k]
            strict = row > boundary+TOL; band = abs(row-boundary) <= TOL
            assert strict.sum() < k <= strict.sum()+band.sum()
            ids = nearest[selected[i], :k]
            values[i, j] = (strict[ids].sum()+band[ids].sum()*(k-strict.sum())/band.sum())/k
            ties.append(int(band.sum()))
        errors.append(float(abs(row[nearest[selected[i]]]-cosine[selected[i]]).max()))
    assert max(errors) <= TOL
    quality = {str(k): {'mean': float(values[:, j].mean()), 'p10': float(np.quantile(values[:, j], .1)),
                        'minimum': float(values[:, j].min())} for j, k in enumerate([15, 30])}
    return selected, values, {'quality': quality, 'maximum_CPU_cosine_error': max(errors),
                            'maximum_boundary_ties': max(ties), 'complete_boundary_band': True,
                            'gate_passed': all(v['mean'] >= .995 and v['p10'] >= .99 for v in quality.values())}


def region(w, vectors, source, store_rows, geometry, vote, lease, cp, cagra):
    started = time.monotonic(); folder = OUT/f'2d-w{w:03d}'; folder.mkdir()
    grpath = GRAPHS/folder.name; gr = read(grpath/'complete.json'); assert gr['graph_gate_passed']
    for name, digest in gr['files'].items(): checked(grpath/name, digest)
    anchors = np.load(grpath/'anchor_indices.u32.npy')
    features = np.asarray(vectors[anchors], np.float32)
    assert array_sha(features) == gr['source_vector_sha256']
    rows = np.flatnonzero((geometry == w) | (vote == w)).astype(np.uint32)
    assert len(rows) >= 128
    queries = norm(source[store_rows[rows]])
    source._mmap.madvise(mmap.MADV_DONTNEED); vectors._mmap.madvise(mmap.MADV_DONTNEED)
    data = cp.asarray(features); wide = data.astype(cp.float64); wide /= cp.linalg.norm(wide, axis=1, keepdims=True)
    index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
        graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
    nearest = np.empty((len(rows), 30), np.int32); cosine = np.empty((len(rows), 30), np.float64); attempts = []
    for topk, width, candidates in [(512, 8, 128), (1024, 16, 256)]:
        tick = time.monotonic(); params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=256)
        for begin in range(0, len(rows), 256):
            end = min(begin+256, len(rows)); q = cp.asarray(queries[begin:end]); qw = q.astype(cp.float64)
            qw /= cp.linalg.norm(qw, axis=1, keepdims=True)
            _, raw = cagra.search(params, index, q, candidates)
            candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
            assert bool(cp.all((candidate >= 0) & (candidate < len(features))))
            score = cp.einsum('qkd,qd->qk', wide[candidate], qw)
            repeated = cp.zeros(candidate.shape, bool); repeated[:, 1:] = candidate[:, 1:] == candidate[:, :-1]
            score[repeated] = -cp.inf
            order = cp.argsort(-score, axis=1, kind='stable')[:, :30]
            ids = cp.take_along_axis(candidate, order, axis=1); val = cp.take_along_axis(score, order, axis=1)
            assert bool(cp.isfinite(val).all())
            nearest[begin:end] = cp.asnumpy(ids); cosine[begin:end] = cp.asnumpy(val)
            if begin % 8192 == 0: check(); lease.check()
        cp.cuda.Stream.null.synchronize()
        aq, av, quality = audit(features, queries, nearest, cosine, w)
        attempts.append({'itopk': topk, 'search_width': width, 'candidates': candidates,
                         'seconds_search_and_CPU_audit': time.monotonic()-tick, **quality})
        if quality['gate_passed']: break
    assert np.all(np.diff(np.sort(nearest, axis=1), axis=1) > 0)
    assert np.all(np.diff(cosine, axis=1) <= 0)
    for name, array in [('map-rows.u32.npy', rows), ('nearest-local.i32.npy', nearest), ('cosine.f64.npy', cosine),
                        ('audit-query-local.u32.npy', aq.astype(np.uint32)), ('audit-recall.f64.npy', av)]: np.save(folder/name, array)
    result = {'status': 'complete', 'utc': now(), 'window': w, 'dimension': 2, 'query_rows': len(rows),
              'geometry_routed_rows': int((geometry == w).sum()), 'source_vote_routed_rows': int((vote == w).sum()),
              'local_source_search_gate_passed': quality['gate_passed'], 'attempts': attempts,
              'source_vectors_sha256': array_sha(features), 'query_vectors_sha256': array_sha(queries),
              'graph_receipt_sha256': sha(grpath/'complete.json'), 'seconds': time.monotonic()-started,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'final_test_queries_used': False,
              'candidate_quality_computed': False}
    write(folder/'complete.json', result)
    del index, data, wide, q, qw, raw, candidate, score, repeated, order, ids, val
    gc.collect(); cp.cuda.Stream.null.synchronize(); lease.check()
    return result


def run():
    started = time.monotonic(); plan = read(H/'openalex-local-search-intent-v1.json'); write(OUT/'contract.json', plan)
    for dependency in [ROUTES, H/'monet-scale-graphs200k-v1']:
        while not (dependency/'terminal.json').exists():
            check(); write(OUT/'progress.json', {'status': 'waiting_for_dependency', 'utc': now(), 'dependency': dependency.name}); time.sleep(5)
        assert read(dependency/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    rr = read(ROUTES/'summary.json')
    for name, digest in rr['files'].items(): checked(ROUTES/name, digest)
    pool = ROOT/'candidate-pool/embeddings.f16.npy'; before = header(pool); assert before == rr['pool_header']
    source = np.load(pool, mmap_mode='r'); vectors = np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    store_rows = np.load(ROUTES/'evaluation-store-rows.u32.npy'); geometry = np.load(ROUTES/'geometry-route.i16.npy'); vote = np.load(ROUTES/'source-vote-route.i16.npy')
    # The support cache and fresh query gathers use the same originalFP16-to-normalizedFP32 route.
    anchor_roles = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    witness = np.linspace(0, len(anchor_roles)-1, 128, dtype=int)
    np.testing.assert_array_equal(norm(source[anchor_roles[witness]]), vectors[witness])
    records = []
    with Lease('hierarchy-openalex-local-query-search') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit = rmm.mr.LimitingResourceAdaptor(stats, 8000000000)
        rmm.mr.set_current_device_resource(limit); cp.cuda.set_allocator(rmm_cupy_allocator)
        for w in range(128):
            records.append(region(w, vectors, source, store_rows, geometry, vote, lease, cp, cagra))
            write(OUT/'progress.json', {'status': 'qualifying_local_query_neighbors', 'utc': now(),
                  'completed_windows': len(records), 'total_windows': 128,
                  'last_gate_passed': records[-1]['local_source_search_gate_passed'], 'seconds': time.monotonic()-started})
        counts = asdict(stats.allocation_counts); assert counts['peak_bytes'] <= 8000000000
    assert header(pool) == before
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': records, 'all_searches_qualified': all(r['local_source_search_gate_passed'] for r in records),
          'route_receipt_sha256': sha(ROUTES/'summary.json'), 'pool_header_unchanged': True,
          'support_gather128row_bitexact': True, 'RMM_allocations': counts,
          'sampled_whole_device_peak_bytes': lease.peak, 'no_embedding_cache_written': True,
          'final_test_queries_used': False, 'candidate_quality_computed': False,
          'scope': 'FP64cosine localquerysource neighbors forunionoftwofrozenroutes, beforestandardUMAPinsertion. Graphaccuracy only;not mapquality.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
