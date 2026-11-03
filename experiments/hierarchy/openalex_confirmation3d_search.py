"""Qualify fixed global and local source searches before confirmation placement."""
from dataclasses import asdict
import gc
import mmap
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, ROOT, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from openalex_local_search import norm, array_sha
from monet_roles import header

OUT = H/'openalex-confirmation3d-search-v3'
ROLES = H/'openalex-confirmation3d-roles-v3'
NATIVE = H/'openalex-confirmation3d-native-v3'
GRAPHS = H/'openalex-full3d-graphs-v1'
TOL = 1e-12


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def boundary_truth(row, k):
    boundary = float(np.partition(row, len(row)-k)[len(row)-k])
    strict = row > boundary+TOL; tied = abs(row-boundary) <= TOL
    assert strict.sum() < k <= strict.sum()+tied.sum()
    ids = np.flatnonzero(strict | tied).astype(np.uint32)
    weights = np.where(strict[ids], 1., (k-int(strict.sum()))/int(tied.sum()))
    return ids, weights, boundary


def calibration_truth(data, vectors, query, lease, cp):
    folder = OUT/'global'; folder.mkdir()
    truth = {k: {'indices': [], 'weights': [], 'indptr': [0], 'boundary': []} for k in [15, 30]}; max_error = 0.
    for begin in range(0, len(query), 64):
        check(); end = min(begin+64, len(query)); q = cp.asarray(query[begin:end], dtype=cp.float64)
        score = cp.empty((end-begin, len(vectors)), cp.float64)
        for left in range(0, len(vectors), 262144):
            check(); right = min(left+262144, len(vectors))
            wide = data[left:right].astype(cp.float64); score[:, left:right] = q @ wide.T
            del wide; lease.check()
        values = cp.asnumpy(score)
        if begin == 0:
            for i in range(4):
                independent = np.einsum('nd,d->n', vectors, query[i], dtype=np.float64)
                error = float(abs(independent-values[i]).max()); assert error <= TOL; max_error = max(max_error, error)
            vectors._mmap.madvise(mmap.MADV_DONTNEED)
        for row in values:
            for k in truth:
                ids, mass, boundary = boundary_truth(row, k); item = truth[k]
                item['indices'].extend(ids.tolist()); item['weights'].extend(mass.tolist())
                item['indptr'].append(len(item['indices'])); item['boundary'].append(boundary)
        del score, values, q
        write(OUT/'progress.json', {'status': 'qualifying_global_calibration_truth', 'utc': now(), 'queries': end, 'total': len(query)})
    result = {}
    for k, item in truth.items():
        result[k] = (np.asarray(item['indptr'], np.uint32), np.asarray(item['indices'], np.uint32), np.asarray(item['weights'], np.float64))
        for name, array in [('indptr.u32', result[k][0]), ('indices.u32', result[k][1]), ('weights.f64', result[k][2]), ('boundary.f64', np.asarray(item['boundary']))]:
            np.save(folder/f'calibration-k{k}-{name}.npy', array)
    return result, max_error


def global_lookup(data, index, query, options, lease, cp, cagra):
    topk, width, count = options; params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=128)
    nearest = []; cosine = []
    for begin in range(0, len(query), 128):
        check(); q = cp.asarray(query[begin:begin+128])
        _, raw = cagra.search(params, index, q, count); candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
        assert bool(cp.all((candidate >= 0) & (candidate < len(data))))
        score = cp.einsum('qkd,qd->qk', data[candidate], q)
        repeated = cp.zeros(candidate.shape, bool); repeated[:, 1:] = candidate[:, 1:] == candidate[:, :-1]; score[repeated] = -cp.inf
        order = cp.argsort(-score, axis=1, kind='stable')[:, :30]
        ids = cp.take_along_axis(candidate, order, axis=1); values = cp.take_along_axis(score, order, axis=1)
        assert bool(cp.isfinite(values).all()); nearest.append(cp.asnumpy(ids).astype(np.uint32)); cosine.append(cp.asnumpy(values)); lease.check()
    return np.concatenate(nearest), np.concatenate(cosine)


def global_search(vectors, queries, calibration, lease, cp, cagra):
    start = time.monotonic(); data = cp.empty(vectors.shape, cp.float32)
    # A single12GB cp.asarray can retain a full-size pinned host staging copy.
    for begin in range(0, len(vectors), 32768):
        check(); end = min(begin+32768, len(vectors)); data[begin:end] = cp.asarray(vectors[begin:end])
        cp.cuda.Stream.null.synchronize(); vectors._mmap.madvise(mmap.MADV_DONTNEED)
        cp.get_default_pinned_memory_pool().free_all_blocks(); lease.check()
        write(OUT/'progress.json', {'status': 'uploading_global_vectors_in_bounded_chunks', 'utc': now(), 'rows': end, 'total': len(vectors)})
    write(OUT/'progress.json', {'status': 'building_fixed4M_source_index', 'utc': now()})
    index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128, graph_degree=64,
        build_algo='nn_descent', nn_descent_niter=20), data); lease.check()
    truth, max_error = calibration_truth(data, vectors, calibration, lease, cp); attempts = []
    for options in [(256, 4, 128), (512, 8, 128), (1024, 16, 256)]:
        found, _ = global_lookup(data, index, calibration, options, lease, cp, cagra)
        quality = {}; recall = np.empty((len(calibration), 2))
        for j, k in enumerate([15, 30]):
            ptr, ids, mass = truth[k]
            for i in range(len(calibration)):
                begin, end = ptr[i:i+2]; weights = dict(zip(ids[begin:end].tolist(), mass[begin:end].tolist()))
                recall[i, j] = sum(weights.get(int(r), 0.) for r in found[i, :k])/k
            quality[str(k)] = {'mean': float(recall[:, j].mean()), 'p10': float(np.quantile(recall[:, j], .1)), 'minimum': float(recall[:, j].min())}
        # Incumbent uses thirty source neighbors; also report fifteen-neighbor accuracy.
        passed = quality['30']['mean'] >= .995 and quality['30']['p10'] >= .99
        attempts.append({'itopk': options[0], 'search_width': options[1], 'candidates': options[2], 'quality': quality, 'gate_passed': passed})
        if passed: break
    assert passed, 'global source-search qualification failed before confirmation quality'
    nearest, cosine = global_lookup(data, index, queries, options, lease, cp, cagra)
    assert nearest.shape == cosine.shape == (5000, 30)
    assert np.all(np.diff(np.sort(nearest, axis=1), axis=1) > 0) and np.all(np.diff(cosine, axis=1) <= 0)
    folder = OUT/'global'
    for name, array in [('nearest.u32.npy', nearest), ('cosine.f32.npy', cosine), ('calibration-found.u32.npy', found), ('calibration-recall.f64.npy', recall)]: np.save(folder/name, array)
    result = {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, 'queries': 5000, 'calibration_queries': len(calibration),
              'gate_passed': True, 'attempts': attempts, 'CPU_full4M_calibration_witnesses': [0, 1, 2, 3],
              'CPU_allscore_max_error': max_error, 'calibration_metric': 'CompleteFP64dot ofFP32normalized source vectors, k15/k30 boundary1e-12',
              'query_recipe': 'Incumbent CAGRA search, FP32 dot candidate rerank and FP32 source weights; source-gate-only fallback frozen before quality',
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); del index, data; gc.collect(); cp.cuda.Stream.null.synchronize(); lease.check()
    return result


def local_audit(features, queries, nearest, cosine):
    x = features.astype(np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = queries.astype(np.float64); q /= np.linalg.norm(q, axis=1, keepdims=True)
    score = q @ x.T; recall = np.empty((len(q), 2)); max_error = 0.
    for i, row in enumerate(score):
        for j, k in enumerate([15, 30]):
            ids, weights, _ = boundary_truth(row, k); mass = dict(zip(ids.tolist(), weights.tolist()))
            recall[i, j] = sum(mass.get(int(v), 0.) for v in nearest[i, :k])/k
        max_error = max(max_error, float(abs(row[nearest[i]]-cosine[i]).max()))
    assert max_error <= TOL
    quality = {str(k): {'mean': float(recall[:, j].mean()), 'p10': float(np.quantile(recall[:, j], .1)), 'minimum': float(recall[:, j].min())} for j, k in enumerate([15, 30])}
    return recall, {'quality': quality, 'CPU_allquery_allreference_max_error': max_error,
                    'gate_passed': all(v['mean'] >= .995 and v['p10'] >= .99 for v in quality.values())}


def local_search(w, vectors, queries, route, lease, cp, cagra):
    start = time.monotonic(); key = f'3d-w{w:03d}'; folder = OUT/key; folder.mkdir(); graph = GRAPHS/key
    gr = read(graph/'complete.json'); assert gr['graph_gate_passed']
    for name, digest in gr['files'].items(): checked(graph/name, digest)
    rows = np.flatnonzero(route == w).astype(np.uint32); anchors = np.load(graph/'anchor_indices.u32.npy')
    features = np.asarray(vectors[anchors], np.float32); assert array_sha(features) == gr['source_vector_sha256']
    vectors._mmap.madvise(mmap.MADV_DONTNEED); qcpu = queries[rows]; attempts = []
    nearest = np.empty((len(rows), 30), np.int32); cosine = np.empty((len(rows), 30), np.float64); recall = np.empty((len(rows), 2))
    if len(rows):
        data = cp.asarray(features); wide = data.astype(cp.float64); wide /= cp.linalg.norm(wide, axis=1, keepdims=True)
        index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128, graph_degree=64,
            build_algo='nn_descent', nn_descent_niter=20), data)
        for topk, width, candidates in [(512, 8, 128), (1024, 16, 256)]:
            params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=256)
            for begin in range(0, len(rows), 256):
                check(); end = min(begin+256, len(rows)); q = cp.asarray(qcpu[begin:end]); qw = q.astype(cp.float64); qw /= cp.linalg.norm(qw, axis=1, keepdims=True)
                _, raw = cagra.search(params, index, q, candidates); candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
                assert bool(cp.all((candidate >= 0) & (candidate < len(features))))
                scores = cp.einsum('qkd,qd->qk', wide[candidate], qw)
                repeated = cp.zeros(candidate.shape, bool); repeated[:, 1:] = candidate[:, 1:] == candidate[:, :-1]; scores[repeated] = -cp.inf
                order = cp.argsort(-scores, axis=1, kind='stable')[:, :30]
                nearest[begin:end] = cp.asnumpy(cp.take_along_axis(candidate, order, axis=1))
                cosine[begin:end] = cp.asnumpy(cp.take_along_axis(scores, order, axis=1)); lease.check()
            recall, quality = local_audit(features, qcpu, nearest, cosine)
            attempts.append({'itopk': topk, 'search_width': width, 'candidates': candidates, **quality})
            if quality['gate_passed']: break
        assert quality['gate_passed'], 'local source-search qualification failed before confirmation quality'
        del index, data, wide, q, qw, raw, candidate, scores, repeated, order
        gc.collect(); cp.cuda.Stream.null.synchronize(); lease.check()
    assert np.all(np.isfinite(cosine)) and np.all(np.diff(np.sort(nearest, axis=1), axis=1) > 0)
    assert np.all(np.diff(cosine, axis=1) <= 0)
    for name, array in [('query-rows.u32.npy', rows), ('nearest-local.i32.npy', nearest), ('cosine.f64.npy', cosine), ('audit-recall.f64.npy', recall)]: np.save(folder/name, array)
    result = {'status': 'complete', 'utc': now(), 'dimension': 3, 'window': w, 'queries': len(rows), 'seconds': time.monotonic()-start,
              'gate_passed': True, 'empty_window_no_search': not bool(len(rows)), 'attempts': attempts,
              'all_routed_queries_CPU_audited': True, 'metric': 'FP64cosine with64renormalization, matching qualifiedlocal recipe',
              'graph_receipt_sha256': sha(graph/'complete.json'), 'source_vectors_sha256': array_sha(features), 'query_vectors_sha256': array_sha(qcpu),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return result


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'search'): return
    start = time.monotonic(); plan = read(H/'openalex-confirmation3d-search-intent-v3.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    for name, digest in read(ROLES/'summary.json')['files'].items(): checked(ROLES/name, digest)
    for name, digest in read(NATIVE/'summary.json')['files'].items(): checked(NATIVE/name, digest)
    path = C/'support4m-graph-v1/graph/anchor-vectors.f32.npy'; before = header(path); vectors = np.load(path, mmap_mode='r')
    source = np.load(ROOT/'candidate-pool/embeddings.f16.npy', mmap_mode='r'); anchors = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    witness = np.linspace(0, len(anchors)-1, 128, dtype=int); np.testing.assert_array_equal(norm(source[anchors[witness]]), vectors[witness])
    source._mmap.madvise(mmap.MADV_DONTNEED); vectors._mmap.madvise(mmap.MADV_DONTNEED)
    qids = np.load(ROLES/'query_store_rows.u32.npy'); assert not np.intersect1d(qids, anchors).size
    queries = np.load(ROLES/'query-vectors.f32.npy'); calibration = np.load(ROLES/'calibration-vectors.f32.npy')
    native = np.load(NATIVE/'native-3d.f32.npy'); centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy')
    route = np.linalg.norm(native.astype(np.float64)[:, None]-centers, axis=2).argmin(1).astype(np.int16)
    for i in range(len(route)):
        distances = [sum((float(x)-float(y))**2 for x, y in zip(native[i], center)) for center in centers]
        assert route[i] == min(range(len(centers)), key=lambda j: (distances[j], j))
    np.save(OUT/'geometry-route.i16.npy', route); records = []
    with Lease('hierarchy-openalex-confirmation3d-search') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource()); limit = rmm.mr.LimitingResourceAdaptor(stats, 28000000000)
        rmm.mr.set_current_device_resource(limit); cp.cuda.set_allocator(rmm_cupy_allocator)
        global_record = global_search(vectors, queries, calibration, lease, cp, cagra)
        for w in range(128):
            records.append(local_search(w, vectors, queries, route, lease, cp, cagra))
            write(OUT/'progress.json', {'status': 'qualifying_confirmation_local_search', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
        counts = asdict(stats.allocation_counts); assert counts['peak_bytes'] <= 28000000000
    assert header(path) == before and sum(r['queries'] for r in records) == 5000
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'global': global_record, 'regions': records, 'all_searches_qualified': True, 'geometry_route_sha256': sha(OUT/'geometry-route.i16.npy'),
          'all5000_routes_scalar_replayed': True, 'source_gather128row_bitexact': True, 'reference_header_unchanged': True,
          'RMM_allocations': counts, 'sampled_whole_device_peak_bytes': lease.peak, 'no_embedding_cache_written': True,
          'role_summary_sha256': sha(ROLES/'summary.json'), 'native_summary_sha256': sha(NATIVE/'summary.json'),
          'confirmation_quality_opened': False, 'final_test_queries_used': False,
          'scope': 'Globalincumbent query search qualified on512 fixed calibration vectors; every local fresh query audited against all94118source anchors. Source accuracy only, no candidate map scores.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
