"""Qualify source graphs and complete development truth for larger MONET regions."""
from dataclasses import asdict
import gc
import hashlib
import mmap
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from hierarchy_gpu import Lease
from monet_roles import header, membership

OUT = H/'monet-scale-graphs200k-v1'
PLAN = H/'monet-scale-graph200k-intent-v1.json'
GEOMETRY = H/'monet-scale-windows-v1'
ROLES = H/'monet-regional-roles-v1'
D = Path('/data2/monet')
TOL = 1e-12


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def norm(a):
    x = np.array(a, np.float32, order='C', copy=True)
    length = np.linalg.norm(x, axis=1, keepdims=True)
    assert np.isfinite(x).all() and np.all(length > 0)
    x /= length
    return x


def hashes(a):
    return np.frombuffer(b''.join(hashlib.blake2b(memoryview(row).cast('B'), digest_size=16).digest()
                                 for row in a), dtype='V16')


def array_sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


def audit(features, neighbors, distance, seed):
    query = np.sort(np.random.default_rng(seed).choice(len(features), 128, replace=False))
    x = features.astype(np.float64)
    values = np.empty((len(query), 2)); ties = np.empty((len(query), 2), np.int32); errors = []
    for begin in range(0, len(query), 16):
        check(); chosen = query[begin:begin+16]
        scores = x @ x[chosen].T; scores[chosen, np.arange(len(chosen))] = -np.inf
        for column, q in enumerate(chosen):
            row = scores[:, column]
            for k, size in enumerate([14, 30]):
                boundary = np.partition(row, len(row)-size)[len(row)-size]
                strict = row > boundary+TOL; band = abs(row-boundary) <= TOL
                assert strict.sum() < size <= strict.sum()+band.sum()
                ids = neighbors[q, 1:1+size]
                values[begin+column, k] = (strict[ids].sum()+band[ids].sum()*(size-strict.sum())/band.sum())/size
                ties[begin+column, k] = band.sum()
            expected = np.maximum(0., 1-x[neighbors[q, 1:]] @ x[q])
            errors.append(float(abs(expected-distance[q, 1:]).max()))
    assert max(errors) <= 1e-7
    quality = {str(size): {'mean': float(values[:, k].mean()), 'p10': float(np.quantile(values[:, k], .1)),
                          'minimum': float(values[:, k].min()), 'max_boundary_tie': int(ties[:, k].max())}
               for k, size in enumerate([14, 30])}
    passed = all(v['mean'] >= .995 and v['p10'] >= .99 for v in quality.values())
    return query, values, {'quality': quality, 'gate_passed': passed,
                          'maximum_saved_FP32_distance_error': max(errors), 'complete_FP64_boundary_ties': True}


def build(d, w, size, gather, sorted_hashes, lease, cp, cagra):
    tick = time.monotonic(); key = f'{d}d-w{w:02d}'; folder = OUT/key; folder.mkdir()
    geometry = GEOMETRY/key; gr = read(geometry/'complete.json')
    for name, digest in gr['files'].items(): checked(geometry/name, digest)
    original_ids = np.load(geometry/f'reference-{size}-fullpos.u32.npy')
    features = gather(original_ids); hit = membership(hashes(features), sorted_hashes)
    excluded = original_ids[hit]; ids = original_ids[~hit]; features = features[~hit]
    assert len(ids) >= .999*size and len(np.unique(ids)) == len(ids)
    qids = np.load(geometry/'development-fullpos.u32.npy'); q = gather(qids)
    assert not membership(hashes(features), sorted_hashes).any()
    data = cp.asarray(features); wide = data.astype(cp.float64)  # Match the prior MONET source metric exactly.
    index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
        graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
    attempts = []; n = len(ids); neighbors = np.empty((n, 31), np.int32); distances = np.empty((n, 31), np.float32)
    neighbors[:, 0] = np.arange(n); distances[:, 0] = 0.
    for topk, width, candidates in [(512, 8, 128), (1024, 16, 256)]:
        search_tick = time.monotonic(); params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=256)
        for begin in range(0, n, 256):
            end = min(begin+256, n)
            _, raw = cagra.search(params, index, data[begin:end], candidates)
            candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
            assert bool(cp.all((candidate >= 0) & (candidate < n)))
            similarity = cp.einsum('qkd,qd->qk', wide[candidate], wide[begin:end])
            duplicate = cp.zeros(candidate.shape, bool); duplicate[:, 1:] = candidate[:, 1:] == candidate[:, :-1]
            duplicate |= candidate == cp.arange(begin, end)[:, None]; similarity[duplicate] = -cp.inf
            order = cp.argsort(-similarity, axis=1, kind='stable')[:, :30]
            chosen = cp.take_along_axis(candidate, order, axis=1); cosine = cp.take_along_axis(similarity, order, axis=1)
            assert bool(cp.isfinite(cosine).all())
            neighbors[begin:end, 1:] = cp.asnumpy(chosen).astype(np.int32)
            distances[begin:end, 1:] = np.maximum(0., 1-cp.asnumpy(cosine)).astype(np.float32)
            if begin % 16384 == 0:
                check(); lease.check()
                write(OUT/'progress.json', {'status': 'qualifying_larger_source_graph', 'utc': now(),
                      'dimension': d, 'window': w, 'rows': n, 'search_completed': end, 'itopk': topk})
        cp.cuda.Stream.null.synchronize(); lease.check()
        aq, av, quality = audit(features, neighbors, distances, 2026101945+d*100+w+size)
        attempts.append({'itopk': topk, 'search_width': width, 'candidates': candidates,
                         'seconds_search_and_audit': time.monotonic()-search_tick, **quality})
        if quality['gate_passed']: break
    assert np.all(neighbors[:, 1:] != np.arange(n)[:, None])
    assert np.all(np.diff(np.sort(neighbors, axis=1), axis=1) > 0)
    assert np.all(np.diff(distances[:, 1:], axis=1) >= 0)
    arrays = {'reference-fullpos.u32.npy': ids, 'excluded-query-clones-fullpos.u32.npy': excluded,
              'development-fullpos.u32.npy': qids, 'neighbors-with-self.i32.npy': neighbors,
              'cosdist-with-self.f32.npy': distances, 'audit-query-local.u32.npy': aq.astype(np.uint32),
              'audit-recall.f64.npy': av}
    # Exhaustive development search uses the same normalized FP32 vectors promoted to FP64.
    qi = np.empty((len(q), 30), np.int32); qv = np.empty((len(q), 30), np.float64)
    truth_ids, truth_weights, pointer, boundaries, strict_counts, band_counts = [], [], [0], [], [], []
    max_error = 0.
    for begin in range(0, len(q), 16):
        check(); lease.check(); end = min(begin+16, len(q))
        score = cp.asarray(q[begin:end], dtype=cp.float64) @ wide.T
        topids = cp.argsort(-score, axis=1, kind='stable')[:, :30]
        tops = cp.take_along_axis(score, topids, axis=1)
        cpu = cp.asnumpy(score); qi[begin:end] = cp.asnumpy(topids); qv[begin:end] = cp.asnumpy(tops)
        if begin == 0:
            witness = q[:8].astype(np.float64) @ features.astype(np.float64).T
            max_error = float(abs(witness-cpu[:8]).max()); assert max_error <= TOL
            np.testing.assert_allclose(np.sort(np.partition(witness, -30, axis=1)[:, -30:], axis=1)[:, ::-1], qv[:8], atol=TOL, rtol=0)
            del witness
        for i, row in enumerate(cpu):
            boundary = float(qv[begin+i, 14]); strict = np.flatnonzero(row > boundary+TOL); band = np.flatnonzero(abs(row-boundary) <= TOL)
            assert len(strict) < 15 <= len(strict)+len(band)
            truth_ids.extend(strict.tolist()+band.tolist()); truth_weights.extend([1.]*len(strict)+[(15-len(strict))/len(band)]*len(band))
            pointer.append(len(truth_ids)); boundaries.append(boundary); strict_counts.append(len(strict)); band_counts.append(len(band))
        del score, cpu, topids, tops
    arrays.update({'development-nearest.i32.npy': qi, 'development-cosine.f64.npy': qv,
                   'truth-indices.u32.npy': np.asarray(truth_ids, np.uint32), 'truth-weights.f64.npy': np.asarray(truth_weights, np.float64),
                   'truth-indptr.u32.npy': np.asarray(pointer, np.uint32), 'truth-boundary.f64.npy': np.asarray(boundaries, np.float64)})
    for i in range(len(q)): assert abs(sum(truth_weights[pointer[i]:pointer[i+1]])-15) < 1e-10
    for name, array in arrays.items(): np.save(folder/name, array)
    record = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'requested_rows': size,
              'reference_rows': n, 'development_queries': len(q), 'training_admitted': quality['gate_passed'],
              'graph_gate_passed': quality['gate_passed'], 'attempts': attempts,
              'query_clones_excluded': len(excluded), 'all8192_query_normalized_vector_exclusion': True,
              'reference_vectors_sha256': array_sha(features), 'query_vectors_sha256': array_sha(q),
              'geometry_receipt_sha256': sha(geometry/'complete.json'), 'roles_receipt_sha256': sha(ROLES/key/'roles.json'),
              'metric': 'FP64 dot of original CLIP512 vectors normalized inFP32;no secondFP64 normalization;same previous MONET metric',
              'strict_above_counts': strict_counts, 'boundary_band_counts': band_counts,
              'complete_source_boundary_band': True, 'CPU_development_allscore_max_error': max_error,
              'CPU_full_reference_development_witnesses': list(range(8)),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
              'confirmation_quality_opened': False, 'candidate_quality_computed': False}
    write(folder/'complete.json', record)
    del index, wide, data, candidate, similarity, duplicate, order, chosen, cosine, raw
    gc.collect(); cp.cuda.Stream.null.synchronize(); lease.check()
    return record


def run():
    started = time.monotonic(); plan = read(PLAN); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    headers = read(ROLES/'summary.json')['source_headers']
    for record in headers: assert header(Path(record['path'])) == record
    source = [np.load(D/part/'clip512.f32.npy', mmap_mode='r') for part in ['pool-20m', 'pool-complement-88m']]
    def gather(rows):
        check(); out = np.empty((len(rows), 512), np.float32); mask = rows < 19344847
        out[mask] = source[0][rows[mask]]; out[~mask] = source[1][rows[~mask]-19344847]
        for a in source: a._mmap.madvise(mmap.MADV_DONTNEED)
        return norm(out)
    sorted_hashes = np.sort(np.load(H/'monet-local-graphs-v1/query-feature-digests.v16.npy'))
    assert len(sorted_hashes) == 8192 and len(np.unique(sorted_hashes)) == 8192
    records = []
    with Lease('hierarchy-monet-scale-source-graphs') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit = rmm.mr.LimitingResourceAdaptor(stats, plan['RMM_limit_bytes'])
        rmm.mr.set_current_device_resource(limit); cp.cuda.set_allocator(rmm_cupy_allocator)
        for d in [2, 3]:
            for w in [0, 4, 8, 12]:
                records.append(build(d, w, plan['rows'], gather, sorted_hashes, lease, cp, cagra))
                write(OUT/'progress.json', {'status': 'qualified_scale_source_graphs', 'utc': now(),
                      'completed_regions': len(records), 'total_regions': 8, 'last_graph_passed': records[-1]['graph_gate_passed']})
        counts = asdict(stats.allocation_counts); assert counts['peak_bytes'] <= plan['RMM_limit_bytes']
    for record in headers: assert header(Path(record['path'])) == record
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': records, 'all_graphs_qualified': all(r['graph_gate_passed'] for r in records),
          'RMM_allocations': counts, 'sampled_whole_device_peak_bytes': lease.peak,
          'source_embedding_sha256_prior_complete_scan': read(H/'monet-global-coverage-v1/summary.json')['source_embedding_sha256'],
          'full_embeddings_rehashed_this_gather': False, 'source_headers_unchanged': True,
          'no_embedding_cache_written': True, 'confirmation_quality_opened': False,
          'scope': 'Larger-region graph qualification and exact development truth; no map quality or confirmation quality computed.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
