"""Qualify the retained 4M source-search recipe for current evaluation roles."""
from dataclasses import asdict
import gc
import mmap
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, OA, guard, read, write, sha, now
from gpu import Lease
from incumbent_helpers import legacy, checked, bind_files


def bounded_local_audit(features, queries, nearest, cosine, helper):
    """The retained exhaustive oracle, bounded to64 queries per score matrix."""
    x = features.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    recall = np.empty((len(queries), 2))
    max_error = 0.
    for begin in range(0, len(queries), 64):
        guard()
        q = queries[begin:begin+64].astype(np.float64)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        score = q @ x.T
        for j, row in enumerate(score):
            i = begin+j
            for column, k in enumerate([15, 30]):
                ids, weights, _ = helper.boundary_truth(row, k)
                mass = dict(zip(ids.tolist(), weights.tolist()))
                recall[i, column] = sum(mass.get(int(v), 0.) for v in nearest[i, :k])/k
            max_error = max(max_error, float(abs(row[nearest[i]]-cosine[i]).max()))
    assert max_error <= helper.TOL
    quality = {str(k): {'mean': float(recall[:, j].mean()),
                       'p10': float(np.quantile(recall[:, j], .1)),
                       'minimum': float(recall[:, j].min())} for j, k in enumerate([15, 30])}
    return recall, {'quality': quality, 'CPU_allquery_allreference_max_error': max_error,
                   'gate_passed': all(v['mean'] >= .995 and v['p10'] >= .99 for v in quality.values()),
                   'oracle_query_block': 64}


def qualify_bounded_audit(helper):
    rng = np.random.default_rng(202610181810)
    x = rng.normal(size=(137, 11)).astype(np.float32)
    q = rng.normal(size=(73, 11)).astype(np.float32)
    xx = x.astype(np.float64); xx /= np.linalg.norm(xx, axis=1, keepdims=True)
    qq = q.astype(np.float64); qq /= np.linalg.norm(qq, axis=1, keepdims=True)
    scores = qq @ xx.T
    nn = np.argsort(-scores, axis=1, kind='stable')[:, :30]
    cosine = np.take_along_axis(scores, nn, axis=1)
    old, a = helper.local_audit(x, q, nn, cosine)
    new, b = bounded_local_audit(x, q, nn, cosine, helper)
    np.testing.assert_array_equal(old, new)
    assert a['gate_passed'] == b['gate_passed'] and a['quality'] == b['quality']
    return {'status': 'passed', 'rows': 73, 'anchors': 137, 'old_vs_bounded_recall_bitexact': True}


def global_search(vectors, queries, calibration, lease, cp, cagra, helper, out):
    tick = time.monotonic()
    data = cp.empty(vectors.shape, cp.float32)
    for begin in range(0, len(vectors), 32768):
        guard()
        end = min(begin+32768, len(vectors))
        data[begin:end] = cp.asarray(vectors[begin:end])
        cp.cuda.Stream.null.synchronize()
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
        cp.get_default_pinned_memory_pool().free_all_blocks()
        lease.check()
        write(out/'progress.json', {'status': 'uploading_retained4Msupport', 'utc': now(), 'rows': end})
    index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
        graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
    truth, error = helper.calibration_truth(data, vectors, calibration, lease, cp)
    attempts = []
    for options in [(256, 4, 128), (512, 8, 128), (1024, 16, 256)]:
        found, _ = helper.global_lookup(data, index, calibration, options, lease, cp, cagra)
        recall = np.empty((len(calibration), 2))
        for j, k in enumerate([15, 30]):
            ptr, ids, mass = truth[k]
            for i in range(len(calibration)):
                begin, end = ptr[i:i+2]
                weights = dict(zip(ids[begin:end].tolist(), mass[begin:end].tolist()))
                recall[i, j] = sum(weights.get(int(r), 0.) for r in found[i, :k])/k
        quality = {str(k): {'mean': float(recall[:, j].mean()), 'p10': float(np.quantile(recall[:, j], .1)),
                           'minimum': float(recall[:, j].min())} for j, k in enumerate([15, 30])}
        passed = quality['30']['mean'] >= .995 and quality['30']['p10'] >= .99
        attempts.append({'itopk': options[0], 'search_width': options[1], 'candidates': options[2],
                         'quality': quality, 'gate_passed': passed})
        if passed:
            break
    assert passed, 'retained global source-search gate'
    nearest, cosine = helper.global_lookup(data, index, queries, options, lease, cp, cagra)
    assert nearest.shape == cosine.shape == (len(queries), 30)
    assert np.all(np.diff(np.sort(nearest, axis=1), axis=1) > 0)
    assert np.all(np.diff(cosine, axis=1) <= 0) and np.isfinite(cosine).all()
    folder = out/'global'
    for name, value in [('nearest.u32.npy', nearest), ('cosine.f32.npy', cosine),
                        ('calibration-found.u32.npy', found), ('calibration-recall.f64.npy', recall)]:
        np.save(folder/name, value)
    record = {'status': 'complete', 'utc': now(), 'rows': len(queries), 'calibration_rows': len(calibration),
              'seconds': time.monotonic()-tick, 'gate_passed': True, 'attempts': attempts,
              'CPU_full4M_allscore_witnesses': 4, 'CPU_max_error': error,
              'truth_metric': 'CompleteFP64dot ofstoredFP32normalized source, retained1e-12cutofftie mass',
              'placement_weights': 'RetainedFP32candidatecosine rerank; doesnot alter original evaluationtruth',
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
    write(folder/'complete.json', record)
    del index, data
    gc.collect()
    cp.cuda.Stream.null.synchronize()
    lease.check()
    return record


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'openalex-incumbent-intent-v2.json')
    write(out/'intent.json', intent)
    helper = legacy('openalex_confirmation_search')
    helper.OUT = out
    helper.check = guard
    qualification = qualify_bounded_audit(helper)
    helper.local_audit = lambda f, q, n, c: bounded_local_audit(f, q, n, c, helper)
    native_dir = H/'incumbent-native-v2'
    bind_files(native_dir)
    roles = H/'incumbent-roles-v2/openalex'
    rr = bind_files(roles, 'complete.json')
    nref, nq = rr['references'], rr['queries']
    queries = np.concatenate([np.load(roles/'reference-vectors.f32.npy'), np.load(roles/'query-vectors.f32.npy')])
    calibration_positions = np.unique(np.r_[np.linspace(0, nref-1, 448).astype(int),
                                           nref+np.linspace(0, nq-1, 64).astype(int)])
    assert len(calibration_positions) == 512
    np.save(out/'calibration-positions.i32.npy', calibration_positions.astype(np.int32))
    path = C/'support4m-graph-v1/graph/anchor-vectors.f32.npy'
    checked(path, intent['support_vectors_sha256'])
    vectors = np.load(path, mmap_mode='r')
    assert vectors.shape == (4000000, 768)
    raw = np.load(OA/'candidate-pool/embeddings.f16.npy', mmap_mode='r')
    anchors_path = C/'support4m-graph-v1/anchor_store_rows.u32.npy'
    checked(anchors_path, intent['anchor_rows_sha256'])
    anchors = np.load(anchors_path)
    witness = np.linspace(0, len(anchors)-1, 128).astype(int)
    normalized = np.array(raw[anchors[witness]], np.float32)
    normalized /= np.linalg.norm(normalized, axis=1, keepdims=True)
    np.testing.assert_array_equal(normalized, vectors[witness])
    raw._mmap.madvise(mmap.MADV_DONTNEED)
    native = np.load(native_dir/'native-2d.f32.npy')
    center_path = C/'hierarchical-preflight-v1/centers-2d.f64.npy'
    checked(center_path, read(H/'openalex-incumbent-implementation-v2.json')['retained_input_sha256'][str(center_path)])
    centers = np.load(center_path)
    route = np.empty(len(native), np.int16)
    for begin in range(0, len(native), 8192):
        route[begin:begin+8192] = np.linalg.norm(native[begin:begin+8192].astype(np.float64)[:, None]-centers, axis=2).argmin(1)
    for i in np.unique(np.r_[calibration_positions, np.linspace(0, len(native)-1, 128).astype(int)]):
        distances = [(float(native[i, 0])-float(x))**2+(float(native[i, 1])-float(y))**2 for x, y in centers]
        assert route[i] == min(range(128), key=lambda j: (distances[j], j))
    np.save(out/'geometry-route.i16.npy', route)
    records = []
    with Lease('hierarchy-transfer-openalex-retained-source') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit = rmm.mr.LimitingResourceAdaptor(stats, 28000000000)
        rmm.mr.set_current_device_resource(limit)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        global_record = global_search(vectors, queries, queries[calibration_positions], lease, cp, cagra, helper, out)
        for w in range(128):
            records.append(helper.local_search(w, vectors, queries, route, lease, cp, cagra))
            write(out/'progress.json', {'status': 'retained_local_searches', 'utc': now(),
                  'completed_windows': len(records), 'total_windows': 128})
        counts = asdict(stats.allocation_counts)
        assert counts['peak_bytes'] <= 28000000000
    assert sum(r['queries'] for r in records) == len(queries)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'rows': len(queries), 'global': global_record, 'regions': records, 'all_searches_qualified': True,
          'bounded_oracle_qualification': qualification, 'RMM_allocations': counts,
          'native_summary_sha256': sha(native_dir/'summary.json'), 'role_receipt_sha256': sha(roles/'complete.json'),
          'source_vectors_sha256': intent['support_vectors_sha256'],
          'files': {p.name: sha(p) for p in out.glob('*.npy')},
          'scope': 'Source accuracy only.512fixedglobalcalibration inputs; allroutedlocalinputs receive exhaustiveCPUFP64audit. '
                   'Localoraclebatched64to boundRAM; no new mapquality inspected bythisstage.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
