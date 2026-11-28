"""Qualify coherent4M support windows with independent local ANN audits."""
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

OUT = H / 'openalex-4m-window-graphs-pilot-v1'
WINDOWS = [0,16,32,48,64,80,96,112]
M = 94118


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def audit(features, neighbors, distance, d, w):
    query = np.sort(np.random.default_rng(2026101898+d*128+w).choice(len(features), 128, replace=False))
    x = features.astype(np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    scores = x @ x[query].T; scores[query, np.arange(len(query))] = -np.inf
    values = np.empty((len(query), 2)); ties = np.empty((len(query), 2), np.int32); errors = []
    for column, q in enumerate(query):
        row = scores[:, column]
        for k, size in enumerate([14,30]):
            boundary = np.partition(row, len(row)-size)[len(row)-size]
            strict = row > boundary+1e-12; band = abs(row-boundary) <= 1e-12
            assert strict.sum() < size <= strict.sum()+band.sum()
            ids = neighbors[q, 1:1+size]
            values[column,k] = (strict[ids].sum()+band[ids].sum()*(size-strict.sum())/band.sum())/size
            ties[column,k] = band.sum()
        expected = np.maximum(0., 1-x[neighbors[q,1:]] @ x[q])
        errors.append(float(abs(expected-distance[q,1:]).max()))
    assert max(errors) <= 1e-7
    quality = {str(size): {'mean': float(values[:,k].mean()), 'p10': float(np.quantile(values[:,k],.1)),
                           'minimum': float(values[:,k].min()), 'max_boundary_tie': int(ties[:,k].max())} for k,size in enumerate([14,30])}
    passed = all(v['mean'] >= .995 and v['p10'] >= .99 for v in quality.values())
    return query, values, {'quality': quality, 'gate_passed': passed,
                          'maximum_saved_FP32_distance_error': max(errors), 'complete_FP64_boundary_ties': True}


def build(d, w, vectors, native, centers, lease, cp, cagra):
    tick = time.monotonic(); key = f'{d}d-w{w:03d}'; folder = OUT / key; folder.mkdir()
    distance = np.linalg.norm(native.astype(np.float64)-centers[w], axis=1)
    ids = np.argpartition(distance, M-1)[:M]
    ids = ids[np.lexsort((ids, distance[ids]))].astype(np.uint32)
    assert len(np.unique(ids)) == M
    features = np.asarray(vectors[ids], np.float32)
    data = cp.asarray(features)
    wide = data.astype(cp.float64); wide /= cp.linalg.norm(wide, axis=1, keepdims=True)
    index = cagra.build(cagra.IndexParams(metric='sqeuclidean', intermediate_graph_degree=128,
        graph_degree=64, build_algo='nn_descent', nn_descent_niter=20), data)
    attempts = []; neighbors = np.empty((M,31), np.int32); distances = np.empty((M,31), np.float32)
    neighbors[:,0] = np.arange(M); distances[:,0] = 0.
    for topk, width, candidates in [(512,8,128),(1024,16,256)]:
        check(); search_tick = time.monotonic()
        params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=256)
        for begin in range(0,M,256):
            end = min(begin+256,M)
            _, raw = cagra.search(params, index, data[begin:end], candidates)
            candidate = cp.asarray(raw).astype(cp.int64); candidate.sort(axis=1)
            assert bool(cp.all((candidate >= 0) & (candidate < M)))
            similarity = cp.einsum('qkd,qd->qk', wide[candidate], wide[begin:end])
            duplicate = cp.zeros(candidate.shape, bool); duplicate[:,1:] = candidate[:,1:] == candidate[:,:-1]
            duplicate |= candidate == cp.arange(begin,end)[:,None]; similarity[duplicate] = -cp.inf
            order = cp.argsort(-similarity, axis=1, kind='stable')[:,:30]
            chosen = cp.take_along_axis(candidate, order, axis=1); cosine = cp.take_along_axis(similarity, order, axis=1)
            assert bool(cp.isfinite(cosine).all())
            neighbors[begin:end,1:] = cp.asnumpy(chosen).astype(np.int32)
            distances[begin:end,1:] = np.maximum(0.,1-cp.asnumpy(cosine)).astype(np.float32)
            if begin % 8192 == 0: check(); lease.check()
        cp.cuda.Stream.null.synchronize(); lease.check()
        query, values, quality = audit(features, neighbors, distances, d, w)
        attempts.append({'itopk': topk, 'search_width': width, 'candidates': candidates,
                         'seconds_search_and_audit': time.monotonic()-search_tick, **quality})
        if quality['gate_passed']: break
    np.testing.assert_array_equal(neighbors[:,0], np.arange(M))
    assert np.all(neighbors[:,1:] != np.arange(M)[:,None]) and np.all(np.diff(np.sort(neighbors,axis=1),axis=1) > 0)
    assert np.all(np.diff(distances[:,1:],axis=1) >= 0)
    for name,array in [('anchor_indices.u32.npy',ids),('neighbors-with-self.i32.npy',neighbors),
                       ('cosdist-with-self.f32.npy',distances),('audit-query-local.u32.npy',query.astype(np.uint32)),
                       ('audit-recall.f64.npy',values)]: np.save(folder / name,array)
    record = {'status':'complete','utc':now(),'dimension':d,'window':w,'rows':M,
              'first2M_fraction':float((ids < 2000000).mean()),'native_radius':float(distance[ids[-1]]),
              'graph_gate_passed':quality['gate_passed'],'attempts':attempts,
              'source_vector_sha256':hashlib.sha256(memoryview(np.ascontiguousarray(features)).cast('B')).hexdigest(),
              'metric':'ExactFP64cosine rerank of CAGRA candidates on retainedFP32support vectors;independent exhaustiveCPUqualification',
              'files':{p.name:sha(p) for p in folder.glob('*.npy')},'seconds':time.monotonic()-tick,
              'query_quality_computed':False,'final_test_queries_used':False}
    write(folder / 'complete.json',record)
    del candidate, similarity, duplicate, order, chosen, cosine, raw, index, data, wide, features
    gc.collect(); cp.cuda.Stream.null.synchronize(); vectors._mmap.madvise(mmap.MADV_DONTNEED)
    return record


def run():
    tick = time.monotonic(); plan=read(H/'openalex-4m-window-graph-pilot-intent-v1.json')
    write(OUT/'contract.json',plan)
    for path,digest in plan['input_sha256'].items(): check(); checked(path,digest)
    roles=np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    assert roles.shape==(4000000,) and roles.min()>=260000 and len(np.unique(roles))==len(roles)
    np.testing.assert_array_equal(roles[:2000000],np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy'))
    vectors=np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')
    assert vectors.shape==(4000000,768)
    records=[]
    with Lease('hierarchy-openalex-coherent4M-window-graphs-pilot') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats=rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit=rmm.mr.LimitingResourceAdaptor(stats,8000000000)
        rmm.mr.set_current_device_resource(limit);cp.cuda.set_allocator(rmm_cupy_allocator)
        gpu_start=time.monotonic()
        for d in [2,3]:
            native=np.load(C/f'support4m-projection-v1/native-{d}d.f32.npy')
            centers=np.load(C/f'hierarchical-preflight-v1/centers-{d}d.f64.npy')
            for w in WINDOWS:
                record=build(d,w,vectors,native,centers,lease,cp,cagra);records.append(record)
                write(OUT/'progress.json',{'status':'qualifying_coherent4M_support_windows','utc':now(),'completed':len(records),'total':16,'last_graph_passed':record['graph_gate_passed']})
        counts=asdict(stats.allocation_counts);assert counts['peak_bytes']<=8000000000
        gpu_seconds=time.monotonic()-gpu_start;lease.check()
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
          'regions':records,'all_graphs_qualified':all(r['graph_gate_passed'] for r in records),
          'RMM_allocations':counts,'GPU_stage_seconds_including_CPU_audits':gpu_seconds,
          'sampled_whole_device_peak_bytes':lease.peak,'no_embedding_cache_written':True,
          'scope':'Trainingonly graphqualification for4M coherent-support windows. No fit or queryquality result.',
          'final_test_queries_used':False})


if __name__=='__main__':
    with threadpool_limits(limits=4):run()
