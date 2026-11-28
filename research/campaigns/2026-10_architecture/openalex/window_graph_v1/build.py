"""CAGRA NN15 per fixed training window, with exact cosine audits before fitting."""
from dataclasses import asdict
import gc
import mmap
import signal
import numpy as np
from threadpoolctl import threadpool_limits
from common import *
from safe_gpu_lease import WaitingGpuLease


def audit(features, neighbors, distances, d, k):
    selected = np.random.default_rng(2026101814 + d*128 + k).choice(len(features), 32, replace=False)
    x = features.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    full = np.clip(1-x @ x[selected].T, 0, 2)
    result, errors, ties = [], [], []
    for column, q in enumerate(selected):
        row = full[:, column];row[q]=np.inf
        radius = np.partition(row,13)[13]
        inside = row < radius-1e-12
        boundary = abs(row-radius)<=1e-12
        nn = neighbors[q,1:]
        assert neighbors[q,0]==q and len(np.unique(nn))==14 and q not in nn
        mass = np.count_nonzero(inside[nn]) + np.count_nonzero(boundary[nn])*(14-inside.sum())/boundary.sum()
        result.append(float(mass/14));ties.append(int(boundary.sum()))
        expected=np.clip(1-x[neighbors[q]]@x[q],0,2)
        errors.append(float(abs(expected-distances[q]).max()))
    assert max(errors)<2e-6
    return {'mean_exact_source_k14_recall':float(np.mean(result)),
        'p10_exact_source_k14_recall':float(np.quantile(result,.1)), 'minimum':min(result),
        'per_query_recall':result,'query_local_rows':selected.tolist(), 'complete_truth_boundary_ties':ties,
        'maximum_cosine_distance_error':max(errors), 'same_queries_as_preflight_where_available':True}


def run():
    started=time.monotonic()
    plan,execution=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    assert sha256(STUDY/'contract.json')==execution['contract_sha256']
    assert sha256(CODE/'manifest.json')==execution['manifest_sha256']
    for name,digest in read(CODE/'manifest.json').items():assert sha256(CODE/name)==digest
    for path,digest in plan['input_sha256'].items():guard();assert sha256(path)==digest
    assert read(C/'local-window-preflight-v1/complete.json')['sampled_graph_gate_passed'] is False
    assert not (STUDY/'graphs').exists()
    (STUDY/'graphs').mkdir()
    vectors=np.load(SOURCE/'anchor-vectors.f32.npy',mmap_mode='r')
    roles=np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    assert vectors.shape==(2000000,768) and roles.min()>=260000
    windows={d:np.load(COVERAGE/f'windows-{d}d.u32.npy',mmap_mode='r') for d in [2,3]}
    pilot=[(2,0),(2,64),(3,0),(3,64)]
    cases=pilot+[(d,k) for d in [2,3] for k in range(128) if (d,k) not in pilot]
    records=[]
    with WaitingGpuLease('openalex-training-window-graphs',ROOT,read(STUDY/'window.json')['deadline_timestamp'],STUDY/'gpu-admission-waits.jsonl') as lease:
        gpu_start=time.monotonic()
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        statistics=rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit=rmm.mr.LimitingResourceAdaptor(statistics,8_000_000_000)
        rmm.mr.set_current_device_resource(limit)
        cp.cuda.set_allocator(rmm_cupy_allocator)
        for index_in_sequence,(d,k) in enumerate(cases):
            guard();key=f'{d}d-c{k:03d}';progress('build_window_graph',case=key,complete_windows=len(records),total_windows=len(cases))
            tick=time.monotonic()
            ids=np.array(windows[d][k]);assert ids.shape==(47059,) and len(np.unique(ids))==len(ids)
            features=np.array(vectors[ids],dtype=np.float32)
            data=cp.asarray(features)
            index=cagra.build(cagra.IndexParams(metric='sqeuclidean',intermediate_graph_degree=128,graph_degree=64,build_algo='nn_descent',nn_descent_niter=20),data)
            params=cagra.SearchParams(itopk_size=512,search_width=8,max_queries=512)
            n=len(ids);neighbors=np.empty((n,15),np.int32);distance=np.empty((n,15),np.float32)
            neighbors[:,0]=np.arange(n);distance[:,0]=0
            norms=cp.linalg.norm(data,axis=1)
            for begin in range(0,n,512):
                end=min(begin+512,n);batch=data[begin:end]
                _,raw=cagra.search(params,index,batch,64)
                candidate=cp.asarray(raw).astype(cp.int64);candidate.sort(axis=1)
                assert bool(cp.all((candidate>=0)&(candidate<n)))
                similarity=cp.einsum('qkd,qd->qk',data[candidate],batch)/(norms[candidate]*norms[begin:end,None])
                duplicate=cp.zeros(candidate.shape,dtype=bool)
                duplicate[:,1:]=candidate[:,1:]==candidate[:,:-1]
                duplicate|=candidate==cp.arange(begin,end)[:,None]
                similarity[duplicate]=-cp.inf
                order=cp.argsort(-similarity,axis=1,kind='stable')[:,:14]
                chosen=cp.take_along_axis(candidate,order,axis=1)
                scores=cp.take_along_axis(similarity,order,axis=1)
                assert bool(cp.isfinite(scores).all())
                neighbors[begin:end,1:]=cp.asnumpy(chosen).astype(np.int32)
                distance[begin:end,1:]=np.maximum(0,1-cp.asnumpy(scores))
                if begin%(512*16)==0:guard();lease.check()
            cp.cuda.Stream.null.synchronize();lease.check(force=True)
            search_seconds=time.monotonic()-tick
            del candidate,similarity,duplicate,order,chosen,scores,raw,batch,index,norms,data
            gc.collect();cp.cuda.Stream.null.synchronize()
            progress('audit_window_graph',case=key,complete_windows=len(records))
            quality=audit(features,neighbors,distance,d,k)
            assert quality['mean_exact_source_k14_recall']>=.95 and quality['p10_exact_source_k14_recall']>=.9, 'Unchanged per-window source graph gate failed'
            assert np.isfinite(distance).all() and (distance>=0).all() and np.all(np.diff(distance[:,1:],axis=1)>=0)
            assert np.all(np.diff(np.sort(neighbors,axis=1),axis=1)>0)
            folder=STUDY/'graphs'/key;folder.mkdir()
            np.save(folder/'anchor_indices.u32.npy',ids)
            np.save(folder/'knn-indices.i32.npy',neighbors)
            np.save(folder/'knn-distances.f32.npy',distance)
            record={'status':'complete','completed_utc':now(),'dimension':d,'center_id':k,'source_graph_size':15,'self_first':True,
                'rows':n,'search_seconds':search_seconds,'seconds_with_audit_and_save':time.monotonic()-tick,
                'quality':quality,'source_window_sha256':plan['input_sha256'][str(COVERAGE/f'windows-{d}d.u32.npy')],
                'files':{p.name:sha256(p) for p in folder.iterdir()},'final_test_queries_used':False}
            write_json(folder/'complete.json',record);records.append(record)
            vectors._mmap.madvise(mmap.MADV_DONTNEED)
            del ids,features,neighbors,distance;gc.collect()
            if index_in_sequence==3:
                # Full-sized probes include GPU build, all-row lookup and CPU exact audit.
                forecast=max(r['seconds_with_audit_and_save'] for r in records)*252*1.5+120
                remaining=read(STUDY/'window.json')['deadline_timestamp']-time.time()
                assert forecast<remaining,'Four-window measured timing refuses remainder'
                write_json(STUDY/'remainder-admission.json',{'status':'admitted_after_four_fixed_graph_audits_and_timing',
                    'utc':now(),'forecast_remaining_seconds':forecast,'remaining_window_seconds':remaining,
                    'four_pilot_records':records,'no_local_layout_fit_admitted':True,'final_test_queries_used':False})
        gpu_seconds=time.monotonic()-gpu_start
        allocations=asdict(statistics.allocation_counts)
        assert allocations['peak_bytes']<=8_000_000_000
        lease.check(force=True)
    guard()
    write_json(STUDY/'complete.json',{'status':'complete','completed_utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'windows':records,'all256_window_graphs_pass_unchanged_gate':True,'seconds':time.monotonic()-started,
        'GPU_stage_seconds':gpu_seconds,'GPU_stage_includes_CPU_graph_audits':True,'RMM_allocation_counts':allocations,
        'observed_whole_device_peak_bytes':lease.peak_bytes,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'GPU_released':True,'new_local_layout_fit_admitted':False,'final_test_queries_used':False})


if __name__=='__main__':
    def interrupt(*unused):raise InterruptedError('Own window graph worker interrupted')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    with threadpool_limits(limits=4):run()
