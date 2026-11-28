"""Rebuild the fixed CAGRA search and qualify on existing calibration witnesses."""
import gc, signal, sys, traceback
from dataclasses import asdict
from replication_common import *
sys.path.insert(0,str(C/'support4m-graph-code-v1'))
from safe_gpu_lease import WaitingGpuLease

def run():
    started=time.monotonic();plan=qualify()
    assert read(S/'placement-qualification.json')['status']=='passed'
    path=C/'support4m-graph-v1/graph/anchor-vectors.f32.npy'
    assert sha(path)==plan['input_sha256'][str(path)]
    x=np.load(path,mmap_mode='r');assert x.shape==(4000000,768)
    q=np.load(S/'query-vectors.f32.npy');calibration=np.load(S/'calibration-vectors.f32.npy')
    boundaries=[]
    for i in range(4):
        guard(True);dots=np.einsum('nd,d->n',x,calibration[i],dtype=np.float64)
        boundaries.append(float(np.partition(dots,-30)[-30]))
    with WaitingGpuLease('openalex-fresh-query-neighbors',ROOT,FIT_DEADLINE,S/'gpu-admission-waits.jsonl') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra,brute_force
        statistics=rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit=rmm.mr.LimitingResourceAdaptor(statistics,28000000000)
        rmm.mr.set_current_device_resource(limit);cp.cuda.set_allocator(rmm_cupy_allocator)
        data=cp.asarray(x);guard(True);lease.check(force=True)
        write(S/'gpu-progress.json',{'utc':now(),'stage':'building_fixed4M_CAGRA'})
        index=cagra.build(cagra.IndexParams(metric='sqeuclidean',intermediate_graph_degree=128,
            graph_degree=64,build_algo='nn_descent',nn_descent_niter=20),data)
        params=cagra.SearchParams(itopk_size=256,search_width=4,max_queries=128)
        exact=brute_force.build(data,metric='inner_product')
        truth=[]
        for a in range(0,len(calibration),64):
            guard(True);_,raw=brute_force.search(exact,cp.asarray(calibration[a:a+64]),30)
            truth.append(cp.asnumpy(cp.asarray(raw)));lease.check()
        truth=np.concatenate(truth)
        for i in range(4):
            selected=np.einsum('nd,d->n',x[truth[i]],calibration[i],dtype=np.float64)
            assert selected.min()>=boundaries[i]-2e-6
        def lookup(query):
            found=[];scores=[]
            for a in range(0,len(query),128):
                guard(True);batch=cp.asarray(query[a:a+128])
                _,raw=cagra.search(params,index,batch,128)
                candidate=cp.asarray(raw).astype(cp.int64);candidate.sort(axis=1)
                assert not bool(cp.any(candidate>=len(x)))
                cosine=cp.einsum('qkd,qd->qk',data[candidate],batch)
                duplicate=cp.zeros(candidate.shape,dtype=bool);duplicate[:,1:]=candidate[:,1:]==candidate[:,:-1]
                cosine[duplicate]=-cp.inf
                order=cp.argsort(-cosine,axis=1,kind='stable')[:,:30]
                chosen=cp.take_along_axis(candidate,order,axis=1);values=cp.take_along_axis(cosine,order,axis=1)
                assert bool(cp.isfinite(values).all())
                found.append(cp.asnumpy(chosen).astype(np.uint32));scores.append(cp.asnumpy(values));lease.check()
            return np.concatenate(found),np.concatenate(scores)
        found,_=lookup(calibration)
        recall=np.array([len(set(a)&set(b))/30 for a,b in zip(found,truth)])
        assert recall.mean()>=.995 and np.quantile(recall,.1)>=1
        write(S/'gpu-progress.json',{'utc':now(),'stage':'query_lookup','calibration_mean':float(recall.mean())})
        nearest,cosine=lookup(q);cp.cuda.Stream.null.synchronize();lease.check(force=True)
        accounting=asdict(statistics.allocation_counts);assert accounting['peak_bytes']<=28000000000
        del index,exact,data;gc.collect();cp.cuda.Stream.null.synchronize()
    assert nearest.shape==cosine.shape==(5000,30) and np.isfinite(cosine).all()
    assert np.all(np.diff(cosine,axis=1)<=0) and np.all(np.diff(np.sort(nearest,axis=1),axis=1)>0)
    np.save(S/'nearest.u32.npy',nearest);np.save(S/'cosine.f32.npy',cosine)
    np.save(S/'calibration-found.u32.npy',found);np.save(S/'calibration-truth.u32.npy',truth)
    write(S/'neighbors-complete.json',{'status':'passed','utc':now(),'rows':5000,'anchors':4000000,
        'search_parameters':{'itopk':256,'width':4,'candidates':128,'stored':30},
        'calibration_mean':float(recall.mean()),'calibration_p10':float(np.quantile(recall,.1)),
        'full_CPU_fp64_boundaries':boundaries,'RMM':accounting,'peak_device_bytes':lease.peak_bytes,
        'files':{n:sha(S/n) for n in ['nearest.u32.npy','cosine.f32.npy','calibration-found.u32.npy','calibration-truth.u32.npy']},
        'seconds':time.monotonic()-started,'new_map_quality_computed':False,'final_test_queries_used':False})

if __name__=='__main__':
    def stop(*unused):raise InterruptedError('Fresh query GPU neighbor stage stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    run()
