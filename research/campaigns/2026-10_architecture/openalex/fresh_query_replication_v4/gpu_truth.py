"""Exhaustive source truth for fresh queries with full CPU boundary witnesses."""
import signal, sys
from replication_common import *
sys.path.insert(0,str(C/'support4m-graph-code-v1'))
from safe_gpu_lease import WaitingGpuLease

def boundary_members(scores):
    boundary=float(np.partition(scores,-15)[-15])
    inside=scores>boundary+1e-12;tied=np.abs(scores-boundary)<=1e-12
    ids=np.flatnonzero(inside|tied).astype(np.uint32)
    weights=np.where(inside[ids],1.,(15-int(inside.sum()))/int(tied.sum()))
    return ids,weights,boundary

def run():
    started=time.monotonic();qualify();guard(True)
    ids=np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    queryids=np.load(S/'query_store_rows.u32.npy');assert not np.intersect1d(ids,queryids).size
    store=np.load(ROOT/'candidate-pool/embeddings.f16.npy',mmap_mode='r')
    x=np.empty((2000000,768),np.float32)
    for a in range(0,len(x),32768):
        guard(True);b=min(a+32768,len(x));x[a:b]=normalize(store[ids[a:b]])
    q=np.load(S/'query-vectors.f32.npy');panels={'original250k':250000,'density2m':2000000}
    expected={name:{} for name in panels}
    for qi in [0,1,271,4999]:
        guard(True);dots=np.einsum('nd,d->n',x,q[qi],dtype=np.float64)
        for name,n in panels.items():expected[name][qi]=boundary_members(dots[:n])
    collected={name:{'offsets':[0],'ids':[],'mass':[],'boundary':[]} for name in panels}
    with WaitingGpuLease('openalex-fresh-query-source-truth',ROOT,FIT_DEADLINE,S/'gpu-admission-waits.jsonl') as lease:
        import torch
        torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.8)
        reference=torch.empty(x.shape,dtype=torch.float64,device='cuda')
        for a in range(0,len(x),32768):
            b=min(a+32768,len(x));reference[a:b]=torch.from_numpy(x[a:b]).cuda().double();guard(True);lease.check()
        for a in range(0,len(q),64):
            b=min(a+64,len(q));guard(True)
            query=torch.from_numpy(q[a:b].astype(np.float64)).cuda();all_scores=query@reference.T
            for name,n in panels.items():
                score=all_scores[:,:n];boundary=torch.topk(score,15,dim=1,largest=True,sorted=False).values.min(1).values
                inside=score>boundary[:,None]+1e-12;tied=torch.abs(score-boundary[:,None])<=1e-12
                strict_count=inside.sum(1);tie_count=tied.sum(1);selected=torch.nonzero(inside|tied)
                row,ref=selected[:,0],selected[:,1]
                mass=torch.where(inside[row,ref],torch.ones(len(ref),dtype=torch.float64,device='cuda'),(15-strict_count[row]).double()/tie_count[row])
                lengths=torch.bincount(row,minlength=b-a).cpu().numpy()
                r=collected[name];r['ids'].append(ref.cpu().numpy().astype(np.uint32));r['mass'].append(mass.cpu().numpy())
                r['boundary'].extend(boundary.cpu().numpy().tolist())
                for length in lengths:r['offsets'].append(r['offsets'][-1]+int(length))
                del score,boundary,inside,tied,selected,row,ref,mass
            del query,all_scores;lease.check()
            write(S/'truth-progress.json',{'utc':now(),'queries':b,'total_queries':5000})
        lease.check(force=True)
    summaries={}
    for name in panels:
        r=collected[name];offsets=np.array(r['offsets'],np.uint64);indices=np.concatenate(r['ids']);mass=np.concatenate(r['mass']);bound=np.array(r['boundary'],np.float64)
        assert offsets.shape==(5001,) and np.all(np.diff(offsets)>=15)
        for i in range(5000):assert abs(mass[offsets[i]:offsets[i+1]].sum()-15)<1e-9
        for i,(wanted,weights,boundary) in expected[name].items():
            a,b=int(offsets[i]),int(offsets[i+1]);np.testing.assert_array_equal(indices[a:b],wanted)
            np.testing.assert_allclose(mass[a:b],weights,atol=1e-12,rtol=0)
            np.testing.assert_allclose(bound[i],boundary,atol=1e-12,rtol=0)
        folder=S/'truth'/name;folder.mkdir(parents=True)
        for filename,array in [('offsets.u64.npy',offsets),('reference_indices.u32.npy',indices),('mass.f64.npy',mass),('boundary.f64.npy',bound)]:np.save(folder/filename,array)
        summaries[name]={'status':'passed','utc':now(),'references':panels[name],'queries':5000,'source_k':15,
            'CPU_full_scan_witnesses':[0,1,271,4999],'boundary_tie_tolerance':1e-12,
            'files':{p.name:sha(p) for p in folder.glob('*.npy')},'query_ids_sha256':sha(S/'query_store_rows.u32.npy'),'final_test_queries_used':False}
        write(folder/'complete.json',summaries[name])
    assert np.all(np.asarray(collected['density2m']['boundary'])>=np.asarray(collected['original250k']['boundary'])-1e-12)
    write(S/'truth-complete.json',{'status':'passed','utc':now(),'panels':summaries,'seconds':time.monotonic()-started,
        'peak_device_bytes':lease.peak_bytes,'final_test_queries_used':False})

if __name__=='__main__':
    def stop(*unused):raise InterruptedError('Fresh source-truth stage stopped')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);run()
