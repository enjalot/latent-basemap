"""Self-excluded training graph from two CAGRA indexes and exact candidate merge."""
from .common import *
from .sharded_search import merge_top15
import numpy as np
import gc
import sys
import time
import resource

os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def normalized(cp, vectors, begin, end):
    x=cp.asarray(vectors[begin:end],dtype=cp.float32)
    norm=cp.linalg.norm(x,axis=1,keepdims=True)
    assert bool(cp.isfinite(norm).all()) and not bool(cp.any(norm==0))
    x/=norm
    return x


def rerank(cp, data, query, candidates, query_rows, offset):
    cand=cp.asarray(candidates,dtype=cp.int64)
    assert not bool(cp.any((cand<0)|(cand>=len(data))))
    cand.sort(axis=1)
    scores=cp.einsum('qkd,qd->qk',data[cand],query)
    excluded=cp.zeros(cand.shape,cp.bool_)
    excluded[:,1:]=cand[:,1:]==cand[:,:-1]
    excluded|=(cand+offset)==cp.asarray(query_rows,dtype=cp.int64)[:,None]
    scores[excluded]=-cp.inf
    order=cp.argsort(-scores,axis=1,kind='stable')[:,:15]
    ids=cp.take_along_axis(cand,order,axis=1)+offset
    selected=cp.take_along_axis(scores,order,axis=1)
    assert bool(cp.isfinite(selected).all())
    return cp.asnumpy(ids).astype(np.int32),cp.asnumpy(selected).astype(np.float32)


def audit(cp, vectors, neighbors, queries, *, check, chunk=65536):
    started=time.monotonic();n=len(vectors)
    # Normalize each audit row with the same GPU row arithmetic as graph input.
    q=cp.concatenate([normalized(cp,vectors,int(i),int(i)+1) for i in queries],axis=0)
    scores=np.empty((len(queries),n),np.float32)
    for a in range(0,n,chunk):
        b=min(a+chunk,n);x=normalized(cp,vectors,a,b)
        scores[:,a:b]=cp.asnumpy(q@x.T);del x;check()
    scores[np.arange(len(queries)),queries]=-np.inf
    values=[]
    for row,s in enumerate(scores):
        cutoff=np.partition(s,n-15)[n-15]
        strict=int(np.count_nonzero(s>cutoff));ties=int(np.count_nonzero(s==cutoff))
        selected=s[neighbors[queries[row]]]
        assert ties>0 and strict<15
        values.append((np.count_nonzero(selected>cutoff)+np.count_nonzero(selected==cutoff)*(15-strict)/ties)/15)
    a=np.asarray(values,np.float64)
    return dict(queries=len(a),mean_recall_at_15=float(a.mean()),p10_recall_at_15=float(np.quantile(a,.1)),
        minimum_recall_at_15=float(a.min()),per_query_recall=a.tolist(),fractional_boundary_ties=True,
        stable_query_row_self_exclusion=True,
        method='Full-support FP32 cosine against every training row;self excluded,candidate andcutoff scores read fromthe same matrix.',
        seconds=time.monotonic()-started)


def build(spec_path):
    from basemap.run_controller import require_active_lease
    lease=require_active_lease();start=time.monotonic();started=now()
    sp=Path(spec_path);spec=read(sp)
    if spec.get('required_sharded_qualification'):
        qp=Path(spec['required_sharded_qualification']);q=read(qp)
        assert q['status']=='passed' and q['core']==bind(Path(__file__))
        assert q['merge_core']==bind(Path(__file__).with_name('sharded_search.py'))
    src=Path(spec['inputs']['train_vectors']);vectors=np.load(src,mmap_mode='r')
    n,dim=vectors.shape;assert int(spec['k'])==15
    gather_binding=None
    if spec.get('gather_receipt_path'):
        gp=Path(spec['gather_receipt_path']);g=read(gp)
        assert g['status']=='complete' and g['output']['path']==str(src)
        assert sha(src)==g['output']['sha256']
        assert g['role_manifest_id']==spec['source_manifest_id'] and g['role_identity']==spec['role_identity']
        gather_binding=bind(gp)
        for path_key,hash_key in [('ordered_ids_path','ordered_ids_sha256'),('store_rows_path','store_rows_sha256')]:
            assert sha(spec['role_identity'][path_key])==spec['role_identity'][hash_key]
    else:
        assert spec.get('canary') is True and n<=32768
    out=Path(spec['output_dir']);assert not out.exists() or not any(out.iterdir());out.mkdir(parents=True,exist_ok=True)
    import cupy as cp
    from cuvs.neighbors import cagra
    cp.get_default_memory_pool().set_limit(size=int(spec.get('gpu_memory_cap_bytes',28*1024**3)))
    neighbors=np.full((n,15),2**31-1,np.int32);similarities=np.full((n,15),-np.inf,np.float32)
    shard_rows=int(spec.get('shard_rows',2000000));batch=int(spec.get('query_batch_rows',128))
    candidates=int(spec.get('candidate_count',128));assert candidates>=16
    stages=[]
    for offset in range(0,n,shard_rows):
        end=min(offset+shard_rows,n);upload=time.monotonic()
        data=cp.empty((end-offset,dim),cp.float32)
        for a in range(offset,end,16384):
            b=min(a+16384,end);data[a-offset:b-offset]=normalized(cp,vectors,a,b);require_active_lease()
        cp.cuda.Stream.null.synchronize();upload=time.monotonic()-upload
        ip=cagra.IndexParams(metric='sqeuclidean',graph_degree=64,intermediate_graph_degree=128,
                            build_algo='nn_descent',nn_descent_niter=20)
        tick=time.monotonic();print('SHARDED TRAIN GRAPH BUILD',offset,end,flush=True)
        index=cagra.build(ip,data);cp.cuda.Stream.null.synchronize();build_seconds=time.monotonic()-tick
        params=cagra.SearchParams(itopk_size=256,search_width=8,max_queries=batch)
        tick=time.monotonic()
        for a in range(0,n,batch):
            b=min(a+batch,n);query=normalized(cp,vectors,a,b)
            _,raw=cagra.search(params,index,query,candidates)
            ids,scores=rerank(cp,data,query,raw,np.arange(a,b),offset)
            neighbors[a:b],similarities[a:b]=merge_top15(neighbors[a:b],similarities[a:b],ids,scores)
            require_active_lease()
            if a%(batch*1024)==0:
                write(out/'progress.json',dict(shard_offset=offset,query_rows_done=b,query_rows_total=n,
                    elapsed_seconds=time.monotonic()-start,updated_utc=now()))
                print('SHARDED TRAIN GRAPH SEARCH',offset,b,n,round(time.monotonic()-start,2),flush=True)
        cp.cuda.Stream.null.synchronize();search_seconds=time.monotonic()-tick
        stages.append(dict(offset=offset,rows=end-offset,reference_upload_seconds=upload,
                           index_build_seconds=build_seconds,search_and_rerank_seconds=search_seconds))
        del query,raw,index,data;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    assert np.isfinite(similarities).all() and neighbors.min()>=0 and neighbors.max()<n
    assert not np.any(neighbors==np.arange(n)[:,None])
    assert not np.any(np.diff(np.sort(neighbors,axis=1),axis=1)==0)
    distances=1.-np.clip(similarities,-1.,1.)
    assert distances.dtype==np.float32 and np.min(np.diff(distances,axis=1))>=-2e-6
    rows=np.sort(np.random.default_rng(int(spec.get('audit_seed',20261019))).choice(
        n,min(int(spec.get('audit_queries',256)),n),replace=False)).astype(np.int32)
    exact=audit(cp,vectors,neighbors,rows,check=require_active_lease,chunk=int(spec.get('exact_tile_rows',65536)))
    mean=float(spec.get('gate_mean_recall',.95));p10=float(spec.get('gate_p10_recall',.9))
    exact['gate']=dict(mean_minimum=mean,p10_minimum=p10,passed=exact['mean_recall_at_15']>=mean and exact['p10_recall_at_15']>=p10)
    for filename,value in [('knn_indices.npy',neighbors),('knn_cosine_distances.npy',distances),('audit_query_rows.npy',rows)]:
        np.save(out/filename,value)
    result=dict(status='complete' if exact['gate']['passed'] else 'quality_gate_failed',dataset=spec['dataset'],
        rows=n,dimensions=dim,k=15,source_manifest_id=spec.get('source_manifest_id'),role_identity=spec.get('role_identity'),
        gather_receipt=gather_binding,source_vectors=dict(path=str(src),sha256=sha(src),bytes=src.stat().st_size,
            source_dtype=str(vectors.dtype),normalization='FP32 GPU rowL2 normalization,bitwise chunk-qualified.'),
        cuVS=dict(library_version=__import__('importlib.metadata',fromlist=['version']).version('cuvs-cu12'),
            cagra_index_params=dict(metric='sqeuclidean',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20),
            search=dict(shard_rows=shard_rows,itopk_size=256,search_width=8,candidate_count_per_shard=candidates,query_batch_rows=batch),
            candidate_rerank_metric='FP32cosine,stable original training-row ties,self excluded before shard top15 merge'),
        exact_sample_audit=exact,shards=stages,specification=bind(sp),
        artifacts={f:{**bind(out/f),'bytes':(out/f).stat().st_size} for f in ['knn_indices.npy','knn_cosine_distances.npy','audit_query_rows.npy']},
        code_sha256=sha(Path(__file__)),merge_core=bind(Path(__file__).with_name('sharded_search.py')),
        qualification=bind(spec['required_sharded_qualification']) if spec.get('required_sharded_qualification') else None,
        lease=dict(controller_id=lease['controller_id']),resource=dict(max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        reference_shards_disjoint_and_exhaustive=True,all_training_rows_query_both_indexes=True,
        graph_backend_differs_from_smaller_scale=True,
        limitation='Approximate construction is quality-gated againstfullsupport. This backend change remains explicit inDINO support-scaling interpretation;graph equality withsmaller-scale NN-Descent is not assumed.',
        started_utc=started,elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(out/'graph_receipt.json',result)
    assert exact['gate']['passed'],exact
    print('SHARDED TRAIN GRAPH COMPLETE',n,exact['mean_recall_at_15'],exact['p10_recall_at_15'],flush=True)
    return result


if __name__=='__main__':build(sys.argv[1])
