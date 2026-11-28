"""Memory-bounded CAGRA search; exact FP32 candidate merge across disjoint shards."""
from .common import *
import gc
import time
import sys
import numpy as np
from experiments.benchmark_20261019 import projection_search as legacy


def merge_top15(ids, scores, extra_ids, extra_scores):
    """Stable original-reference-row tie break, independent of shard arrival order."""
    ids=np.concatenate([ids,extra_ids],axis=1)
    scores=np.concatenate([scores,extra_scores],axis=1)
    order=np.argsort(ids,axis=1,kind='stable')
    ids=np.take_along_axis(ids,order,axis=1);scores=np.take_along_axis(scores,order,axis=1)
    order=np.argsort(-scores,axis=1,kind='stable')[:,:15]
    return np.take_along_axis(ids,order,axis=1),np.take_along_axis(scores,order,axis=1)


def search_shard(cp, data, query_inputs, outputs, *, offset, config, check):
    from cuvs.neighbors import cagra
    started=time.monotonic()
    ip=cagra.IndexParams(metric='sqeuclidean',graph_degree=int(config.get('graph_degree',64)),
        intermediate_graph_degree=int(config.get('intermediate_graph_degree',128)),
        build_algo='nn_descent',nn_descent_niter=int(config.get('nn_descent_niter',20)))
    index=cagra.build(ip,data);cp.cuda.Stream.null.synchronize()
    build_seconds=time.monotonic()-started
    batch=int(config.get('query_batch_rows',128));candidates=int(config.get('candidate_count',128))
    params=cagra.SearchParams(itopk_size=int(config.get('itopk_size',256)),
        search_width=int(config.get('search_width',8)),max_queries=batch)
    started=time.monotonic()
    for role,(n,order,reader) in query_inputs.items():
        for begin in range(0,n,batch):
            end=min(begin+batch,n);q=cp.asarray(reader(begin,end,order))
            _,raw=cagra.search(params,index,q,candidates);cand=cp.asarray(raw,dtype=cp.int64)
            assert cand.shape==(end-begin,candidates)
            assert not bool(cp.any((cand<0)|(cand>=len(data))))
            cand.sort(axis=1);sims=cp.einsum('qkd,qd->qk',data[cand],q)
            dup=cp.zeros(cand.shape,dtype=cp.bool_);dup[:,1:]=cand[:,1:]==cand[:,:-1]
            sims[dup]=-cp.inf;rank=cp.argsort(-sims,axis=1,kind='stable')[:,:15]
            local=cp.asnumpy(cp.take_along_axis(cand,rank,axis=1)).astype(np.int32)+offset
            values=cp.asnumpy(cp.take_along_axis(sims,rank,axis=1))
            assert np.isfinite(values).all()
            rows=order[begin:end];old_ids,old_sims=outputs[role]
            merged=merge_top15(old_ids[rows],old_sims[rows],local,values)
            old_ids[rows]=merged[0];old_sims[rows]=merged[1]
            check()
    cp.cuda.Stream.null.synchronize();search_seconds=time.monotonic()-started
    del index;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    return dict(offset=offset,rows=len(data),index_build_seconds=build_seconds,search_seconds=search_seconds)


def exact_audit(cp, ref_reader, n, queries, neighbors, *, chunk=131072, check=lambda:None):
    """Every reference participates; candidates and cutoff read from identical FP32 scores."""
    started=time.monotonic();q=cp.asarray(queries,dtype=cp.float32)
    scores=np.empty((len(q),n),np.float32)
    for a in range(0,n,chunk):
        b=min(a+chunk,n);x=cp.asarray(ref_reader(a,b))
        scores[:,a:b]=cp.asnumpy(q@x.T);del x;check()
    values=[]
    for row,s in enumerate(scores):
        cutoff=np.partition(s,n-15)[n-15];strict=int(np.count_nonzero(s>cutoff));ties=int(np.count_nonzero(s==cutoff))
        selected=s[neighbors[row]]
        values.append((np.count_nonzero(selected>cutoff)+np.count_nonzero(selected==cutoff)*(15-strict)/ties)/15)
    a=np.asarray(values,np.float64)
    return dict(queries=len(a),mean_recall_at_15=float(a.mean()),p10_recall_at_15=float(np.quantile(a,.1)),
        minimum_recall_at_15=float(a.min()),per_query_recall=a.tolist(),fractional_boundary_ties=True,
        method='Exhaustive FP32 cosine over every shard; candidates and boundary share identical tiled GEMM scores.',
        seconds=time.monotonic()-started)


def qualify():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import cupy as cp
    rng=np.random.default_rng(42)
    # Deliberate boundary ties, shuffled shard order, and uneven shard lengths.
    ids=np.tile(np.arange(47),(6,1));scores=rng.integers(0,4,size=ids.shape).astype(np.float32)
    expected=np.argsort(-scores,axis=1,kind='stable')[:,:15]
    for slices in [[(0,17),(17,31),(31,47)],[(31,47),(0,17),(17,31)]]:
        got=np.full((6,15),2**31-1,np.int32);vals=np.full((6,15),-np.inf,np.float32)
        for a,b in slices:got,vals=merge_top15(got,vals,ids[:,a:b],scores[:,a:b])
        np.testing.assert_array_equal(got,expected)
    x=rng.normal(size=(2048,64)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
    q=rng.normal(size=(33,64)).astype(np.float32);q/=np.linalg.norm(q,axis=1,keepdims=True)
    output={'fixture':(np.full((len(q),15),2**31-1,np.int32),np.full((len(q),15),-np.inf,np.float32))}
    inputs={'fixture':(len(q),np.arange(len(q)),lambda a,b,order:q[order[a:b]])}
    for a,b in [(0,1024),(1024,2048)]:
        data=cp.asarray(x[a:b]);search_shard(cp,data,inputs,output,offset=a,config={'query_batch_rows':17},check=require_active_lease)
        del data;cp.get_default_memory_pool().free_all_blocks()
    audit=exact_audit(cp,lambda a,b:x[a:b],len(x),q,output['fixture'][0],chunk=317,check=require_active_lease)
    assert audit['mean_recall_at_15']>=.95 and audit['p10_recall_at_15']>=.9,audit
    write(ROOT/'reports/sharded-search-qualification-v1.json',dict(status='passed',merge_tie_and_shard_order_oracle=True,
        exact_full_support_audit=audit,core=bind(Path(__file__)),completed_utc=now()))


def run(spec_path):
    from basemap.run_controller import require_active_lease
    lease=require_active_lease();started=time.monotonic()
    sp=Path(spec_path);spec=read(sp)
    assert spec['query_roles']==['dev_queries','ref_heldout','projection']
    qual=ROOT/'reports/sharded-search-qualification-v1.json';qr=read(qual)
    assert qr['status']=='passed' and qr['core']==bind(Path(__file__))
    contract=legacy.audit_manifest(spec)
    import cupy as cp
    from experiments.benchmark_20261019.source_store import open_verified_store
    cp.get_default_memory_pool().set_limit(size=28*1024**3)
    store=open_verified_store(spec['inputs']['source_vector_store_manifest'])
    train={'name':'train',**spec['roles']['train']};reference_identity=legacy._array_role_identity(train)
    ref,ref_rows=legacy._role_matrix(spec,train,store);assert ref_rows is None
    n=len(ref);assert n==4000000
    refs=np.load(train['ids'],mmap_mode='r');out=Path(spec['output_dir']);assert not out.exists();out.mkdir(parents=True)
    query_inputs={};identities={};outputs={};audit_inputs={}
    for role in spec['query_roles']:
        rs={'name':role,**spec['roles'][role]};identities[role]=legacy._array_role_identity(rs)
        qs,rows=legacy._role_matrix(spec,rs,store);nq=int(rs['rows'])
        assert np.intersect1d(refs,np.load(rs['ids'],mmap_mode='r'),assume_unique=True).size==0
        order=np.argsort(rows,kind='stable').astype(np.int64)
        reader=lambda a,b,o,qs=qs,rows=rows:legacy._read_block(qs,rows,a,b,order=o)
        query_inputs[role]=(nq,order,reader)
        outputs[role]=(np.full((nq,15),2**31-1,np.int32),np.full((nq,15),-np.inf,np.float32))
        sample=np.sort(np.random.default_rng(int(spec.get('audit_seed',20261019))).choice(nq,min(128,nq),replace=False)).astype(np.int32)
        audit_q=np.stack([legacy._read_block(qs,rows,int(i),int(i)+1)[0] for i in sample])
        audit_inputs[role]=(sample,audit_q)
    stages=[]
    ref_reader=lambda a,b:legacy._read_block(ref,None,a,b)
    for a in range(0,n,2000000):
        b=min(a+2000000,n);data=cp.empty((b-a,ref.shape[1]),cp.float32)
        upload=time.monotonic()
        for c in range(a,b,16384):
            d=min(c+16384,b);data[c-a:d-a]=cp.asarray(ref_reader(c,d));require_active_lease()
        cp.cuda.Stream.null.synchronize();upload=time.monotonic()-upload
        stage=search_shard(cp,data,query_inputs,outputs,offset=a,config=spec,check=require_active_lease)
        stage['reference_upload_seconds']=upload;stages.append(stage)
        del data;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        write(out/f'shard-{a}.json',dict(status='complete',**stage,completed_utc=now()))
    query_results={}
    for role,(nq,order,_) in query_inputs.items():
        nearest,cosine=outputs[role];sample,q=audit_inputs[role]
        assert nearest.min()>=0 and nearest.max()<n and np.isfinite(cosine).all()
        assert not np.any(np.diff(np.sort(nearest,axis=1),axis=1)==0)
        assert not np.any(np.diff(cosine,axis=1)>2e-6)
        audit=exact_audit(cp,ref_reader,n,q,nearest[sample],check=require_active_lease)
        mean=float(spec.get('gate_mean_recall',.95));p10=float(spec.get('gate_p10_recall',.9))
        audit['gate']=dict(mean_minimum=mean,p10_minimum=p10,passed=audit['mean_recall_at_15']>=mean and audit['p10_recall_at_15']>=p10)
        artifacts={}
        for key,value in [('nearest_indices',nearest),('cosine_similarities',cosine),('audit_query_rows',sample),('read_order',order)]:
            path=out/f'{role}.{key}.npy';np.save(path,value);artifacts[key]={**bind(path),'bytes':path.stat().st_size}
        query_results[role]=dict(query_identity=identities[role],query_rows=nq,exact_sample_audit=audit,artifacts=artifacts)
    path=out/'reference_read_order.npy';np.save(path,np.arange(n,dtype=np.int64))
    store.close();passed=all(v['exact_sample_audit']['gate']['passed'] for v in query_results.values())
    result=dict(status='complete' if passed else 'quality_gate_failed',dataset=spec['dataset'],
        reference_identity=reference_identity,query_results=query_results,reference_rows=n,dimensions=ref.shape[1],
        query_rows={k:v['query_rows'] for k,v in query_results.items()},role_names=list(query_results),
        role_manifest_id=spec['role_manifest_id'],role_manifest_sha256=spec['role_manifest_sha256'],role_manifest=contract,
        specification=bind(sp),qualification=bind(qual),shards=stages,source=bind(Path(__file__)),
        search_config=dict(shard_rows=2000000,candidates_per_shard=int(spec.get('candidate_count',128)),
            arithmetic='FP32 normalization and cosine candidate reranking',merge='Exact top15 merge; original reference row stable ties'),
        source_ordering=dict(method='Reference role order; queries read in physical source order and scattered to role order',
            reference_role_row_permutation=bind(path)),artifacts=dict(reference_read_order={**bind(path),'bytes':path.stat().st_size}),
        exact_sample_audit={k:v['exact_sample_audit'] for k,v in query_results.items()},test_gate=None,
        elapsed_seconds=time.monotonic()-started,gpu_lease_controller_id=lease['controller_id'],completed_utc=now())
    write(out/'search_receipt.json',result);assert passed,result['exact_sample_audit']


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(sys.argv[1])
